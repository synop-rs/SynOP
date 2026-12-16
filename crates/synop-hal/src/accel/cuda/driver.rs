//! Module `057`: Runtime-loaded CUDA Driver API (`libcuda.so.1`, `cuGetProcAddress_v2` ABI 12000+),
//! optional `libnvrtc.so.12` runtime compiler, 1-cycle TLS context cache, and RFC 1857 drop-safe resources.

use core::any::Any;
use core::cell::Cell;
use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use core::fmt;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::ffi::CString;
use std::sync::{Arc, RwLock};

use crate::core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBuffer, DeviceCapabilitiesSummary,
    DeviceCapabilitiesTable, DeviceHandle, DeviceKind, EventFlags, ExecutionContext,
    ExecutionStream, HalError, HalEventToken, HalResult, HardwareDevice, KernelArgs, KernelSpec,
    MemoryCopyKind, PartitionId, StreamGenId, StreamId, StreamKey, StreamLeaseKind, StreamPriority,
};
use crate::pal::{
    DriverProbeResult, DriverProbeSpec, DynamicLib, ForkEpochStamp, LibrarySearchPolicy,
    LoaderError, SymbolResolver,
};

// CUDA Driver API constants
const CUDA_SUCCESS: i32 = 0;
const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
const CUDA_ERROR_NOT_READY: i32 = 600;
const CU_STREAM_NON_BLOCKING: u32 = 0x01;
const CU_EVENT_DEFAULT: u32 = 0x00;
const CU_EVENT_DISABLE_TIMING: u32 = 0x02;
const CU_EVENT_BLOCKING_SYNC: u32 = 0x01;

// CUdevice_attribute enum values (stable CUDA Driver ABI)
const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 1;
const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: i32 = 2;
const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: i32 = 3;
const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: i32 = 4;
const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: i32 = 5;
const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: i32 = 6;
const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: i32 = 7;
const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;
const CU_DEVICE_ATTRIBUTE_WARP_SIZE: i32 = 10;
const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: i32 = 13;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: i32 = 36;
const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: i32 = 37;
const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: i32 = 38;
const CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT: i32 = 40;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

type CuInitFn = unsafe extern "C" fn(c_uint) -> c_int;
type CuDriverGetVersionFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type CuGetProcAddressV2Fn =
    unsafe extern "C" fn(*const c_char, *mut *mut c_void, c_int, u64, *mut c_int) -> c_int;
type CuDeviceGetCountFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type CuDeviceGetFn = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
type CuDeviceTotalMemV2Fn = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
type CuDeviceGetAttributeFn = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
type CuDevicePrimaryCtxRetainFn = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
type CuDevicePrimaryCtxReleaseV2Fn = unsafe extern "C" fn(c_int) -> c_int;
type CuCtxSetCurrentFn = unsafe extern "C" fn(usize) -> c_int;
type CuCtxSynchronizeFn = unsafe extern "C" fn() -> c_int;
type CuMemGetInfoV2Fn = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type CuMemAllocV2Fn = unsafe extern "C" fn(*mut u64, usize) -> c_int;
type CuMemFreeV2Fn = unsafe extern "C" fn(u64) -> c_int;
type CuMemsetD8AsyncFn = unsafe extern "C" fn(u64, u8, usize, usize) -> c_int;
type CuMemcpyHtoDAsyncV2Fn = unsafe extern "C" fn(u64, *const c_void, usize, usize) -> c_int;
type CuMemcpyDtoHAsyncV2Fn = unsafe extern "C" fn(*mut c_void, u64, usize, usize) -> c_int;
type CuMemcpyDtoDAsyncV2Fn = unsafe extern "C" fn(u64, u64, usize, usize) -> c_int;
type CuStreamCreateWithPriorityFn = unsafe extern "C" fn(*mut usize, c_uint, c_int) -> c_int;
type CuStreamDestroyV2Fn = unsafe extern "C" fn(usize) -> c_int;
type CuStreamSynchronizeFn = unsafe extern "C" fn(usize) -> c_int;
type CuStreamWaitEventFn = unsafe extern "C" fn(usize, usize, c_uint) -> c_int;
type CuEventCreateFn = unsafe extern "C" fn(*mut usize, c_uint) -> c_int;
type CuEventDestroyV2Fn = unsafe extern "C" fn(usize) -> c_int;
type CuEventRecordFn = unsafe extern "C" fn(usize, usize) -> c_int;
type CuEventQueryFn = unsafe extern "C" fn(usize) -> c_int;
type CuEventElapsedTimeFn = unsafe extern "C" fn(*mut f32, usize, usize) -> c_int;
type CuModuleLoadDataExFn =
    unsafe extern "C" fn(*mut usize, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> c_int;
type CuModuleUnloadFn = unsafe extern "C" fn(usize) -> c_int;
type CuModuleGetFunctionFn = unsafe extern "C" fn(*mut usize, usize, *const c_char) -> c_int;
type CuFuncSetAttributeFn = unsafe extern "C" fn(usize, c_int, c_int) -> c_int;
const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
type CuLaunchKernelFn = unsafe extern "C" fn(
    usize,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    usize,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;
type CuStreamBeginCaptureV2Fn = unsafe extern "C" fn(usize, c_int) -> c_int;
type CuStreamEndCaptureFn = unsafe extern "C" fn(usize, *mut usize) -> c_int;
type CuGraphInstantiateWithFlagsFn = unsafe extern "C" fn(*mut usize, usize, u64) -> c_int;
type CuGraphLaunchFn = unsafe extern "C" fn(usize, usize) -> c_int;
type CuGraphDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CuGraphExecDestroyFn = unsafe extern "C" fn(usize) -> c_int;
// VMM Driver API (CUDA 10.2+)
type CuMemGetAllocGranularityFn = unsafe extern "C" fn(*mut usize, *const c_void, c_int) -> c_int;
type CuMemAddressReserveFn = unsafe extern "C" fn(*mut u64, usize, usize, u64, u64) -> c_int;
type CuMemAddressFreeFn = unsafe extern "C" fn(u64, usize) -> c_int;
type CuMemCreateFn = unsafe extern "C" fn(*mut u64, usize, *const c_void, u64) -> c_int;
type CuMemReleaseFn = unsafe extern "C" fn(u64) -> c_int;
type CuMemMapFn = unsafe extern "C" fn(u64, usize, usize, u64, u64) -> c_int;
type CuMemUnmapFn = unsafe extern "C" fn(u64, usize) -> c_int;
type CuMemSetAccessFn = unsafe extern "C" fn(u64, usize, *const c_void, usize) -> c_int;
// Green Context API (CUDA 12.4+ optional)
type CuDeviceGetDevResourceFn = unsafe extern "C" fn(c_int, *mut c_void, c_int) -> c_int;
type CuDevSmResourceSplitByCountFn =
    unsafe extern "C" fn(*mut c_void, *mut c_uint, *const c_void, *mut c_void, c_uint, c_uint) -> c_int;
type CuDevResourceGenerateDescFn = unsafe extern "C" fn(*mut usize, *mut c_void, c_uint) -> c_int;
type CuGreenCtxCreateFn = unsafe extern "C" fn(*mut usize, usize, c_int, c_uint) -> c_int;
type CuGreenCtxDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type CuGetErrorNameFn = unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int;

// NVRTC runtime compiler C ABI
type NvrtcCreateProgramFn = unsafe extern "C" fn(
    *mut usize,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type NvrtcDestroyProgramFn = unsafe extern "C" fn(*mut usize) -> c_int;
type NvrtcCompileProgramFn = unsafe extern "C" fn(usize, c_int, *const *const c_char) -> c_int;
type NvrtcGetProgramLogSizeFn = unsafe extern "C" fn(usize, *mut usize) -> c_int;
type NvrtcGetProgramLogFn = unsafe extern "C" fn(usize, *mut c_char) -> c_int;
type NvrtcGetPtxSizeFn = unsafe extern "C" fn(usize, *mut usize) -> c_int;
type NvrtcGetPtxFn = unsafe extern "C" fn(usize, *mut c_char) -> c_int;
type NvrtcVersionFn = unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int;

// ============================================================================
// CudaError
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaError {
    DriverNotFound(LoaderError),
    IncompatibleDriverAbi {
        found_version: i32,
        min_required: i32,
    },
    ForkedChildContextInvalid {
        expected_epoch: u64,
        actual_epoch: u64,
    },
    ApiError {
        op: &'static str,
        code: i32,
        name: Box<str>,
    },
    OutOfMemory {
        requested_bytes: usize,
        device: DeviceHandle,
    },
    IllegalSyncDuringCapture {
        stream_id: StreamId,
    },
    DeviceShutDown(DeviceHandle),
    EventPoolExhausted {
        capacity: usize,
    },
    EventTimingDisabled(HalEventToken),
    InvalidKernelBinary {
        detail: Box<str>,
    },
    StreamDeviceMismatch {
        expected: DeviceHandle,
        actual: DeviceHandle,
    },
    UnsupportedFeature {
        feature: &'static str,
        sm_arch: u32,
    },
}

impl CudaError {
    pub fn into_hal(self, device: DeviceHandle) -> HalError {
        match self {
            Self::DriverNotFound(e) => HalError::Loader(e),
            Self::IncompatibleDriverAbi {
                found_version,
                min_required,
            } => HalError::DriverBackendError {
                device,
                backend: "cuda",
                raw_code: found_version as i64,
                message: format!(
                    "incompatible CUDA driver ABI {found_version} < {min_required}"
                )
                .into_boxed_str(),
            },
            Self::ForkedChildContextInvalid {
                expected_epoch,
                actual_epoch,
            } => HalError::ForkedChildContextInvalid {
                device,
                expected_epoch,
                actual_epoch,
            },
            Self::ApiError { op, code, name } => HalError::DriverBackendError {
                device,
                backend: "cuda",
                raw_code: code as i64,
                message: format!("{op} failed: {name} ({code})").into_boxed_str(),
            },
            Self::OutOfMemory {
                requested_bytes,
                device: d,
            } => HalError::OutOfMemory {
                device: d,
                requested_bytes,
                available_bytes: None,
            },
            Self::IllegalSyncDuringCapture { stream_id } => {
                HalError::IllegalSyncDuringCapture { device, stream_id }
            }
            Self::DeviceShutDown(d) => HalError::DeviceShutDown(d),
            Self::EventPoolExhausted { capacity } => {
                HalError::EventPoolExhausted { device, capacity }
            }
            Self::EventTimingDisabled(t) => HalError::EventTimingDisabled(t),
            Self::InvalidKernelBinary { detail } => HalError::KernelCompileFailed {
                device,
                kernel_name: Box::from("cuda_module"),
                log: detail,
            },
            Self::StreamDeviceMismatch { expected, actual } => {
                HalError::DeviceMismatch { expected, actual }
            }
            Self::UnsupportedFeature { feature, .. } => HalError::UnsupportedCapability {
                device,
                capability: feature,
            },
        }
    }
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaError {}

// ============================================================================
// CudaDriverApiVTable (zero static libcuda, cuGetProcAddress_v2 ABI 12000+)
// ============================================================================

fn probe_cuda_driver_abi(resolver: &SymbolResolver) -> Result<u32, LoaderError> {
    // SAFETY: `cuDriverGetVersion` takes `*mut c_int` and returns `CUresult`.
    let get_ver: CuDriverGetVersionFn = unsafe { resolver.resolve_fn(c"cuDriverGetVersion") }?;
    let mut ver: c_int = 0;
    // SAFETY: valid pointer `ver`.
    let rc = unsafe { get_ver(&mut ver) };
    if rc != CUDA_SUCCESS || ver < 0 {
        return Err(LoaderError::IncompatibleAbi {
            driver_name: "cuda",
            found_version: None,
            min_required: 12000,
        });
    }
    Ok(ver as u32)
}

pub struct CudaDriverApiVTable {
    pub driver_version: i32,
    cu_get_proc_address_v2: Option<CuGetProcAddressV2Fn>,
    cu_init: CuInitFn,
    cu_device_get_count: CuDeviceGetCountFn,
    cu_device_get: CuDeviceGetFn,
    cu_device_get_name: CuDeviceGetNameFn,
    cu_device_total_mem_v2: CuDeviceTotalMemV2Fn,
    cu_device_get_attribute: CuDeviceGetAttributeFn,
    cu_device_primary_ctx_retain: CuDevicePrimaryCtxRetainFn,
    cu_device_primary_ctx_release_v2: CuDevicePrimaryCtxReleaseV2Fn,
    cu_ctx_set_current: CuCtxSetCurrentFn,
    cu_ctx_synchronize: CuCtxSynchronizeFn,
    cu_mem_get_info_v2: CuMemGetInfoV2Fn,
    cu_mem_alloc_v2: CuMemAllocV2Fn,
    cu_mem_free_v2: CuMemFreeV2Fn,
    cu_memset_d8_async: CuMemsetD8AsyncFn,
    cu_memcpy_htod_async_v2: CuMemcpyHtoDAsyncV2Fn,
    cu_memcpy_dtoh_async_v2: CuMemcpyDtoHAsyncV2Fn,
    cu_memcpy_dtod_async_v2: CuMemcpyDtoDAsyncV2Fn,
    cu_stream_create_with_priority: CuStreamCreateWithPriorityFn,
    cu_stream_destroy_v2: CuStreamDestroyV2Fn,
    cu_stream_synchronize: CuStreamSynchronizeFn,
    cu_stream_wait_event: CuStreamWaitEventFn,
    cu_event_create: CuEventCreateFn,
    cu_event_destroy_v2: CuEventDestroyV2Fn,
    cu_event_record: CuEventRecordFn,
    cu_event_query: CuEventQueryFn,
    cu_event_elapsed_time: CuEventElapsedTimeFn,
    pub(crate) cu_module_load_data_ex: CuModuleLoadDataExFn,
    pub(crate) cu_module_unload: CuModuleUnloadFn,
    pub(crate) cu_module_get_function: CuModuleGetFunctionFn,
    pub(crate) cu_func_set_attribute: Option<CuFuncSetAttributeFn>,
    pub(crate) cu_launch_kernel: CuLaunchKernelFn,
    pub(crate) cu_stream_begin_capture_v2: CuStreamBeginCaptureV2Fn,
    pub(crate) cu_stream_end_capture: CuStreamEndCaptureFn,
    pub(crate) cu_graph_instantiate_with_flags: CuGraphInstantiateWithFlagsFn,
    pub(crate) cu_graph_launch: CuGraphLaunchFn,
    pub(crate) cu_graph_destroy: CuGraphDestroyFn,
    pub(crate) cu_graph_exec_destroy: CuGraphExecDestroyFn,
    pub(crate) cu_mem_get_alloc_granularity: CuMemGetAllocGranularityFn,
    pub(crate) cu_mem_address_reserve: CuMemAddressReserveFn,
    pub(crate) cu_mem_address_free: CuMemAddressFreeFn,
    pub(crate) cu_mem_create: CuMemCreateFn,
    pub(crate) cu_mem_release: CuMemReleaseFn,
    pub(crate) cu_mem_map: CuMemMapFn,
    pub(crate) cu_mem_unmap: CuMemUnmapFn,
    pub(crate) cu_mem_set_access: CuMemSetAccessFn,
    pub(crate) cu_device_get_dev_resource: Option<CuDeviceGetDevResourceFn>,
    pub(crate) cu_dev_sm_resource_split_by_count: Option<CuDevSmResourceSplitByCountFn>,
    pub(crate) cu_dev_resource_generate_desc: Option<CuDevResourceGenerateDescFn>,
    pub(crate) cu_green_ctx_create: Option<CuGreenCtxCreateFn>,
    pub(crate) cu_green_ctx_destroy: Option<CuGreenCtxDestroyFn>,
    cu_get_error_name: Option<CuGetErrorNameFn>,
    /// RFC 1857 LAST field: `libcuda.so.1` unloads only after every context/handle has dropped.
    _lib: Arc<DynamicLib>,
}

// SAFETY: CUDA Driver API function pointers are process-global and thread-safe.
unsafe impl Send for CudaDriverApiVTable {}
unsafe impl Sync for CudaDriverApiVTable {}

impl CudaDriverApiVTable {
    pub const PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "cuda",
        linux_candidates: &["libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"],
        windows_candidates: &["nvcuda.dll"],
        macos_candidates: &[],
        required_symbols: &[c"cuInit", c"cuDriverGetVersion", c"cuDeviceGetCount"],
        abi_probe_fn: Some(probe_cuda_driver_abi),
        min_abi_version: 12000,
        policy: LibrarySearchPolicy::SystemOnly,
    };

    pub fn probe_and_load() -> Result<Option<Arc<Self>>, CudaError> {
        static CACHED: std::sync::OnceLock<Option<Arc<CudaDriverApiVTable>>> =
            std::sync::OnceLock::new();
        if let Some(cached) = CACHED.get() {
            return Ok(cached.clone());
        }
        let loaded = Self::probe_and_load_uncached()?;
        let _ = CACHED.set(loaded.clone());
        Ok(loaded)
    }

    fn probe_and_load_uncached() -> Result<Option<Arc<Self>>, CudaError> {
        let (lib, abi_ver) = match Self::PROBE_SPEC.probe() {
            DriverProbeResult::Found {
                lib, abi_version, ..
            } => (lib, abi_version as i32),
            DriverProbeResult::NotInstalled { .. } => return Ok(None),
            DriverProbeResult::IncompatibleAbi {
                found_abi_version,
                min_required_abi,
                ..
            } => {
                return Err(CudaError::IncompatibleDriverAbi {
                    found_version: found_abi_version.unwrap_or(0) as i32,
                    min_required: min_required_abi as i32,
                });
            }
        };

        let resolver = lib.resolver();
        // SAFETY: symbol signatures match NVIDIA CUDA 12.x Driver API C headers.
        let cu_get_proc_address_v2: Option<CuGetProcAddressV2Fn> =
            unsafe { resolver.resolve_optional_fn(c"cuGetProcAddress_v2") };

        let resolve = |sym: &'static CStr, fallback_sym: &'static CStr| -> Result<*mut c_void, CudaError> {
            if let Some(gpa) = cu_get_proc_address_v2 {
                let mut pfn: *mut c_void = ptr::null_mut();
                let mut status: c_int = 0;
                // SAFETY: querying ABI-pinned 12000 symbol pointer via `cuGetProcAddress_v2`.
                let rc = unsafe { gpa(sym.as_ptr(), &mut pfn, 12000, 0, &mut status) };
                if rc == CUDA_SUCCESS && !pfn.is_null() {
                    return Ok(pfn);
                }
            }
            resolver
                .resolve_raw(fallback_sym)
                .map(|p| p.as_ptr())
                .map_err(CudaError::DriverNotFound)
        };

        macro_rules! load_fn {
            ($base:literal, $v2:literal, $ty:ty) => {{
                let p = resolve($base, $v2)?;
                // SAFETY: validated pointer size/alignment and exact CUDA Driver API signature.
                unsafe { core::mem::transmute_copy::<*mut c_void, $ty>(&p) }
            }};
        }

        let cu_init: CuInitFn = load_fn!(c"cuInit", c"cuInit", CuInitFn);
        // SAFETY: initialize CUDA driver before calling device/context queries.
        let rc_init = unsafe { cu_init(0) };
        const CUDA_ERROR_NO_DEVICE: i32 = 100;
        if rc_init == CUDA_ERROR_NO_DEVICE {
            return Ok(None);
        }
        if rc_init != CUDA_SUCCESS {
            return Err(CudaError::ApiError {
                op: "cuInit",
                code: rc_init,
                name: Box::from("CUDA_INIT_FAILED"),
            });
        }

        let cu_get_error_name: Option<CuGetErrorNameFn> =
            unsafe { resolver.resolve_optional_fn(c"cuGetErrorName") };

        let vtable = Self {
            driver_version: abi_ver,
            cu_get_proc_address_v2,
            cu_init,
            cu_device_get_count: load_fn!(c"cuDeviceGetCount", c"cuDeviceGetCount", CuDeviceGetCountFn),
            cu_device_get: load_fn!(c"cuDeviceGet", c"cuDeviceGet", CuDeviceGetFn),
            cu_device_get_name: load_fn!(c"cuDeviceGetName", c"cuDeviceGetName", CuDeviceGetNameFn),
            cu_device_total_mem_v2: load_fn!(c"cuDeviceTotalMem", c"cuDeviceTotalMem_v2", CuDeviceTotalMemV2Fn),
            cu_device_get_attribute: load_fn!(c"cuDeviceGetAttribute", c"cuDeviceGetAttribute", CuDeviceGetAttributeFn),
            cu_device_primary_ctx_retain: load_fn!(c"cuDevicePrimaryCtxRetain", c"cuDevicePrimaryCtxRetain", CuDevicePrimaryCtxRetainFn),
            cu_device_primary_ctx_release_v2: load_fn!(c"cuDevicePrimaryCtxRelease", c"cuDevicePrimaryCtxRelease_v2", CuDevicePrimaryCtxReleaseV2Fn),
            cu_ctx_set_current: load_fn!(c"cuCtxSetCurrent", c"cuCtxSetCurrent", CuCtxSetCurrentFn),
            cu_ctx_synchronize: load_fn!(c"cuCtxSynchronize", c"cuCtxSynchronize", CuCtxSynchronizeFn),
            cu_mem_get_info_v2: load_fn!(c"cuMemGetInfo", c"cuMemGetInfo_v2", CuMemGetInfoV2Fn),
            cu_mem_alloc_v2: load_fn!(c"cuMemAlloc", c"cuMemAlloc_v2", CuMemAllocV2Fn),
            cu_mem_free_v2: load_fn!(c"cuMemFree", c"cuMemFree_v2", CuMemFreeV2Fn),
            cu_memset_d8_async: load_fn!(c"cuMemsetD8Async", c"cuMemsetD8Async", CuMemsetD8AsyncFn),
            cu_memcpy_htod_async_v2: load_fn!(c"cuMemcpyHtoDAsync", c"cuMemcpyHtoDAsync_v2", CuMemcpyHtoDAsyncV2Fn),
            cu_memcpy_dtoh_async_v2: load_fn!(c"cuMemcpyDtoHAsync", c"cuMemcpyDtoHAsync_v2", CuMemcpyDtoHAsyncV2Fn),
            cu_memcpy_dtod_async_v2: load_fn!(c"cuMemcpyDtoDAsync", c"cuMemcpyDtoDAsync_v2", CuMemcpyDtoDAsyncV2Fn),
            cu_stream_create_with_priority: load_fn!(c"cuStreamCreateWithPriority", c"cuStreamCreateWithPriority", CuStreamCreateWithPriorityFn),
            cu_stream_destroy_v2: load_fn!(c"cuStreamDestroy", c"cuStreamDestroy_v2", CuStreamDestroyV2Fn),
            cu_stream_synchronize: load_fn!(c"cuStreamSynchronize", c"cuStreamSynchronize", CuStreamSynchronizeFn),
            cu_stream_wait_event: load_fn!(c"cuStreamWaitEvent", c"cuStreamWaitEvent", CuStreamWaitEventFn),
            cu_event_create: load_fn!(c"cuEventCreate", c"cuEventCreate", CuEventCreateFn),
            cu_event_destroy_v2: load_fn!(c"cuEventDestroy", c"cuEventDestroy_v2", CuEventDestroyV2Fn),
            cu_event_record: load_fn!(c"cuEventRecord", c"cuEventRecord", CuEventRecordFn),
            cu_event_query: load_fn!(c"cuEventQuery", c"cuEventQuery", CuEventQueryFn),
            cu_event_elapsed_time: load_fn!(c"cuEventElapsedTime", c"cuEventElapsedTime", CuEventElapsedTimeFn),
            cu_module_load_data_ex: load_fn!(c"cuModuleLoadDataEx", c"cuModuleLoadDataEx", CuModuleLoadDataExFn),
            cu_module_unload: load_fn!(c"cuModuleUnload", c"cuModuleUnload", CuModuleUnloadFn),
            cu_module_get_function: load_fn!(c"cuModuleGetFunction", c"cuModuleGetFunction", CuModuleGetFunctionFn),
            cu_func_set_attribute: unsafe { resolver.resolve_optional_fn(c"cuFuncSetAttribute") },
            cu_launch_kernel: load_fn!(c"cuLaunchKernel", c"cuLaunchKernel", CuLaunchKernelFn),
            cu_stream_begin_capture_v2: load_fn!(c"cuStreamBeginCapture", c"cuStreamBeginCapture_v2", CuStreamBeginCaptureV2Fn),
            cu_stream_end_capture: load_fn!(c"cuStreamEndCapture", c"cuStreamEndCapture", CuStreamEndCaptureFn),
            cu_graph_instantiate_with_flags: load_fn!(c"cuGraphInstantiateWithFlags", c"cuGraphInstantiateWithFlags", CuGraphInstantiateWithFlagsFn),
            cu_graph_launch: load_fn!(c"cuGraphLaunch", c"cuGraphLaunch", CuGraphLaunchFn),
            cu_graph_destroy: load_fn!(c"cuGraphDestroy", c"cuGraphDestroy", CuGraphDestroyFn),
            cu_graph_exec_destroy: load_fn!(c"cuGraphExecDestroy", c"cuGraphExecDestroy", CuGraphExecDestroyFn),
            cu_mem_get_alloc_granularity: load_fn!(c"cuMemGetAllocationGranularity", c"cuMemGetAllocationGranularity", CuMemGetAllocGranularityFn),
            cu_mem_address_reserve: load_fn!(c"cuMemAddressReserve", c"cuMemAddressReserve", CuMemAddressReserveFn),
            cu_mem_address_free: load_fn!(c"cuMemAddressFree", c"cuMemAddressFree", CuMemAddressFreeFn),
            cu_mem_create: load_fn!(c"cuMemCreate", c"cuMemCreate", CuMemCreateFn),
            cu_mem_release: load_fn!(c"cuMemRelease", c"cuMemRelease", CuMemReleaseFn),
            cu_mem_map: load_fn!(c"cuMemMap", c"cuMemMap", CuMemMapFn),
            cu_mem_unmap: load_fn!(c"cuMemUnmap", c"cuMemUnmap", CuMemUnmapFn),
            cu_mem_set_access: load_fn!(c"cuMemSetAccess", c"cuMemSetAccess", CuMemSetAccessFn),
            cu_device_get_dev_resource: unsafe { resolver.resolve_optional_fn(c"cuDeviceGetDevResource") },
            cu_dev_sm_resource_split_by_count: unsafe { resolver.resolve_optional_fn(c"cuDevSmResourceSplitByCount") },
            cu_dev_resource_generate_desc: unsafe { resolver.resolve_optional_fn(c"cuDevResourceGenerateDesc") },
            cu_green_ctx_create: unsafe { resolver.resolve_optional_fn(c"cuGreenCtxCreate") },
            cu_green_ctx_destroy: unsafe { resolver.resolve_optional_fn(c"cuGreenCtxDestroy") },
            cu_get_error_name,
            _lib: lib,
        };
        let _ = (vtable.cu_get_proc_address_v2, vtable.cu_init);
        Ok(Some(Arc::new(vtable)))
    }

    pub fn check_rc(&self, rc: i32, op: &'static str) -> Result<(), CudaError> {
        if rc == CUDA_SUCCESS {
            return Ok(());
        }
        let name = if let Some(get_name) = self.cu_get_error_name {
            let mut p: *const c_char = ptr::null();
            // SAFETY: `cuGetErrorName` writes a static C string pointer.
            if unsafe { get_name(rc, &mut p) } == CUDA_SUCCESS && !p.is_null() {
                // SAFETY: static NUL-terminated error name owned by libcuda.
                unsafe { CStr::from_ptr(p) }
                    .to_string_lossy()
                    .into_owned()
                    .into_boxed_str()
            } else {
                Box::from("CUDA_ERROR_UNKNOWN")
            }
        } else {
            Box::from("CUDA_ERROR_UNKNOWN")
        };
        Err(CudaError::ApiError { op, code: rc, name })
    }
}

// ============================================================================
// NvrtcCompiler (runtime-loaded libnvrtc.so.12 -> PTX compilation)
// ============================================================================

pub struct NvrtcCompiler {
    create_program: NvrtcCreateProgramFn,
    destroy_program: NvrtcDestroyProgramFn,
    compile_program: NvrtcCompileProgramFn,
    get_log_size: NvrtcGetProgramLogSizeFn,
    get_log: NvrtcGetProgramLogFn,
    get_ptx_size: NvrtcGetPtxSizeFn,
    get_ptx: NvrtcGetPtxFn,
    nvrtc_major: i32,
    nvrtc_minor: i32,
    _lib: Arc<DynamicLib>,
}

// SAFETY: NVRTC program handles are created and destroyed locally per compile call.
unsafe impl Send for NvrtcCompiler {}
unsafe impl Sync for NvrtcCompiler {}

impl NvrtcCompiler {
    pub const PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "nvrtc",
        linux_candidates: &[
            "libnvrtc.so.13",
            "/usr/local/cuda/lib64/libnvrtc.so.13",
            "libnvrtc.so.12",
            "/usr/local/cuda/lib64/libnvrtc.so.12",
            "libnvrtc.so",
            "/usr/local/cuda/lib64/libnvrtc.so",
        ],
        windows_candidates: &["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"],
        macos_candidates: &[],
        required_symbols: &[
            c"nvrtcCreateProgram",
            c"nvrtcCompileProgram",
            c"nvrtcGetPTXSize",
            c"nvrtcGetPTX",
        ],
        abi_probe_fn: None,
        min_abi_version: 1,
        policy: LibrarySearchPolicy::SystemAndBundled,
    };

    pub fn probe_and_load() -> Option<Arc<Self>> {
        static CACHED_DEFAULT: std::sync::OnceLock<Option<Arc<NvrtcCompiler>>> =
            std::sync::OnceLock::new();
        static PINNED_CUSTOM: std::sync::Mutex<Vec<(String, Arc<NvrtcCompiler>)>> =
            std::sync::Mutex::new(Vec::new());
        if let Ok(custom_path) = std::env::var("SYNOP_NVRTC_PATH") {
            if !custom_path.is_empty() {
                if let Ok(g) = PINNED_CUSTOM.lock() {
                    if let Some((_, c)) = g.iter().find(|(p, _)| *p == custom_path) {
                        return Some(c.clone());
                    }
                }
                let loaded = Self::probe_and_load_uncached(Some(&custom_path))?;
                if let Ok(mut g) = PINNED_CUSTOM.lock() {
                    g.push((custom_path, loaded.clone()));
                }
                return Some(loaded);
            }
        }
        CACHED_DEFAULT
            .get_or_init(|| Self::probe_and_load_uncached(None))
            .clone()
    }

    fn probe_and_load_uncached(custom_path: Option<&str>) -> Option<Arc<Self>> {
        let lib = if let Some(p) = custom_path {
            DynamicLib::open(p, LibrarySearchPolicy::SystemAndBundled)
                .ok()
                .map(Arc::new)?
        } else {
            Self::PROBE_SPEC.probe().into_lib()?.0
        };
        let r = lib.resolver();
        // SAFETY: exact NVRTC C ABI signatures.
        unsafe {
            let version_fn: Option<NvrtcVersionFn> = r.resolve_optional_fn(c"nvrtcVersion");
            let (mut major, mut minor) = (12i32, 0i32);
            if let Some(vf) = version_fn {
                let _ = vf(&mut major, &mut minor);
            }
            Some(Arc::new(Self {
                create_program: r.resolve_fn(c"nvrtcCreateProgram").ok()?,
                destroy_program: r.resolve_fn(c"nvrtcDestroyProgram").ok()?,
                compile_program: r.resolve_fn(c"nvrtcCompileProgram").ok()?,
                get_log_size: r.resolve_fn(c"nvrtcGetProgramLogSize").ok()?,
                get_log: r.resolve_fn(c"nvrtcGetProgramLog").ok()?,
                get_ptx_size: r.resolve_fn(c"nvrtcGetPTXSize").ok()?,
                get_ptx: r.resolve_fn(c"nvrtcGetPTX").ok()?,
                nvrtc_major: major,
                nvrtc_minor: minor,
                _lib: lib,
            }))
        }
    }

    /// Returns `(major, minor)` of the loaded `libnvrtc` toolkit (e.g., `(12, 4)` or `(12, 8)`).
    pub const fn toolkit_version(&self) -> (i32, i32) {
        (self.nvrtc_major, self.nvrtc_minor)
    }

    pub fn compile_to_ptx(
        &self,
        source: &str,
        name: &str,
        sm_arch: u32,
    ) -> Result<Vec<u8>, CudaError> {
        let c_src = CString::new(source).map_err(|_| CudaError::InvalidKernelBinary {
            detail: Box::from("NVRTC source contains interior NUL"),
        })?;
        let c_name = CString::new(name).map_err(|_| CudaError::InvalidKernelBinary {
            detail: Box::from("NVRTC program name contains interior NUL"),
        })?;
        let mk_opt = |s: String| -> Result<CString, CudaError> {
            CString::new(s).map_err(|_| CudaError::InvalidKernelBinary {
                detail: Box::from("NVRTC compile option contains interior NUL"),
            })
        };
        let res = crate::core::NvrtcTargetResolver::resolve_for_nvrtc(
            sm_arch,
            self.nvrtc_major,
            self.nvrtc_minor,
        );
        let profile = crate::core::GpuArchProfile::from_cuda_sm(
            (res.resolved_sm / 10) as u16,
            (res.resolved_sm % 10) as u16,
        );
        let arch_opt = mk_opt(res.arch_flag.to_string())?;
        let fast_opt = mk_opt("--use_fast_math".to_owned())?;
        let mut owned_defs = vec![
            mk_opt(format!("-DSYNOP_SM_ARCH={}", res.resolved_sm))?,
            mk_opt(format!("-DSYNOP_REQ_SM_ARCH={sm_arch}"))?,
            mk_opt(format!(
                "-DSYNOP_HAS_CP_ASYNC={}",
                if profile.supports_cp_async { 1 } else { 0 }
            ))?,
            mk_opt(format!(
                "-DSYNOP_HAS_TMA={}",
                if profile.supports_tma && !res.clamped_by_toolkit { 1 } else { 0 }
            ))?,
            mk_opt(format!(
                "-DSYNOP_HAS_WGMMA={}",
                if profile.supports_wgmma && !res.clamped_by_toolkit { 1 } else { 0 }
            ))?,
            mk_opt(format!(
                "-DSYNOP_HAS_TCGEN05_TMEM={}",
                if profile.supports_tcgen05_tmem && !res.clamped_by_toolkit { 1 } else { 0 }
            ))?,
            mk_opt(format!(
                "-DSYNOP_HAS_SM120_MMA={}",
                if profile.supports_sm120_block_scaled_mma && !res.clamped_by_toolkit { 1 } else { 0 }
            ))?,
            mk_opt(format!(
                "-DSYNOP_HAS_FP8_TC={}",
                if profile.supports_fp8_tensorcore { 1 } else { 0 }
            ))?,
            mk_opt(format!(
                "-DSYNOP_HAS_NVFP4_HW={}",
                if profile.supports_nvfp4_hw && !res.clamped_by_toolkit { 1 } else { 0 }
            ))?,
        ];
        let mut prog: usize = 0;
        // SAFETY: valid CStrings; no headers passed.
        let rc = unsafe {
            (self.create_program)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        };
        if rc != 0 {
            return Err(CudaError::InvalidKernelBinary {
                detail: format!("nvrtcCreateProgram failed (rc={rc})").into_boxed_str(),
            });
        }
        let mut opts: Vec<*const c_char> = Vec::with_capacity(2 + owned_defs.len());
        opts.push(arch_opt.as_ptr());
        opts.push(fast_opt.as_ptr());
        for d in &owned_defs {
            opts.push(d.as_ptr());
        }
        // Keep `owned_defs` alive through `compile_program`!
        let _ = &mut owned_defs;
        // SAFETY: valid `prog` and option pointers.
        let crc = unsafe { (self.compile_program)(prog, opts.len() as c_int, opts.as_ptr()) };
        if crc != 0 {
            let mut log_sz: usize = 0;
            // SAFETY: querying compiler diagnostic log.
            unsafe { (self.get_log_size)(prog, &mut log_sz) };
            let mut log_buf = vec![0u8; log_sz.max(1)];
            if log_sz > 0 {
                unsafe { (self.get_log)(prog, log_buf.as_mut_ptr() as *mut c_char) };
            }
            unsafe { (self.destroy_program)(&mut prog) };
            let log_str = String::from_utf8_lossy(&log_buf)
                .trim_end_matches('\0')
                .to_owned();
            return Err(CudaError::InvalidKernelBinary {
                detail: format!("nvrtcCompileProgram failed (rc={crc}):\n{log_str}").into_boxed_str(),
            });
        }

        let mut ptx_sz: usize = 0;
        // SAFETY: querying compiled PTX size.
        let s_rc = unsafe { (self.get_ptx_size)(prog, &mut ptx_sz) };
        if s_rc != 0 || ptx_sz == 0 {
            unsafe { (self.destroy_program)(&mut prog) };
            return Err(CudaError::InvalidKernelBinary {
                detail: format!("nvrtcGetPTXSize failed (rc={s_rc})").into_boxed_str(),
            });
        }
        let mut ptx = vec![0u8; ptx_sz];
        // SAFETY: `ptx` has exact capacity `ptx_sz` including NUL terminator.
        let g_rc = unsafe { (self.get_ptx)(prog, ptx.as_mut_ptr() as *mut c_char) };
        unsafe { (self.destroy_program)(&mut prog) };
        if g_rc != 0 {
            return Err(CudaError::InvalidKernelBinary {
                detail: format!("nvrtcGetPTX failed (rc={g_rc})").into_boxed_str(),
            });
        }
        Ok(ptx)
    }
}

// ============================================================================
// CudaPrimaryContext (1-Cycle TLS Cache + Fork Epoch Guard)
// ============================================================================

thread_local! {
    static TLS_CU_CTX: Cell<(usize, u64)> = const { Cell::new((0, 0)) };
}

pub struct CudaPrimaryContext {
    raw_ctx: usize,
    cu_device: i32,
    fork_epoch: ForkEpochStamp,
    vtable: Arc<CudaDriverApiVTable>,
}

// SAFETY: CUDA primary contexts are thread-safe when bound via `cuCtxSetCurrent`.
unsafe impl Send for CudaPrimaryContext {}
unsafe impl Sync for CudaPrimaryContext {}

impl CudaPrimaryContext {
    pub fn retain(
        vtable: Arc<CudaDriverApiVTable>,
        cu_device: i32,
        fork_epoch: ForkEpochStamp,
    ) -> Result<Arc<Self>, CudaError> {
        let mut raw_ctx: usize = 0;
        // SAFETY: valid `cu_device` handle from `cuDeviceGet`.
        let rc = unsafe { (vtable.cu_device_primary_ctx_retain)(&mut raw_ctx, cu_device) };
        vtable.check_rc(rc, "cuDevicePrimaryCtxRetain")?;
        Ok(Arc::new(Self {
            raw_ctx,
            cu_device,
            fork_epoch,
            vtable,
        }))
    }

    #[inline]
    pub fn bind_current(&self) -> Result<(), CudaError> {
        if let Err((expected_epoch, actual_epoch)) = self.fork_epoch.verify_current() {
            return Err(CudaError::ForkedChildContextInvalid {
                expected_epoch,
                actual_epoch,
            });
        }
        let hit = TLS_CU_CTX.with(|c| {
            let (cached_ctx, cached_epoch) = c.get();
            cached_ctx == self.raw_ctx && cached_epoch == self.fork_epoch.epoch
        });
        if hit {
            return Ok(());
        }
        // SAFETY: `self.raw_ctx` is a live retained CUDA primary context.
        let rc = unsafe { (self.vtable.cu_ctx_set_current)(self.raw_ctx) };
        self.vtable.check_rc(rc, "cuCtxSetCurrent")?;
        TLS_CU_CTX.with(|c| c.set((self.raw_ctx, self.fork_epoch.epoch)));
        Ok(())
    }

    pub fn invalidate_tls_cache() {
        TLS_CU_CTX.with(|c| c.set((0, 0)));
    }

    pub const fn raw_ctx(&self) -> usize {
        self.raw_ctx
    }

    pub const fn cu_device(&self) -> i32 {
        self.cu_device
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.bind_current()?;
        // SAFETY: primary context is bound to current thread.
        let rc = unsafe { (self.vtable.cu_ctx_synchronize)() };
        self.vtable.check_rc(rc, "cuCtxSynchronize")
    }
}

impl Drop for CudaPrimaryContext {
    fn drop(&mut self) {
        if self.fork_epoch.verify_current().is_err() {
            return;
        }
        TLS_CU_CTX.with(|c| {
            if c.get().0 == self.raw_ctx {
                c.set((0, 0));
            }
        });
        // SAFETY: balanced release matching `cuDevicePrimaryCtxRetain`.
        let _ = unsafe { (self.vtable.cu_device_primary_ctx_release_v2)(self.cu_device) };
    }
}

// ============================================================================
// CudaStream, CudaBuffer, CudaEventSlot, CudaCompiledKernel (RFC 1857 Order)
// ============================================================================

pub struct CudaStream {
    key: StreamKey,
    raw_stream: usize,
    priority: StreamPriority,
    lease_kind: StreamLeaseKind,
    owns_handle: bool,
    timeline_cursor: AtomicU64,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

// SAFETY: CUDA non-blocking streams are thread-safe handles.
unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new(
        key: StreamKey,
        priority: StreamPriority,
        lease_kind: StreamLeaseKind,
        primary_ctx: Arc<CudaPrimaryContext>,
        vtable: Arc<CudaDriverApiVTable>,
    ) -> Result<Arc<Self>, CudaError> {
        primary_ctx.bind_current()?;
        let mut raw_stream: usize = 0;
        // SAFETY: primary context is current; `CU_STREAM_NON_BLOCKING` prevents legacy stream 0 stalls.
        let rc = unsafe {
            (vtable.cu_stream_create_with_priority)(
                &mut raw_stream,
                CU_STREAM_NON_BLOCKING,
                if priority.is_high_or_above() { -1 } else { 0 },
            )
        };
        vtable.check_rc(rc, "cuStreamCreateWithPriority")?;
        Ok(Arc::new(Self {
            key,
            raw_stream,
            priority,
            lease_kind,
            owns_handle: true,
            timeline_cursor: AtomicU64::new(0),
            fork_epoch: primary_ctx.fork_epoch,
            primary_ctx,
            vtable,
        }))
    }

    pub const fn raw_stream(&self) -> usize {
        self.raw_stream
    }

    pub const fn lease_kind(&self) -> StreamLeaseKind {
        self.lease_kind
    }

    pub fn next_timeline_value(&self) -> u64 {
        self.timeline_cursor.fetch_add(1, Ordering::Relaxed) + 1
    }
}

impl ExecutionStream for CudaStream {
    fn key(&self) -> StreamKey {
        self.key
    }
    fn device(&self) -> DeviceHandle {
        self.key.device
    }
    fn priority(&self) -> StreamPriority {
        self.priority
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.owns_handle || self.fork_epoch.verify_current().is_err() {
            return;
        }
        if self.primary_ctx.bind_current().is_ok() {
            // SAFETY: valid owned CUstream destroyed before `primary_ctx` and `vtable`.
            let _ = unsafe { (self.vtable.cu_stream_destroy_v2)(self.raw_stream) };
        }
    }
}

pub struct CudaBuffer {
    device: DeviceHandle,
    dev_ptr: u64,
    byte_len: usize,
    align: usize,
    owns_memory: bool,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

// SAFETY: device memory pointer is owned by `CudaBuffer` and synchronized via CUDA streams.
unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

impl CudaBuffer {
    pub const fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }
}

impl DeviceBuffer for CudaBuffer {
    fn device(&self) -> DeviceHandle {
        self.device
    }
    fn byte_len(&self) -> usize {
        self.byte_len
    }
    fn align(&self) -> usize {
        self.align
    }
    fn raw_ptr(&self) -> usize {
        self.dev_ptr as usize
    }
    fn as_host_slice(&self) -> Option<&[u8]> {
        None
    }
    fn as_host_slice_mut(&mut self) -> Option<&mut [u8]> {
        None
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if !self.owns_memory || self.dev_ptr == 0 || self.fork_epoch.verify_current().is_err() {
            return;
        }
        if self.primary_ctx.bind_current().is_ok() {
            // SAFETY: owned allocation freed before `primary_ctx` and `vtable` drop.
            let _ = unsafe { (self.vtable.cu_mem_free_v2)(self.dev_ptr) };
        }
    }
}

pub struct CudaEventSlot {
    raw_event: usize,
    timing_enabled: bool,
    slot_index: u16,
    slot_gen: u16,
    recorded_timeline: AtomicU64,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

// SAFETY: CUDA event handles are thread-safe.
unsafe impl Send for CudaEventSlot {}
unsafe impl Sync for CudaEventSlot {}

impl CudaEventSlot {
    pub fn new(
        primary_ctx: Arc<CudaPrimaryContext>,
        vtable: Arc<CudaDriverApiVTable>,
        slot_index: u16,
        slot_gen: u16,
        flags: EventFlags,
    ) -> Result<Self, CudaError> {
        primary_ctx.bind_current()?;
        let timing_enabled = flags.contains(EventFlags::ENABLE_TIMING);
        let mut cu_flags = if timing_enabled {
            CU_EVENT_DEFAULT
        } else {
            CU_EVENT_DISABLE_TIMING
        };
        if flags.contains(EventFlags::BLOCKING_SYNC) {
            cu_flags |= CU_EVENT_BLOCKING_SYNC;
        }
        let mut raw_event: usize = 0;
        // SAFETY: primary context is current.
        let rc = unsafe { (vtable.cu_event_create)(&mut raw_event, cu_flags) };
        vtable.check_rc(rc, "cuEventCreate")?;
        Ok(Self {
            raw_event,
            timing_enabled,
            slot_index,
            slot_gen,
            recorded_timeline: AtomicU64::new(0),
            fork_epoch: primary_ctx.fork_epoch,
            primary_ctx,
            vtable,
        })
    }

    pub fn record_on(&self, stream: &CudaStream, timeline_val: u64) -> Result<(), CudaError> {
        self.primary_ctx.bind_current()?;
        // SAFETY: valid event and stream handles on the same context.
        let rc = unsafe { (self.vtable.cu_event_record)(self.raw_event, stream.raw_stream()) };
        self.vtable.check_rc(rc, "cuEventRecord")?;
        self.recorded_timeline.store(timeline_val, Ordering::Release);
        Ok(())
    }

    pub fn query_nonblocking(&self) -> Result<bool, CudaError> {
        self.primary_ctx.bind_current()?;
        // SAFETY: non-blocking CUDA event poll.
        let rc = unsafe { (self.vtable.cu_event_query)(self.raw_event) };
        if rc == CUDA_SUCCESS {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            self.vtable.check_rc(rc, "cuEventQuery")?;
            Ok(false)
        }
    }

    pub fn elapsed_ms_since(&self, start: &Self) -> Result<f32, CudaError> {
        if !self.timing_enabled || !start.timing_enabled {
            return Err(CudaError::EventTimingDisabled(HalEventToken::INVALID));
        }
        self.primary_ctx.bind_current()?;
        let mut ms: f32 = 0.0;
        // SAFETY: both events are live and timing-enabled.
        let rc = unsafe { (self.vtable.cu_event_elapsed_time)(&mut ms, start.raw_event, self.raw_event) };
        self.vtable.check_rc(rc, "cuEventElapsedTime")?;
        Ok(ms)
    }

    pub const fn raw_event(&self) -> usize {
        self.raw_event
    }

    pub const fn packed_slot(&self) -> u32 {
        HalEventToken::pack_pool_slot(self.slot_index, self.slot_gen)
    }
}

impl Drop for CudaEventSlot {
    fn drop(&mut self) {
        if self.fork_epoch.verify_current().is_err() {
            return;
        }
        if self.primary_ctx.bind_current().is_ok() {
            // SAFETY: valid owned event handle.
            let _ = unsafe { (self.vtable.cu_event_destroy_v2)(self.raw_event) };
        }
    }
}

pub struct CudaCompiledKernel {
    name: Arc<str>,
    raw_module: usize,
    tma_entry: Option<usize>,
    non_tma_fallback: usize,
    /// High-water mark of dynamic shared memory opted in via `cuFuncSetAttribute` (default 48 KiB).
    max_dynamic_smem: AtomicU32,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

// SAFETY: loaded CUmodule / CUfunction handles are immutable after module load.
unsafe impl Send for CudaCompiledKernel {}
unsafe impl Sync for CudaCompiledKernel {}

impl CudaCompiledKernel {
    pub fn load_module(
        name: &str,
        entry_point: &str,
        fallback_entry_point: Option<&str>,
        image_bytes: &[u8],
        primary_ctx: Arc<CudaPrimaryContext>,
        vtable: Arc<CudaDriverApiVTable>,
    ) -> Result<Self, CudaError> {
        primary_ctx.bind_current()?;
        // Ensure NUL-termination for PTX images.
        let mut nul_buf;
        let img_ptr = if image_bytes.last() == Some(&0) {
            image_bytes.as_ptr() as *const c_void
        } else {
            nul_buf = Vec::with_capacity(image_bytes.len() + 1);
            nul_buf.extend_from_slice(image_bytes);
            nul_buf.push(0);
            nul_buf.as_ptr() as *const c_void
        };

        let mut raw_module: usize = 0;
        // SAFETY: `img_ptr` points to valid PTX/CUBIN bytes; primary context is current.
        let rc = unsafe {
            (vtable.cu_module_load_data_ex)(
                &mut raw_module,
                img_ptr,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        vtable.check_rc(rc, "cuModuleLoadDataEx")?;

        let c_entry = CString::new(entry_point).map_err(|_| CudaError::InvalidKernelBinary {
            detail: Box::from("entry_point contains interior NUL"),
        })?;
        let mut primary_fn: usize = 0;
        // SAFETY: `raw_module` is live and `c_entry` is NUL-terminated.
        let f_rc = unsafe { (vtable.cu_module_get_function)(&mut primary_fn, raw_module, c_entry.as_ptr()) };
        if f_rc != CUDA_SUCCESS {
            unsafe { (vtable.cu_module_unload)(raw_module) };
            return Err(vtable.check_rc(f_rc, "cuModuleGetFunction").unwrap_err());
        }

        let (tma_entry, non_tma_fallback) = if let Some(fb) = fallback_entry_point {
            let c_fb = CString::new(fb).map_err(|_| CudaError::InvalidKernelBinary {
                detail: Box::from("fallback_entry_point contains interior NUL"),
            })?;
            let mut fb_fn: usize = 0;
            let fb_rc =
                unsafe { (vtable.cu_module_get_function)(&mut fb_fn, raw_module, c_fb.as_ptr()) };
            if fb_rc == CUDA_SUCCESS {
                (Some(primary_fn), fb_fn)
            } else {
                (None, primary_fn)
            }
        } else {
            (None, primary_fn)
        };

        Ok(Self {
            name: Arc::from(name),
            raw_module,
            tma_entry,
            non_tma_fallback,
            max_dynamic_smem: AtomicU32::new(32_768),
            fork_epoch: primary_ctx.fork_epoch,
            primary_ctx,
            vtable,
        })
    }

    pub const fn select_entry(&self, tma_eligible: bool) -> usize {
        match (tma_eligible, self.tma_entry) {
            (true, Some(f)) => f,
            _ => self.non_tma_fallback,
        }
    }

    pub const fn has_tma_entry(&self) -> bool {
        self.tma_entry.is_some()
    }
}

impl CompiledKernel for CudaCompiledKernel {
    fn name(&self) -> &str {
        &self.name
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for CudaCompiledKernel {
    fn drop(&mut self) {
        if self.fork_epoch.verify_current().is_err() {
            return;
        }
        if self.primary_ctx.bind_current().is_ok() {
            // SAFETY: unloading owned module before `primary_ctx` drops.
            let _ = unsafe { (self.vtable.cu_module_unload)(self.raw_module) };
        }
    }
}

// ============================================================================
// CudaDevice (implements HardwareDevice)
// ============================================================================

pub struct CudaDevice {
    handle: DeviceHandle,
    cu_device: i32,
    sm_arch: u32,
    capabilities: DeviceCapabilitiesTable,
    default_stream: Arc<CudaStream>,
    events: RwLock<Vec<Arc<CudaEventSlot>>>,
    nvrtc: Option<Arc<NvrtcCompiler>>,
    next_stream_id: AtomicU32,
    next_stream_gen: AtomicU64,
    is_shutdown: AtomicBool,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    vtable: Arc<CudaDriverApiVTable>,
}

impl CudaDevice {
    pub fn enumerate_all() -> HalResult<Vec<Arc<Self>>> {
        let Some(vtable) = CudaDriverApiVTable::probe_and_load()
            .map_err(|e| e.into_hal(DeviceHandle::cuda(0)))?
        else {
            return Ok(Vec::new());
        };
        let mut count: c_int = 0;
        // SAFETY: `cuInit` already succeeded during `probe_and_load`.
        let rc = unsafe { (vtable.cu_device_get_count)(&mut count) };
        vtable
            .check_rc(rc, "cuDeviceGetCount")
            .map_err(|e| e.into_hal(DeviceHandle::cuda(0)))?;

        let nvrtc = NvrtcCompiler::probe_and_load();
        let mut devices = Vec::with_capacity(count.max(0) as usize);
        for ordinal in 0..count {
            let dev = Self::open_ordinal(Arc::clone(&vtable), nvrtc.clone(), ordinal)?;
            devices.push(dev);
        }
        Ok(devices)
    }

    pub fn open_device(ordinal: u32) -> HalResult<Arc<Self>> {
        let vtable = CudaDriverApiVTable::probe_and_load()
            .map_err(|e| e.into_hal(DeviceHandle::cuda(ordinal)))?
            .ok_or_else(|| HalError::DeviceNotFound(DeviceHandle::cuda(ordinal)))?;
        let nvrtc = NvrtcCompiler::probe_and_load();
        Self::open_ordinal(vtable, nvrtc, ordinal as i32)
    }

    fn open_ordinal(
        vtable: Arc<CudaDriverApiVTable>,
        nvrtc: Option<Arc<NvrtcCompiler>>,
        ordinal: i32,
    ) -> HalResult<Arc<Self>> {
        let handle = DeviceHandle::cuda(ordinal as u32);
        let mut cu_device: c_int = 0;
        let rc = unsafe { (vtable.cu_device_get)(&mut cu_device, ordinal) };
        vtable
            .check_rc(rc, "cuDeviceGet")
            .map_err(|e| e.into_hal(handle))?;

        let get_attr = |attr: i32| -> i32 {
            let mut val: c_int = 0;
            let _ = unsafe { (vtable.cu_device_get_attribute)(&mut val, attr, cu_device) };
            val
        };

        let mut name_buf = [0u8; 256];
        let _ = unsafe {
            (vtable.cu_device_get_name)(
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len() as c_int,
                cu_device,
            )
        };
        let name_end = name_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_buf.len());
        let dev_name = String::from_utf8_lossy(&name_buf[..name_end]).into_owned();

        let mut total_mem: usize = 0;
        let _ = unsafe { (vtable.cu_device_total_mem_v2)(&mut total_mem, cu_device) };

        let major = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).max(0) as u16;
        let minor = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).max(0) as u16;
        let sm_arch = (major as u32) * 10 + (minor as u32);

        let summary = DeviceCapabilitiesSummary {
            owner: handle,
            compute_major: major,
            compute_minor: minor,
            multiprocessor_count: get_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).max(0) as u32,
            warp_size: get_attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE).max(32) as u32,
            max_threads_per_block: get_attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK).max(1) as u32,
            max_shared_mem_per_block: get_attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
                .max(0) as u32,
            total_memory_bytes: total_mem as u64,
            l2_cache_bytes: get_attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE).max(0) as u32,
            memory_bus_width_bits: get_attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH).max(0)
                as u32,
            clock_rate_khz: get_attr(CU_DEVICE_ATTRIBUTE_CLOCK_RATE).max(0) as u32,
            memory_clock_khz: get_attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE).max(0) as u32,
            supports_fp16: sm_arch >= 53,
            supports_bf16: sm_arch >= 80,
            supports_tf32: sm_arch >= 80,
            supports_fp8: sm_arch >= 89,
            supports_fp4: sm_arch >= 100,
            _pad: [0; 3],
        };

        let mut capabilities = DeviceCapabilitiesTable::from_summary(
            summary,
            dev_name,
            "NVIDIA",
            format!("sm_{sm_arch}"),
        );
        capabilities.driver_version =
            format!("{}.{}", vtable.driver_version / 1000, (vtable.driver_version % 1000) / 10)
                .into_boxed_str();
        capabilities.abi_version = vtable.driver_version as u32;
        capabilities.max_grid_dims = [
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X).max(1) as u32,
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y).max(1) as u32,
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z).max(1) as u32,
        ];
        capabilities.max_block_dims = [
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X).max(1) as u32,
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y).max(1) as u32,
            get_attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z).max(1) as u32,
        ];
        capabilities.async_engine_count =
            get_attr(CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT).clamp(1, 255) as u8;

        let fork_epoch = ForkEpochStamp::current();
        let primary_ctx = CudaPrimaryContext::retain(Arc::clone(&vtable), cu_device, fork_epoch)
            .map_err(|e| e.into_hal(handle))?;

        let default_key = StreamKey::new(handle, StreamId::DEFAULT, StreamGenId::FIRST);
        let default_stream = CudaStream::new(
            default_key,
            StreamPriority::Normal,
            StreamLeaseKind::Dedicated,
            Arc::clone(&primary_ctx),
            Arc::clone(&vtable),
        )
        .map_err(|e| e.into_hal(handle))?;

        Ok(Arc::new(Self {
            handle,
            cu_device,
            sm_arch,
            capabilities,
            default_stream,
            events: RwLock::new(Vec::new()),
            nvrtc,
            next_stream_id: AtomicU32::new(1),
            next_stream_gen: AtomicU64::new(2),
            is_shutdown: AtomicBool::new(false),
            fork_epoch,
            primary_ctx,
            vtable,
        }))
    }

    pub const fn sm_arch(&self) -> u32 {
        self.sm_arch
    }

    pub const fn cu_device(&self) -> i32 {
        self.cu_device
    }

    /// Binds this GPU's primary CUDA context as current on the calling OS thread (for external C-ABI services like NCCL).
    pub fn bind_current_ctx(&self) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.handle))
    }

    pub fn default_stream(&self) -> Arc<CudaStream> {
        Arc::clone(&self.default_stream)
    }

    pub(crate) fn primary_ctx(&self) -> Arc<CudaPrimaryContext> {
        Arc::clone(&self.primary_ctx)
    }

    pub(crate) fn driver_vtable(&self) -> Arc<CudaDriverApiVTable> {
        Arc::clone(&self.vtable)
    }

    pub(crate) fn fork_epoch(&self) -> ForkEpochStamp {
        self.fork_epoch
    }

    /// Queries `(free_bytes, total_bytes)` on this GPU via `cuMemGetInfo_v2`.
    pub fn memory_info(&self) -> HalResult<(usize, usize)> {
        self.check_ready()?;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        // SAFETY: primary context is bound via `check_ready`.
        let rc = unsafe { (self.vtable.cu_mem_get_info_v2)(&mut free_b, &mut total_b) };
        self.vtable
            .check_rc(rc, "cuMemGetInfo_v2")
            .map_err(|e| e.into_hal(self.handle))?;
        Ok((free_b, total_b))
    }

    fn check_ready(&self) -> HalResult<()> {
        if self.is_shutdown.load(Ordering::Acquire) {
            return Err(HalError::DeviceShutDown(self.handle));
        }
        if let Err((expected_epoch, actual_epoch)) = self.fork_epoch.verify_current() {
            return Err(HalError::ForkedChildContextInvalid {
                device: self.handle,
                expected_epoch,
                actual_epoch,
            });
        }
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.handle))
    }

    fn downcast_stream<'a>(&self, stream: &'a dyn ExecutionStream) -> HalResult<&'a CudaStream> {
        if stream.device() != self.handle {
            return Err(HalError::DeviceMismatch {
                expected: self.handle,
                actual: stream.device(),
            });
        }
        stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaDevice",
                reason: "stream is not a CudaStream",
            })
    }

    fn resolve_event(&self, token: &HalEventToken) -> HalResult<Arc<CudaEventSlot>> {
        if !token.is_valid() || token.device != self.handle {
            return Err(HalError::InvalidEventToken(*token));
        }
        let idx = token
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*token))? as usize;
        let guard = self.events.read().expect("events rwlock poisoned");
        let slot = guard
            .get(idx)
            .ok_or(HalError::InvalidEventToken(*token))?;
        if slot.slot_gen != token.slot_generation() {
            return Err(HalError::InvalidEventToken(*token));
        }
        Ok(Arc::clone(slot))
    }
}

impl HardwareDevice for CudaDevice {
    fn handle(&self) -> DeviceHandle {
        self.handle
    }

    fn capabilities(&self) -> &DeviceCapabilitiesTable {
        &self.capabilities
    }

    fn allocate(
        &self,
        bytes: usize,
        align: usize,
        hint: AllocHint,
    ) -> HalResult<Box<dyn DeviceBuffer>> {
        self.check_ready()?;
        let effective_bytes = bytes.max(1);
        let mut dev_ptr: u64 = 0;
        // SAFETY: primary context is bound; `cuMemAlloc_v2` returns 256B-aligned device memory.
        let rc = unsafe { (self.vtable.cu_mem_alloc_v2)(&mut dev_ptr, effective_bytes) };
        if rc == CUDA_ERROR_OUT_OF_MEMORY {
            let avail = self.memory_info().ok().map(|(f, _)| f);
            return Err(HalError::OutOfMemory {
                device: self.handle,
                requested_bytes: bytes,
                available_bytes: avail,
            });
        }
        self.vtable
            .check_rc(rc, "cuMemAlloc_v2")
            .map_err(|e| e.into_hal(self.handle))?;

        if hint.has_flag(AllocHint::ZERO_INIT) && bytes > 0 {
            let z_rc = unsafe {
                (self.vtable.cu_memset_d8_async)(
                    dev_ptr,
                    0,
                    bytes,
                    self.default_stream.raw_stream(),
                )
            };
            self.vtable
                .check_rc(z_rc, "cuMemsetD8Async")
                .map_err(|e| e.into_hal(self.handle))?;
        }

        Ok(Box::new(CudaBuffer {
            device: self.handle,
            dev_ptr,
            byte_len: bytes,
            align: align.max(256),
            owns_memory: true,
            fork_epoch: self.fork_epoch,
            primary_ctx: Arc::clone(&self.primary_ctx),
            vtable: Arc::clone(&self.vtable),
        }))
    }

    fn create_stream(
        &self,
        prio: StreamPriority,
        lease: StreamLeaseKind,
        _part: Option<PartitionId>,
    ) -> HalResult<Arc<dyn ExecutionStream>> {
        self.check_ready()?;
        let sid = StreamId::new(self.next_stream_id.fetch_add(1, Ordering::Relaxed));
        let sgen = StreamGenId::new(self.next_stream_gen.fetch_add(1, Ordering::Relaxed));
        let key = StreamKey::new(self.handle, sid, sgen);
        let stream = CudaStream::new(
            key,
            prio,
            lease,
            Arc::clone(&self.primary_ctx),
            Arc::clone(&self.vtable),
        )
        .map_err(|e| e.into_hal(self.handle))?;
        Ok(stream)
    }

    fn record_event(
        &self,
        stream: &dyn ExecutionStream,
        flags: EventFlags,
    ) -> HalResult<HalEventToken> {
        self.check_ready()?;
        let cu_stream = self.downcast_stream(stream)?;
        let tl = cu_stream.next_timeline_value();
        let mut guard = self.events.write().expect("events rwlock poisoned");
        if guard.len() >= u16::MAX as usize {
            return Err(HalError::EventPoolExhausted {
                device: self.handle,
                capacity: u16::MAX as usize,
            });
        }
        let idx = guard.len() as u16;
        let slot = Arc::new(
            CudaEventSlot::new(
                Arc::clone(&self.primary_ctx),
                Arc::clone(&self.vtable),
                idx,
                1,
                flags,
            )
            .map_err(|e| e.into_hal(self.handle))?,
        );
        slot.record_on(cu_stream, tl)
            .map_err(|e| e.into_hal(self.handle))?;
        let packed = slot.packed_slot();
        guard.push(slot);
        Ok(HalEventToken::new(self.handle, cu_stream.key().id, packed, tl))
    }

    fn query_event(&self, token: &HalEventToken) -> HalResult<bool> {
        self.check_ready()?;
        let slot = self.resolve_event(token)?;
        slot.query_nonblocking().map_err(|e| e.into_hal(self.handle))
    }

    fn wait_event(&self, stream: &dyn ExecutionStream, token: &HalEventToken) -> HalResult<()> {
        self.check_ready()?;
        let cu_stream = self.downcast_stream(stream)?;
        let slot = self.resolve_event(token)?;
        // SAFETY: valid stream and event handles.
        let rc = unsafe {
            (self.vtable.cu_stream_wait_event)(cu_stream.raw_stream(), slot.raw_event(), 0)
        };
        self.vtable
            .check_rc(rc, "cuStreamWaitEvent")
            .map_err(|e| e.into_hal(self.handle))
    }

    fn elapsed_ms(&self, start: &HalEventToken, end: &HalEventToken) -> HalResult<f32> {
        self.check_ready()?;
        let s_slot = self.resolve_event(start)?;
        let e_slot = self.resolve_event(end)?;
        e_slot
            .elapsed_ms_since(&s_slot)
            .map_err(|e| e.into_hal(self.handle))
    }

    fn compile_kernel(&self, spec: &KernelSpec<'_>) -> HalResult<Box<dyn CompiledKernel>> {
        self.check_ready()?;
        spec.validate()?;
        if spec.target_kind != DeviceKind::CUDA {
            return Err(HalError::InvalidArgument {
                op: "CudaDevice::compile_kernel",
                reason: "KernelSpec target_kind is not DeviceKind::CUDA",
            });
        }

        let ptx_owned;
        let image_bytes: &[u8] = match spec.format_tag {
            KernelSpec::FMT_CUDA_PTX | KernelSpec::FMT_CUDA_CUBIN => spec.binary,
            KernelSpec::FMT_CUDA_NVRTC_SRC => {
                let nvrtc = self.nvrtc.as_ref().ok_or(HalError::UnsupportedCapability {
                    device: self.handle,
                    capability: "libnvrtc",
                })?;
                let src_str = core::str::from_utf8(spec.binary).map_err(|_| {
                    HalError::InvalidArgument {
                        op: "CudaDevice::compile_kernel",
                        reason: "NVRTC source is not valid UTF-8",
                    }
                })?;
                ptx_owned = nvrtc
                    .compile_to_ptx(src_str, spec.name, self.sm_arch)
                    .map_err(|e| e.into_hal(self.handle))?;
                &ptx_owned
            }
            _ => {
                return Err(HalError::InvalidArgument {
                    op: "CudaDevice::compile_kernel",
                    reason: "unsupported CUDA kernel format tag",
                });
            }
        };

        let kernel = CudaCompiledKernel::load_module(
            spec.name,
            spec.entry_point,
            spec.fallback_entry_point,
            image_bytes,
            Arc::clone(&self.primary_ctx),
            Arc::clone(&self.vtable),
        )
        .map_err(|e| e.into_hal(self.handle))?;
        Ok(Box::new(kernel))
    }

    fn launch(
        &self,
        stream: &dyn ExecutionStream,
        kernel: &dyn CompiledKernel,
        args: &KernelArgs<'_>,
        ctx: &ExecutionContext,
    ) -> HalResult<()> {
        self.check_ready()?;
        args.grid.validate()?;
        let cu_stream = self.downcast_stream(stream)?;
        let cu_kernel =
            kernel
                .downcast_ref::<CudaCompiledKernel>()
                .ok_or(HalError::InvalidArgument {
                    op: "CudaDevice::launch",
                    reason: "kernel is not a CudaCompiledKernel",
                })?;

        let total_args = args.total_arg_count();
        // Pack device pointers + u64 scalars into stable stack-backed arrays (<= 32 args zero-heap).
        let mut dev_ptrs = [0u64; 32];
        let mut scalars = [0u64; 32];
        let mut param_ptrs: [*mut c_void; 32] = [ptr::null_mut(); 32];
        if total_args > 32 {
            return Err(HalError::InvalidArgument {
                op: "CudaDevice::launch",
                reason: "kernel exceeds 32 stack-packed arguments",
            });
        }
        for (i, buf) in args.buffers.iter().enumerate() {
            if buf.device() != self.handle {
                return Err(HalError::DeviceMismatch {
                    expected: self.handle,
                    actual: buf.device(),
                });
            }
            dev_ptrs[i] = buf.raw_ptr() as u64;
            param_ptrs[i] = (&mut dev_ptrs[i] as *mut u64) as *mut c_void;
        }
        let b_len = args.buffers.len();
        for (j, &s) in args.scalars_u64.iter().enumerate() {
            scalars[j] = s;
            param_ptrs[b_len + j] = (&mut scalars[j] as *mut u64) as *mut c_void;
        }

        let tma_ok = !ctx.deterministic
            && self.capabilities.supports_tma
            && (args.grid.flags & crate::core::LaunchGrid::FLAG_USE_NON_TMA_FALLBACK) == 0;
        let func = cu_kernel.select_entry(tma_ok);

        // Opt into extended dynamic shared memory (> 48 KiB, e.g. Gemma-3 head_dim=256 FlashAttn
        // requiring 64 KiB SMEM on SM80/86/89/90/100/120!) at most once per high-water mark.
        let req_smem = args.grid.shared_mem_bytes;
        if req_smem > cu_kernel.max_dynamic_smem.load(Ordering::Relaxed) {
            if let Some(set_attr) = self.vtable.cu_func_set_attribute {
                // SAFETY: `func` is a valid CUfunction in the current primary CUDA context.
                let attr_rc = unsafe {
                    set_attr(
                        func,
                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        req_smem as c_int,
                    )
                };
                if attr_rc != CUDA_SUCCESS {
                    return Err(HalError::KernelLaunchFailed {
                        device: self.handle,
                        kernel_name: Box::from(cu_kernel.name()),
                        code: attr_rc as i64,
                    });
                }
                cu_kernel.max_dynamic_smem.fetch_max(req_smem, Ordering::Relaxed);
            }
        }

        // SAFETY: `func`, `cu_stream`, and `param_ptrs` point to live values for the duration of `cuLaunchKernel`.
        let rc = unsafe {
            (self.vtable.cu_launch_kernel)(
                func,
                args.grid.grid[0],
                args.grid.grid[1],
                args.grid.grid[2],
                args.grid.block[0],
                args.grid.block[1],
                args.grid.block[2],
                args.grid.shared_mem_bytes,
                cu_stream.raw_stream(),
                param_ptrs.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(HalError::KernelLaunchFailed {
                device: self.handle,
                kernel_name: Box::from(cu_kernel.name()),
                code: rc as i64,
            });
        }
        Ok(())
    }

    fn copy_async(
        &self,
        stream: &dyn ExecutionStream,
        src: CopyEndpoint<'_>,
        dst: CopyEndpoint<'_>,
        bytes: usize,
    ) -> HalResult<()> {
        self.check_ready()?;
        src.validate_bounds(bytes)?;
        dst.validate_bounds(bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        let cu_stream = self.downcast_stream(stream)?;
        let kind = CopyEndpoint::classify_copy(&src, &dst);

        let dev_addr = |ep: CopyEndpoint<'_>| -> HalResult<u64> {
            match ep {
                CopyEndpoint::DeviceBuf { buf, offset_bytes } => {
                    if buf.device() != self.handle {
                        return Err(HalError::DeviceMismatch {
                            expected: self.handle,
                            actual: buf.device(),
                        });
                    }
                    Ok((buf.raw_ptr() + offset_bytes) as u64)
                }
                CopyEndpoint::DeviceRawPtr { device, ptr } => {
                    if device != self.handle {
                        return Err(HalError::DeviceMismatch {
                            expected: self.handle,
                            actual: device,
                        });
                    }
                    Ok(ptr as u64)
                }
                _ => Err(HalError::InvalidArgument {
                    op: "copy_async",
                    reason: "expected device endpoint",
                }),
            }
        };

        match kind {
            MemoryCopyKind::HostToDevice => {
                let CopyEndpoint::HostReadPtr { ptr: h_ptr, .. } = src else {
                    return Err(HalError::InvalidArgument {
                        op: "copy_async",
                        reason: "H2D source must be HostReadPtr",
                    });
                };
                let d_ptr = dev_addr(dst)?;
                // SAFETY: bounds validated; stream and pointers are valid.
                let rc = unsafe {
                    (self.vtable.cu_memcpy_htod_async_v2)(
                        d_ptr,
                        h_ptr as *const c_void,
                        bytes,
                        cu_stream.raw_stream(),
                    )
                };
                self.vtable
                    .check_rc(rc, "cuMemcpyHtoDAsync_v2")
                    .map_err(|e| e.into_hal(self.handle))
            }
            MemoryCopyKind::DeviceToHost => {
                let d_ptr = dev_addr(src)?;
                let CopyEndpoint::HostWritePtr { ptr: h_ptr, .. } = dst else {
                    return Err(HalError::InvalidArgument {
                        op: "copy_async",
                        reason: "D2H destination must be HostWritePtr",
                    });
                };
                // SAFETY: bounds validated; stream and pointers are valid.
                let rc = unsafe {
                    (self.vtable.cu_memcpy_dtoh_async_v2)(
                        h_ptr as *mut c_void,
                        d_ptr,
                        bytes,
                        cu_stream.raw_stream(),
                    )
                };
                self.vtable
                    .check_rc(rc, "cuMemcpyDtoHAsync_v2")
                    .map_err(|e| e.into_hal(self.handle))
            }
            MemoryCopyKind::DeviceToDevice => {
                let s_ptr = dev_addr(src)?;
                let d_ptr = dev_addr(dst)?;
                // SAFETY: bounds validated; both pointers reside on this device.
                let rc = unsafe {
                    (self.vtable.cu_memcpy_dtod_async_v2)(
                        d_ptr,
                        s_ptr,
                        bytes,
                        cu_stream.raw_stream(),
                    )
                };
                self.vtable
                    .check_rc(rc, "cuMemcpyDtoDAsync_v2")
                    .map_err(|e| e.into_hal(self.handle))
            }
            _ => Err(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "copy_kind",
            }),
        }
    }

    fn synchronize(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        self.check_ready()?;
        let cu_stream = self.downcast_stream(stream)?;
        // SAFETY: primary context is bound and stream is live.
        let rc = unsafe { (self.vtable.cu_stream_synchronize)(cu_stream.raw_stream()) };
        self.vtable
            .check_rc(rc, "cuStreamSynchronize")
            .map_err(|e| e.into_hal(self.handle))
    }

    fn shutdown(&self) -> HalResult<()> {
        if self.is_shutdown.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let _ = self.primary_ctx.synchronize();
        self.events.write().expect("events rwlock poisoned").clear();
        Ok(())
    }
}
