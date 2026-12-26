//! CUDA Driver API C ABI constants, function typedefs, [`CudaError`], [`CudaDriverApiVTable`],
//! and [`NvrtcCompiler`].

use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use core::fmt;
use core::ptr;
use std::ffi::CString;
use std::sync::Arc;

use crate::core::{
    DeviceHandle, HalError, HalEventToken, L2AccessPolicyWindow, L2AccessProperty, StreamId,
};
use crate::pal::{
    DriverProbeResult, DriverProbeSpec, DynamicLib, LibrarySearchPolicy, LoaderError,
    SymbolResolver,
};

// CUDA Driver API constants
pub(super) const CUDA_SUCCESS: i32 = 0;
pub(super) const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
pub(super) const CUDA_ERROR_NOT_READY: i32 = 600;
pub(super) const CU_STREAM_NON_BLOCKING: u32 = 0x01;
pub(super) const CU_EVENT_DEFAULT: u32 = 0x00;
pub(super) const CU_EVENT_DISABLE_TIMING: u32 = 0x02;
pub(super) const CU_EVENT_BLOCKING_SYNC: u32 = 0x01;

// CUdevice_attribute enum values (stable CUDA Driver ABI)
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 1;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: i32 = 2;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: i32 = 3;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: i32 = 4;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: i32 = 5;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: i32 = 6;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: i32 = 7;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;
pub(super) const CU_DEVICE_ATTRIBUTE_WARP_SIZE: i32 = 10;
pub(super) const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: i32 = 13;
pub(super) const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub(super) const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: i32 = 36;
pub(super) const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: i32 = 37;
pub(super) const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: i32 = 38;
pub(super) const CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT: i32 = 40;
pub(super) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub(super) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: i32 = 108;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: i32 = 109;

// CUDA 11+ L2 cache persistence C ABI constants (verified from cuda.h)
pub(super) const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 0x06;
pub(super) const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub(super) const CU_ACCESS_PROPERTY_NORMAL: c_int = 0;
pub(super) const CU_ACCESS_PROPERTY_STREAMING: c_int = 1;
pub(super) const CU_ACCESS_PROPERTY_PERSISTING: c_int = 2;

/// CUDA 11+ `CUaccessPolicyWindow` (`CUaccessPolicyWindow_st`) C ABI layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct CuAccessPolicyWindow {
    pub(super) base_ptr: *mut c_void,
    pub(super) num_bytes: usize,
    pub(super) hit_ratio: f32,
    pub(super) hit_prop: c_int,
    pub(super) miss_prop: c_int,
}

/// CUDA 11+ 64-byte `CUstreamAttrValue` (`CUlaunchAttributeValue_union`) C ABI layout.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) union CuStreamAttrValue {
    pub(super) pad: [u8; 64],
    pub(super) access_policy_window: CuAccessPolicyWindow,
}

#[inline]
const fn access_property_to_cu(prop: L2AccessProperty) -> c_int {
    match prop {
        L2AccessProperty::Normal => CU_ACCESS_PROPERTY_NORMAL,
        L2AccessProperty::Streaming => CU_ACCESS_PROPERTY_STREAMING,
        L2AccessProperty::Persisting => CU_ACCESS_PROPERTY_PERSISTING,
    }
}

impl CuStreamAttrValue {
    /// Builds a zero-padded 64-byte `CUstreamAttrValue` carrying `accessPolicyWindow`.
    pub(super) fn from_access_policy_window(window: &L2AccessPolicyWindow) -> Self {
        let mut val = Self { pad: [0u8; 64] };
        // SAFETY: `val` is fully zero-initialized; writing each field directly preserves
        // zeroed trailing padding bytes across the 64-byte union.
        unsafe {
            let w = &mut val.access_policy_window;
            w.base_ptr = window.base_ptr as usize as *mut c_void;
            w.num_bytes = window.num_bytes;
            w.hit_ratio = window.hit_ratio;
            w.hit_prop = access_property_to_cu(window.hit_prop);
            w.miss_prop = access_property_to_cu(window.miss_prop);
        }
        val
    }
}

// Compile-time CUDA 11+ CUstreamAttrValue / CUaccessPolicyWindow C ABI layout proofs.
const _: () = {
    assert!(core::mem::size_of::<CuStreamAttrValue>() == 64);
    assert!(core::mem::align_of::<CuStreamAttrValue>() == core::mem::align_of::<*mut c_void>());
    assert!(core::mem::align_of::<CuAccessPolicyWindow>() == core::mem::align_of::<*mut c_void>());
    assert!(core::mem::size_of::<CuAccessPolicyWindow>() <= 64);
    assert!(core::mem::offset_of!(CuAccessPolicyWindow, base_ptr) == 0);
    assert!(
        core::mem::offset_of!(CuAccessPolicyWindow, num_bytes)
            == core::mem::size_of::<*mut c_void>()
    );
    assert!(
        core::mem::offset_of!(CuAccessPolicyWindow, hit_ratio)
            == core::mem::size_of::<*mut c_void>() + core::mem::size_of::<usize>()
    );
    assert!(
        core::mem::offset_of!(CuAccessPolicyWindow, hit_prop)
            == core::mem::size_of::<*mut c_void>() + core::mem::size_of::<usize>() + 4
    );
    assert!(
        core::mem::offset_of!(CuAccessPolicyWindow, miss_prop)
            == core::mem::size_of::<*mut c_void>() + core::mem::size_of::<usize>() + 8
    );
};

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
type CuMemHostAllocFn = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> c_int;
type CuMemFreeHostFn = unsafe extern "C" fn(*mut c_void) -> c_int;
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
pub(super) const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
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
// L2 Cache Persistence Driver API (CUDA 11.0+ optional)
type CuCtxSetLimitFn = unsafe extern "C" fn(c_int, usize) -> c_int;
type CuCtxResetPersistingL2CacheFn = unsafe extern "C" fn() -> c_int;
type CuStreamSetAttributeFn =
    unsafe extern "C" fn(usize, c_int, *const CuStreamAttrValue) -> c_int;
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
    pub(super) cu_device_get_count: CuDeviceGetCountFn,
    pub(super) cu_device_get: CuDeviceGetFn,
    pub(super) cu_device_get_name: CuDeviceGetNameFn,
    pub(super) cu_device_total_mem_v2: CuDeviceTotalMemV2Fn,
    pub(super) cu_device_get_attribute: CuDeviceGetAttributeFn,
    pub(super) cu_device_primary_ctx_retain: CuDevicePrimaryCtxRetainFn,
    pub(super) cu_device_primary_ctx_release_v2: CuDevicePrimaryCtxReleaseV2Fn,
    pub(super) cu_ctx_set_current: CuCtxSetCurrentFn,
    pub(super) cu_ctx_synchronize: CuCtxSynchronizeFn,
    pub(super) cu_mem_get_info_v2: CuMemGetInfoV2Fn,
    pub(super) cu_mem_alloc_v2: CuMemAllocV2Fn,
    pub(super) cu_mem_free_v2: CuMemFreeV2Fn,
    pub(super) cu_mem_host_alloc: CuMemHostAllocFn,
    pub(super) cu_mem_free_host: CuMemFreeHostFn,
    pub(super) cu_memset_d8_async: CuMemsetD8AsyncFn,
    pub(super) cu_memcpy_htod_async_v2: CuMemcpyHtoDAsyncV2Fn,
    pub(super) cu_memcpy_dtoh_async_v2: CuMemcpyDtoHAsyncV2Fn,
    pub(super) cu_memcpy_dtod_async_v2: CuMemcpyDtoDAsyncV2Fn,
    pub(super) cu_stream_create_with_priority: CuStreamCreateWithPriorityFn,
    pub(super) cu_stream_destroy_v2: CuStreamDestroyV2Fn,
    pub(super) cu_stream_synchronize: CuStreamSynchronizeFn,
    pub(super) cu_stream_wait_event: CuStreamWaitEventFn,
    pub(super) cu_event_create: CuEventCreateFn,
    pub(super) cu_event_destroy_v2: CuEventDestroyV2Fn,
    pub(super) cu_event_record: CuEventRecordFn,
    pub(super) cu_event_query: CuEventQueryFn,
    pub(super) cu_event_elapsed_time: CuEventElapsedTimeFn,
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
    pub(super) cu_ctx_set_limit: Option<CuCtxSetLimitFn>,
    pub(super) cu_ctx_reset_persisting_l2_cache: Option<CuCtxResetPersistingL2CacheFn>,
    pub(super) cu_stream_set_attribute: Option<CuStreamSetAttributeFn>,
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
            cu_mem_host_alloc: load_fn!(c"cuMemHostAlloc", c"cuMemHostAlloc", CuMemHostAllocFn),
            cu_mem_free_host: load_fn!(c"cuMemFreeHost", c"cuMemFreeHost", CuMemFreeHostFn),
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
            cu_ctx_set_limit: unsafe { resolver.resolve_optional_fn(c"cuCtxSetLimit") },
            cu_ctx_reset_persisting_l2_cache: unsafe {
                resolver.resolve_optional_fn(c"cuCtxResetPersistingL2Cache")
            },
            cu_stream_set_attribute: unsafe {
                resolver
                    .resolve_optional_fn(c"cuStreamSetAttribute")
                    .or_else(|| resolver.resolve_optional_fn(c"cuStreamSetAttribute_ptsz"))
            },
            cu_get_error_name,
            _lib: lib,
        };
        let _ = (vtable.cu_get_proc_address_v2, vtable.cu_init);
        Ok(Some(Arc::new(vtable)))
    }

    /// Returns `true` iff all three optional CUDA 11+ L2 persistence symbols resolved via `dlsym`.
    pub(super) const fn supports_l2_persistence_api(&self) -> bool {
        self.cu_ctx_set_limit.is_some()
            && self.cu_ctx_reset_persisting_l2_cache.is_some()
            && self.cu_stream_set_attribute.is_some()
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

#[cfg(test)]
mod l2_abi_tests {
    use super::*;

    #[test]
    fn cu_stream_attr_value_abi_size_alignment_and_offsets() {
        assert_eq!(core::mem::size_of::<CuStreamAttrValue>(), 64);
        assert_eq!(
            core::mem::align_of::<CuStreamAttrValue>(),
            core::mem::align_of::<*mut c_void>()
        );
        assert_eq!(
            core::mem::align_of::<CuAccessPolicyWindow>(),
            core::mem::align_of::<*mut c_void>()
        );

        let ptr_sz = core::mem::size_of::<*mut c_void>();
        let usize_sz = core::mem::size_of::<usize>();
        assert_eq!(core::mem::offset_of!(CuAccessPolicyWindow, base_ptr), 0);
        assert_eq!(core::mem::offset_of!(CuAccessPolicyWindow, num_bytes), ptr_sz);
        assert_eq!(
            core::mem::offset_of!(CuAccessPolicyWindow, hit_ratio),
            ptr_sz + usize_sz
        );
        assert_eq!(
            core::mem::offset_of!(CuAccessPolicyWindow, hit_prop),
            ptr_sz + usize_sz + 4
        );
        assert_eq!(
            core::mem::offset_of!(CuAccessPolicyWindow, miss_prop),
            ptr_sz + usize_sz + 8
        );

        // Verify exact CUDA 11+ cuda.h constants
        assert_eq!(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, 38);
        assert_eq!(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, 108);
        assert_eq!(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, 109);
        assert_eq!(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 0x06);
        assert_eq!(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, 1);
        assert_eq!(CU_ACCESS_PROPERTY_NORMAL, 0);
        assert_eq!(CU_ACCESS_PROPERTY_STREAMING, 1);
        assert_eq!(CU_ACCESS_PROPERTY_PERSISTING, 2);
    }

    #[test]
    fn cu_stream_attr_value_packing_and_zero_padding() {
        let win = L2AccessPolicyWindow::persisting(0x0000_7f12_3456_0000, 16 * 1024 * 1024, 0.75)
            .expect("valid persisting window");
        let attr = CuStreamAttrValue::from_access_policy_window(&win);

        // SAFETY: `access_policy_window` was just populated by `from_access_policy_window`.
        let w = unsafe { attr.access_policy_window };
        assert_eq!(w.base_ptr as usize, 0x0000_7f12_3456_0000usize);
        assert_eq!(w.num_bytes, 16 * 1024 * 1024);
        assert_eq!(w.hit_ratio, 0.75);
        assert_eq!(w.hit_prop, CU_ACCESS_PROPERTY_PERSISTING);
        assert_eq!(w.miss_prop, CU_ACCESS_PROPERTY_STREAMING);

        // SAFETY: `pad` is fully initialized (`[0u8; 64]` before field writes).
        let raw_bytes = unsafe { attr.pad };
        let tail_start = core::mem::offset_of!(CuAccessPolicyWindow, miss_prop) + 4;
        assert!(
            raw_bytes[tail_start..].iter().all(|&b| b == 0),
            "trailing union bytes {tail_start}..64 must be zero-padded"
        );

        let dis_attr = CuStreamAttrValue::from_access_policy_window(&L2AccessPolicyWindow::disabled());
        // SAFETY: `pad` is fully zero-initialized for disabled window.
        let dis_bytes = unsafe { dis_attr.pad };
        assert_eq!(dis_bytes, [0u8; 64]);
    }
}
