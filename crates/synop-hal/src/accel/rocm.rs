//! Module `059`: Runtime-loaded AMD ROCm / HIP Driver (`libamdhip64.so`) implementing `HardwareDevice`
//! (zero build-time ROCm SDK link, RFC 1857 `_lib` LAST drop order, non-panicking probe).

use core::any::Any;
use core::ffi::{c_char, c_int, c_uint, c_void};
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
};

const HIP_SUCCESS: c_int = 0;
const HIP_ERROR_NOT_READY: c_int = 600;
const HIP_STREAM_NON_BLOCKING: c_uint = 0x01;
const HIP_EVENT_DEFAULT: c_uint = 0x00;
const HIP_EVENT_DISABLE_TIMING: c_uint = 0x02;
const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
const HIP_ATTR_MAX_THREADS_PER_BLOCK: c_int = 52;
const HIP_ATTR_MULTIPROCESSOR_COUNT: c_int = 63;
const HIP_ATTR_WARP_SIZE: c_int = 87;
const HIP_ATTR_COMPUTE_MAJOR: c_int = 14;
const HIP_ATTR_COMPUTE_MINOR: c_int = 15;

type HipGetDeviceCountFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type HipSetDeviceFn = unsafe extern "C" fn(c_int) -> c_int;
type HipDeviceGetAttributeFn = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
type HipDeviceTotalMemFn = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
type HipMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type HipFreeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipMemsetAsyncFn = unsafe extern "C" fn(*mut c_void, c_int, usize, usize) -> c_int;
type HipMemcpyAsyncFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, usize) -> c_int;
type HipStreamCreateWithFlagsFn = unsafe extern "C" fn(*mut usize, c_uint) -> c_int;
type HipStreamDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type HipStreamSynchronizeFn = unsafe extern "C" fn(usize) -> c_int;
type HipStreamWaitEventFn = unsafe extern "C" fn(usize, usize, c_uint) -> c_int;
type HipEventCreateWithFlagsFn = unsafe extern "C" fn(*mut usize, c_uint) -> c_int;
type HipEventDestroyFn = unsafe extern "C" fn(usize) -> c_int;
type HipEventRecordFn = unsafe extern "C" fn(usize, usize) -> c_int;
type HipEventQueryFn = unsafe extern "C" fn(usize) -> c_int;
type HipEventElapsedTimeFn = unsafe extern "C" fn(*mut f32, usize, usize) -> c_int;
type HipModuleLoadDataFn = unsafe extern "C" fn(*mut usize, *const c_void) -> c_int;
type HipModuleUnloadFn = unsafe extern "C" fn(usize) -> c_int;
type HipModuleGetFunctionFn = unsafe extern "C" fn(*mut usize, usize, *const c_char) -> c_int;
type HipModuleLaunchKernelFn = unsafe extern "C" fn(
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

/// Runtime-loaded AMD ROCm/HIP C ABI vtable (`_lib` strictly LAST per RFC 1857).
pub struct HipDriverApiVTable {
    hip_get_device_count: HipGetDeviceCountFn,
    hip_set_device: HipSetDeviceFn,
    hip_device_get_attribute: HipDeviceGetAttributeFn,
    hip_device_total_mem: HipDeviceTotalMemFn,
    hip_malloc: HipMallocFn,
    hip_free: HipFreeFn,
    hip_memset_async: HipMemsetAsyncFn,
    hip_memcpy_async: HipMemcpyAsyncFn,
    hip_stream_create_with_flags: HipStreamCreateWithFlagsFn,
    hip_stream_destroy: HipStreamDestroyFn,
    hip_stream_synchronize: HipStreamSynchronizeFn,
    hip_stream_wait_event: HipStreamWaitEventFn,
    hip_event_create_with_flags: HipEventCreateWithFlagsFn,
    hip_event_destroy: HipEventDestroyFn,
    hip_event_record: HipEventRecordFn,
    hip_event_query: HipEventQueryFn,
    hip_event_elapsed_time: HipEventElapsedTimeFn,
    hip_module_load_data: HipModuleLoadDataFn,
    hip_module_unload: HipModuleUnloadFn,
    hip_module_get_function: HipModuleGetFunctionFn,
    hip_module_launch_kernel: HipModuleLaunchKernelFn,
    _lib: Arc<DynamicLib>,
}

// SAFETY: HIP API function pointers are process-global immutable symbols.
unsafe impl Send for HipDriverApiVTable {}
unsafe impl Sync for HipDriverApiVTable {}

impl HipDriverApiVTable {
    pub const PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "rocm_hip",
        linux_candidates: &[
            "libamdhip64.so.6",
            "/opt/rocm/lib/libamdhip64.so.6",
            "libamdhip64.so",
            "/opt/rocm/lib/libamdhip64.so",
        ],
        windows_candidates: &["amdhip64_6.dll", "amdhip64.dll"],
        macos_candidates: &[],
        required_symbols: &[c"hipGetDeviceCount", c"hipSetDevice", c"hipMalloc", c"hipFree"],
        abi_probe_fn: None,
        min_abi_version: 1,
        policy: LibrarySearchPolicy::SystemAndBundled,
    };

    pub fn probe_and_load() -> Option<Arc<Self>> {
        let lib = match Self::PROBE_SPEC.probe() {
            DriverProbeResult::Found { lib, .. } => lib,
            _ => return None,
        };
        let r = lib.resolver();
        unsafe {
            Some(Arc::new(Self {
                hip_get_device_count: r.resolve_fn(c"hipGetDeviceCount").ok()?,
                hip_set_device: r.resolve_fn(c"hipSetDevice").ok()?,
                hip_device_get_attribute: r.resolve_fn(c"hipDeviceGetAttribute").ok()?,
                hip_device_total_mem: r.resolve_fn(c"hipDeviceTotalMem").ok()?,
                hip_malloc: r.resolve_fn(c"hipMalloc").ok()?,
                hip_free: r.resolve_fn(c"hipFree").ok()?,
                hip_memset_async: r.resolve_fn(c"hipMemsetAsync").ok()?,
                hip_memcpy_async: r.resolve_fn(c"hipMemcpyAsync").ok()?,
                hip_stream_create_with_flags: r.resolve_fn(c"hipStreamCreateWithFlags").ok()?,
                hip_stream_destroy: r.resolve_fn(c"hipStreamDestroy").ok()?,
                hip_stream_synchronize: r.resolve_fn(c"hipStreamSynchronize").ok()?,
                hip_stream_wait_event: r.resolve_fn(c"hipStreamWaitEvent").ok()?,
                hip_event_create_with_flags: r.resolve_fn(c"hipEventCreateWithFlags").ok()?,
                hip_event_destroy: r.resolve_fn(c"hipEventDestroy").ok()?,
                hip_event_record: r.resolve_fn(c"hipEventRecord").ok()?,
                hip_event_query: r.resolve_fn(c"hipEventQuery").ok()?,
                hip_event_elapsed_time: r.resolve_fn(c"hipEventElapsedTime").ok()?,
                hip_module_load_data: r.resolve_fn(c"hipModuleLoadData").ok()?,
                hip_module_unload: r.resolve_fn(c"hipModuleUnload").ok()?,
                hip_module_get_function: r.resolve_fn(c"hipModuleGetFunction").ok()?,
                hip_module_launch_kernel: r.resolve_fn(c"hipModuleLaunchKernel").ok()?,
                _lib: lib,
            }))
        }
    }

    fn check(&self, device: DeviceHandle, rc: c_int, op: &'static str) -> HalResult<()> {
        if rc == HIP_SUCCESS {
            Ok(())
        } else {
            Err(HalError::DriverBackendError {
                device,
                backend: "rocm_hip",
                raw_code: rc as i64,
                message: format!("{op} failed (hipError_t={rc})").into_boxed_str(),
            })
        }
    }
}

pub struct RocmBuffer {
    device: DeviceHandle,
    ordinal: c_int,
    ptr: *mut c_void,
    byte_len: usize,
    align: usize,
    fork_epoch: ForkEpochStamp,
    vtable: Arc<HipDriverApiVTable>,
}

unsafe impl Send for RocmBuffer {}
unsafe impl Sync for RocmBuffer {}

impl DeviceBuffer for RocmBuffer {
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
        self.ptr as usize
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

impl Drop for RocmBuffer {
    fn drop(&mut self) {
        if self.ptr.is_null() || self.fork_epoch.verify_current().is_err() {
            return;
        }
        unsafe {
            let _ = (self.vtable.hip_set_device)(self.ordinal);
            let _ = (self.vtable.hip_free)(self.ptr);
        }
    }
}

pub struct RocmStream {
    key: StreamKey,
    ordinal: c_int,
    raw_stream: usize,
    priority: StreamPriority,
    timeline: AtomicU64,
    fork_epoch: ForkEpochStamp,
    vtable: Arc<HipDriverApiVTable>,
}

unsafe impl Send for RocmStream {}
unsafe impl Sync for RocmStream {}

impl ExecutionStream for RocmStream {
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

impl Drop for RocmStream {
    fn drop(&mut self) {
        if self.raw_stream == 0 || self.fork_epoch.verify_current().is_err() {
            return;
        }
        unsafe {
            let _ = (self.vtable.hip_set_device)(self.ordinal);
            let _ = (self.vtable.hip_stream_destroy)(self.raw_stream);
        }
    }
}

struct RocmEventSlot {
    ordinal: c_int,
    raw_event: usize,
    timing: bool,
    fork_epoch: ForkEpochStamp,
    vtable: Arc<HipDriverApiVTable>,
}

impl Drop for RocmEventSlot {
    fn drop(&mut self) {
        if self.raw_event == 0 || self.fork_epoch.verify_current().is_err() {
            return;
        }
        unsafe {
            let _ = (self.vtable.hip_set_device)(self.ordinal);
            let _ = (self.vtable.hip_event_destroy)(self.raw_event);
        }
    }
}

pub struct RocmCompiledKernel {
    name: Arc<str>,
    ordinal: c_int,
    raw_module: usize,
    raw_func: usize,
    fork_epoch: ForkEpochStamp,
    vtable: Arc<HipDriverApiVTable>,
}

unsafe impl Send for RocmCompiledKernel {}
unsafe impl Sync for RocmCompiledKernel {}

impl CompiledKernel for RocmCompiledKernel {
    fn name(&self) -> &str {
        &self.name
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for RocmCompiledKernel {
    fn drop(&mut self) {
        if self.raw_module == 0 || self.fork_epoch.verify_current().is_err() {
            return;
        }
        unsafe {
            let _ = (self.vtable.hip_set_device)(self.ordinal);
            let _ = (self.vtable.hip_module_unload)(self.raw_module);
        }
    }
}

/// AMD ROCm/HIP hardware device (`059`, `impl HardwareDevice`).
pub struct RocmDevice {
    handle: DeviceHandle,
    ordinal: c_int,
    capabilities: DeviceCapabilitiesTable,
    events: RwLock<Vec<Arc<RocmEventSlot>>>,
    next_stream_id: AtomicU32,
    next_stream_gen: AtomicU64,
    is_shutdown: AtomicBool,
    fork_epoch: ForkEpochStamp,
    vtable: Arc<HipDriverApiVTable>,
}

impl RocmDevice {
    pub fn enumerate_all() -> HalResult<Vec<Arc<Self>>> {
        let Some(vtable) = HipDriverApiVTable::probe_and_load() else {
            return Ok(Vec::new());
        };
        let mut count: c_int = 0;
        let rc = unsafe { (vtable.hip_get_device_count)(&mut count) };
        if rc != HIP_SUCCESS || count <= 0 {
            return Ok(Vec::new());
        }
        let mut devs = Vec::with_capacity(count as usize);
        for ord in 0..count {
            let handle = DeviceHandle::new(DeviceKind::ROCM, crate::core::DeviceId(ord as u32));
            let get_attr = |a: c_int| -> i32 {
                let mut v: c_int = 0;
                unsafe { (vtable.hip_device_get_attribute)(&mut v, a, ord) };
                v
            };
            let mut total_mem: usize = 0;
            unsafe { (vtable.hip_device_total_mem)(&mut total_mem, ord) };
            let major = get_attr(HIP_ATTR_COMPUTE_MAJOR).max(0) as u16;
            let minor = get_attr(HIP_ATTR_COMPUTE_MINOR).max(0) as u16;
            let summary = DeviceCapabilitiesSummary {
                owner: handle,
                compute_major: major,
                compute_minor: minor,
                multiprocessor_count: get_attr(HIP_ATTR_MULTIPROCESSOR_COUNT).max(1) as u32,
                warp_size: get_attr(HIP_ATTR_WARP_SIZE).max(64) as u32,
                max_threads_per_block: get_attr(HIP_ATTR_MAX_THREADS_PER_BLOCK).max(256) as u32,
                max_shared_mem_per_block: 65536,
                total_memory_bytes: total_mem as u64,
                l2_cache_bytes: 0,
                memory_bus_width_bits: 0,
                clock_rate_khz: 0,
                memory_clock_khz: 0,
                supports_fp16: true,
                supports_bf16: major >= 9,
                supports_tf32: false,
                supports_fp8: major >= 9 && minor >= 4,
                supports_fp4: false,
                _pad: [0; 3],
            };
            let caps = DeviceCapabilitiesTable::from_summary(
                summary,
                format!("AMD ROCm GPU #{ord}"),
                "AMD",
                format!("gfx{major}{minor}"),
            );
            devs.push(Arc::new(Self {
                handle,
                ordinal: ord,
                capabilities: caps,
                events: RwLock::new(Vec::new()),
                next_stream_id: AtomicU32::new(1),
                next_stream_gen: AtomicU64::new(2),
                is_shutdown: AtomicBool::new(false),
                fork_epoch: ForkEpochStamp::current(),
                vtable: Arc::clone(&vtable),
            }));
        }
        Ok(devs)
    }

    fn bind_device(&self) -> HalResult<()> {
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
        let rc = unsafe { (self.vtable.hip_set_device)(self.ordinal) };
        self.vtable.check(self.handle, rc, "hipSetDevice")
    }
}

impl HardwareDevice for RocmDevice {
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
        self.bind_device()?;
        let mut ptr: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.vtable.hip_malloc)(&mut ptr, bytes.max(1)) };
        self.vtable.check(self.handle, rc, "hipMalloc")?;
        if hint.has_flag(AllocHint::ZERO_INIT) && bytes > 0 {
            let zrc = unsafe { (self.vtable.hip_memset_async)(ptr, 0, bytes, 0) };
            self.vtable.check(self.handle, zrc, "hipMemsetAsync")?;
        }
        Ok(Box::new(RocmBuffer {
            device: self.handle,
            ordinal: self.ordinal,
            ptr,
            byte_len: bytes,
            align: align.max(256),
            fork_epoch: self.fork_epoch,
            vtable: Arc::clone(&self.vtable),
        }))
    }

    fn create_stream(
        &self,
        prio: StreamPriority,
        _lease: StreamLeaseKind,
        _part: Option<PartitionId>,
    ) -> HalResult<Arc<dyn ExecutionStream>> {
        self.bind_device()?;
        let mut raw_stream: usize = 0;
        let rc =
            unsafe { (self.vtable.hip_stream_create_with_flags)(&mut raw_stream, HIP_STREAM_NON_BLOCKING) };
        self.vtable.check(self.handle, rc, "hipStreamCreateWithFlags")?;
        let key = StreamKey::new(
            self.handle,
            StreamId::new(self.next_stream_id.fetch_add(1, Ordering::Relaxed)),
            StreamGenId::new(self.next_stream_gen.fetch_add(1, Ordering::Relaxed)),
        );
        Ok(Arc::new(RocmStream {
            key,
            ordinal: self.ordinal,
            raw_stream,
            priority: prio,
            timeline: AtomicU64::new(0),
            fork_epoch: self.fork_epoch,
            vtable: Arc::clone(&self.vtable),
        }))
    }

    fn record_event(
        &self,
        stream: &dyn ExecutionStream,
        flags: EventFlags,
    ) -> HalResult<HalEventToken> {
        self.bind_device()?;
        let rs = stream
            .downcast_ref::<RocmStream>()
            .ok_or(HalError::InvalidArgument {
                op: "RocmDevice::record_event",
                reason: "stream is not a RocmStream",
            })?;
        let timing = flags.contains(EventFlags::ENABLE_TIMING);
        let hip_flags = if timing {
            HIP_EVENT_DEFAULT
        } else {
            HIP_EVENT_DISABLE_TIMING
        };
        let mut raw_event: usize = 0;
        let rc = unsafe { (self.vtable.hip_event_create_with_flags)(&mut raw_event, hip_flags) };
        self.vtable.check(self.handle, rc, "hipEventCreateWithFlags")?;
        let rrc = unsafe { (self.vtable.hip_event_record)(raw_event, rs.raw_stream) };
        self.vtable.check(self.handle, rrc, "hipEventRecord")?;
        let tl = rs.timeline.fetch_add(1, Ordering::Relaxed) + 1;
        let mut g = self.events.write().expect("rocm events poisoned");
        let idx = g.len() as u16;
        g.push(Arc::new(RocmEventSlot {
            ordinal: self.ordinal,
            raw_event,
            timing,
            fork_epoch: self.fork_epoch,
            vtable: Arc::clone(&self.vtable),
        }));
        Ok(HalEventToken::new(
            self.handle,
            rs.key.id,
            HalEventToken::pack_pool_slot(idx, 1),
            tl,
        ))
    }

    fn query_event(&self, token: &HalEventToken) -> HalResult<bool> {
        self.bind_device()?;
        let idx = token.slot_index().ok_or(HalError::InvalidEventToken(*token))? as usize;
        let slot = Arc::clone(
            self.events
                .read()
                .expect("rocm events poisoned")
                .get(idx)
                .ok_or(HalError::InvalidEventToken(*token))?,
        );
        let rc = unsafe { (self.vtable.hip_event_query)(slot.raw_event) };
        if rc == HIP_SUCCESS {
            Ok(true)
        } else if rc == HIP_ERROR_NOT_READY {
            Ok(false)
        } else {
            self.vtable.check(self.handle, rc, "hipEventQuery")?;
            Ok(false)
        }
    }

    fn wait_event(&self, stream: &dyn ExecutionStream, token: &HalEventToken) -> HalResult<()> {
        self.bind_device()?;
        let rs = stream
            .downcast_ref::<RocmStream>()
            .ok_or(HalError::InvalidArgument {
                op: "RocmDevice::wait_event",
                reason: "stream is not a RocmStream",
            })?;
        let idx = token.slot_index().ok_or(HalError::InvalidEventToken(*token))? as usize;
        let slot = Arc::clone(
            self.events
                .read()
                .expect("rocm events poisoned")
                .get(idx)
                .ok_or(HalError::InvalidEventToken(*token))?,
        );
        let rc = unsafe { (self.vtable.hip_stream_wait_event)(rs.raw_stream, slot.raw_event, 0) };
        self.vtable.check(self.handle, rc, "hipStreamWaitEvent")
    }

    fn elapsed_ms(&self, start: &HalEventToken, end: &HalEventToken) -> HalResult<f32> {
        self.bind_device()?;
        let g = self.events.read().expect("rocm events poisoned");
        let s = g
            .get(start.slot_index().ok_or(HalError::InvalidEventToken(*start))? as usize)
            .ok_or(HalError::InvalidEventToken(*start))?;
        let e = g
            .get(end.slot_index().ok_or(HalError::InvalidEventToken(*end))? as usize)
            .ok_or(HalError::InvalidEventToken(*end))?;
        if !s.timing || !e.timing {
            return Err(HalError::EventTimingDisabled(*end));
        }
        let mut ms = 0.0f32;
        let rc = unsafe { (self.vtable.hip_event_elapsed_time)(&mut ms, s.raw_event, e.raw_event) };
        self.vtable.check(self.handle, rc, "hipEventElapsedTime")?;
        Ok(ms)
    }

    fn compile_kernel(&self, spec: &KernelSpec<'_>) -> HalResult<Box<dyn CompiledKernel>> {
        self.bind_device()?;
        spec.validate()?;
        let owned_hsaco: Vec<u8>;
        let hsaco_bytes: &[u8] = match spec.format_tag {
            KernelSpec::FMT_ROCM_HSACO => spec.binary,
            KernelSpec::FMT_ROCM_HIPRTC_SRC => {
                let src_str = core::str::from_utf8(spec.binary).map_err(|_| {
                    HalError::InvalidArgument {
                        op: "RocmDevice::compile_kernel",
                        reason: "HIPRTC source is not valid UTF-8",
                    }
                })?;
                let hiprtc = HiprtcCompiler::probe_and_load().ok_or(
                    HalError::UnsupportedCapability {
                        device: self.handle,
                        capability: "libhiprtc_not_found",
                    },
                )?;
                owned_hsaco = hiprtc.compile_to_hsaco(self.handle, spec.name, src_str, &[])?;
                &owned_hsaco
            }
            _ => {
                return Err(HalError::InvalidArgument {
                    op: "RocmDevice::compile_kernel",
                    reason: "expected FMT_ROCM_HSACO or FMT_ROCM_HIPRTC_SRC",
                });
            }
        };
        let mut raw_module: usize = 0;
        let rc = unsafe {
            (self.vtable.hip_module_load_data)(&mut raw_module, hsaco_bytes.as_ptr() as *const c_void)
        };
        self.vtable.check(self.handle, rc, "hipModuleLoadData")?;
        let c_entry = CString::new(spec.entry_point).map_err(|_| HalError::InvalidArgument {
            op: "RocmDevice::compile_kernel",
            reason: "entry_point contains interior NUL",
        })?;
        let mut raw_func: usize = 0;
        let frc = unsafe {
            (self.vtable.hip_module_get_function)(&mut raw_func, raw_module, c_entry.as_ptr())
        };
        if frc != HIP_SUCCESS {
            unsafe { (self.vtable.hip_module_unload)(raw_module) };
            self.vtable.check(self.handle, frc, "hipModuleGetFunction")?;
        }
        Ok(Box::new(RocmCompiledKernel {
            name: Arc::from(spec.name),
            ordinal: self.ordinal,
            raw_module,
            raw_func,
            fork_epoch: self.fork_epoch,
            vtable: Arc::clone(&self.vtable),
        }))
    }

    fn launch(
        &self,
        stream: &dyn ExecutionStream,
        kernel: &dyn CompiledKernel,
        args: &KernelArgs<'_>,
        _ctx: &ExecutionContext,
    ) -> HalResult<()> {
        self.bind_device()?;
        args.grid.validate()?;
        let rs = stream
            .downcast_ref::<RocmStream>()
            .ok_or(HalError::InvalidArgument {
                op: "RocmDevice::launch",
                reason: "stream is not a RocmStream",
            })?;
        let rk = kernel
            .downcast_ref::<RocmCompiledKernel>()
            .ok_or(HalError::InvalidArgument {
                op: "RocmDevice::launch",
                reason: "kernel is not a RocmCompiledKernel",
            })?;
        let mut ptrs = [0u64; 32];
        let mut scalars = [0u64; 32];
        let mut params = [ptr::null_mut::<c_void>(); 32];
        if args.total_arg_count() > 32 {
            return Err(HalError::InvalidArgument {
                op: "RocmDevice::launch",
                reason: "exceeds 32 stack-packed arguments",
            });
        }
        for (i, b) in args.buffers.iter().enumerate() {
            ptrs[i] = b.raw_ptr() as u64;
            params[i] = (&mut ptrs[i] as *mut u64) as *mut c_void;
        }
        let bl = args.buffers.len();
        for (j, &s) in args.scalars_u64.iter().enumerate() {
            scalars[j] = s;
            params[bl + j] = (&mut scalars[j] as *mut u64) as *mut c_void;
        }
        let rc = unsafe {
            (self.vtable.hip_module_launch_kernel)(
                rk.raw_func,
                args.grid.grid[0],
                args.grid.grid[1],
                args.grid.grid[2],
                args.grid.block[0],
                args.grid.block[1],
                args.grid.block[2],
                args.grid.shared_mem_bytes,
                rs.raw_stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        self.vtable.check(self.handle, rc, "hipModuleLaunchKernel")
    }

    fn copy_async(
        &self,
        stream: &dyn ExecutionStream,
        src: CopyEndpoint<'_>,
        dst: CopyEndpoint<'_>,
        bytes: usize,
    ) -> HalResult<()> {
        self.bind_device()?;
        src.validate_bounds(bytes)?;
        dst.validate_bounds(bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        let rs = stream
            .downcast_ref::<RocmStream>()
            .ok_or(HalError::InvalidArgument {
                op: "RocmDevice::copy_async",
                reason: "stream is not a RocmStream",
            })?;
        let kind = CopyEndpoint::classify_copy(&src, &dst);
        let hip_kind = match kind {
            MemoryCopyKind::HostToDevice => HIP_MEMCPY_HOST_TO_DEVICE,
            MemoryCopyKind::DeviceToHost => HIP_MEMCPY_DEVICE_TO_HOST,
            MemoryCopyKind::DeviceToDevice => HIP_MEMCPY_DEVICE_TO_DEVICE,
            _ => {
                return Err(HalError::UnsupportedCapability {
                    device: self.handle,
                    capability: "rocm_copy_kind",
                });
            }
        };
        let s_ptr = match src {
            CopyEndpoint::DeviceBuf { buf, offset_bytes } => (buf.raw_ptr() + offset_bytes) as *const c_void,
            CopyEndpoint::DeviceRawPtr { ptr, .. } => ptr as *const c_void,
            CopyEndpoint::HostReadPtr { ptr, .. } => ptr as *const c_void,
            CopyEndpoint::HostWritePtr { ptr, .. } => ptr as *const c_void,
        };
        let d_ptr = match dst {
            CopyEndpoint::DeviceBuf { buf, offset_bytes } => (buf.raw_ptr() + offset_bytes) as *mut c_void,
            CopyEndpoint::DeviceRawPtr { ptr, .. } => ptr as *mut c_void,
            CopyEndpoint::HostWritePtr { ptr, .. } => ptr as *mut c_void,
            CopyEndpoint::HostReadPtr { .. } => {
                return Err(HalError::InvalidArgument {
                    op: "RocmDevice::copy_async",
                    reason: "destination cannot be HostReadPtr",
                });
            }
        };
        let rc = unsafe { (self.vtable.hip_memcpy_async)(d_ptr, s_ptr, bytes, hip_kind, rs.raw_stream) };
        self.vtable.check(self.handle, rc, "hipMemcpyAsync")
    }

    fn synchronize(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        self.bind_device()?;
        let rs = stream
            .downcast_ref::<RocmStream>()
            .ok_or(HalError::InvalidArgument {
                op: "RocmDevice::synchronize",
                reason: "stream is not a RocmStream",
            })?;
        let rc = unsafe { (self.vtable.hip_stream_synchronize)(rs.raw_stream) };
        self.vtable.check(self.handle, rc, "hipStreamSynchronize")
    }

    fn shutdown(&self) -> HalResult<()> {
        self.is_shutdown.store(true, Ordering::Release);
        self.events.write().expect("rocm events poisoned").clear();
        Ok(())
    }
}


// ============================================================================
// Runtime-loaded AMD `libhiprtc.so` JIT Compiler (HIP C++ -> HSACO)
// ============================================================================

const HIPRTC_SUCCESS: c_int = 0;

type HiprtcCreateProgramFn = unsafe extern "C" fn(
    *mut *mut c_void,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type HiprtcCompileProgramFn =
    unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
type HiprtcGetCodeSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type HiprtcGetCodeFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
type HiprtcGetProgramLogSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type HiprtcGetProgramLogFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
type HiprtcDestroyProgramFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;

/// Runtime-loaded AMD `libhiprtc` JIT compiler (`HIP C++ source -> HSACO binary`).
pub struct HiprtcCompiler {
    create_program: HiprtcCreateProgramFn,
    compile_program: HiprtcCompileProgramFn,
    get_code_size: HiprtcGetCodeSizeFn,
    get_code: HiprtcGetCodeFn,
    get_log_size: HiprtcGetProgramLogSizeFn,
    get_log: HiprtcGetProgramLogFn,
    destroy_program: HiprtcDestroyProgramFn,
    _lib: Arc<DynamicLib>,
}

// SAFETY: `libhiprtc` symbols are process-global immutable function pointers.
unsafe impl Send for HiprtcCompiler {}
unsafe impl Sync for HiprtcCompiler {}

impl HiprtcCompiler {
    pub const PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "rocm_hiprtc",
        linux_candidates: &[
            "libhiprtc.so.6",
            "/opt/rocm/lib/libhiprtc.so.6",
            "libhiprtc.so",
            "/opt/rocm/lib/libhiprtc.so",
        ],
        windows_candidates: &["hiprtc0600.dll", "hiprtc.dll"],
        macos_candidates: &[],
        required_symbols: &[
            c"hiprtcCreateProgram",
            c"hiprtcCompileProgram",
            c"hiprtcGetCodeSize",
            c"hiprtcGetCode",
            c"hiprtcDestroyProgram",
        ],
        abi_probe_fn: None,
        min_abi_version: 1,
        policy: LibrarySearchPolicy::SystemAndBundled,
    };

    pub fn probe_and_load() -> Option<Arc<Self>> {
        let lib = match Self::PROBE_SPEC.probe() {
            DriverProbeResult::Found { lib, .. } => lib,
            _ => return None,
        };
        let r = lib.resolver();
        unsafe {
            Some(Arc::new(Self {
                create_program: r.resolve_fn(c"hiprtcCreateProgram").ok()?,
                compile_program: r.resolve_fn(c"hiprtcCompileProgram").ok()?,
                get_code_size: r.resolve_fn(c"hiprtcGetCodeSize").ok()?,
                get_code: r.resolve_fn(c"hiprtcGetCode").ok()?,
                get_log_size: r.resolve_fn(c"hiprtcGetProgramLogSize").ok()?,
                get_log: r.resolve_fn(c"hiprtcGetProgramLog").ok()?,
                destroy_program: r.resolve_fn(c"hiprtcDestroyProgram").ok()?,
                _lib: lib,
            }))
        }
    }

    /// Compiles HIP C++ source into a loadable HSACO ELF binary.
    pub fn compile_to_hsaco(
        &self,
        dev: DeviceHandle,
        name: &str,
        source: &str,
        options: &[&str],
    ) -> HalResult<Vec<u8>> {
        let c_src = CString::new(source).map_err(|_| HalError::InvalidArgument {
            op: "HiprtcCompiler::compile_to_hsaco",
            reason: "source contains interior NUL",
        })?;
        let c_name = CString::new(name).map_err(|_| HalError::InvalidArgument {
            op: "HiprtcCompiler::compile_to_hsaco",
            reason: "name contains interior NUL",
        })?;
        let c_opts: Vec<CString> = options
            .iter()
            .map(|o| {
                CString::new(*o).map_err(|_| HalError::InvalidArgument {
                    op: "HiprtcCompiler::compile_to_hsaco",
                    reason: "option contains interior NUL",
                })
            })
            .collect::<HalResult<_>>()?;
        let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();

        let mut prog: *mut c_void = ptr::null_mut();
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
        if rc != HIPRTC_SUCCESS || prog.is_null() {
            return Err(HalError::DriverBackendError {
                device: dev,
                backend: "rocm_hiprtc",
                raw_code: rc as i64,
                message: format!("hiprtcCreateProgram failed ({rc})").into_boxed_str(),
            });
        }

        let res = (|| -> HalResult<Vec<u8>> {
            let crc = unsafe {
                (self.compile_program)(
                    prog,
                    opt_ptrs.len() as c_int,
                    if opt_ptrs.is_empty() {
                        ptr::null()
                    } else {
                        opt_ptrs.as_ptr()
                    },
                )
            };
            if crc != HIPRTC_SUCCESS {
                let mut log_sz: usize = 0;
                unsafe { (self.get_log_size)(prog, &mut log_sz) };
                let mut log = vec![0u8; log_sz.max(1)];
                if log_sz > 0 {
                    unsafe { (self.get_log)(prog, log.as_mut_ptr() as *mut c_char) };
                }
                let msg = String::from_utf8_lossy(&log).trim_end_matches('\0').to_owned();
                return Err(HalError::DriverBackendError {
                    device: dev,
                    backend: "rocm_hiprtc",
                    raw_code: crc as i64,
                    message: format!("hiprtcCompileProgram failed ({crc}): {msg}").into_boxed_str(),
                });
            }
            let mut code_sz: usize = 0;
            let s_rc = unsafe { (self.get_code_size)(prog, &mut code_sz) };
            if s_rc != HIPRTC_SUCCESS || code_sz == 0 {
                return Err(HalError::DriverBackendError {
                    device: dev,
                    backend: "rocm_hiprtc",
                    raw_code: s_rc as i64,
                    message: format!("hiprtcGetCodeSize failed ({s_rc})").into_boxed_str(),
                });
            }
            let mut code = vec![0u8; code_sz];
            let g_rc = unsafe { (self.get_code)(prog, code.as_mut_ptr() as *mut c_char) };
            if g_rc != HIPRTC_SUCCESS {
                return Err(HalError::DriverBackendError {
                    device: dev,
                    backend: "rocm_hiprtc",
                    raw_code: g_rc as i64,
                    message: format!("hiprtcGetCode failed ({g_rc})").into_boxed_str(),
                });
            }
            Ok(code)
        })();

        unsafe { (self.destroy_program)(&mut prog) };
        res
    }
}
