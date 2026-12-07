//! Module `060`: Runtime-loaded Apple Metal UMA Compute Driver (`Metal.framework` + `libobjc.A.dylib`)
//! implementing full `HardwareDevice` (UMA shared buffers, MSL/metallib pipeline compile,
//! `MTLComputeCommandEncoder` dispatch, `MTLSharedEvent` timeline sync, zero build-time Apple SDK).

use core::any::Any;
use core::ffi::{c_char, c_void};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::ffi::CString;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use crate::core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBuffer, DeviceCapabilitiesSummary,
    DeviceCapabilitiesTable, DeviceHandle, DeviceKind, EventFlags, ExecutionContext,
    ExecutionStream, HalError, HalEventToken, HalResult, HardwareDevice, KernelArgs, KernelSpec,
    PartitionId, StreamGenId, StreamId, StreamKey, StreamLeaseKind, StreamPriority,
};
use crate::pal::{DriverProbeResult, DriverProbeSpec, DynamicLib, LibrarySearchPolicy};

/// Exact Apple `MTLSize` 3D grid/threadgroup descriptor (`3 x NSUInteger = 24B` on 64-bit macOS/iOS).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtlSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

const _: () = {
    assert!(core::mem::size_of::<MtlSize>() == 24);
};

// Typed ObjC runtime function pointer signatures (zero varargs UB on ARM64 & x86_64).
type MtlCreateSystemDefaultDeviceFn = unsafe extern "C" fn() -> *mut c_void;
type ObjcGetClassFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type ObjcSelRegisterNameFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type ObjcMsgSendPtrFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
type ObjcMsgSendPtrCstrFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char) -> *mut c_void;
type ObjcMsgSendPtr1Fn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> *mut c_void;
type ObjcMsgSendPtr1ErrFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut *mut c_void) -> *mut c_void;
type ObjcMsgSendPtr2ErrFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut *mut c_void,
) -> *mut c_void;
type ObjcMsgSendU64Fn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u64;
type ObjcMsgSendAllocBufFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, usize, usize) -> *mut c_void;
type ObjcMsgSendVoidFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
type ObjcMsgSendVoidPtrFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void);
type ObjcMsgSendSetBufFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, usize, usize);
type ObjcMsgSendSetBytesFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, usize, usize);
type ObjcMsgSendSetTgMemFn = unsafe extern "C" fn(*mut c_void, *mut c_void, usize, usize);
type ObjcMsgSendDispatchTgFn = unsafe extern "C" fn(*mut c_void, *mut c_void, MtlSize, MtlSize);
type ObjcMsgSendEventValFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, u64);
type DispatchDataCreateFn =
    unsafe extern "C" fn(*const c_void, usize, *mut c_void, *const c_void) -> *mut c_void;
type DispatchReleaseFn = unsafe extern "C" fn(*mut c_void);

/// Runtime-loaded Metal + ObjC ABI vtable (`_objc_lib`, `_system_lib`, `_metal_lib` LAST per RFC 1857).
pub struct MetalApiVTable {
    mtl_create_default_device: MtlCreateSystemDefaultDeviceFn,
    objc_get_class: ObjcGetClassFn,
    sel_register_name: ObjcSelRegisterNameFn,
    msg_send_ptr: ObjcMsgSendPtrFn,
    msg_send_ptr_cstr: ObjcMsgSendPtrCstrFn,
    msg_send_ptr_1: ObjcMsgSendPtr1Fn,
    msg_send_ptr_1_err: ObjcMsgSendPtr1ErrFn,
    msg_send_ptr_2_err: ObjcMsgSendPtr2ErrFn,
    msg_send_u64: ObjcMsgSendU64Fn,
    msg_send_alloc_buf: ObjcMsgSendAllocBufFn,
    msg_send_void: ObjcMsgSendVoidFn,
    msg_send_void_ptr: ObjcMsgSendVoidPtrFn,
    msg_send_set_buf: ObjcMsgSendSetBufFn,
    msg_send_set_bytes: ObjcMsgSendSetBytesFn,
    msg_send_set_tg_mem: ObjcMsgSendSetTgMemFn,
    msg_send_dispatch_tg: ObjcMsgSendDispatchTgFn,
    msg_send_event_val: ObjcMsgSendEventValFn,
    dispatch_data_create: Option<DispatchDataCreateFn>,
    dispatch_release: Option<DispatchReleaseFn>,
    // RFC 1857: keep dynamic libraries strictly LAST!
    _system_lib: Option<Arc<DynamicLib>>,
    _objc_lib: Arc<DynamicLib>,
    _metal_lib: Arc<DynamicLib>,
}

// SAFETY: Metal/ObjC symbol addresses are immutable process-global function pointers.
unsafe impl Send for MetalApiVTable {}
unsafe impl Sync for MetalApiVTable {}

impl MetalApiVTable {
    pub const METAL_PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "metal",
        linux_candidates: &[],
        windows_candidates: &[],
        macos_candidates: &["/System/Library/Frameworks/Metal.framework/Metal"],
        required_symbols: &[c"MTLCreateSystemDefaultDevice"],
        abi_probe_fn: None,
        min_abi_version: 1,
        policy: LibrarySearchPolicy::SystemOnly,
    };

    pub const OBJC_PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "objc",
        linux_candidates: &[],
        windows_candidates: &[],
        macos_candidates: &["/usr/lib/libobjc.A.dylib"],
        required_symbols: &[c"objc_msgSend", c"objc_getClass", c"sel_registerName"],
        abi_probe_fn: None,
        min_abi_version: 1,
        policy: LibrarySearchPolicy::SystemOnly,
    };

    pub const SYSTEM_PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "libsystem_dispatch",
        linux_candidates: &[],
        windows_candidates: &[],
        macos_candidates: &["/usr/lib/libSystem.B.dylib"],
        required_symbols: &[c"dispatch_data_create", c"dispatch_release"],
        abi_probe_fn: None,
        min_abi_version: 1,
        policy: LibrarySearchPolicy::SystemOnly,
    };

    pub fn probe_and_load() -> Option<Arc<Self>> {
        let metal_lib = match Self::METAL_PROBE_SPEC.probe() {
            DriverProbeResult::Found { lib, .. } => lib,
            _ => return None,
        };
        let objc_lib = match Self::OBJC_PROBE_SPEC.probe() {
            DriverProbeResult::Found { lib, .. } => lib,
            _ => return None,
        };
        let system_lib = match Self::SYSTEM_PROBE_SPEC.probe() {
            DriverProbeResult::Found { lib, .. } => Some(lib),
            _ => None,
        };
        let mr = metal_lib.resolver();
        let or = objc_lib.resolver();
        unsafe {
            let (dispatch_data_create, dispatch_release) = match &system_lib {
                Some(sl) => {
                    let sr = sl.resolver();
                    (
                        sr.resolve_optional_fn(c"dispatch_data_create"),
                        sr.resolve_optional_fn(c"dispatch_release"),
                    )
                }
                None => (None, None),
            };
            Some(Arc::new(Self {
                mtl_create_default_device: mr.resolve_fn(c"MTLCreateSystemDefaultDevice").ok()?,
                objc_get_class: or.resolve_fn(c"objc_getClass").ok()?,
                sel_register_name: or.resolve_fn(c"sel_registerName").ok()?,
                msg_send_ptr: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_ptr_cstr: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_ptr_1: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_ptr_1_err: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_ptr_2_err: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_u64: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_alloc_buf: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_void: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_void_ptr: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_set_buf: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_set_bytes: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_set_tg_mem: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_dispatch_tg: or.resolve_fn(c"objc_msgSend").ok()?,
                msg_send_event_val: or.resolve_fn(c"objc_msgSend").ok()?,
                dispatch_data_create,
                dispatch_release,
                _system_lib: system_lib,
                _objc_lib: objc_lib,
                _metal_lib: metal_lib,
            }))
        }
    }

    #[inline]
    unsafe fn sel(&self, name: &core::ffi::CStr) -> *mut c_void {
        unsafe { (self.sel_register_name)(name.as_ptr()) }
    }

    #[inline]
    unsafe fn release(&self, obj: *mut c_void) {
        if !obj.is_null() {
            let sel_rel = unsafe { self.sel(c"release") };
            unsafe { (self.msg_send_void)(obj, sel_rel) };
        }
    }

    #[inline]
    unsafe fn retain(&self, obj: *mut c_void) -> *mut c_void {
        if obj.is_null() {
            return ptr::null_mut();
        }
        let sel_ret = unsafe { self.sel(c"retain") };
        unsafe { (self.msg_send_ptr)(obj, sel_ret) }
    }

    /// Creates an autoreleased `NSString*` from a NUL-terminated UTF-8 byte string.
    unsafe fn ns_string(&self, s: &CString) -> *mut c_void {
        let cls = unsafe { (self.objc_get_class)(c"NSString".as_ptr()) };
        if cls.is_null() {
            return ptr::null_mut();
        }
        let sel = unsafe { self.sel(c"stringWithUTF8String:") };
        unsafe { (self.msg_send_ptr_cstr)(cls, sel, s.as_ptr()) }
    }

    /// Extracts human-readable `localizedDescription` UTF-8 message from an `NSError*`.
    unsafe fn ns_error_message(&self, err: *mut c_void) -> String {
        if err.is_null() {
            return String::from("unknown Metal error");
        }
        let sel_desc = unsafe { self.sel(c"localizedDescription") };
        let ns_str = unsafe { (self.msg_send_ptr)(err, sel_desc) };
        if ns_str.is_null() {
            return String::from("Metal NSError (no localizedDescription)");
        }
        let sel_utf8 = unsafe { self.sel(c"UTF8String") };
        let cptr = unsafe { (self.msg_send_ptr)(ns_str, sel_utf8) } as *const c_char;
        if cptr.is_null() {
            return String::from("Metal NSError (null UTF8String)");
        }
        unsafe { core::ffi::CStr::from_ptr(cptr) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Unified-Memory (`MTLResourceStorageModeShared`) buffer with zero-copy host slice access.
pub struct MetalBuffer {
    device: DeviceHandle,
    mtl_buf: *mut c_void,
    host_ptr: *mut u8,
    byte_len: usize,
    vtable: Arc<MetalApiVTable>,
}

// SAFETY: `MTLBuffer` is thread-safe for concurrent encoding/access once synchronized via stream/event.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    pub fn raw_mtl_buffer(&self) -> *mut c_void {
        self.mtl_buf
    }
}

impl DeviceBuffer for MetalBuffer {
    fn device(&self) -> DeviceHandle {
        self.device
    }
    fn byte_len(&self) -> usize {
        self.byte_len
    }
    fn align(&self) -> usize {
        256
    }
    fn raw_ptr(&self) -> usize {
        self.host_ptr as usize
    }
    fn as_host_slice(&self) -> Option<&[u8]> {
        if self.host_ptr.is_null() {
            None
        } else {
            Some(unsafe { core::slice::from_raw_parts(self.host_ptr, self.byte_len) })
        }
    }
    fn as_host_slice_mut(&mut self) -> Option<&mut [u8]> {
        if self.host_ptr.is_null() {
            None
        } else {
            Some(unsafe { core::slice::from_raw_parts_mut(self.host_ptr, self.byte_len) })
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        unsafe { self.vtable.release(self.mtl_buf) };
    }
}

/// Compiled Metal compute pipeline (`MTLLibrary` + `MTLFunction` + `MTLComputePipelineState`).
pub struct MetalCompiledKernel {
    name: Arc<str>,
    mtl_library: *mut c_void,
    mtl_function: *mut c_void,
    mtl_pso: *mut c_void,
    vtable: Arc<MetalApiVTable>,
}

// SAFETY: `MTLComputePipelineState` is immutable and explicitly documented thread-safe by Apple Metal.
unsafe impl Send for MetalCompiledKernel {}
unsafe impl Sync for MetalCompiledKernel {}

impl CompiledKernel for MetalCompiledKernel {
    fn name(&self) -> &str {
        &self.name
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for MetalCompiledKernel {
    fn drop(&mut self) {
        unsafe {
            self.vtable.release(self.mtl_pso);
            self.vtable.release(self.mtl_function);
            self.vtable.release(self.mtl_library);
        }
    }
}

/// Metal execution stream backed by `MTLCommandQueue` + retained last committed `MTLCommandBuffer`.
pub struct MetalStream {
    key: StreamKey,
    mtl_queue: *mut c_void,
    last_cmd_buf: Mutex<usize>,
    priority: StreamPriority,
    vtable: Arc<MetalApiVTable>,
}

// SAFETY: `MTLCommandQueue` is thread-safe; `last_cmd_buf` is mutex-protected.
unsafe impl Send for MetalStream {}
unsafe impl Sync for MetalStream {}

impl MetalStream {
    fn set_last_cmd_buf(&self, cmd_buf: *mut c_void) {
        let retained = unsafe { self.vtable.retain(cmd_buf) };
        let mut g = self.last_cmd_buf.lock().expect("metal last_cmd_buf poisoned");
        let prev = *g as *mut c_void;
        *g = retained as usize;
        drop(g);
        if !prev.is_null() {
            unsafe { self.vtable.release(prev) };
        }
    }

    fn take_last_cmd_buf(&self) -> *mut c_void {
        let mut g = self.last_cmd_buf.lock().expect("metal last_cmd_buf poisoned");
        let prev = *g as *mut c_void;
        *g = 0;
        prev
    }
}

impl ExecutionStream for MetalStream {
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

impl Drop for MetalStream {
    fn drop(&mut self) {
        let prev = self.take_last_cmd_buf();
        unsafe {
            self.vtable.release(prev);
            self.vtable.release(self.mtl_queue);
        }
    }
}

struct MetalEventRecord {
    signal_value: u64,
    recorded_at: Instant,
}

/// Runtime-loaded Apple Metal GPU device (`impl HardwareDevice`).
pub struct MetalDevice {
    handle: DeviceHandle,
    mtl_device: *mut c_void,
    shared_event: *mut c_void,
    vtable: Arc<MetalApiVTable>,
    capabilities: DeviceCapabilitiesTable,
    next_stream_id: AtomicU32,
    next_stream_gen: AtomicU64,
    next_event_val: AtomicU64,
    events: RwLock<Vec<MetalEventRecord>>,
    is_shutdown: AtomicBool,
}

// SAFETY: `MTLDevice` and `MTLSharedEvent` are thread-safe Apple Metal handles.
unsafe impl Send for MetalDevice {}
unsafe impl Sync for MetalDevice {}

impl MetalDevice {
    /// Non-panicking enumeration. Returns `Ok(vec![])` on Linux/Windows or hosts without Metal.
    pub fn enumerate_all() -> HalResult<Vec<Arc<Self>>> {
        let Some(vtable) = MetalApiVTable::probe_and_load() else {
            return Ok(Vec::new());
        };
        let mtl_device = unsafe { (vtable.mtl_create_default_device)() };
        if mtl_device.is_null() {
            return Ok(Vec::new());
        }
        let handle = DeviceHandle::new(DeviceKind::METAL, crate::core::DeviceId(0));
        let sel_max_mem = unsafe { vtable.sel(c"recommendedMaxWorkingSetSize") };
        let total_mem = unsafe { (vtable.msg_send_u64)(mtl_device, sel_max_mem) };
        let sel_shared_ev = unsafe { vtable.sel(c"newSharedEvent") };
        let shared_event = unsafe { (vtable.msg_send_ptr)(mtl_device, sel_shared_ev) };

        let summary = DeviceCapabilitiesSummary {
            owner: handle,
            compute_major: 3,
            compute_minor: 0,
            multiprocessor_count: 16,
            warp_size: 32,
            max_threads_per_block: 1024,
            max_shared_mem_per_block: 32 * 1024,
            total_memory_bytes: total_mem,
            l2_cache_bytes: 0,
            memory_bus_width_bits: 256,
            clock_rate_khz: 0,
            memory_clock_khz: 0,
            supports_fp16: true,
            supports_bf16: true,
            supports_tf32: false,
            supports_fp8: false,
            supports_fp4: false,
            _pad: [0; 3],
        };
        let mut capabilities = DeviceCapabilitiesTable::from_summary(
            summary,
            String::from("Apple Metal GPU (UMA)"),
            "Apple",
            "metal_3",
        );
        capabilities.supports_uma_zero_copy = true;
        capabilities.supports_graph_capture = false;
        capabilities.supports_vmm_expandable = false;

        Ok(vec![Arc::new(Self {
            handle,
            mtl_device,
            shared_event,
            vtable,
            capabilities,
            next_stream_id: AtomicU32::new(1),
            next_stream_gen: AtomicU64::new(2),
            next_event_val: AtomicU64::new(1),
            events: RwLock::new(Vec::new()),
            is_shutdown: AtomicBool::new(false),
        })])
    }
}

impl Drop for MetalDevice {
    fn drop(&mut self) {
        unsafe {
            self.vtable.release(self.shared_event);
            self.vtable.release(self.mtl_device);
        }
    }
}

impl HardwareDevice for MetalDevice {
    fn handle(&self) -> DeviceHandle {
        self.handle
    }

    fn capabilities(&self) -> &DeviceCapabilitiesTable {
        &self.capabilities
    }

    fn allocate(
        &self,
        bytes: usize,
        _align: usize,
        hint: AllocHint,
    ) -> HalResult<Box<dyn DeviceBuffer>> {
        if self.is_shutdown.load(Ordering::Acquire) {
            return Err(HalError::DeviceShutDown(self.handle));
        }
        let eff = bytes.max(1);
        // MTLResourceStorageModeShared = 0 (UMA zero-copy host+GPU access).
        let sel_alloc = unsafe { self.vtable.sel(c"newBufferWithLength:options:") };
        let mtl_buf = unsafe { (self.vtable.msg_send_alloc_buf)(self.mtl_device, sel_alloc, eff, 0) };
        if mtl_buf.is_null() {
            return Err(HalError::OutOfMemory {
                device: self.handle,
                requested_bytes: bytes,
                available_bytes: None,
            });
        }
        let sel_contents = unsafe { self.vtable.sel(c"contents") };
        let host_ptr = unsafe { (self.vtable.msg_send_ptr)(mtl_buf, sel_contents) } as *mut u8;
        if hint.has_flag(AllocHint::ZERO_INIT) && !host_ptr.is_null() {
            unsafe { ptr::write_bytes(host_ptr, 0, bytes) };
        }
        Ok(Box::new(MetalBuffer {
            device: self.handle,
            mtl_buf,
            host_ptr,
            byte_len: bytes,
            vtable: Arc::clone(&self.vtable),
        }))
    }

    fn create_stream(
        &self,
        prio: StreamPriority,
        _lease: StreamLeaseKind,
        _part: Option<PartitionId>,
    ) -> HalResult<Arc<dyn ExecutionStream>> {
        let sel_q = unsafe { self.vtable.sel(c"newCommandQueue") };
        let mtl_queue = unsafe { (self.vtable.msg_send_ptr)(self.mtl_device, sel_q) };
        if mtl_queue.is_null() {
            return Err(HalError::DriverBackendError {
                device: self.handle,
                backend: "metal",
                raw_code: -1,
                message: "newCommandQueue returned null".into(),
            });
        }
        let key = StreamKey::new(
            self.handle,
            StreamId::new(self.next_stream_id.fetch_add(1, Ordering::Relaxed)),
            StreamGenId::new(self.next_stream_gen.fetch_add(1, Ordering::Relaxed)),
        );
        Ok(Arc::new(MetalStream {
            key,
            mtl_queue,
            last_cmd_buf: Mutex::new(0),
            priority: prio,
            vtable: Arc::clone(&self.vtable),
        }))
    }

    fn record_event(
        &self,
        stream: &dyn ExecutionStream,
        _flags: EventFlags,
    ) -> HalResult<HalEventToken> {
        let ms = stream
            .downcast_ref::<MetalStream>()
            .ok_or(HalError::InvalidArgument {
                op: "MetalDevice::record_event",
                reason: "stream is not a MetalStream",
            })?;
        let sig_val = self.next_event_val.fetch_add(1, Ordering::AcqRel);
        if !self.shared_event.is_null() {
            unsafe {
                let sel_cb = self.vtable.sel(c"commandBuffer");
                let cmd_buf = (self.vtable.msg_send_ptr)(ms.mtl_queue, sel_cb);
                if !cmd_buf.is_null() {
                    let sel_sig = self.vtable.sel(c"encodeSignalEvent:value:");
                    (self.vtable.msg_send_event_val)(cmd_buf, sel_sig, self.shared_event, sig_val);
                    let sel_commit = self.vtable.sel(c"commit");
                    (self.vtable.msg_send_void)(cmd_buf, sel_commit);
                    ms.set_last_cmd_buf(cmd_buf);
                }
            }
        }
        let mut g = self.events.write().expect("metal events poisoned");
        let idx = g.len() as u16;
        g.push(MetalEventRecord {
            signal_value: sig_val,
            recorded_at: Instant::now(),
        });
        Ok(HalEventToken::new(
            self.handle,
            ms.key.id,
            HalEventToken::pack_pool_slot(idx, 1),
            sig_val,
        ))
    }

    fn query_event(&self, token: &HalEventToken) -> HalResult<bool> {
        let idx = token
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*token))? as usize;
        let target = {
            let g = self.events.read().expect("metal events poisoned");
            g.get(idx)
                .ok_or(HalError::InvalidEventToken(*token))?
                .signal_value
        };
        if self.shared_event.is_null() {
            return Ok(true);
        }
        let sel_val = unsafe { self.vtable.sel(c"signaledValue") };
        let current = unsafe { (self.vtable.msg_send_u64)(self.shared_event, sel_val) };
        Ok(current >= target)
    }

    fn wait_event(&self, stream: &dyn ExecutionStream, token: &HalEventToken) -> HalResult<()> {
        let ms = stream
            .downcast_ref::<MetalStream>()
            .ok_or(HalError::InvalidArgument {
                op: "MetalDevice::wait_event",
                reason: "stream is not a MetalStream",
            })?;
        let idx = token
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*token))? as usize;
        let target = {
            let g = self.events.read().expect("metal events poisoned");
            g.get(idx)
                .ok_or(HalError::InvalidEventToken(*token))?
                .signal_value
        };
        if !self.shared_event.is_null() {
            unsafe {
                let sel_cb = self.vtable.sel(c"commandBuffer");
                let cmd_buf = (self.vtable.msg_send_ptr)(ms.mtl_queue, sel_cb);
                if !cmd_buf.is_null() {
                    let sel_wait = self.vtable.sel(c"encodeWaitForEvent:value:");
                    (self.vtable.msg_send_event_val)(cmd_buf, sel_wait, self.shared_event, target);
                    let sel_commit = self.vtable.sel(c"commit");
                    (self.vtable.msg_send_void)(cmd_buf, sel_commit);
                    ms.set_last_cmd_buf(cmd_buf);
                }
            }
        }
        Ok(())
    }

    fn elapsed_ms(&self, start: &HalEventToken, end: &HalEventToken) -> HalResult<f32> {
        let si = start
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*start))? as usize;
        let ei = end.slot_index().ok_or(HalError::InvalidEventToken(*end))? as usize;
        let g = self.events.read().expect("metal events poisoned");
        let t0 = g
            .get(si)
            .ok_or(HalError::InvalidEventToken(*start))?
            .recorded_at;
        let t1 = g
            .get(ei)
            .ok_or(HalError::InvalidEventToken(*end))?
            .recorded_at;
        Ok((t1.saturating_duration_since(t0).as_secs_f64() * 1000.0) as f32)
    }

    fn compile_kernel(&self, spec: &KernelSpec<'_>) -> HalResult<Box<dyn CompiledKernel>> {
        spec.validate()?;
        let mut ns_err: *mut c_void = ptr::null_mut();
        let mtl_library = match spec.format_tag {
            KernelSpec::FMT_METAL_MSL => {
                let c_src = CString::new(spec.binary).map_err(|_| HalError::InvalidArgument {
                    op: "MetalDevice::compile_kernel",
                    reason: "MSL source contains interior NUL byte",
                })?;
                unsafe {
                    let ns_src = self.vtable.ns_string(&c_src);
                    let sel_lib = self.vtable.sel(c"newLibraryWithSource:options:error:");
                    (self.vtable.msg_send_ptr_2_err)(
                        self.mtl_device,
                        sel_lib,
                        ns_src,
                        ptr::null_mut(),
                        &mut ns_err,
                    )
                }
            }
            KernelSpec::FMT_METAL_LIB => {
                let (Some(dd_create), Some(dd_rel)) =
                    (self.vtable.dispatch_data_create, self.vtable.dispatch_release)
                else {
                    return Err(HalError::UnsupportedCapability {
                        device: self.handle,
                        capability: "metal_dispatch_data_create_unavailable",
                    });
                };
                unsafe {
                    // DISPATCH_DATA_DESTRUCTOR_DEFAULT == NULL copies buffer into dispatch_data_t.
                    let dd = dd_create(
                        spec.binary.as_ptr() as *const c_void,
                        spec.binary.len(),
                        ptr::null_mut(),
                        ptr::null(),
                    );
                    if dd.is_null() {
                        return Err(HalError::OutOfMemory {
                            device: self.handle,
                            requested_bytes: spec.binary.len(),
                            available_bytes: None,
                        });
                    }
                    let sel_lib = self.vtable.sel(c"newLibraryWithData:error:");
                    let lib =
                        (self.vtable.msg_send_ptr_1_err)(self.mtl_device, sel_lib, dd, &mut ns_err);
                    dd_rel(dd);
                    lib
                }
            }
            _ => {
                return Err(HalError::InvalidArgument {
                    op: "MetalDevice::compile_kernel",
                    reason: "expected FMT_METAL_MSL or FMT_METAL_LIB",
                });
            }
        };

        if mtl_library.is_null() {
            let msg = unsafe { self.vtable.ns_error_message(ns_err) };
            return Err(HalError::DriverBackendError {
                device: self.handle,
                backend: "metal",
                raw_code: -2,
                message: format!("MTLLibrary compilation failed: {msg}").into_boxed_str(),
            });
        }

        let c_entry = CString::new(spec.entry_point).map_err(|_| {
            unsafe { self.vtable.release(mtl_library) };
            HalError::InvalidArgument {
                op: "MetalDevice::compile_kernel",
                reason: "entry_point contains interior NUL",
            }
        })?;
        let mtl_function = unsafe {
            let ns_name = self.vtable.ns_string(&c_entry);
            let sel_fn = self.vtable.sel(c"newFunctionWithName:");
            (self.vtable.msg_send_ptr_1)(mtl_library, sel_fn, ns_name)
        };
        if mtl_function.is_null() {
            unsafe { self.vtable.release(mtl_library) };
            return Err(HalError::DriverBackendError {
                device: self.handle,
                backend: "metal",
                raw_code: -3,
                message: format!("MTLFunction '{}' not found in library", spec.entry_point)
                    .into_boxed_str(),
            });
        }

        let mut pso_err: *mut c_void = ptr::null_mut();
        let mtl_pso = unsafe {
            let sel_pso = self
                .vtable
                .sel(c"newComputePipelineStateWithFunction:error:");
            (self.vtable.msg_send_ptr_1_err)(
                self.mtl_device,
                sel_pso,
                mtl_function,
                &mut pso_err,
            )
        };
        if mtl_pso.is_null() {
            let msg = unsafe { self.vtable.ns_error_message(pso_err) };
            unsafe {
                self.vtable.release(mtl_function);
                self.vtable.release(mtl_library);
            }
            return Err(HalError::DriverBackendError {
                device: self.handle,
                backend: "metal",
                raw_code: -4,
                message: format!("MTLComputePipelineState failed: {msg}").into_boxed_str(),
            });
        }

        Ok(Box::new(MetalCompiledKernel {
            name: Arc::from(spec.name),
            mtl_library,
            mtl_function,
            mtl_pso,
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
        args.grid.validate()?;
        let ms = stream
            .downcast_ref::<MetalStream>()
            .ok_or(HalError::InvalidArgument {
                op: "MetalDevice::launch",
                reason: "stream is not a MetalStream",
            })?;
        let mk = kernel
            .downcast_ref::<MetalCompiledKernel>()
            .ok_or(HalError::InvalidArgument {
                op: "MetalDevice::launch",
                reason: "kernel is not a MetalCompiledKernel",
            })?;

        unsafe {
            let sel_cb = self.vtable.sel(c"commandBuffer");
            let cmd_buf = (self.vtable.msg_send_ptr)(ms.mtl_queue, sel_cb);
            if cmd_buf.is_null() {
                return Err(HalError::DriverBackendError {
                    device: self.handle,
                    backend: "metal",
                    raw_code: -5,
                    message: "commandBuffer returned null".into(),
                });
            }
            let sel_enc = self.vtable.sel(c"computeCommandEncoder");
            let enc = (self.vtable.msg_send_ptr)(cmd_buf, sel_enc);
            if enc.is_null() {
                return Err(HalError::DriverBackendError {
                    device: self.handle,
                    backend: "metal",
                    raw_code: -6,
                    message: "computeCommandEncoder returned null".into(),
                });
            }

            let sel_set_pso = self.vtable.sel(c"setComputePipelineState:");
            (self.vtable.msg_send_void_ptr)(enc, sel_set_pso, mk.mtl_pso);

            let sel_set_buf = self.vtable.sel(c"setBuffer:offset:atIndex:");
            for (idx, buf) in args.buffers.iter().enumerate() {
                let mb = buf
                    .downcast_ref::<MetalBuffer>()
                    .ok_or(HalError::InvalidArgument {
                        op: "MetalDevice::launch",
                        reason: "buffer argument is not a MetalBuffer",
                    })?;
                (self.vtable.msg_send_set_buf)(enc, sel_set_buf, mb.raw_mtl_buffer(), 0, idx);
            }

            let sel_set_bytes = self.vtable.sel(c"setBytes:length:atIndex:");
            let base_idx = args.buffers.len();
            for (j, scalar) in args.scalars_u64.iter().enumerate() {
                (self.vtable.msg_send_set_bytes)(
                    enc,
                    sel_set_bytes,
                    (scalar as *const u64) as *const c_void,
                    core::mem::size_of::<u64>(),
                    base_idx + j,
                );
            }

            if args.grid.shared_mem_bytes > 0 {
                let sel_tg_mem = self.vtable.sel(c"setThreadgroupMemoryLength:atIndex:");
                (self.vtable.msg_send_set_tg_mem)(
                    enc,
                    sel_tg_mem,
                    args.grid.shared_mem_bytes as usize,
                    0,
                );
            }

            let grid_sz = MtlSize {
                width: args.grid.grid[0] as usize,
                height: args.grid.grid[1] as usize,
                depth: args.grid.grid[2] as usize,
            };
            let block_sz = MtlSize {
                width: args.grid.block[0] as usize,
                height: args.grid.block[1] as usize,
                depth: args.grid.block[2] as usize,
            };
            let sel_dispatch = self.vtable.sel(c"dispatchThreadgroups:threadsPerThreadgroup:");
            (self.vtable.msg_send_dispatch_tg)(enc, sel_dispatch, grid_sz, block_sz);

            let sel_end = self.vtable.sel(c"endEncoding");
            (self.vtable.msg_send_void)(enc, sel_end);

            let sel_commit = self.vtable.sel(c"commit");
            (self.vtable.msg_send_void)(cmd_buf, sel_commit);
            ms.set_last_cmd_buf(cmd_buf);
        }
        Ok(())
    }

    fn copy_async(
        &self,
        _stream: &dyn ExecutionStream,
        src: CopyEndpoint<'_>,
        dst: CopyEndpoint<'_>,
        bytes: usize,
    ) -> HalResult<()> {
        src.validate_bounds(bytes)?;
        dst.validate_bounds(bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        let s_ptr = match src {
            CopyEndpoint::DeviceBuf { buf, offset_bytes } => {
                (buf.raw_ptr() + offset_bytes) as *const u8
            }
            CopyEndpoint::DeviceRawPtr { ptr, .. } => ptr as *const u8,
            CopyEndpoint::HostReadPtr { ptr, .. } => ptr,
            CopyEndpoint::HostWritePtr { ptr, .. } => ptr as *const u8,
        };
        let d_ptr = match dst {
            CopyEndpoint::DeviceBuf { buf, offset_bytes } => {
                (buf.raw_ptr() + offset_bytes) as *mut u8
            }
            CopyEndpoint::DeviceRawPtr { ptr, .. } => ptr as *mut u8,
            CopyEndpoint::HostWritePtr { ptr, .. } => ptr,
            CopyEndpoint::HostReadPtr { .. } => {
                return Err(HalError::InvalidArgument {
                    op: "MetalDevice::copy_async",
                    reason: "destination cannot be HostReadPtr",
                });
            }
        };
        // SAFETY: UMA `MTLResourceStorageModeShared` buffers are host-coherent memory.
        unsafe { core::ptr::copy_nonoverlapping(s_ptr, d_ptr, bytes) };
        Ok(())
    }

    fn synchronize(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        let ms = stream
            .downcast_ref::<MetalStream>()
            .ok_or(HalError::InvalidArgument {
                op: "MetalDevice::synchronize",
                reason: "stream is not a MetalStream",
            })?;
        let last = ms.take_last_cmd_buf();
        if !last.is_null() {
            unsafe {
                let sel_wait = self.vtable.sel(c"waitUntilCompleted");
                (self.vtable.msg_send_void)(last, sel_wait);
                self.vtable.release(last);
            }
        }
        Ok(())
    }

    fn shutdown(&self) -> HalResult<()> {
        self.is_shutdown.store(true, Ordering::Release);
        self.events.write().expect("metal events poisoned").clear();
        Ok(())
    }
}
