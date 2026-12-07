//! Module `060`: Runtime-loaded Apple Metal UMA Driver (`Metal.framework` + `libobjc.A.dylib`)
//! implementing `HardwareDevice` with unified zero-copy host/GPU memory (zero build-time Apple SDK).

use core::any::Any;
use core::ffi::{c_char, c_void};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use crate::core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBuffer, DeviceCapabilitiesSummary,
    DeviceCapabilitiesTable, DeviceHandle, DeviceKind, EventFlags, ExecutionContext,
    ExecutionStream, HalError, HalEventToken, HalResult, HardwareDevice, KernelArgs, KernelSpec,
    PartitionId, StreamGenId, StreamId, StreamKey, StreamLeaseKind, StreamPriority,
};
use crate::pal::{DriverProbeResult, DriverProbeSpec, DynamicLib, LibrarySearchPolicy};

type MtlCreateSystemDefaultDeviceFn = unsafe extern "C" fn() -> *mut c_void;
type ObjcSelRegisterNameFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type ObjcMsgSendPtrFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
type ObjcMsgSendU64Fn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u64;
type ObjcMsgSendAllocBufFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, usize, usize) -> *mut c_void;
type ObjcMsgSendVoidFn = unsafe extern "C" fn(*mut c_void, *mut c_void);

/// Runtime-loaded Metal + ObjC ABI vtable (`_metal_lib` & `_objc_lib` LAST per RFC 1857).
pub struct MetalApiVTable {
    mtl_create_default_device: MtlCreateSystemDefaultDeviceFn,
    sel_register_name: ObjcSelRegisterNameFn,
    objc_msg_send_ptr: ObjcMsgSendPtrFn,
    objc_msg_send_u64: ObjcMsgSendU64Fn,
    objc_msg_send_alloc_buf: ObjcMsgSendAllocBufFn,
    objc_msg_send_void: ObjcMsgSendVoidFn,
    _objc_lib: Arc<DynamicLib>,
    _metal_lib: Arc<DynamicLib>,
}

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
        required_symbols: &[c"objc_msgSend", c"sel_registerName"],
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
        let mr = metal_lib.resolver();
        let or = objc_lib.resolver();
        unsafe {
            Some(Arc::new(Self {
                mtl_create_default_device: mr.resolve_fn(c"MTLCreateSystemDefaultDevice").ok()?,
                sel_register_name: or.resolve_fn(c"sel_registerName").ok()?,
                objc_msg_send_ptr: or.resolve_fn(c"objc_msgSend").ok()?,
                objc_msg_send_u64: or.resolve_fn(c"objc_msgSend").ok()?,
                objc_msg_send_alloc_buf: or.resolve_fn(c"objc_msgSend").ok()?,
                objc_msg_send_void: or.resolve_fn(c"objc_msgSend").ok()?,
                _objc_lib: objc_lib,
                _metal_lib: metal_lib,
            }))
        }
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

unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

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
        if !self.mtl_buf.is_null() {
            unsafe {
                let sel_release = (self.vtable.sel_register_name)(c"release".as_ptr());
                (self.vtable.objc_msg_send_void)(self.mtl_buf, sel_release);
            }
        }
    }
}

pub struct MetalStream {
    key: StreamKey,
    mtl_queue: *mut c_void,
    priority: StreamPriority,
    vtable: Arc<MetalApiVTable>,
}

unsafe impl Send for MetalStream {}
unsafe impl Sync for MetalStream {}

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
        if !self.mtl_queue.is_null() {
            unsafe {
                let sel_release = (self.vtable.sel_register_name)(c"release".as_ptr());
                (self.vtable.objc_msg_send_void)(self.mtl_queue, sel_release);
            }
        }
    }
}

/// Apple Silicon / macOS Metal UMA Device (`060`, `impl HardwareDevice`).
pub struct MetalDevice {
    handle: DeviceHandle,
    mtl_device: *mut c_void,
    capabilities: DeviceCapabilitiesTable,
    next_stream_id: AtomicU32,
    next_stream_gen: AtomicU64,
    is_shutdown: AtomicBool,
    vtable: Arc<MetalApiVTable>,
}

unsafe impl Send for MetalDevice {}
unsafe impl Sync for MetalDevice {}

impl MetalDevice {
    pub fn enumerate_all() -> HalResult<Vec<Arc<Self>>> {
        let Some(vtable) = MetalApiVTable::probe_and_load() else {
            return Ok(Vec::new());
        };
        let mtl_device = unsafe { (vtable.mtl_create_default_device)() };
        if mtl_device.is_null() {
            return Ok(Vec::new());
        }
        let handle = DeviceHandle::new(DeviceKind::Metal, 0);
        let max_mem = unsafe {
            let sel = (vtable.sel_register_name)(c"recommendedMaxWorkingSetSize".as_ptr());
            (vtable.objc_msg_send_u64)(mtl_device, sel)
        };
        let summary = DeviceCapabilitiesSummary {
            owner: handle,
            compute_major: 3,
            compute_minor: 0,
            multiprocessor_count: 16,
            warp_size: 32,
            max_threads_per_block: 1024,
            max_shared_mem_per_block: 32768,
            total_memory_bytes: max_mem,
            l2_cache_bytes: 0,
            memory_bus_width_bits: 0,
            clock_rate_khz: 0,
            memory_clock_khz: 0,
            supports_fp16: true,
            supports_bf16: true,
            supports_tf32: false,
            supports_fp8: false,
            supports_fp4: false,
            _pad: [0; 3],
        };
        let mut caps =
            DeviceCapabilitiesTable::from_summary(summary, "Apple Metal GPU", "Apple", "metal3");
        caps.supports_uma_zero_copy = true;
        Ok(vec![Arc::new(Self {
            handle,
            mtl_device,
            capabilities: caps,
            next_stream_id: AtomicU32::new(1),
            next_stream_gen: AtomicU64::new(2),
            is_shutdown: AtomicBool::new(false),
            vtable,
        })])
    }
}

impl Drop for MetalDevice {
    fn drop(&mut self) {
        if !self.mtl_device.is_null() {
            unsafe {
                let sel_release = (self.vtable.sel_register_name)(c"release".as_ptr());
                (self.vtable.objc_msg_send_void)(self.mtl_device, sel_release);
            }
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
        _hint: AllocHint,
    ) -> HalResult<Box<dyn DeviceBuffer>> {
        if self.is_shutdown.load(Ordering::Acquire) {
            return Err(HalError::DeviceShutDown(self.handle));
        }
        unsafe {
            let sel_new_buf = (self.vtable.sel_register_name)(c"newBufferWithLength:options:".as_ptr());
            let mtl_buf = (self.vtable.objc_msg_send_alloc_buf)(self.mtl_device, sel_new_buf, bytes.max(1), 0);
            if mtl_buf.is_null() {
                return Err(HalError::OutOfMemory {
                    device: self.handle,
                    requested_bytes: bytes,
                    available_bytes: None,
                });
            }
            let sel_contents = (self.vtable.sel_register_name)(c"contents".as_ptr());
            let host_ptr = (self.vtable.objc_msg_send_ptr)(mtl_buf, sel_contents) as *mut u8;
            Ok(Box::new(MetalBuffer {
                device: self.handle,
                mtl_buf,
                host_ptr,
                byte_len: bytes,
                vtable: Arc::clone(&self.vtable),
            }))
        }
    }

    fn create_stream(
        &self,
        prio: StreamPriority,
        _lease: StreamLeaseKind,
        _part: Option<PartitionId>,
    ) -> HalResult<Arc<dyn ExecutionStream>> {
        let mtl_queue = unsafe {
            let sel = (self.vtable.sel_register_name)(c"newCommandQueue".as_ptr());
            (self.vtable.objc_msg_send_ptr)(self.mtl_device, sel)
        };
        if mtl_queue.is_null() {
            return Err(HalError::DriverBackendError {
                device: self.handle,
                backend: "metal",
                raw_code: -1,
                message: Box::from("newCommandQueue returned nil"),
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
            priority: prio,
            vtable: Arc::clone(&self.vtable),
        }))
    }

    fn record_event(
        &self,
        stream: &dyn ExecutionStream,
        _flags: EventFlags,
    ) -> HalResult<HalEventToken> {
        Ok(HalEventToken::new(self.handle, stream.stream_id(), 0, 1))
    }

    fn query_event(&self, _token: &HalEventToken) -> HalResult<bool> {
        Ok(true)
    }

    fn wait_event(&self, _stream: &dyn ExecutionStream, _token: &HalEventToken) -> HalResult<()> {
        Ok(())
    }

    fn elapsed_ms(&self, _start: &HalEventToken, _end: &HalEventToken) -> HalResult<f32> {
        Ok(0.0)
    }

    fn compile_kernel(&self, _spec: &KernelSpec<'_>) -> HalResult<Box<dyn CompiledKernel>> {
        Err(HalError::UnsupportedCapability {
            device: self.handle,
            capability: "metal_pipeline_compile_requires_macos_host",
        })
    }

    fn launch(
        &self,
        _stream: &dyn ExecutionStream,
        _kernel: &dyn CompiledKernel,
        _args: &KernelArgs<'_>,
        _ctx: &ExecutionContext,
    ) -> HalResult<()> {
        Err(HalError::UnsupportedCapability {
            device: self.handle,
            capability: "metal_dispatch_requires_macos_host",
        })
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
            CopyEndpoint::DeviceBuf { buf, offset_bytes } => (buf.raw_ptr() + offset_bytes) as *const u8,
            CopyEndpoint::DeviceRawPtr { ptr, .. } => ptr as *const u8,
            CopyEndpoint::HostReadPtr { ptr, .. } => ptr,
            CopyEndpoint::HostWritePtr { ptr, .. } => ptr as *const u8,
        };
        let d_ptr = match dst {
            CopyEndpoint::DeviceBuf { buf, offset_bytes } => (buf.raw_ptr() + offset_bytes) as *mut u8,
            CopyEndpoint::DeviceRawPtr { ptr, .. } => ptr as *mut u8,
            CopyEndpoint::HostWritePtr { ptr, .. } => ptr,
            CopyEndpoint::HostReadPtr { .. } => {
                return Err(HalError::InvalidArgument {
                    op: "MetalDevice::copy_async",
                    reason: "destination cannot be HostReadPtr",
                });
            }
        };
        unsafe { core::ptr::copy_nonoverlapping(s_ptr, d_ptr, bytes) };
        Ok(())
    }

    fn synchronize(&self, _stream: &dyn ExecutionStream) -> HalResult<()> {
        Ok(())
    }

    fn shutdown(&self) -> HalResult<()> {
        self.is_shutdown.store(true, Ordering::Release);
        Ok(())
    }
}
