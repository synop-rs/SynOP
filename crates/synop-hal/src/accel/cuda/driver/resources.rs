//! CUDA primary context (1-cycle TLS cache) and RFC 1857 drop-safe resource wrappers
//! ([`CudaStream`], [`CudaBuffer`], [`CudaEventSlot`], [`CudaCompiledKernel`]).

use core::any::Any;
use core::cell::Cell;
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::ffi::CString;
use std::sync::Arc;

use crate::core::{
    CompiledKernel, DeviceBuffer, DeviceHandle, EventFlags, ExecutionStream, HalEventToken,
    StreamKey, StreamLeaseKind, StreamPriority,
};
use crate::pal::ForkEpochStamp;

use super::ffi_vtable::{
    CudaDriverApiVTable, CudaError, CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CU_EVENT_BLOCKING_SYNC,
    CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING, CU_STREAM_NON_BLOCKING,
};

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
    pub(super) device: DeviceHandle,
    pub(super) dev_ptr: u64,
    pub(super) byte_len: usize,
    pub(super) align: usize,
    pub(super) owns_memory: bool,
    pub(super) fork_epoch: ForkEpochStamp,
    pub(super) primary_ctx: Arc<CudaPrimaryContext>,
    pub(super) vtable: Arc<CudaDriverApiVTable>,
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
    pub(super) slot_gen: u16,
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
    pub(super) max_dynamic_smem: AtomicU32,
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
