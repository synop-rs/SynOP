//! Module `043`/`046`: `CpuDevice` (`impl HardwareDevice`), 64B-aligned `CpuBuffer`, and `CpuStream`.

use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::alloc::{alloc, alloc_zeroed, dealloc, Layout};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use crate::core::{
    AllocHint, CompiledKernel, CopyEndpoint, DeviceBuffer, DeviceCapabilitiesSummary,
    DeviceCapabilitiesTable, DeviceHandle, EventFlags, ExecutionContext, ExecutionStream, HalError,
    HalEventToken, HalResult, HardwareDevice, KernelArgs, KernelSpec, MemoryCopyKind, PartitionId,
    StreamGenId, StreamId, StreamKey, StreamLeaseKind, StreamPriority,
};
use crate::cpu::simd::{blis_gemm_f32, IsaCapabilityProbe, SimdKernelVTable};

/// 64-byte cache-line aligned host buffer implementing [`DeviceBuffer`].
pub struct CpuBuffer {
    device: DeviceHandle,
    ptr: *mut u8,
    byte_len: usize,
    layout: Layout,
}

// SAFETY: `CpuBuffer` exclusively owns its heap allocation.
unsafe impl Send for CpuBuffer {}
unsafe impl Sync for CpuBuffer {}

impl CpuBuffer {
    pub fn allocate(
        device: DeviceHandle,
        bytes: usize,
        align: usize,
        zero_init: bool,
    ) -> HalResult<Self> {
        let eff_align = align.max(64).next_power_of_two();
        let eff_len = bytes.max(1);
        let layout = Layout::from_size_align(eff_len, eff_align).map_err(|_| {
            HalError::InvalidAlignment {
                requested: align,
                required_multiple: 64,
            }
        })?;
        // SAFETY: `eff_len >= 1` and `eff_align` is a valid power of two.
        let ptr = unsafe {
            if zero_init {
                alloc_zeroed(layout)
            } else {
                alloc(layout)
            }
        };
        if ptr.is_null() {
            return Err(HalError::OutOfMemory {
                device,
                requested_bytes: bytes,
                available_bytes: None,
            });
        }
        Ok(Self {
            device,
            ptr,
            byte_len: bytes,
            layout,
        })
    }
}

impl DeviceBuffer for CpuBuffer {
    fn device(&self) -> DeviceHandle {
        self.device
    }
    fn byte_len(&self) -> usize {
        self.byte_len
    }
    fn align(&self) -> usize {
        self.layout.align()
    }
    fn raw_ptr(&self) -> usize {
        self.ptr as usize
    }
    fn as_host_slice(&self) -> Option<&[u8]> {
        // SAFETY: `self.ptr` is valid for `self.byte_len` bytes for `&self`.
        Some(unsafe { core::slice::from_raw_parts(self.ptr, self.byte_len) })
    }
    fn as_host_slice_mut(&mut self) -> Option<&mut [u8]> {
        // SAFETY: `self.ptr` is uniquely owned for `&mut self`.
        Some(unsafe { core::slice::from_raw_parts_mut(self.ptr, self.byte_len) })
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for CpuBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated with the exact `self.layout`.
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }
}

/// CPU execution stream handle.
pub struct CpuStream {
    key: StreamKey,
    priority: StreamPriority,
    timeline: AtomicU64,
}

impl CpuStream {
    pub fn next_timeline(&self) -> u64 {
        self.timeline.fetch_add(1, Ordering::Relaxed) + 1
    }
}

impl ExecutionStream for CpuStream {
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

/// Host CPU hardware device backed by runtime-dispatched [`SimdKernelVTable`] (`AVX2+FMA+F16C`).
pub struct CpuDevice {
    handle: DeviceHandle,
    isa_probe: IsaCapabilityProbe,
    vtable: &'static SimdKernelVTable,
    capabilities: DeviceCapabilitiesTable,
    events: RwLock<Vec<Instant>>,
    next_stream_id: AtomicU32,
    next_stream_gen: AtomicU64,
    is_shutdown: AtomicBool,
}

impl CpuDevice {
    pub fn new(ordinal: u32) -> Arc<Self> {
        let handle = DeviceHandle::cpu(ordinal);
        let isa_probe = IsaCapabilityProbe::probe();
        let vtable = SimdKernelVTable::init_once(&isa_probe);
        let cores = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1);

        let summary = DeviceCapabilitiesSummary {
            owner: handle,
            compute_major: isa_probe.active_isa as u16,
            compute_minor: 0,
            multiprocessor_count: cores,
            warp_size: isa_probe.f32_lanes() as u32,
            max_threads_per_block: 1024,
            max_shared_mem_per_block: 32 * 1024,
            total_memory_bytes: 0,
            l2_cache_bytes: 512 * 1024,
            memory_bus_width_bits: 256,
            clock_rate_khz: 0,
            memory_clock_khz: 0,
            supports_fp16: isa_probe.has_f16c_or_fp16,
            supports_bf16: isa_probe.has_bf16_hw,
            supports_tf32: false,
            supports_fp8: false,
            supports_fp4: false,
            _pad: [0; 3],
        };
        let mut capabilities = DeviceCapabilitiesTable::from_summary(
            summary,
            format!("CPU ({}, {} threads)", isa_probe.active_isa.canonical_name(), cores),
            "Host",
            isa_probe.active_isa.canonical_name(),
        );
        capabilities.supports_uma_zero_copy = true;
        capabilities.supports_graph_capture = false;
        capabilities.supports_vmm_expandable = false;

        Arc::new(Self {
            handle,
            isa_probe,
            vtable,
            capabilities,
            events: RwLock::new(Vec::new()),
            next_stream_id: AtomicU32::new(1),
            next_stream_gen: AtomicU64::new(2),
            is_shutdown: AtomicBool::new(false),
        })
    }

    pub const fn isa_probe(&self) -> IsaCapabilityProbe {
        self.isa_probe
    }

    pub const fn vtable(&self) -> &'static SimdKernelVTable {
        self.vtable
    }

    pub fn gemm_f32(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
    ) {
        blis_gemm_f32(m, n, k, alpha, a, k, b, n, beta, c, n);
    }

    pub fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        // SAFETY: slices have equal length `a.len()`.
        unsafe { (self.vtable.dot_f32)(a.as_ptr(), b.as_ptr(), a.len()) }
    }

    pub fn dot_q4_0_f32(&self, blocks: &[u8], rhs: &[f32]) -> f32 {
        assert_eq!(rhs.len() % 32, 0);
        let n_blocks = rhs.len() / 32;
        assert_eq!(blocks.len(), n_blocks * 18);
        // SAFETY: exact block counts verified above.
        unsafe { (self.vtable.dot_q4_0_f32)(blocks.as_ptr(), rhs.as_ptr(), n_blocks) }
    }

    pub fn dot_mxfp4_f32(&self, q_data: &[u8], scales: &[u8], rhs: &[f32]) -> f32 {
        assert_eq!(rhs.len() % 32, 0);
        let n_blocks = rhs.len() / 32;
        assert_eq!(q_data.len(), n_blocks * 16);
        assert_eq!(scales.len(), n_blocks);
        // SAFETY: exact block counts verified above.
        unsafe {
            (self.vtable.dot_mxfp4_f32)(q_data.as_ptr(), scales.as_ptr(), rhs.as_ptr(), n_blocks)
        }
    }
}

impl HardwareDevice for CpuDevice {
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
        if self.is_shutdown.load(Ordering::Acquire) {
            return Err(HalError::DeviceShutDown(self.handle));
        }
        let buf = CpuBuffer::allocate(
            self.handle,
            bytes,
            align,
            hint.has_flag(AllocHint::ZERO_INIT),
        )?;
        Ok(Box::new(buf))
    }

    fn create_stream(
        &self,
        prio: StreamPriority,
        _lease: StreamLeaseKind,
        _part: Option<PartitionId>,
    ) -> HalResult<Arc<dyn ExecutionStream>> {
        let sid = StreamId::new(self.next_stream_id.fetch_add(1, Ordering::Relaxed));
        let sgen = StreamGenId::new(self.next_stream_gen.fetch_add(1, Ordering::Relaxed));
        Ok(Arc::new(CpuStream {
            key: StreamKey::new(self.handle, sid, sgen),
            priority: prio,
            timeline: AtomicU64::new(0),
        }))
    }

    fn record_event(
        &self,
        stream: &dyn ExecutionStream,
        _flags: EventFlags,
    ) -> HalResult<HalEventToken> {
        let cs = stream
            .downcast_ref::<CpuStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CpuDevice::record_event",
                reason: "stream is not a CpuStream",
            })?;
        let tl = cs.next_timeline();
        let mut g = self.events.write().expect("cpu events poisoned");
        let idx = g.len() as u16;
        g.push(Instant::now());
        Ok(HalEventToken::new(
            self.handle,
            cs.key.id,
            HalEventToken::pack_pool_slot(idx, 1),
            tl,
        ))
    }

    fn query_event(&self, token: &HalEventToken) -> HalResult<bool> {
        if !token.is_valid() || token.device != self.handle {
            return Err(HalError::InvalidEventToken(*token));
        }
        Ok(true)
    }

    fn wait_event(&self, _stream: &dyn ExecutionStream, token: &HalEventToken) -> HalResult<()> {
        if !token.is_valid() || token.device != self.handle {
            return Err(HalError::InvalidEventToken(*token));
        }
        Ok(())
    }

    fn elapsed_ms(&self, start: &HalEventToken, end: &HalEventToken) -> HalResult<f32> {
        let si = start
            .slot_index()
            .ok_or(HalError::InvalidEventToken(*start))? as usize;
        let ei = end.slot_index().ok_or(HalError::InvalidEventToken(*end))? as usize;
        let g = self.events.read().expect("cpu events poisoned");
        let t0 = *g.get(si).ok_or(HalError::InvalidEventToken(*start))?;
        let t1 = *g.get(ei).ok_or(HalError::InvalidEventToken(*end))?;
        Ok((t1.saturating_duration_since(t0).as_secs_f64() * 1000.0) as f32)
    }

    fn compile_kernel(&self, _spec: &KernelSpec<'_>) -> HalResult<Box<dyn CompiledKernel>> {
        Err(HalError::UnsupportedCapability {
            device: self.handle,
            capability: "cpu_jit_compile",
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
            capability: "cpu_kernel_launch",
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
        let kind = CopyEndpoint::classify_copy(&src, &dst);
        if matches!(kind, MemoryCopyKind::PeerToPeer) {
            return Err(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "p2p_copy",
            });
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
                    op: "CpuDevice::copy_async",
                    reason: "destination cannot be read-only HostReadPtr",
                });
            }
        };
        // SAFETY: bounds validated and both pointers are host-accessible memory.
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
