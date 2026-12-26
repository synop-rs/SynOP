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
use crate::cpu::allocator::{NumaSlabAllocator, SlabAllocation};
use crate::cpu::jit::{CpuCompiledKernel, CpuJitEntryFn};
use crate::cpu::pool::CpuWorkStealingPool;
use crate::cpu::simd::{blis_gemm_f32, blis_gemm_f32_parallel, IsaCapabilityProbe, SimdKernelVTable};
use crate::pal::NumaNodeId;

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

/// Host CPU hardware device backed by runtime-dispatched [`SimdKernelVTable`] (`AVX2+FMA+F16C`),
/// persistent [`CpuWorkStealingPool`] (`044`), and [`NumaSlabAllocator`] (`047`).
pub struct CpuDevice {
    handle: DeviceHandle,
    isa_probe: IsaCapabilityProbe,
    vtable: &'static SimdKernelVTable,
    pool: Arc<CpuWorkStealingPool>,
    slab_allocator: Arc<NumaSlabAllocator>,
    capabilities: DeviceCapabilitiesTable,
    events: RwLock<Vec<Instant>>,
    next_stream_id: AtomicU32,
    next_stream_gen: AtomicU64,
    is_shutdown: AtomicBool,
}

/// Detects the number of physical CPU cores across OSes & architectures (x86_64/ARM64/RISC-V).
/// Respects `SYNOP_NUM_THREADS` env override when set to a positive integer.
fn detect_physical_cores() -> usize {
    if let Ok(raw) = std::env::var("SYNOP_NUM_THREADS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            let mut pairs = std::collections::HashSet::<(String, String)>::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if let Some(rest) = name_str.strip_prefix("cpu") {
                    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                        let topo = entry.path().join("topology");
                        if let (Ok(pkg), Ok(core)) = (
                            std::fs::read_to_string(topo.join("physical_package_id")),
                            std::fs::read_to_string(topo.join("core_id")),
                        ) {
                            pairs.insert((pkg.trim().to_string(), core.trim().to_string()));
                        }
                    }
                }
            }
            if !pairs.is_empty() {
                return pairs.len();
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

impl CpuDevice {
    /// Detects the number of physical CPU cores across OSes & architectures (x86_64/ARM64/RISC-V).
    /// Respects `SYNOP_NUM_THREADS` env override when set to a positive integer.
    pub fn detect_physical_cores() -> usize {
        detect_physical_cores()
    }

    pub fn new(ordinal: u32) -> Arc<Self> {
        // Use exact physical core count (avoiding SMT FMA contention while utilizing 100% of cores).
        let phys_cores = detect_physical_cores();
        Self::with_threads(ordinal, phys_cores)
    }

    pub fn with_threads(ordinal: u32, num_threads: usize) -> Arc<Self> {
        let handle = DeviceHandle::cpu(ordinal);
        let isa_probe = IsaCapabilityProbe::probe();
        let vtable = SimdKernelVTable::init_once(&isa_probe);
        let pool = CpuWorkStealingPool::new(num_threads);
        let slab_allocator = NumaSlabAllocator::new(NumaNodeId::UNSPECIFIED);
        let cores = pool.num_threads() as u32;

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
            pool,
            slab_allocator,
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

    pub fn pool(&self) -> &Arc<CpuWorkStealingPool> {
        &self.pool
    }

    pub fn slab_allocator(&self) -> &Arc<NumaSlabAllocator> {
        &self.slab_allocator
    }

    pub fn allocate_numa_slab(
        &self,
        bytes: usize,
        hint: AllocHint,
    ) -> HalResult<SlabAllocation> {
        let ft = if hint.has_flag(AllocHint::FIRST_TOUCH_PARALLEL) {
            Some(self.pool.as_ref())
        } else {
            None
        };
        self.slab_allocator
            .allocate(bytes, hint.huge_page, hint.has_flag(AllocHint::ZERO_INIT), ft)
            .ok_or(HalError::OutOfMemory {
                device: self.handle,
                requested_bytes: bytes,
                available_bytes: None,
            })
    }

    /// Single-threaded BLIS SIMD GEMM (dispatched via `SimdKernelVTable` for AVX2/NEON/Scalar).
    #[allow(clippy::too_many_arguments)]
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

    /// Single-threaded BLIS SIMD GEMM with explicit leading dimensions `(lda, ldb, ldc)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_strided(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        beta: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        blis_gemm_f32(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

    /// Numerically stable in-place row softmax dispatched via `SimdKernelVTable` (AVX2/NEON/Scalar).
    /// Returns `lse = max + ln(sum)`.
    #[inline]
    pub fn softmax_row_f32(&self, row: &mut [f32]) -> f32 {
        // SAFETY: `row` is a valid mutable slice of `row.len()` f32s matching the active ISA vtable.
        unsafe { (self.vtable.softmax_row_f32)(row.as_mut_ptr(), row.len()) }
    }

    /// Multi-core work-stealing shared-B-panel BLIS SIMD GEMM across `self.pool` (AVX2/NEON/Scalar).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_parallel(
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
        blis_gemm_f32_parallel(self.pool.as_ref(), m, n, k, alpha, a, k, b, n, beta, c, n);
    }

    /// Multi-core work-stealing AVX2+FMA fused GGUF Q4_0 GEMV (`y[m] = W_q4[m, k] * x[k]`).
    pub fn gemv_q4_0_f32_parallel(
        &self,
        m: usize,
        k: usize,
        w_q4: &[u8],
        x: &[f32],
        y: &mut [f32],
    ) {
        assert_eq!(k % 32, 0);
        let blocks_per_row = k / 32;
        let row_bytes = blocks_per_row * 18;
        assert_eq!(w_q4.len(), m * row_bytes);
        assert_eq!(x.len(), k);
        assert_eq!(y.len(), m);
        let vt = self.vtable;
        let y_base = y.as_mut_ptr() as usize;
        self.pool.parallel_for(m, 16, |r0, r1| {
            for r in r0..r1 {
                // SAFETY: disjoint output indices `r` and valid row slices.
                unsafe {
                    let row_ptr = w_q4.as_ptr().add(r * row_bytes);
                    let val = (vt.dot_q4_0_f32)(row_ptr, x.as_ptr(), blocks_per_row);
                    *(y_base as *mut f32).add(r) = val;
                }
            }
        });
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

    /// Finite-checked MXFP4 dot product: rejects E8M0 NaN scale sentinels (`0xFF`),
    /// non-finite `rhs` inputs, and non-finite outputs at the hardware kernel boundary.
    pub fn try_dot_mxfp4_f32(
        &self,
        q_data: &[u8],
        scales: &[u8],
        rhs: &[f32],
    ) -> Result<synop_dtype::FiniteF32, synop_dtype::NonFiniteError> {
        if scales.contains(&0xFF) {
            return Err(synop_dtype::NonFiniteError::Nan);
        }
        if let Err((_, err)) = synop_dtype::validate_slice_f32(rhs) {
            return Err(err);
        }
        synop_dtype::FiniteF32::try_new(self.dot_mxfp4_f32(q_data, scales, rhs))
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

    fn compile_kernel(&self, spec: &KernelSpec<'_>) -> HalResult<Box<dyn CompiledKernel>> {
        spec.validate()?;
        if spec.target_kind != crate::core::DeviceKind::CPU {
            return Err(HalError::InvalidArgument {
                op: "CpuDevice::compile_kernel",
                reason: "KernelSpec target_kind is not DeviceKind::CPU",
            });
        }
        match spec.format_tag {
            KernelSpec::FMT_CPU_JIT_WX => {
                let k = CpuCompiledKernel::from_wx_code(
                    self.handle,
                    spec.name,
                    spec.binary,
                    spec.max_args,
                    spec.compile_flags,
                )?;
                Ok(Box::new(k))
            }
            KernelSpec::FMT_CPU_STATIC_FN => {
                let ptr_sz = core::mem::size_of::<usize>();
                if spec.binary.len() != ptr_sz {
                    return Err(HalError::InvalidArgument {
                        op: "CpuDevice::compile_kernel",
                        reason: "FMT_CPU_STATIC_FN binary must contain a single native pointer",
                    });
                }
                let mut raw = [0u8; core::mem::size_of::<usize>()];
                raw.copy_from_slice(spec.binary);
                let addr = usize::from_ne_bytes(raw);
                if addr == 0 {
                    return Err(HalError::InvalidArgument {
                        op: "CpuDevice::compile_kernel",
                        reason: "FMT_CPU_STATIC_FN entry pointer is null",
                    });
                }
                // SAFETY: caller passed a valid `CpuJitEntryFn` function pointer encoded in `spec.binary`.
                let entry: CpuJitEntryFn = unsafe { core::mem::transmute(addr) };
                Ok(Box::new(CpuCompiledKernel::from_static_fn(
                    spec.name,
                    entry,
                    spec.max_args,
                    spec.compile_flags,
                )))
            }
            _ => Err(HalError::UnsupportedCapability {
                device: self.handle,
                capability: "cpu_jit_compile_format",
            }),
        }
    }

    fn launch(
        &self,
        stream: &dyn ExecutionStream,
        kernel: &dyn CompiledKernel,
        args: &KernelArgs<'_>,
        _ctx: &ExecutionContext,
    ) -> HalResult<()> {
        if stream.device() != self.handle {
            return Err(HalError::DeviceMismatch {
                expected: self.handle,
                actual: stream.device(),
            });
        }
        args.grid.validate()?;
        let cpu_kernel = kernel
            .downcast_ref::<CpuCompiledKernel>()
            .ok_or(HalError::InvalidArgument {
                op: "CpuDevice::launch",
                reason: "kernel is not a CpuCompiledKernel",
            })?;

        let total_work = if args.total_elems > 0 {
            args.total_elems
        } else {
            (args.grid.grid[0] as usize).saturating_mul(args.grid.block[0] as usize)
        };
        if total_work == 0 {
            return Ok(());
        }

        // Pack buffer raw pointers without heap allocation for <= 32 buffers.
        let mut stack_ptrs = [core::ptr::null_mut::<u8>(); 32];
        let mut heap_ptrs: Vec<*mut u8>;
        let ptrs_slice: &[*mut u8] = if args.buffers.len() <= stack_ptrs.len() {
            for (dst, buf) in stack_ptrs.iter_mut().zip(args.buffers.iter()) {
                if buf.device() != self.handle {
                    return Err(HalError::DeviceMismatch {
                        expected: self.handle,
                        actual: buf.device(),
                    });
                }
                *dst = buf.raw_ptr() as *mut u8;
            }
            &stack_ptrs[..args.buffers.len()]
        } else {
            heap_ptrs = Vec::with_capacity(args.buffers.len());
            for buf in args.buffers {
                if buf.device() != self.handle {
                    return Err(HalError::DeviceMismatch {
                        expected: self.handle,
                        actual: buf.device(),
                    });
                }
                heap_ptrs.push(buf.raw_ptr() as *mut u8);
            }
            &heap_ptrs
        };

        let grain = (args.grid.block[0] as usize).max(1);
        let entry = cpu_kernel.entry_fn();
        let bufs_addr = ptrs_slice.as_ptr() as usize;
        let scalars_addr = args.scalars_u64.as_ptr() as usize;

        if args.grid.grid[0] > 1 && total_work >= grain.saturating_mul(2) {
            self.pool.parallel_for(total_work, grain, |begin, end| {
                // SAFETY: `ptrs_slice` and `args.scalars_u64` outlive the scoped `parallel_for`,
                // and every worker operates on a disjoint `[begin, end)` work slice.
                unsafe {
                    entry(
                        bufs_addr as *const *mut u8,
                        scalars_addr as *const u64,
                        begin,
                        end,
                    );
                }
            });
        } else {
            // SAFETY: single-range synchronous invocation on validated buffers.
            unsafe {
                entry(ptrs_slice.as_ptr(), args.scalars_u64.as_ptr(), 0, total_work);
            }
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
