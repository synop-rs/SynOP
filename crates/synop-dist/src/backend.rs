//! Pluggable Multi-GPU / Multi-Device Collective Communication SPI (`CollectiveBackend`):
//! - [`NcclCollectiveBackend`]: Real NVIDIA NCCL 2.x multi-GPU collectives (`ncclAllReduce`,
//!   `ncclAllGather`, `ncclReduceScatter`, `ncclBroadcast`, `ncclCommSplit`, `ncclSend`/`ncclRecv`
//!   for `AllToAll` & `Ring` P2P) executing directly on GPU VRAM & dedicated `CUstream`s with
//!   `HalEventToken` compute↔comm stream handshakes (zero host stall on async overlap paths).
//! - [`InProcessCollectiveBackend`]: Device-agnostic reference collective backend supporting CPU,
//!   single-GPU, and external OOT accelerators across all dense [`ScalarDType`]s.
//! - [`CommStreamPool`] & [`CommWorkHandle`]: Dedicated high-priority `all_gather` / `reduce_scatter`
//!   communication streams and non-blocking event handles for FSDP2 forward prefetch and backward
//!   compute↔communication overlap.

use core::ffi::{c_int, c_void};
use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::{read_dense_elem_c128, write_dense_elem_c128, ScalarDType};
use synop_hal::{
    CopyEndpoint, CudaStream, EventFlags, ExecutionStream, HalEventToken, StreamLeaseKind,
    StreamPriority,
};

use crate::nccl_sys::{
    CudaStreamRaw, NcclApiVTable, NcclComm, NcclDataType, NcclRedOp, NCCL_SPLIT_NOCOLOR,
};

/// Collective reduction operator across ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Avg,
    Max,
    Min,
    Prod,
}

impl ReduceOp {
    pub fn to_nccl(self) -> NcclRedOp {
        match self {
            Self::Sum => NcclRedOp::Sum,
            Self::Avg => NcclRedOp::Avg,
            Self::Max => NcclRedOp::Max,
            Self::Min => NcclRedOp::Min,
            Self::Prod => NcclRedOp::Prod,
        }
    }
}

/// Non-blocking completion handle returned by async collective operations (`all_gather_async`,
/// `reduce_scatter_async`, `all_reduce_async`, `all_gather_coalesced`, `reduce_scatter_coalesced`).
///
/// Tracks per-rank [`HalEventToken`]s recorded on the communication stream so compute streams can
/// enqueue GPU-side `wait_event` dependencies without stalling the host CPU, and retains any
/// temporary coalesced staging buffers until this handle is dropped (zero use-after-free).
pub struct CommWorkHandle {
    events: Vec<HalEventToken>,
    comm_streams: Vec<Arc<dyn ExecutionStream>>,
    completed_inline: bool,
    _staging_keep_alive: Vec<DenseTensor>,
}

impl CommWorkHandle {
    /// Constructs a handle representing work already completed synchronously (e.g. `InProcess`).
    pub fn completed_inline(ctxs: &[Arc<ComputeContext>]) -> ComputeResult<Self> {
        let mut events = Vec::with_capacity(ctxs.len());
        let mut comm_streams = Vec::with_capacity(ctxs.len());
        for c in ctxs {
            let s = Arc::clone(c.stream());
            let ev = c.device().record_event(s.as_ref(), EventFlags::DEFAULT)?;
            events.push(ev);
            comm_streams.push(s);
        }
        Ok(Self {
            events,
            comm_streams,
            completed_inline: true,
            _staging_keep_alive: Vec::new(),
        })
    }

    /// Constructs a handle backed by real communication-stream `HalEventToken`s.
    pub fn from_stream_events(
        events: Vec<HalEventToken>,
        comm_streams: Vec<Arc<dyn ExecutionStream>>,
    ) -> Self {
        Self {
            events,
            comm_streams,
            completed_inline: false,
            _staging_keep_alive: Vec::new(),
        }
    }

    /// Attaches temporary device staging tensors so their allocations stay alive until the
    /// async communication stream finishes using them.
    pub fn with_staging_buffers(mut self, bufs: Vec<DenseTensor>) -> Self {
        self._staging_keep_alive.extend(bufs);
        self
    }

    /// Enqueues a non-blocking device-side stream dependency (`compute_stream.wait_event(comm_event)`)
    /// on every rank so subsequent compute kernels wait for the collective WITHOUT stalling the host.
    pub fn wait_on_compute_streams(&self, ctxs: &[Arc<ComputeContext>]) -> ComputeResult<()> {
        if ctxs.len() != self.events.len() {
            return Err(ComputeError::InvalidArgument(
                "CommWorkHandle::wait_on_compute_streams rank count mismatch",
            ));
        }
        for (c, ev) in ctxs.iter().zip(self.events.iter()) {
            c.device().wait_event(c.stream().as_ref(), ev)?;
        }
        Ok(())
    }

    /// Explicitly blocks the host thread until all communication streams in this handle finish.
    pub fn synchronize_host(&self, ctxs: &[Arc<ComputeContext>]) -> ComputeResult<()> {
        if ctxs.len() != self.comm_streams.len() {
            return Err(ComputeError::InvalidArgument(
                "CommWorkHandle::synchronize_host rank count mismatch",
            ));
        }
        for (c, s) in ctxs.iter().zip(self.comm_streams.iter()) {
            c.device().synchronize(s.as_ref())?;
        }
        Ok(())
    }

    /// Non-blocking poll checking whether all ranks' communication events have completed.
    pub fn is_complete(&self, ctxs: &[Arc<ComputeContext>]) -> ComputeResult<bool> {
        if self.completed_inline {
            return Ok(true);
        }
        if ctxs.len() != self.events.len() {
            return Err(ComputeError::InvalidArgument(
                "CommWorkHandle::is_complete rank count mismatch",
            ));
        }
        for (c, ev) in ctxs.iter().zip(self.events.iter()) {
            if !c.device().query_event(ev)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn num_ranks(&self) -> usize {
        self.events.len()
    }
}

/// Dedicated per-rank high-priority communication streams for FSDP2 compute↔communication overlap.
///
/// Separates `all_gather_streams` (forward/backward weight prefetch) from `reduce_scatter_streams`
/// (backward gradient scatter) so prefetch and gradient reduction never serialize behind each other
/// or behind the default compute stream.
pub struct CommStreamPool {
    all_gather_streams: Vec<Arc<dyn ExecutionStream>>,
    reduce_scatter_streams: Vec<Arc<dyn ExecutionStream>>,
}

impl CommStreamPool {
    pub fn new(ctxs: &[Arc<ComputeContext>]) -> ComputeResult<Self> {
        let mut all_gather_streams = Vec::with_capacity(ctxs.len());
        let mut reduce_scatter_streams = Vec::with_capacity(ctxs.len());
        for c in ctxs {
            let ag = c.device().create_stream(
                StreamPriority::High,
                StreamLeaseKind::Dedicated,
                None,
            )?;
            let rs = c.device().create_stream(
                StreamPriority::High,
                StreamLeaseKind::Dedicated,
                None,
            )?;
            all_gather_streams.push(ag);
            reduce_scatter_streams.push(rs);
        }
        Ok(Self {
            all_gather_streams,
            reduce_scatter_streams,
        })
    }

    pub fn all_gather_streams(&self) -> &[Arc<dyn ExecutionStream>] {
        &self.all_gather_streams
    }

    pub fn reduce_scatter_streams(&self) -> &[Arc<dyn ExecutionStream>] {
        &self.reduce_scatter_streams
    }

    /// Selects a subset of `all_gather` streams matching `subgroup_ranks`.
    pub fn select_all_gather(&self, subgroup_ranks: &[usize]) -> Vec<Arc<dyn ExecutionStream>> {
        subgroup_ranks
            .iter()
            .map(|&r| Arc::clone(&self.all_gather_streams[r]))
            .collect()
    }

    /// Selects a subset of `reduce_scatter` streams matching `subgroup_ranks`.
    pub fn select_reduce_scatter(&self, subgroup_ranks: &[usize]) -> Vec<Arc<dyn ExecutionStream>> {
        subgroup_ranks
            .iter()
            .map(|&r| Arc::clone(&self.reduce_scatter_streams[r]))
            .collect()
    }

    /// GPU-side event handshake ensuring each rank's `comm_stream` sees all prior writes on its
    /// `compute_stream` without blocking the host CPU.
    pub fn handshake_compute_to_comm(
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
    ) -> ComputeResult<()> {
        if ctxs.len() != comm_streams.len() {
            return Err(ComputeError::InvalidArgument(
                "handshake_compute_to_comm rank count mismatch",
            ));
        }
        for (c, cs) in ctxs.iter().zip(comm_streams.iter()) {
            let ev = c
                .device()
                .record_event(c.stream().as_ref(), EventFlags::DEFAULT)?;
            c.device().wait_event(cs.as_ref(), &ev)?;
        }
        Ok(())
    }
}

/// Pluggable multi-rank collective communication SPI (NCCL, RCCL, Gloo, PJRT-ICI, or custom OOT).
pub trait CollectiveBackend: Send + Sync + 'static {
    fn name(&self) -> &'static str;
    fn world_size(&self) -> usize;

    /// In-place `AllReduce(op)` across all `world_size` rank tensors (same shape & dtype).
    fn all_reduce(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tensors: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<()>;

    /// `AllGather`: gathers `shards[r]` (each of length `shard_numel`) into `out_full[r]`
    /// (each of length `world_size * shard_numel`) on every rank `r`.
    fn all_gather(
        &self,
        ctxs: &[Arc<ComputeContext>],
        shards: &[DenseTensor],
        out_full: &mut [DenseTensor],
    ) -> ComputeResult<()>;

    /// `ReduceScatter(op)`: reduces `full_inputs[r]` (each of length `world_size * shard_numel`)
    /// across ranks and scatters rank `r`'s slice into `out_shards[r]` (length `shard_numel`).
    fn reduce_scatter(
        &self,
        ctxs: &[Arc<ComputeContext>],
        full_inputs: &[DenseTensor],
        out_shards: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<()>;

    /// `Broadcast` from `root` rank into all other ranks' tensors in-place.
    fn broadcast(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tensors: &mut [DenseTensor],
        root: usize,
    ) -> ComputeResult<()>;

    /// Splits a sub-communicator covering `subgroup_ranks` (subset of `0..self.world_size()`)
    /// for N-D `DeviceMesh` axes (e.g., `replicate`, `shard`, `tp`, `cp`, `ep`, `pp`).
    fn split_group(
        &self,
        subgroup_ranks: &[usize],
        color: i32,
        key_offset: i32,
    ) -> ComputeResult<Arc<dyn CollectiveBackend>>;

    /// `AllToAll`: each rank `r` supplies `send_bufs[r]` of length `world_size * chunk_numel`,
    /// where chunk `j` is sent to rank `j` and received into `recv_bufs[j]` at slot `r`.
    /// Essential for Ulysses Context Parallelism, MoE Expert Parallelism, and `Shard(d1)->Shard(d2)`.
    fn all_to_all(
        &self,
        ctxs: &[Arc<ComputeContext>],
        send_bufs: &[DenseTensor],
        recv_bufs: &mut [DenseTensor],
    ) -> ComputeResult<()>;

    /// Point-to-point ring exchange: rank `r` sends `send_bufs[r]` to `(r + shift) % world_size`
    /// and receives from `(r + world_size - shift) % world_size` into `recv_bufs[r]`.
    /// Essential for Ring-Attention Context Parallelism and Pipeline Parallelism.
    fn send_recv_ring(
        &self,
        ctxs: &[Arc<ComputeContext>],
        send_bufs: &[DenseTensor],
        recv_bufs: &mut [DenseTensor],
        shift: usize,
    ) -> ComputeResult<()>;

    /// Non-blocking `AllGather` launched on dedicated `comm_streams` with compute→comm event handshake.
    fn all_gather_async(
        &self,
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
        shards: &[DenseTensor],
        out_full: &mut [DenseTensor],
    ) -> ComputeResult<CommWorkHandle> {
        let _ = comm_streams;
        self.all_gather(ctxs, shards, out_full)?;
        CommWorkHandle::completed_inline(ctxs)
    }

    /// Non-blocking `ReduceScatter` launched on dedicated `comm_streams` with compute→comm event handshake.
    fn reduce_scatter_async(
        &self,
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
        full_inputs: &[DenseTensor],
        out_shards: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<CommWorkHandle> {
        let _ = comm_streams;
        self.reduce_scatter(ctxs, full_inputs, out_shards, op)?;
        CommWorkHandle::completed_inline(ctxs)
    }

    /// Non-blocking `AllReduce` launched on dedicated `comm_streams` with compute→comm event handshake.
    fn all_reduce_async(
        &self,
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
        tensors: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<CommWorkHandle> {
        let _ = comm_streams;
        self.all_reduce(ctxs, tensors, op)?;
        CommWorkHandle::completed_inline(ctxs)
    }

    /// Coalesced `AllGather`: packs multiple per-parameter shards (same `dtype`) per rank into one
    /// contiguous bucket, performs a single `all_gather_async`, and unpacks per-parameter full tensors.
    fn all_gather_coalesced(
        &self,
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
        param_shards: &[&[DenseTensor]],
        out_param_fulls: &mut [Vec<DenseTensor>],
    ) -> ComputeResult<CommWorkHandle> {
        coalesced_all_gather_impl(self, ctxs, comm_streams, param_shards, out_param_fulls)
    }

    /// Coalesced `ReduceScatter`: packs multiple per-parameter full gradients (same `dtype`) per rank
    /// into one contiguous bucket, performs a single `reduce_scatter_async`, and unpacks per-parameter shards.
    fn reduce_scatter_coalesced(
        &self,
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
        param_full_grads: &[&[DenseTensor]],
        out_param_shards: &mut [Vec<DenseTensor>],
        op: ReduceOp,
    ) -> ComputeResult<CommWorkHandle> {
        coalesced_reduce_scatter_impl(self, ctxs, comm_streams, param_full_grads, out_param_shards, op)
    }
}

/// Device-to-device asynchronous copy directly on `stream` (zero host CPU roundtrip!).
pub(crate) fn copy_d2d_on_stream(
    ctx: &ComputeContext,
    stream: &dyn ExecutionStream,
    src: &DenseTensor,
    src_byte_offset: usize,
    dst: &DenseTensor,
    dst_byte_offset: usize,
    bytes: usize,
) -> ComputeResult<()> {
    if bytes == 0 {
        return Ok(());
    }
    ctx.device().copy_async(
        stream,
        CopyEndpoint::device_buf(src.buffer(), src_byte_offset),
        CopyEndpoint::device_buf(dst.buffer(), dst_byte_offset),
        bytes,
    )?;
    Ok(())
}

/// Device-to-device tensor clone on `ctx.stream()` (zero host CPU roundtrip!).
pub(crate) fn clone_device_tensor(
    ctx: &ComputeContext,
    src: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let shape: Vec<i64> = src.dims()[..src.rank()].iter().map(|&d| d as i64).collect();
    let dst = DenseTensor::allocate(ctx, &shape, src.dtype())?;
    copy_d2d_on_stream(ctx, ctx.stream().as_ref(), src, 0, &dst, 0, src.byte_len())?;
    Ok(dst)
}

fn coalesced_all_gather_impl<B: CollectiveBackend + ?Sized>(
    backend: &B,
    ctxs: &[Arc<ComputeContext>],
    comm_streams: &[Arc<dyn ExecutionStream>],
    param_shards: &[&[DenseTensor]],
    out_param_fulls: &mut [Vec<DenseTensor>],
) -> ComputeResult<CommWorkHandle> {
    if param_shards.is_empty() {
        return CommWorkHandle::completed_inline(ctxs);
    }
    if param_shards.len() != out_param_fulls.len() {
        return Err(ComputeError::InvalidArgument(
            "all_gather_coalesced param count mismatch",
        ));
    }
    let w = backend.world_size();
    let dt = param_shards[0][0].dtype();
    let bsz = dt.byte_size();
    let mut shard_numels = Vec::with_capacity(param_shards.len());
    let mut bucket_shard_numel = 0usize;
    for ps in param_shards {
        if ps.len() != w {
            return Err(ComputeError::InvalidArgument(
                "all_gather_coalesced rank count mismatch",
            ));
        }
        let n = ps[0].numel();
        for t in *ps {
            if t.dtype() != dt || t.numel() != n {
                return Err(ComputeError::InvalidArgument(
                    "all_gather_coalesced requires homogeneous dtype and equal shard numel across ranks",
                ));
            }
        }
        shard_numels.push(n);
        bucket_shard_numel += n;
    }

    // 1. Device-side event handshake so `comm_streams` see prior compute writes (zero host stall!).
    CommStreamPool::handshake_compute_to_comm(ctxs, comm_streams)?;

    // 2. Pack rank `r`'s parameter shards into one contiguous device bucket via async D2D copies!
    let mut packed_shards = Vec::with_capacity(w);
    let mut packed_fulls = Vec::with_capacity(w);
    for r in 0..w {
        let st = DenseTensor::allocate(&ctxs[r], &[bucket_shard_numel as i64], dt)?;
        let mut off_bytes = 0usize;
        for (p_idx, ps) in param_shards.iter().enumerate() {
            let chunk_bytes = shard_numels[p_idx] * bsz;
            copy_d2d_on_stream(
                &ctxs[r],
                comm_streams[r].as_ref(),
                &ps[r],
                0,
                &st,
                off_bytes,
                chunk_bytes,
            )?;
            off_bytes += chunk_bytes;
        }
        packed_shards.push(st);
        packed_fulls.push(DenseTensor::allocate(
            &ctxs[r],
            &[(bucket_shard_numel * w) as i64],
            dt,
        )?);
    }

    // 3. Launch single coalesced async `AllGather` on `comm_streams` (zero host stall!).
    let _inner_handle =
        backend.all_gather_async(ctxs, comm_streams, &packed_shards, &mut packed_fulls)?;

    // 4. Unpack from `packed_fulls[r]` into `out_param_fulls[p_idx][r]` directly on `comm_streams[r]` via D2D!
    for r in 0..w {
        let mut p_off = 0usize;
        for (p_idx, &sn) in shard_numels.iter().enumerate() {
            let chunk_bytes = sn * bsz;
            for src in 0..w {
                let src_off_bytes = (src * bucket_shard_numel + p_off) * bsz;
                let dst_off_bytes = src * chunk_bytes;
                copy_d2d_on_stream(
                    &ctxs[r],
                    comm_streams[r].as_ref(),
                    &packed_fulls[r],
                    src_off_bytes,
                    &out_param_fulls[p_idx][r],
                    dst_off_bytes,
                    chunk_bytes,
                )?;
            }
            p_off += sn;
        }
    }

    // 5. Record completion events on `comm_streams` and keep staging buffers alive until handle drops!
    let mut events = Vec::with_capacity(w);
    for r in 0..w {
        events.push(
            ctxs[r]
                .device()
                .record_event(comm_streams[r].as_ref(), EventFlags::DEFAULT)?,
        );
    }
    let mut keep_alive = packed_shards;
    keep_alive.extend(packed_fulls);
    Ok(CommWorkHandle::from_stream_events(events, comm_streams.to_vec())
        .with_staging_buffers(keep_alive))
}

fn coalesced_reduce_scatter_impl<B: CollectiveBackend + ?Sized>(
    backend: &B,
    ctxs: &[Arc<ComputeContext>],
    comm_streams: &[Arc<dyn ExecutionStream>],
    param_full_grads: &[&[DenseTensor]],
    out_param_shards: &mut [Vec<DenseTensor>],
    op: ReduceOp,
) -> ComputeResult<CommWorkHandle> {
    if param_full_grads.is_empty() {
        return CommWorkHandle::completed_inline(ctxs);
    }
    if param_full_grads.len() != out_param_shards.len() {
        return Err(ComputeError::InvalidArgument(
            "reduce_scatter_coalesced param count mismatch",
        ));
    }
    let w = backend.world_size();
    let dt = param_full_grads[0][0].dtype();
    let bsz = dt.byte_size();
    let mut shard_numels = Vec::with_capacity(param_full_grads.len());
    let mut bucket_shard_numel = 0usize;
    for (p_idx, pg) in param_full_grads.iter().enumerate() {
        if pg.len() != w || out_param_shards[p_idx].len() != w {
            return Err(ComputeError::InvalidArgument(
                "reduce_scatter_coalesced rank count mismatch",
            ));
        }
        let sn = out_param_shards[p_idx][0].numel();
        for r in 0..w {
            if pg[r].dtype() != dt
                || pg[r].numel() != sn * w
                || out_param_shards[p_idx][r].dtype() != dt
                || out_param_shards[p_idx][r].numel() != sn
            {
                return Err(ComputeError::InvalidArgument(
                    "reduce_scatter_coalesced shape/dtype mismatch",
                ));
            }
        }
        shard_numels.push(sn);
        bucket_shard_numel += sn;
    }

    // 1. Device-side event handshake so `comm_streams` see backward gradients without host stall!
    CommStreamPool::handshake_compute_to_comm(ctxs, comm_streams)?;

    // 2. Interleave by target rank `dst` directly on `comm_streams` via async D2D copies!
    let mut packed_fulls = Vec::with_capacity(w);
    let mut packed_shards = Vec::with_capacity(w);
    for r in 0..w {
        let ft = DenseTensor::allocate(&ctxs[r], &[(bucket_shard_numel * w) as i64], dt)?;
        let mut dst_off_bytes = 0usize;
        for dst in 0..w {
            for (p_idx, &sn) in shard_numels.iter().enumerate() {
                let chunk_bytes = sn * bsz;
                let src_off_bytes = dst * chunk_bytes;
                copy_d2d_on_stream(
                    &ctxs[r],
                    comm_streams[r].as_ref(),
                    &param_full_grads[p_idx][r],
                    src_off_bytes,
                    &ft,
                    dst_off_bytes,
                    chunk_bytes,
                )?;
                dst_off_bytes += chunk_bytes;
            }
        }
        packed_fulls.push(ft);
        packed_shards.push(DenseTensor::allocate(&ctxs[r], &[bucket_shard_numel as i64], dt)?);
    }

    // 3. Launch single coalesced async `ReduceScatter(op)` on `comm_streams`!
    let _inner_handle = backend.reduce_scatter_async(
        ctxs,
        comm_streams,
        &packed_fulls,
        &mut packed_shards,
        op,
    )?;

    // 4. Unpack rank `r`'s reduced shards into `out_param_shards[p_idx][r]` directly via async D2D!
    for r in 0..w {
        let mut off_bytes = 0usize;
        for (p_idx, &sn) in shard_numels.iter().enumerate() {
            let chunk_bytes = sn * bsz;
            copy_d2d_on_stream(
                &ctxs[r],
                comm_streams[r].as_ref(),
                &packed_shards[r],
                off_bytes,
                &out_param_shards[p_idx][r],
                0,
                chunk_bytes,
            )?;
            off_bytes += chunk_bytes;
        }
    }

    // 5. Record completion events on `comm_streams` and keep staging buffers alive!
    let mut events = Vec::with_capacity(w);
    for r in 0..w {
        events.push(
            ctxs[r]
                .device()
                .record_event(comm_streams[r].as_ref(), EventFlags::DEFAULT)?,
        );
    }
    let mut keep_alive = packed_fulls;
    keep_alive.extend(packed_shards);
    Ok(CommWorkHandle::from_stream_events(events, comm_streams.to_vec())
        .with_staging_buffers(keep_alive))
}

pub(crate) fn upload_raw_bytes(
    ctx: &ComputeContext,
    dst: &mut DenseTensor,
    bytes: &[u8],
) -> ComputeResult<()> {
    if !bytes.is_empty() {
        ctx.device().copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::host_slice(bytes, false),
            CopyEndpoint::device_buf(dst.buffer(), 0),
            bytes.len(),
        )?;
        ctx.synchronize()?;
    }
    Ok(())
}

// ============================================================================
// 1. Real NVIDIA NCCL 2.x Multi-GPU Backend (`NcclCollectiveBackend`)
// ============================================================================

/// Multi-GPU NVIDIA NCCL 2.x collective communicator group (`comms` destroyed strictly before `_api` drop).
pub struct NcclCollectiveBackend {
    comms: Vec<NcclComm>,
    ordinals: Vec<i32>,
    api: Arc<NcclApiVTable>,
}

// SAFETY: NCCL communicators are thread-safe when synchronized via `ncclGroupStart`/`ncclGroupEnd` & streams.
unsafe impl Send for NcclCollectiveBackend {}
unsafe impl Sync for NcclCollectiveBackend {}

impl NcclCollectiveBackend {
    /// Initializes a live multi-GPU NCCL communicator ring across all provided CUDA `ComputeContext`s
    /// via `ncclCommInitAll`.
    pub fn from_cuda_contexts(ctxs: &[Arc<ComputeContext>]) -> ComputeResult<Arc<Self>> {
        if ctxs.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "NCCL requires >= 1 CUDA context",
            ));
        }
        let api = NcclApiVTable::probe_and_load()
            .map_err(|_| ComputeError::InvalidArgument("libnccl.so.2 unavailable on host"))?;
        let mut ordinals = Vec::with_capacity(ctxs.len());
        for c in ctxs {
            let cdev = c.cuda_device().ok_or(ComputeError::InvalidArgument(
                "NcclCollectiveBackend requires CUDA contexts",
            ))?;
            ordinals.push(cdev.cu_device());
        }
        Self::init_all_from_ordinals(api, ordinals)
    }

    fn init_all_from_ordinals(api: Arc<NcclApiVTable>, ordinals: Vec<i32>) -> ComputeResult<Arc<Self>> {
        let mut comms: Vec<NcclComm> = vec![core::ptr::null_mut(); ordinals.len()];
        // SAFETY: `comms` and `ordinals` both have length `ordinals.len()`, and `api.nccl_comm_init_all`
        // is a valid NCCL symbol backed by `api._lib`.
        let rc = unsafe {
            (api.nccl_comm_init_all)(
                comms.as_mut_ptr(),
                ordinals.len() as c_int,
                ordinals.as_ptr(),
            )
        };
        api.check_rc(rc, "ncclCommInitAll")
            .map_err(|_| ComputeError::InvalidArgument("ncclCommInitAll failed"))?;
        Ok(Arc::new(Self {
            comms,
            ordinals,
            api,
        }))
    }

    pub fn nccl_version(&self) -> i32 {
        self.api.version
    }

    pub fn api(&self) -> &Arc<NcclApiVTable> {
        &self.api
    }

    pub fn device_ordinals(&self) -> &[i32] {
        &self.ordinals
    }

    fn raw_cuda_stream_from_exec(stream: &dyn ExecutionStream) -> ComputeResult<CudaStreamRaw> {
        let cs = stream
            .as_any()
            .downcast_ref::<CudaStream>()
            .ok_or(ComputeError::InvalidArgument(
                "expected CudaStream for NCCL collective",
            ))?;
        Ok(cs.raw_stream() as CudaStreamRaw)
    }

    fn raw_cuda_stream(ctx: &ComputeContext) -> ComputeResult<CudaStreamRaw> {
        Self::raw_cuda_stream_from_exec(ctx.stream().as_ref())
    }

    fn sync_all(ctxs: &[Arc<ComputeContext>]) -> ComputeResult<()> {
        for c in ctxs {
            c.synchronize()?;
        }
        Ok(())
    }

    fn record_comm_events(
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
    ) -> ComputeResult<CommWorkHandle> {
        let mut events = Vec::with_capacity(ctxs.len());
        for (c, cs) in ctxs.iter().zip(comm_streams.iter()) {
            let ev = c.device().record_event(cs.as_ref(), EventFlags::DEFAULT)?;
            events.push(ev);
        }
        Ok(CommWorkHandle::from_stream_events(
            events,
            comm_streams.to_vec(),
        ))
    }
}

impl Drop for NcclCollectiveBackend {
    fn drop(&mut self) {
        for &comm in &self.comms {
            if !comm.is_null() {
                // SAFETY: Each non-null `comm` was initialized by `ncclCommInitAll` or `ncclCommSplit`
                // and `self.api` keeps `libnccl.so.2` loaded until after `Drop`.
                unsafe {
                    let _ = (self.api.nccl_comm_destroy)(comm);
                }
            }
        }
    }
}

/// RAII guard guaranteeing `ncclGroupEnd()` is ALWAYS paired with `ncclGroupStart()`,
/// even if an intermediate rank returns an error before reaching the end of the loop.
struct NcclGroupGuard<'a> {
    api: &'a NcclApiVTable,
    active: bool,
}

impl<'a> NcclGroupGuard<'a> {
    unsafe fn start(api: &'a NcclApiVTable) -> ComputeResult<Self> {
        api.check_rc((api.nccl_group_start)(), "ncclGroupStart")
            .map_err(|_| ComputeError::InvalidArgument("ncclGroupStart failed"))?;
        Ok(Self { api, active: true })
    }

    unsafe fn finish(mut self) -> ComputeResult<()> {
        self.active = false;
        self.api
            .check_rc((self.api.nccl_group_end)(), "ncclGroupEnd")
            .map_err(|_| ComputeError::InvalidArgument("ncclGroupEnd failed"))
    }
}

impl Drop for NcclGroupGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            // SAFETY: `self.active == true` guarantees `ncclGroupStart` succeeded and has not yet been closed.
            unsafe {
                let _ = (self.api.nccl_group_end)();
            }
            self.active = false;
        }
    }
}

impl CollectiveBackend for NcclCollectiveBackend {
    fn name(&self) -> &'static str {
        "nccl-runtime-v2"
    }

    fn world_size(&self) -> usize {
        self.comms.len()
    }

    fn all_reduce(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tensors: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<()> {
        let streams: Vec<Arc<dyn ExecutionStream>> = ctxs.iter().map(|c| Arc::clone(c.stream())).collect();
        let h = self.all_reduce_async(ctxs, &streams, tensors, op)?;
        h.synchronize_host(ctxs)
    }

    fn all_gather(
        &self,
        ctxs: &[Arc<ComputeContext>],
        shards: &[DenseTensor],
        out_full: &mut [DenseTensor],
    ) -> ComputeResult<()> {
        let streams: Vec<Arc<dyn ExecutionStream>> = ctxs.iter().map(|c| Arc::clone(c.stream())).collect();
        let h = self.all_gather_async(ctxs, &streams, shards, out_full)?;
        h.synchronize_host(ctxs)
    }

    fn reduce_scatter(
        &self,
        ctxs: &[Arc<ComputeContext>],
        full_inputs: &[DenseTensor],
        out_shards: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<()> {
        let streams: Vec<Arc<dyn ExecutionStream>> = ctxs.iter().map(|c| Arc::clone(c.stream())).collect();
        let h = self.reduce_scatter_async(ctxs, &streams, full_inputs, out_shards, op)?;
        h.synchronize_host(ctxs)
    }

    fn broadcast(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tensors: &mut [DenseTensor],
        root: usize,
    ) -> ComputeResult<()> {
        let w = self.comms.len();
        if ctxs.len() != w || tensors.len() != w || root >= w {
            return Err(ComputeError::InvalidArgument(
                "broadcast rank count or root invalid",
            ));
        }
        let count = tensors[0].numel();
        let dt = tensors[0].dtype();
        for t in &tensors[1..] {
            if t.numel() != count || t.dtype() != dt {
                return Err(ComputeError::InvalidArgument(
                    "broadcast rank tensor numel or dtype mismatch",
                ));
            }
        }
        let nccl_dt = NcclDataType::for_raw_transfer(dt)
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL broadcast"))?;
        Self::sync_all(ctxs)?;
        // SAFETY: All `w` communicators, CUDA contexts, streams, and device pointers are validated
        // to match `count` and `nccl_dt`; `NcclGroupGuard` pairs `ncclGroupStart`/`ncclGroupEnd`.
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for r in 0..w {
                ctxs[r].require_cuda_device()?.bind_current_ctx()?;
                let ptr = tensors[r].buffer().raw_ptr() as *mut c_void;
                let stream = Self::raw_cuda_stream(&ctxs[r])?;
                let rc = (self.api.nccl_broadcast)(
                    ptr as *const c_void,
                    ptr,
                    count,
                    nccl_dt as c_int,
                    root as c_int,
                    self.comms[r],
                    stream,
                );
                self.api
                    .check_rc(rc, "ncclBroadcast")
                    .map_err(|_| ComputeError::InvalidArgument("ncclBroadcast failed"))?;
            }
            group.finish()?;
        }
        Self::sync_all(ctxs)
    }

    fn split_group(
        &self,
        subgroup_ranks: &[usize],
        color: i32,
        key_offset: i32,
    ) -> ComputeResult<Arc<dyn CollectiveBackend>> {
        if subgroup_ranks.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "split_group requires >= 1 rank",
            ));
        }
        let w = self.comms.len();
        for &r in subgroup_ranks {
            if r >= w {
                return Err(ComputeError::InvalidArgument(
                    "split_group rank index out of bounds",
                ));
            }
        }
        let sub_ordinals: Vec<i32> = subgroup_ranks.iter().map(|&r| self.ordinals[r]).collect();

        // Prefer zero-reinit `ncclCommSplit` (NCCL 2.18+) when available.
        if let Some(comm_split) = self.api.nccl_comm_split {
            let mut new_comms_all: Vec<NcclComm> = vec![core::ptr::null_mut(); w];
            let mut rank_pos = vec![None; w];
            for (pos, &r) in subgroup_ranks.iter().enumerate() {
                rank_pos[r] = Some(pos);
            }
            // SAFETY: All `w` communicators in `self.comms` are valid and `new_comms_all` has length `w`;
            // `NcclGroupGuard` ensures `ncclGroupEnd` runs even on early error.
            let split_res = unsafe {
                let group = NcclGroupGuard::start(&self.api)?;
                for r in 0..w {
                    let (c_val, k_val) = match rank_pos[r] {
                        Some(pos) => (color as c_int, key_offset + pos as c_int),
                        None => (NCCL_SPLIT_NOCOLOR, 0),
                    };
                    let rc = (comm_split)(
                        self.comms[r],
                        c_val,
                        k_val,
                        &mut new_comms_all[r],
                        core::ptr::null(),
                    );
                    self.api
                        .check_rc(rc, "ncclCommSplit")
                        .map_err(|_| ComputeError::InvalidArgument("ncclCommSplit failed"))?;
                }
                group.finish()
            };
            if split_res.is_ok() {
                let sub_comms: Vec<NcclComm> = subgroup_ranks
                    .iter()
                    .map(|&r| new_comms_all[r])
                    .collect();
                if sub_comms.iter().all(|c| !c.is_null()) {
                    return Ok(Arc::new(Self {
                        comms: sub_comms,
                        ordinals: sub_ordinals,
                        api: Arc::clone(&self.api),
                    }));
                }
            }
        }

        // Fallback for NCCL < 2.18: initialize subgroup communicator directly via `ncclCommInitAll`.
        let sub = Self::init_all_from_ordinals(Arc::clone(&self.api), sub_ordinals)?;
        Ok(sub)
    }

    fn all_to_all(
        &self,
        ctxs: &[Arc<ComputeContext>],
        send_bufs: &[DenseTensor],
        recv_bufs: &mut [DenseTensor],
    ) -> ComputeResult<()> {
        let w = self.comms.len();
        if ctxs.len() != w || send_bufs.len() != w || recv_bufs.len() != w {
            return Err(ComputeError::InvalidArgument("all_to_all rank count mismatch"));
        }
        let send_fn = self.api.nccl_send.ok_or(ComputeError::InvalidArgument(
            "ncclSend unavailable in loaded libnccl.so.2",
        ))?;
        let recv_fn = self.api.nccl_recv.ok_or(ComputeError::InvalidArgument(
            "ncclRecv unavailable in loaded libnccl.so.2",
        ))?;
        let total = send_bufs[0].numel();
        if total % w != 0 {
            return Err(ComputeError::InvalidArgument(
                "all_to_all numel must be divisible by world_size",
            ));
        }
        let chunk = total / w;
        let dt = send_bufs[0].dtype();
        let bsz = dt.byte_size();
        let nccl_dt = NcclDataType::for_raw_transfer(dt)
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL all_to_all"))?;
        Self::sync_all(ctxs)?;
        // SAFETY: `send_bufs[r]` and `recv_bufs[r]` each hold `chunk * w` elements of size `bsz`,
        // so `peer * chunk * bsz` stays strictly within allocation bounds for `peer in 0..w`.
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for r in 0..w {
                ctxs[r].require_cuda_device()?.bind_current_ctx()?;
                let stream = Self::raw_cuda_stream(&ctxs[r])?;
                let sbase = send_bufs[r].buffer().raw_ptr() as *const u8;
                let rbase = recv_bufs[r].buffer().raw_ptr() as *mut u8;
                for peer in 0..w {
                    let sptr = sbase.add(peer * chunk * bsz) as *const c_void;
                    let rptr = rbase.add(peer * chunk * bsz) as *mut c_void;
                    let rc1 = (send_fn)(sptr, chunk, nccl_dt as c_int, peer as c_int, self.comms[r], stream);
                    self.api
                        .check_rc(rc1, "ncclSend(all_to_all)")
                        .map_err(|_| ComputeError::InvalidArgument("ncclSend failed"))?;
                    let rc2 = (recv_fn)(rptr, chunk, nccl_dt as c_int, peer as c_int, self.comms[r], stream);
                    self.api
                        .check_rc(rc2, "ncclRecv(all_to_all)")
                        .map_err(|_| ComputeError::InvalidArgument("ncclRecv failed"))?;
                }
            }
            group.finish()?;
        }
        Self::sync_all(ctxs)
    }

    fn send_recv_ring(
        &self,
        ctxs: &[Arc<ComputeContext>],
        send_bufs: &[DenseTensor],
        recv_bufs: &mut [DenseTensor],
        shift: usize,
    ) -> ComputeResult<()> {
        let w = self.comms.len();
        if ctxs.len() != w || send_bufs.len() != w || recv_bufs.len() != w {
            return Err(ComputeError::InvalidArgument(
                "send_recv_ring rank count mismatch",
            ));
        }
        let send_fn = self.api.nccl_send.ok_or(ComputeError::InvalidArgument(
            "ncclSend unavailable in loaded libnccl.so.2",
        ))?;
        let recv_fn = self.api.nccl_recv.ok_or(ComputeError::InvalidArgument(
            "ncclRecv unavailable in loaded libnccl.so.2",
        ))?;
        let count = send_bufs[0].numel();
        let dt = send_bufs[0].dtype();
        let nccl_dt = NcclDataType::for_raw_transfer(dt)
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL ring P2P"))?;
        let step = shift % w;
        Self::sync_all(ctxs)?;
        // SAFETY: All `w` communicators, streams, and `count`-element device buffers are valid
        // and synchronized prior to launching grouped ring `ncclSend`/`ncclRecv`.
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for r in 0..w {
                ctxs[r].require_cuda_device()?.bind_current_ctx()?;
                let stream = Self::raw_cuda_stream(&ctxs[r])?;
                let dst_peer = (r + step) % w;
                let src_peer = (r + w - step) % w;
                let sptr = send_bufs[r].buffer().raw_ptr() as *const c_void;
                let rptr = recv_bufs[r].buffer().raw_ptr() as *mut c_void;
                let rc1 = (send_fn)(sptr, count, nccl_dt as c_int, dst_peer as c_int, self.comms[r], stream);
                self.api
                    .check_rc(rc1, "ncclSend(ring)")
                    .map_err(|_| ComputeError::InvalidArgument("ncclSend(ring) failed"))?;
                let rc2 = (recv_fn)(rptr, count, nccl_dt as c_int, src_peer as c_int, self.comms[r], stream);
                self.api
                    .check_rc(rc2, "ncclRecv(ring)")
                    .map_err(|_| ComputeError::InvalidArgument("ncclRecv(ring) failed"))?;
            }
            group.finish()?;
        }
        Self::sync_all(ctxs)
    }

    fn all_gather_async(
        &self,
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
        shards: &[DenseTensor],
        out_full: &mut [DenseTensor],
    ) -> ComputeResult<CommWorkHandle> {
        let w = self.comms.len();
        if ctxs.len() != w || comm_streams.len() != w || shards.len() != w || out_full.len() != w {
            return Err(ComputeError::InvalidArgument(
                "all_gather_async rank count mismatch",
            ));
        }
        let sendcount = shards[0].numel();
        let dt = shards[0].dtype();
        let nccl_dt = NcclDataType::for_raw_transfer(dt)
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL all_gather"))?;
        for r in 0..w {
            if shards[r].numel() != sendcount
                || shards[r].dtype() != dt
                || out_full[r].numel() != sendcount * w
                || out_full[r].dtype() != dt
            {
                return Err(ComputeError::InvalidArgument(
                    "all_gather shard/output numel or dtype mismatch",
                ));
            }
        }
        // Device-side stream handshake (zero host CPU stall!).
        CommStreamPool::handshake_compute_to_comm(ctxs, comm_streams)?;
        // SAFETY: `shards[r]` has `sendcount` elements and `out_full[r]` has `sendcount * w` elements
        // of matching `nccl_dt`; `comm_streams[r]` is synchronized with compute via event handshake.
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for r in 0..w {
                ctxs[r].require_cuda_device()?.bind_current_ctx()?;
                let sptr = shards[r].buffer().raw_ptr() as *const c_void;
                let rptr = out_full[r].buffer().raw_ptr() as *mut c_void;
                let stream = Self::raw_cuda_stream_from_exec(comm_streams[r].as_ref())?;
                let rc = (self.api.nccl_all_gather)(
                    sptr,
                    rptr,
                    sendcount,
                    nccl_dt as c_int,
                    self.comms[r],
                    stream,
                );
                self.api
                    .check_rc(rc, "ncclAllGather")
                    .map_err(|_| ComputeError::InvalidArgument("ncclAllGather failed"))?;
            }
            group.finish()?;
        }
        Self::record_comm_events(ctxs, comm_streams)
    }

    fn reduce_scatter_async(
        &self,
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
        full_inputs: &[DenseTensor],
        out_shards: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<CommWorkHandle> {
        let w = self.comms.len();
        if ctxs.len() != w
            || comm_streams.len() != w
            || full_inputs.len() != w
            || out_shards.len() != w
        {
            return Err(ComputeError::InvalidArgument(
                "reduce_scatter_async rank count mismatch",
            ));
        }
        let recvcount = out_shards[0].numel();
        let dt = full_inputs[0].dtype();
        let nccl_dt = NcclDataType::from_scalar_dtype(dt).ok_or(ComputeError::InvalidArgument(
            "unsupported DType for NCCL reduce_scatter",
        ))?;
        let nccl_op = op.to_nccl();
        for r in 0..w {
            if full_inputs[r].numel() != recvcount * w
                || full_inputs[r].dtype() != dt
                || out_shards[r].numel() != recvcount
                || out_shards[r].dtype() != dt
            {
                return Err(ComputeError::InvalidArgument(
                    "reduce_scatter input/output numel or dtype mismatch",
                ));
            }
        }
        CommStreamPool::handshake_compute_to_comm(ctxs, comm_streams)?;
        // SAFETY: `full_inputs[r]` has `recvcount * w` elements and `out_shards[r]` has `recvcount`
        // elements of matching `nccl_dt`; `comm_streams[r]` is ordered after compute via event handshake.
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for r in 0..w {
                ctxs[r].require_cuda_device()?.bind_current_ctx()?;
                let sptr = full_inputs[r].buffer().raw_ptr() as *const c_void;
                let rptr = out_shards[r].buffer().raw_ptr() as *mut c_void;
                let stream = Self::raw_cuda_stream_from_exec(comm_streams[r].as_ref())?;
                let rc = (self.api.nccl_reduce_scatter)(
                    sptr,
                    rptr,
                    recvcount,
                    nccl_dt as c_int,
                    nccl_op as c_int,
                    self.comms[r],
                    stream,
                );
                self.api
                    .check_rc(rc, "ncclReduceScatter")
                    .map_err(|_| ComputeError::InvalidArgument("ncclReduceScatter failed"))?;
            }
            group.finish()?;
        }
        Self::record_comm_events(ctxs, comm_streams)
    }

    fn all_reduce_async(
        &self,
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
        tensors: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<CommWorkHandle> {
        let w = self.comms.len();
        if ctxs.len() != w || comm_streams.len() != w || tensors.len() != w {
            return Err(ComputeError::InvalidArgument(
                "all_reduce_async rank count mismatch",
            ));
        }
        let count = tensors[0].numel();
        let dt = tensors[0].dtype();
        for t in &tensors[1..] {
            if t.numel() != count || t.dtype() != dt {
                return Err(ComputeError::InvalidArgument(
                    "all_reduce rank tensor numel or dtype mismatch",
                ));
            }
        }
        let nccl_dt = NcclDataType::from_scalar_dtype(dt)
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL"))?;
        let nccl_op = op.to_nccl();
        CommStreamPool::handshake_compute_to_comm(ctxs, comm_streams)?;
        // SAFETY: Each `tensors[r]` has `count` elements of `nccl_dt` on its bound CUDA device,
        // and `comm_streams[r]` is ordered after compute via device-side event handshake.
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for r in 0..w {
                ctxs[r].require_cuda_device()?.bind_current_ctx()?;
                let ptr = tensors[r].buffer().raw_ptr() as *mut c_void;
                let stream = Self::raw_cuda_stream_from_exec(comm_streams[r].as_ref())?;
                let rc = (self.api.nccl_all_reduce)(
                    ptr as *const c_void,
                    ptr,
                    count,
                    nccl_dt as c_int,
                    nccl_op as c_int,
                    self.comms[r],
                    stream,
                );
                self.api
                    .check_rc(rc, "ncclAllReduce")
                    .map_err(|_| ComputeError::InvalidArgument("ncclAllReduce failed"))?;
            }
            group.finish()?;
        }
        Self::record_comm_events(ctxs, comm_streams)
    }
}

// ============================================================================
// 2. Universal Device-Agnostic Fallback (`InProcessCollectiveBackend`)
//    Works on CPU, single-GPU, AND any external OOT custom device across ALL 33 ScalarDTypes!
// ============================================================================

pub struct InProcessCollectiveBackend {
    world_size: usize,
}

impl InProcessCollectiveBackend {
    pub fn new(world_size: usize) -> Arc<Self> {
        Arc::new(Self { world_size })
    }

    fn reduce_pair(acc: f64, val: f64, op: ReduceOp) -> f64 {
        match op {
            ReduceOp::Sum | ReduceOp::Avg => acc + val,
            ReduceOp::Max => acc.max(val),
            ReduceOp::Min => acc.min(val),
            ReduceOp::Prod => acc * val,
        }
    }
}

impl CollectiveBackend for InProcessCollectiveBackend {
    fn name(&self) -> &'static str {
        "in-process-universal-collective"
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tensors: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<()> {
        let w = self.world_size;
        if ctxs.len() != w || tensors.len() != w {
            return Err(ComputeError::InvalidArgument(
                "in-process all_reduce rank count mismatch",
            ));
        }
        let n = tensors[0].numel();
        let dt = tensors[0].dtype();
        let bsz = dt.byte_size();
        let mut raws = Vec::with_capacity(w);
        for r in 0..w {
            raws.push(tensors[r].to_raw_bytes(&ctxs[r])?);
        }
        let mut out = vec![0u8; n * bsz];
        for i in 0..n {
            let (mut re, mut im) = read_dense_elem_c128(&raws[0], dt, i);
            for raw in raws.iter().skip(1) {
                let (vr, vi) = read_dense_elem_c128(raw, dt, i);
                re = Self::reduce_pair(re, vr, op);
                im = Self::reduce_pair(im, vi, op);
            }
            if op == ReduceOp::Avg {
                re /= w as f64;
                im /= w as f64;
            }
            write_dense_elem_c128(&mut out, dt, i, re, im);
        }
        for r in 0..w {
            upload_raw_bytes(&ctxs[r], &mut tensors[r], &out)?;
        }
        Ok(())
    }

    fn all_gather(
        &self,
        ctxs: &[Arc<ComputeContext>],
        shards: &[DenseTensor],
        out_full: &mut [DenseTensor],
    ) -> ComputeResult<()> {
        let w = self.world_size;
        if ctxs.len() != w || shards.len() != w || out_full.len() != w {
            return Err(ComputeError::InvalidArgument(
                "in-process all_gather rank count mismatch",
            ));
        }
        let mut full_bytes = Vec::new();
        for r in 0..w {
            full_bytes.extend_from_slice(&shards[r].to_raw_bytes(&ctxs[r])?);
        }
        for r in 0..w {
            upload_raw_bytes(&ctxs[r], &mut out_full[r], &full_bytes)?;
        }
        Ok(())
    }

    fn reduce_scatter(
        &self,
        ctxs: &[Arc<ComputeContext>],
        full_inputs: &[DenseTensor],
        out_shards: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<()> {
        let w = self.world_size;
        if ctxs.len() != w || full_inputs.len() != w || out_shards.len() != w {
            return Err(ComputeError::InvalidArgument(
                "in-process reduce_scatter rank count mismatch",
            ));
        }
        let shard_n = out_shards[0].numel();
        let dt: ScalarDType = full_inputs[0].dtype();
        let bsz = dt.byte_size();
        let mut raws = Vec::with_capacity(w);
        for r in 0..w {
            raws.push(full_inputs[r].to_raw_bytes(&ctxs[r])?);
        }
        for r in 0..w {
            let mut shard_out = vec![0u8; shard_n * bsz];
            for i in 0..shard_n {
                let global_i = r * shard_n + i;
                let (mut re, mut im) = read_dense_elem_c128(&raws[0], dt, global_i);
                for raw in raws.iter().skip(1) {
                    let (vr, vi) = read_dense_elem_c128(raw, dt, global_i);
                    re = Self::reduce_pair(re, vr, op);
                    im = Self::reduce_pair(im, vi, op);
                }
                if op == ReduceOp::Avg {
                    re /= w as f64;
                    im /= w as f64;
                }
                write_dense_elem_c128(&mut shard_out, dt, i, re, im);
            }
            upload_raw_bytes(&ctxs[r], &mut out_shards[r], &shard_out)?;
        }
        Ok(())
    }

    fn broadcast(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tensors: &mut [DenseTensor],
        root: usize,
    ) -> ComputeResult<()> {
        if ctxs.len() != self.world_size || tensors.len() != self.world_size || root >= self.world_size {
            return Err(ComputeError::InvalidArgument(
                "in-process broadcast rank count or root invalid",
            ));
        }
        let root_bytes = tensors[root].to_raw_bytes(&ctxs[root])?;
        for r in 0..self.world_size {
            if r != root {
                upload_raw_bytes(&ctxs[r], &mut tensors[r], &root_bytes)?;
            }
        }
        Ok(())
    }

    fn split_group(
        &self,
        subgroup_ranks: &[usize],
        _color: i32,
        _key_offset: i32,
    ) -> ComputeResult<Arc<dyn CollectiveBackend>> {
        if subgroup_ranks.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "split_group requires >= 1 rank",
            ));
        }
        for &r in subgroup_ranks {
            if r >= self.world_size {
                return Err(ComputeError::InvalidArgument(
                    "split_group rank index out of bounds",
                ));
            }
        }
        Ok(Self::new(subgroup_ranks.len()))
    }

    fn all_to_all(
        &self,
        ctxs: &[Arc<ComputeContext>],
        send_bufs: &[DenseTensor],
        recv_bufs: &mut [DenseTensor],
    ) -> ComputeResult<()> {
        let w = self.world_size;
        if ctxs.len() != w || send_bufs.len() != w || recv_bufs.len() != w {
            return Err(ComputeError::InvalidArgument(
                "in-process all_to_all rank count mismatch",
            ));
        }
        let total = send_bufs[0].numel();
        if total % w != 0 {
            return Err(ComputeError::InvalidArgument(
                "all_to_all numel must be divisible by world_size",
            ));
        }
        let dt = send_bufs[0].dtype();
        let chunk_bytes = (total / w) * dt.byte_size();
        let mut send_raws = Vec::with_capacity(w);
        for r in 0..w {
            if send_bufs[r].numel() != total || recv_bufs[r].numel() != total {
                return Err(ComputeError::InvalidArgument(
                    "all_to_all tensor numel mismatch across ranks",
                ));
            }
            send_raws.push(send_bufs[r].to_raw_bytes(&ctxs[r])?);
        }
        for dst in 0..w {
            let mut out = Vec::with_capacity(total * dt.byte_size());
            for src in 0..w {
                let start = dst * chunk_bytes;
                out.extend_from_slice(&send_raws[src][start..start + chunk_bytes]);
            }
            upload_raw_bytes(&ctxs[dst], &mut recv_bufs[dst], &out)?;
        }
        Ok(())
    }

    fn send_recv_ring(
        &self,
        ctxs: &[Arc<ComputeContext>],
        send_bufs: &[DenseTensor],
        recv_bufs: &mut [DenseTensor],
        shift: usize,
    ) -> ComputeResult<()> {
        let w = self.world_size;
        if ctxs.len() != w || send_bufs.len() != w || recv_bufs.len() != w {
            return Err(ComputeError::InvalidArgument(
                "in-process send_recv_ring rank count mismatch",
            ));
        }
        let step = shift % w;
        let mut send_raws = Vec::with_capacity(w);
        for r in 0..w {
            send_raws.push(send_bufs[r].to_raw_bytes(&ctxs[r])?);
        }
        for r in 0..w {
            let src = (r + w - step) % w;
            upload_raw_bytes(&ctxs[r], &mut recv_bufs[r], &send_raws[src])?;
        }
        Ok(())
    }
}
