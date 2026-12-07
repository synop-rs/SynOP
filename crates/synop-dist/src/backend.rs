//! Pluggable Multi-GPU / Multi-Device Collective Communication SPI (`CollectiveBackend`):
//! - [`NcclCollectiveBackend`]: Real NVIDIA NCCL 2.x multi-GPU collectives (`ncclAllReduce`,
//!   `ncclAllGather`, `ncclReduceScatter`, `ncclBroadcast`) executing directly on GPU VRAM & `CUstream`s
//!   inside `ncclGroupStart`/`ncclGroupEnd` (zero compile-time `-lnccl` linking).
//! - [`InProcessCollectiveBackend`]: Device-agnostic reference collective backend supporting CPU,
//!   single-GPU, and external OOT accelerators across all dense [`ScalarDType`]s.

use core::ffi::{c_int, c_void};
use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::{read_dense_elem_c128, write_dense_elem_c128, ScalarDType};
use synop_hal::{CopyEndpoint, CudaStream};

use crate::nccl_sys::{CudaStreamRaw, NcclApiVTable, NcclComm, NcclDataType, NcclRedOp};

/// Collective reduction operator across ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
            return Err(ComputeError::InvalidArgument("NCCL requires >= 1 CUDA context"));
        }
        let api = NcclApiVTable::probe_and_load()
            .map_err(|_| ComputeError::InvalidArgument("libnccl.so.2 unavailable on host"))?;
        let mut ordinals = Vec::with_capacity(ctxs.len());
        for c in ctxs {
            let cdev = c
                .cuda_device()
                .ok_or(ComputeError::InvalidArgument("NcclCollectiveBackend requires CUDA contexts"))?;
            ordinals.push(cdev.cu_device());
        }
        let mut comms: Vec<NcclComm> = vec![core::ptr::null_mut(); ordinals.len()];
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

    pub fn device_ordinals(&self) -> &[i32] {
        &self.ordinals
    }

    fn raw_cuda_stream(ctx: &ComputeContext) -> ComputeResult<CudaStreamRaw> {
        let cs = ctx
            .stream()
            .as_any()
            .downcast_ref::<CudaStream>()
            .ok_or(ComputeError::InvalidArgument("expected CudaStream for NCCL collective"))?;
        Ok(cs.raw_stream() as CudaStreamRaw)
    }

    fn sync_all(ctxs: &[Arc<ComputeContext>]) -> ComputeResult<()> {
        for c in ctxs {
            c.synchronize()?;
        }
        Ok(())
    }
}

impl Drop for NcclCollectiveBackend {
    fn drop(&mut self) {
        for &comm in &self.comms {
            if !comm.is_null() {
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
        let w = self.comms.len();
        if ctxs.len() != w || tensors.len() != w {
            return Err(ComputeError::InvalidArgument("all_reduce rank count mismatch"));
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
        // Ensure prior compute kernels on every GPU stream are visible before group launch.
        Self::sync_all(ctxs)?;
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for r in 0..w {
                ctxs[r].cuda_device().unwrap().bind_current_ctx()?;
                let ptr = tensors[r].buffer().raw_ptr() as *mut c_void;
                let stream = Self::raw_cuda_stream(&ctxs[r])?;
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
        Self::sync_all(ctxs)
    }

    fn all_gather(
        &self,
        ctxs: &[Arc<ComputeContext>],
        shards: &[DenseTensor],
        out_full: &mut [DenseTensor],
    ) -> ComputeResult<()> {
        let w = self.comms.len();
        if ctxs.len() != w || shards.len() != w || out_full.len() != w {
            return Err(ComputeError::InvalidArgument("all_gather rank count mismatch"));
        }
        let sendcount = shards[0].numel();
        let dt = shards[0].dtype();
        let nccl_dt = NcclDataType::from_scalar_dtype(dt)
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
        Self::sync_all(ctxs)?;
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for r in 0..w {
                ctxs[r].cuda_device().unwrap().bind_current_ctx()?;
                let sptr = shards[r].buffer().raw_ptr() as *const c_void;
                let rptr = out_full[r].buffer().raw_ptr() as *mut c_void;
                let stream = Self::raw_cuda_stream(&ctxs[r])?;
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
        Self::sync_all(ctxs)
    }

    fn reduce_scatter(
        &self,
        ctxs: &[Arc<ComputeContext>],
        full_inputs: &[DenseTensor],
        out_shards: &mut [DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<()> {
        let w = self.comms.len();
        if ctxs.len() != w || full_inputs.len() != w || out_shards.len() != w {
            return Err(ComputeError::InvalidArgument("reduce_scatter rank count mismatch"));
        }
        let recvcount = out_shards[0].numel();
        let dt = full_inputs[0].dtype();
        let nccl_dt = NcclDataType::from_scalar_dtype(dt)
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL reduce_scatter"))?;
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
        Self::sync_all(ctxs)?;
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for r in 0..w {
                ctxs[r].cuda_device().unwrap().bind_current_ctx()?;
                let sptr = full_inputs[r].buffer().raw_ptr() as *const c_void;
                let rptr = out_shards[r].buffer().raw_ptr() as *mut c_void;
                let stream = Self::raw_cuda_stream(&ctxs[r])?;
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
        Self::sync_all(ctxs)
    }

    fn broadcast(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tensors: &mut [DenseTensor],
        root: usize,
    ) -> ComputeResult<()> {
        let w = self.comms.len();
        if ctxs.len() != w || tensors.len() != w || root >= w {
            return Err(ComputeError::InvalidArgument("broadcast rank count or root invalid"));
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
        let nccl_dt = NcclDataType::from_scalar_dtype(dt)
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL broadcast"))?;
        Self::sync_all(ctxs)?;
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for r in 0..w {
                ctxs[r].cuda_device().unwrap().bind_current_ctx()?;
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

    fn upload_bytes(ctx: &ComputeContext, dst: &mut DenseTensor, bytes: &[u8]) -> ComputeResult<()> {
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
            Self::upload_bytes(&ctxs[r], &mut tensors[r], &out)?;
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
        let mut full_bytes = Vec::new();
        for r in 0..w {
            full_bytes.extend_from_slice(&shards[r].to_raw_bytes(&ctxs[r])?);
        }
        for r in 0..w {
            Self::upload_bytes(&ctxs[r], &mut out_full[r], &full_bytes)?;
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
            Self::upload_bytes(&ctxs[r], &mut out_shards[r], &shard_out)?;
        }
        Ok(())
    }

    fn broadcast(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tensors: &mut [DenseTensor],
        root: usize,
    ) -> ComputeResult<()> {
        let root_bytes = tensors[root].to_raw_bytes(&ctxs[root])?;
        for r in 0..self.world_size {
            if r != root {
                Self::upload_bytes(&ctxs[r], &mut tensors[r], &root_bytes)?;
            }
        }
        Ok(())
    }
}
