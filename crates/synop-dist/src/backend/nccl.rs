use core::ffi::{c_int, c_void};
use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_hal::{CudaStream, EventFlags, ExecutionStream};

use crate::nccl_sys::{
    CudaStreamRaw, NcclApiVTable, NcclComm, NcclDataType, NCCL_SPLIT_NOCOLOR,
};

use super::{CollectiveBackend, CommStreamPool, CommWorkHandle, ReduceOp};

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

    /// Coalesced multi-tensor NCCL AllReduce across all ranks in a SINGLE `ncclGroupStart/End`
    /// launch on dedicated `comm_streams`, eliminating per-parameter group launch overhead in DDP.
    ///
    /// `param_tensors`: slice of length `num_params`, where `param_tensors[p]` has length `world_size`
    /// holding each rank's GPU tensor for parameter `p`.
    pub fn all_reduce_coalesced_async(
        &self,
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
        param_tensors: &[Vec<DenseTensor>],
        op: ReduceOp,
    ) -> ComputeResult<CommWorkHandle> {
        let w = self.comms.len();
        if ctxs.len() != w || comm_streams.len() != w {
            return Err(ComputeError::InvalidArgument(
                "all_reduce_coalesced_async rank count mismatch",
            ));
        }
        if param_tensors.is_empty() {
            return Self::record_comm_events(ctxs, comm_streams);
        }
        let nccl_op = op.to_nccl();
        // Validate every parameter group before opening the NCCL group.
        let mut meta = Vec::with_capacity(param_tensors.len());
        for group in param_tensors {
            if group.len() != w {
                return Err(ComputeError::InvalidArgument(
                    "all_reduce_coalesced param rank count mismatch",
                ));
            }
            let count = group[0].numel();
            let dt = group[0].dtype();
            for t in &group[1..] {
                if t.numel() != count || t.dtype() != dt {
                    return Err(ComputeError::InvalidArgument(
                        "all_reduce_coalesced rank tensor numel or dtype mismatch",
                    ));
                }
            }
            let nccl_dt = NcclDataType::from_scalar_dtype(dt)
                .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL"))?;
            meta.push((count, nccl_dt));
        }

        CommStreamPool::handshake_compute_to_comm(ctxs, comm_streams)?;
        // SAFETY: All `w` communicators, streams, and device pointers in `param_tensors` have been
        // validated for matching `count` and `nccl_dt`; `NcclGroupGuard` guarantees `ncclGroupEnd`.
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for (tensors, &(count, nccl_dt)) in param_tensors.iter().zip(meta.iter()) {
                if count == 0 {
                    continue;
                }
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
                        .check_rc(rc, "ncclAllReduce(coalesced)")
                        .map_err(|_| ComputeError::InvalidArgument("ncclAllReduce(coalesced) failed"))?;
                }
            }
            group.finish()?;
        }
        Self::record_comm_events(ctxs, comm_streams)
    }

    /// Variable-length NCCL All-to-All (`all_to_all_v`) across all in-process GPUs via grouped
    /// `ncclSend`/`ncclRecv` for imbalanced MoE Expert Parallelism token routing.
    pub fn all_to_all_v_async(
        &self,
        ctxs: &[Arc<ComputeContext>],
        comm_streams: &[Arc<dyn ExecutionStream>],
        send_bufs: &[DenseTensor],
        recv_bufs: &mut [DenseTensor],
        send_splits: &[Vec<usize>],
        recv_splits: &[Vec<usize>],
    ) -> ComputeResult<CommWorkHandle> {
        let w = self.comms.len();
        if ctxs.len() != w
            || comm_streams.len() != w
            || send_bufs.len() != w
            || recv_bufs.len() != w
            || send_splits.len() != w
            || recv_splits.len() != w
        {
            return Err(ComputeError::InvalidArgument(
                "all_to_all_v rank count mismatch",
            ));
        }
        let send_fn = self.api.nccl_send.ok_or(ComputeError::InvalidArgument(
            "ncclSend unavailable in loaded libnccl.so.2",
        ))?;
        let recv_fn = self.api.nccl_recv.ok_or(ComputeError::InvalidArgument(
            "ncclRecv unavailable in loaded libnccl.so.2",
        ))?;
        let dt = send_bufs[0].dtype();
        let bsz = dt.byte_size();
        let nccl_dt = NcclDataType::for_raw_transfer(dt)
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL all_to_all_v"))?;
        for r in 0..w {
            if send_bufs[r].dtype() != dt || recv_bufs[r].dtype() != dt {
                return Err(ComputeError::InvalidArgument(
                    "all_to_all_v dtype mismatch across ranks",
                ));
            }
            if send_splits[r].len() != w || recv_splits[r].len() != w {
                return Err(ComputeError::InvalidArgument(
                    "all_to_all_v split length must equal world_size",
                ));
            }
            let stot: usize = send_splits[r].iter().sum();
            let rtot: usize = recv_splits[r].iter().sum();
            if stot > send_bufs[r].numel() || rtot > recv_bufs[r].numel() {
                return Err(ComputeError::InvalidArgument(
                    "all_to_all_v split sum exceeds tensor numel",
                ));
            }
        }
        CommStreamPool::handshake_compute_to_comm(ctxs, comm_streams)?;
        unsafe {
            let group = NcclGroupGuard::start(&self.api)?;
            for r in 0..w {
                ctxs[r].require_cuda_device()?.bind_current_ctx()?;
                let stream = Self::raw_cuda_stream_from_exec(comm_streams[r].as_ref())?;
                let sbase = send_bufs[r].buffer().raw_ptr() as *const u8;
                let rbase = recv_bufs[r].buffer().raw_ptr() as *mut u8;
                let mut soff = 0usize;
                let mut roff = 0usize;
                for peer in 0..w {
                    let sc = send_splits[r][peer];
                    let rc_len = recv_splits[r][peer];
                    if sc > 0 {
                        let sptr = sbase.add(soff * bsz) as *const c_void;
                        let rc1 = (send_fn)(
                            sptr,
                            sc,
                            nccl_dt as c_int,
                            peer as c_int,
                            self.comms[r],
                            stream,
                        );
                        self.api
                            .check_rc(rc1, "ncclSend(all_to_all_v)")
                            .map_err(|_| ComputeError::InvalidArgument("ncclSend failed"))?;
                        soff += sc;
                    }
                    if rc_len > 0 {
                        let rptr = rbase.add(roff * bsz) as *mut c_void;
                        let rc2 = (recv_fn)(
                            rptr,
                            rc_len,
                            nccl_dt as c_int,
                            peer as c_int,
                            self.comms[r],
                            stream,
                        );
                        self.api
                            .check_rc(rc2, "ncclRecv(all_to_all_v)")
                            .map_err(|_| ComputeError::InvalidArgument("ncclRecv failed"))?;
                        roff += rc_len;
                    }
                }
            }
            group.finish()?;
        }
        Self::record_comm_events(ctxs, comm_streams)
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
