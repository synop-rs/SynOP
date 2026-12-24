//! Multi-Process / Multi-Node SPMD NVIDIA NCCL 2.x Communicator (`NcclSpmdCommunicator`).
//!
//! Binds one rank per process (`1 GPU = 1 process`, zero Python GIL contention) using
//! [`SpmdEnv`] + [`TcpStoreServer`]/[`TcpStoreClient`] + `ncclGetUniqueId` + `ncclCommInitRank`.
//! Compatible with `torchrun --nproc_per_node=N`, SLURM (`SLURM_PROCID`/`SLURM_NTASKS`), and
//! multi-node IB/RDMA/RoCE/TCP clusters.

use core::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_hal::{
    CudaStream, EventFlags, ExecutionStream, HalEventToken, StreamLeaseKind, StreamPriority,
};

use crate::nccl_sys::{
    CudaStreamRaw, NcclApiVTable, NcclComm, NcclDataType, NcclUniqueId, NCCL_SPLIT_NOCOLOR,
};
use crate::spmd::{SpmdEnv, TcpStoreClient, TcpStoreServer};

use super::ReduceOp;

/// Non-blocking completion handle for an async SPMD NCCL collective launched on `comm_stream`.
pub struct SpmdWorkHandle {
    event: HalEventToken,
    comm_stream: Arc<dyn ExecutionStream>,
}

impl SpmdWorkHandle {
    /// Device-side wait: makes `ctx.stream()` wait for `comm_stream`'s event (zero host stall).
    pub fn wait_on_compute_stream(&self, ctx: &ComputeContext) -> ComputeResult<()> {
        ctx.device().wait_event(ctx.stream().as_ref(), &self.event)?;
        Ok(())
    }

    /// Host-side wait: blocks until the collective completes on `comm_stream`.
    pub fn synchronize_host(&self, ctx: &ComputeContext) -> ComputeResult<()> {
        ctx.device().synchronize(self.comm_stream.as_ref())?;
        Ok(())
    }

    pub fn is_complete(&self, ctx: &ComputeContext) -> ComputeResult<bool> {
        let _ = &self.comm_stream;
        Ok(ctx.device().query_event(&self.event)?)
    }
}

/// Real multi-process / multi-node SPMD NCCL 2.x communicator for a single rank.
///
/// Field drop order: `comm` is destroyed in `Drop` strictly before `_api` (`libnccl.so.2`) and
/// `_store_server` are dropped.
pub struct NcclSpmdCommunicator {
    comm: NcclComm,
    rank: usize,
    local_rank: usize,
    world_size: usize,
    ctx: Arc<ComputeContext>,
    comm_stream: Arc<dyn ExecutionStream>,
    store: TcpStoreClient,
    barrier_seq: AtomicU64,
    _store_server: Option<TcpStoreServer>,
    api: Arc<NcclApiVTable>,
}

// SAFETY: NCCL communicators are thread-safe when synchronized via CUDA streams.
unsafe impl Send for NcclSpmdCommunicator {}
unsafe impl Sync for NcclSpmdCommunicator {}

impl NcclSpmdCommunicator {
    /// Bootstraps a multi-process / multi-node NCCL communicator from `torchrun` / SLURM env vars.
    pub fn init_from_env(
        ctx: Arc<ComputeContext>,
        group_name: &str,
        timeout: Duration,
    ) -> ComputeResult<Arc<Self>> {
        let env = SpmdEnv::from_env()?;
        Self::init(
            ctx,
            env.rank,
            env.world_size,
            env.local_rank,
            &env.master_addr,
            env.master_port,
            group_name,
            timeout,
        )
    }

    /// Bootstraps a multi-process / multi-node NCCL communicator with explicit rank & rendezvous.
    #[allow(clippy::too_many_arguments)]
    pub fn init(
        ctx: Arc<ComputeContext>,
        rank: usize,
        world_size: usize,
        local_rank: usize,
        master_addr: &str,
        master_port: u16,
        group_name: &str,
        timeout: Duration,
    ) -> ComputeResult<Arc<Self>> {
        if world_size == 0 || rank >= world_size {
            return Err(ComputeError::InvalidArgument(
                "NcclSpmdCommunicator requires 0 <= rank < world_size",
            ));
        }
        let cdev = ctx.require_cuda_device()?;
        cdev.bind_current_ctx()?;

        let api = NcclApiVTable::probe_and_load()
            .map_err(|_| ComputeError::InvalidArgument("libnccl.so.2 unavailable on host"))?;

        // Rank 0 hosts the TCP rendezvous store on `0.0.0.0:<master_port>` (falling back to
        // `<master_addr>:<master_port>` if needed) so both loopback and multi-node peers connect.
        let store_server = if rank == 0 {
            let bind_all = format!("0.0.0.0:{master_port}");
            let srv = TcpStoreServer::bind(&bind_all)
                .or_else(|_| TcpStoreServer::bind(&format!("{master_addr}:{master_port}")))
                .map_err(|_| ComputeError::InvalidArgument("TcpStoreServer bind failed"))?;
            Some(srv)
        } else {
            None
        };

        let store = TcpStoreClient::new(format!("{master_addr}:{master_port}"), timeout);

        let root_uid = if rank == 0 {
            let mut uid = NcclUniqueId::default();
            // SAFETY: `uid` is valid 128-byte `NcclUniqueId` and `api.nccl_get_unique_id` is live.
            let rc = unsafe { (api.nccl_get_unique_id)(&mut uid) };
            api.check_rc(rc, "ncclGetUniqueId")
                .map_err(|_| ComputeError::InvalidArgument("ncclGetUniqueId failed"))?;
            Some(uid)
        } else {
            None
        };

        let uid = store
            .exchange_nccl_unique_id(group_name, rank, root_uid)
            .map_err(|_| ComputeError::InvalidArgument("TcpStore NcclUniqueId exchange failed"))?;

        let mut comm: NcclComm = core::ptr::null_mut();
        // SAFETY: `cdev` is bound on the current thread, `uid` is the broadcasted 128-byte ID,
        // and `0 <= rank < world_size`.
        let rc = unsafe {
            (api.nccl_comm_init_rank)(&mut comm, world_size as c_int, uid, rank as c_int)
        };
        api.check_rc(rc, "ncclCommInitRank")
            .map_err(|_| ComputeError::InvalidArgument("ncclCommInitRank failed"))?;

        let comm_stream = ctx.device().create_stream(
            StreamPriority::High,
            StreamLeaseKind::Dedicated,
            None,
        )?;

        Ok(Arc::new(Self {
            comm,
            rank,
            local_rank,
            world_size,
            ctx,
            comm_stream,
            store,
            barrier_seq: AtomicU64::new(0),
            _store_server: store_server,
            api,
        }))
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn local_rank(&self) -> usize {
        self.local_rank
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub fn nccl_version(&self) -> i32 {
        self.api.version
    }

    pub fn context(&self) -> &Arc<ComputeContext> {
        &self.ctx
    }

    pub fn comm_stream(&self) -> &Arc<dyn ExecutionStream> {
        &self.comm_stream
    }

    fn raw_comm_stream(&self) -> ComputeResult<CudaStreamRaw> {
        let cs = self
            .comm_stream
            .as_any()
            .downcast_ref::<CudaStream>()
            .ok_or(ComputeError::InvalidArgument(
                "expected CudaStream for SPMD NCCL",
            ))?;
        Ok(cs.raw_stream() as CudaStreamRaw)
    }

    fn handshake_compute_to_comm(&self) -> ComputeResult<()> {
        let ev = self
            .ctx
            .device()
            .record_event(self.ctx.stream().as_ref(), EventFlags::DEFAULT)?;
        self.ctx
            .device()
            .wait_event(self.comm_stream.as_ref(), &ev)?;
        Ok(())
    }

    fn record_comm_done(&self) -> ComputeResult<SpmdWorkHandle> {
        let event = self
            .ctx
            .device()
            .record_event(self.comm_stream.as_ref(), EventFlags::DEFAULT)?;
        Ok(SpmdWorkHandle {
            event,
            comm_stream: Arc::clone(&self.comm_stream),
        })
    }

    /// Synchronizes both compute and communication streams on this rank's GPU.
    pub fn synchronize(&self) -> ComputeResult<()> {
        self.ctx.synchronize()?;
        self.ctx.device().synchronize(self.comm_stream.as_ref())?;
        Ok(())
    }

    /// Splits this SPMD communicator into disjoint subgroups for 2D/3D hybrid parallelism
    /// (`TP × DP × PP × CP × EP`) using zero-reinit `ncclCommSplit` (NCCL 2.18+), with automatic
    /// `TcpStore` + `ncclCommInitRank` fallback on older NCCL versions.
    ///
    /// Pass `color == NCCL_SPLIT_NOCOLOR (-1)` to exclude this rank from any new subgroup
    /// (returns `Ok(None)` while still participating in the collective split).
    pub fn split(
        &self,
        color: i32,
        key: i32,
        new_rank: usize,
        new_world_size: usize,
    ) -> ComputeResult<Option<Arc<Self>>> {
        if color != NCCL_SPLIT_NOCOLOR && (new_world_size == 0 || new_rank >= new_world_size) {
            return Err(ComputeError::InvalidArgument(
                "NcclSpmdCommunicator::split requires 0 <= new_rank < new_world_size",
            ));
        }
        self.ctx.require_cuda_device()?.bind_current_ctx()?;

        if let Some(comm_split) = self.api.nccl_comm_split {
            let mut new_comm: NcclComm = core::ptr::null_mut();
            // SAFETY: `self.comm` is a live NCCL communicator; `ncclCommSplit` is collective across
            // all ranks of `self.comm`.
            let rc = unsafe {
                (comm_split)(
                    self.comm,
                    color as c_int,
                    key as c_int,
                    &mut new_comm,
                    core::ptr::null(),
                )
            };
            self.api
                .check_rc(rc, "ncclCommSplit(spmd)")
                .map_err(|_| ComputeError::InvalidArgument("ncclCommSplit(spmd) failed"))?;
            if color == NCCL_SPLIT_NOCOLOR || new_comm.is_null() {
                return Ok(None);
            }
            let comm_stream = self.ctx.device().create_stream(
                StreamPriority::High,
                StreamLeaseKind::Dedicated,
                None,
            )?;
            return Ok(Some(Arc::new(Self {
                comm: new_comm,
                rank: new_rank,
                local_rank: self.local_rank,
                world_size: new_world_size,
                ctx: Arc::clone(&self.ctx),
                comm_stream,
                store: self.store.clone(),
                barrier_seq: AtomicU64::new(0),
                _store_server: None,
                api: Arc::clone(&self.api),
            })));
        }

        // Fallback for NCCL < 2.18: exchange subgroup NcclUniqueId via shared TcpStore
        if color == NCCL_SPLIT_NOCOLOR {
            return Ok(None);
        }
        let seq = self.barrier_seq.fetch_add(1, Ordering::Relaxed);
        let sub_name = format!("split_{seq}_c{color}");
        let root_uid = if new_rank == 0 {
            let mut uid = NcclUniqueId::default();
            let rc = unsafe { (self.api.nccl_get_unique_id)(&mut uid) };
            self.api
                .check_rc(rc, "ncclGetUniqueId(split)")
                .map_err(|_| ComputeError::InvalidArgument("ncclGetUniqueId(split) failed"))?;
            Some(uid)
        } else {
            None
        };
        let uid = self
            .store
            .exchange_nccl_unique_id(&sub_name, new_rank, root_uid)
            .map_err(|_| ComputeError::InvalidArgument("TcpStore split NcclUniqueId failed"))?;
        let mut new_comm: NcclComm = core::ptr::null_mut();
        let rc = unsafe {
            (self.api.nccl_comm_init_rank)(&mut new_comm, new_world_size as c_int, uid, new_rank as c_int)
        };
        self.api
            .check_rc(rc, "ncclCommInitRank(split)")
            .map_err(|_| ComputeError::InvalidArgument("ncclCommInitRank(split) failed"))?;
        let comm_stream = self.ctx.device().create_stream(
            StreamPriority::High,
            StreamLeaseKind::Dedicated,
            None,
        )?;
        Ok(Some(Arc::new(Self {
            comm: new_comm,
            rank: new_rank,
            local_rank: self.local_rank,
            world_size: new_world_size,
            ctx: Arc::clone(&self.ctx),
            comm_stream,
            store: self.store.clone(),
            barrier_seq: AtomicU64::new(0),
            _store_server: None,
            api: Arc::clone(&self.api),
        })))
    }

    /// Global barrier across all SPMD processes (flushes local streams + TCP rendezvous barrier).
    pub fn barrier(&self) -> ComputeResult<()> {
        self.synchronize()?;
        let seq = self.barrier_seq.fetch_add(1, Ordering::Relaxed);
        let tag = format!("spmd_b_{seq}");
        self.store
            .barrier(&tag, self.world_size)
            .map_err(|_| ComputeError::InvalidArgument("SPMD TCP barrier failed"))
    }

    /// Zero-copy in-place NCCL AllReduce on `comm_stream`.
    pub fn all_reduce_async(
        &self,
        tensor: &DenseTensor,
        op: ReduceOp,
    ) -> ComputeResult<SpmdWorkHandle> {
        let count = tensor.numel();
        if count == 0 {
            return self.record_comm_done();
        }
        let nccl_dt = NcclDataType::from_scalar_dtype(tensor.dtype())
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL all_reduce"))?;
        self.ctx.require_cuda_device()?.bind_current_ctx()?;
        self.handshake_compute_to_comm()?;
        let ptr = tensor.buffer().raw_ptr() as *mut c_void;
        let stream = self.raw_comm_stream()?;
        // SAFETY: Validated device pointer, count, dtype, communicator, and stream.
        let rc = unsafe {
            (self.api.nccl_all_reduce)(
                ptr as *const c_void,
                ptr,
                count,
                nccl_dt as c_int,
                op.to_nccl() as c_int,
                self.comm,
                stream,
            )
        };
        self.api
            .check_rc(rc, "ncclAllReduce(spmd)")
            .map_err(|_| ComputeError::InvalidArgument("ncclAllReduce(spmd) failed"))?;
        self.record_comm_done()
    }

    /// Coalesced multi-tensor in-place NCCL AllReduce inside a SINGLE `ncclGroupStart/End`.
    pub fn all_reduce_coalesced_async(
        &self,
        tensors: &[DenseTensor],
        op: ReduceOp,
    ) -> ComputeResult<SpmdWorkHandle> {
        if tensors.is_empty() {
            return self.record_comm_done();
        }
        let mut meta = Vec::with_capacity(tensors.len());
        for t in tensors {
            let nccl_dt = NcclDataType::from_scalar_dtype(t.dtype())
                .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL all_reduce"))?;
            meta.push((t.numel(), nccl_dt));
        }
        self.ctx.require_cuda_device()?.bind_current_ctx()?;
        self.handshake_compute_to_comm()?;
        let stream = self.raw_comm_stream()?;
        let nccl_op = op.to_nccl() as c_int;
        unsafe {
            let rc_s = (self.api.nccl_group_start)();
            self.api
                .check_rc(rc_s, "ncclGroupStart")
                .map_err(|_| ComputeError::InvalidArgument("ncclGroupStart failed"))?;
            for (t, &(count, nccl_dt)) in tensors.iter().zip(meta.iter()) {
                if count == 0 {
                    continue;
                }
                let ptr = t.buffer().raw_ptr() as *mut c_void;
                let rc = (self.api.nccl_all_reduce)(
                    ptr as *const c_void,
                    ptr,
                    count,
                    nccl_dt as c_int,
                    nccl_op,
                    self.comm,
                    stream,
                );
                if rc != 0 {
                    let _ = (self.api.nccl_group_end)();
                    return Err(ComputeError::InvalidArgument("ncclAllReduce(coalesced) failed"));
                }
            }
            let rc_e = (self.api.nccl_group_end)();
            self.api
                .check_rc(rc_e, "ncclGroupEnd")
                .map_err(|_| ComputeError::InvalidArgument("ncclGroupEnd failed"))?;
        }
        self.record_comm_done()
    }

    /// Zero-copy in-place NCCL Broadcast from `root` to all ranks.
    pub fn broadcast_async(
        &self,
        tensor: &DenseTensor,
        root: usize,
    ) -> ComputeResult<SpmdWorkHandle> {
        if root >= self.world_size {
            return Err(ComputeError::InvalidArgument("broadcast root out of range"));
        }
        let count = tensor.numel();
        if count == 0 {
            return self.record_comm_done();
        }
        let nccl_dt = NcclDataType::for_raw_transfer(tensor.dtype())
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL broadcast"))?;
        self.ctx.require_cuda_device()?.bind_current_ctx()?;
        self.handshake_compute_to_comm()?;
        let ptr = tensor.buffer().raw_ptr() as *mut c_void;
        let stream = self.raw_comm_stream()?;
        let rc = unsafe {
            (self.api.nccl_broadcast)(
                ptr as *const c_void,
                ptr,
                count,
                nccl_dt as c_int,
                root as c_int,
                self.comm,
                stream,
            )
        };
        self.api
            .check_rc(rc, "ncclBroadcast(spmd)")
            .map_err(|_| ComputeError::InvalidArgument("ncclBroadcast(spmd) failed"))?;
        self.record_comm_done()
    }

    /// Zero-copy NCCL AllGather (`send_shard` -> `recv_full` of size `send_shard.numel() * world_size`).
    pub fn all_gather_async(
        &self,
        send_shard: &DenseTensor,
        recv_full: &DenseTensor,
    ) -> ComputeResult<SpmdWorkHandle> {
        let sendcount = send_shard.numel();
        if recv_full.numel() != sendcount * self.world_size || recv_full.dtype() != send_shard.dtype() {
            return Err(ComputeError::InvalidArgument(
                "all_gather recv_full numel or dtype mismatch",
            ));
        }
        if sendcount == 0 {
            return self.record_comm_done();
        }
        let nccl_dt = NcclDataType::for_raw_transfer(send_shard.dtype())
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL all_gather"))?;
        self.ctx.require_cuda_device()?.bind_current_ctx()?;
        self.handshake_compute_to_comm()?;
        let stream = self.raw_comm_stream()?;
        let rc = unsafe {
            (self.api.nccl_all_gather)(
                send_shard.buffer().raw_ptr() as *const c_void,
                recv_full.buffer().raw_ptr() as *mut c_void,
                sendcount,
                nccl_dt as c_int,
                self.comm,
                stream,
            )
        };
        self.api
            .check_rc(rc, "ncclAllGather(spmd)")
            .map_err(|_| ComputeError::InvalidArgument("ncclAllGather(spmd) failed"))?;
        self.record_comm_done()
    }

    /// Zero-copy NCCL ReduceScatter (`send_full` -> `recv_shard` of size `send_full.numel() / world_size`).
    pub fn reduce_scatter_async(
        &self,
        send_full: &DenseTensor,
        recv_shard: &DenseTensor,
        op: ReduceOp,
    ) -> ComputeResult<SpmdWorkHandle> {
        let recvcount = recv_shard.numel();
        if send_full.numel() != recvcount * self.world_size || send_full.dtype() != recv_shard.dtype() {
            return Err(ComputeError::InvalidArgument(
                "reduce_scatter send_full numel or dtype mismatch",
            ));
        }
        if recvcount == 0 {
            return self.record_comm_done();
        }
        let nccl_dt = NcclDataType::from_scalar_dtype(send_full.dtype())
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL reduce_scatter"))?;
        self.ctx.require_cuda_device()?.bind_current_ctx()?;
        self.handshake_compute_to_comm()?;
        let stream = self.raw_comm_stream()?;
        let rc = unsafe {
            (self.api.nccl_reduce_scatter)(
                send_full.buffer().raw_ptr() as *const c_void,
                recv_shard.buffer().raw_ptr() as *mut c_void,
                recvcount,
                nccl_dt as c_int,
                op.to_nccl() as c_int,
                self.comm,
                stream,
            )
        };
        self.api
            .check_rc(rc, "ncclReduceScatter(spmd)")
            .map_err(|_| ComputeError::InvalidArgument("ncclReduceScatter(spmd) failed"))?;
        self.record_comm_done()
    }

    /// Uniform NCCL All-to-All (`send_buf` -> `recv_buf`, equal chunks per peer).
    pub fn all_to_all_async(
        &self,
        send_buf: &DenseTensor,
        recv_buf: &DenseTensor,
    ) -> ComputeResult<SpmdWorkHandle> {
        let total = send_buf.numel();
        if total % self.world_size != 0 || recv_buf.numel() != total {
            return Err(ComputeError::InvalidArgument(
                "all_to_all numel must match and be divisible by world_size",
            ));
        }
        let chunk = total / self.world_size;
        let splits = vec![chunk; self.world_size];
        self.all_to_all_v_async(send_buf, recv_buf, &splits, &splits)
    }

    /// Variable-length NCCL All-to-All (`all_to_all_v`) via grouped `ncclSend`/`ncclRecv`.
    ///
    /// Supports imbalanced MoE Expert Parallelism token routing where each peer receives
    /// `send_splits[peer]` elements and sends `recv_splits[peer]` elements.
    pub fn all_to_all_v_async(
        &self,
        send_buf: &DenseTensor,
        recv_buf: &DenseTensor,
        send_splits: &[usize],
        recv_splits: &[usize],
    ) -> ComputeResult<SpmdWorkHandle> {
        if send_splits.len() != self.world_size || recv_splits.len() != self.world_size {
            return Err(ComputeError::InvalidArgument(
                "all_to_all_v split lengths must equal world_size",
            ));
        }
        if send_buf.dtype() != recv_buf.dtype() {
            return Err(ComputeError::InvalidArgument(
                "all_to_all_v send/recv dtype mismatch",
            ));
        }
        let send_total: usize = send_splits.iter().sum();
        let recv_total: usize = recv_splits.iter().sum();
        if send_total > send_buf.numel() || recv_total > recv_buf.numel() {
            return Err(ComputeError::InvalidArgument(
                "all_to_all_v split sum exceeds tensor numel",
            ));
        }
        let send_fn = self.api.nccl_send.ok_or(ComputeError::InvalidArgument(
            "ncclSend unavailable in loaded libnccl.so.2",
        ))?;
        let recv_fn = self.api.nccl_recv.ok_or(ComputeError::InvalidArgument(
            "ncclRecv unavailable in loaded libnccl.so.2",
        ))?;
        let dt = send_buf.dtype();
        let bsz = dt.byte_size();
        let nccl_dt = NcclDataType::for_raw_transfer(dt)
            .ok_or(ComputeError::InvalidArgument("unsupported DType for NCCL all_to_all_v"))?;

        self.ctx.require_cuda_device()?.bind_current_ctx()?;
        self.handshake_compute_to_comm()?;
        let stream = self.raw_comm_stream()?;
        let sbase = send_buf.buffer().raw_ptr() as *const u8;
        let rbase = recv_buf.buffer().raw_ptr() as *mut u8;

        unsafe {
            let rc_s = (self.api.nccl_group_start)();
            self.api
                .check_rc(rc_s, "ncclGroupStart")
                .map_err(|_| ComputeError::InvalidArgument("ncclGroupStart failed"))?;
            let mut soff = 0usize;
            let mut roff = 0usize;
            for peer in 0..self.world_size {
                let sc = send_splits[peer];
                let rc_len = recv_splits[peer];
                if sc > 0 {
                    let sptr = sbase.add(soff * bsz) as *const c_void;
                    let rc1 = (send_fn)(sptr, sc, nccl_dt as c_int, peer as c_int, self.comm, stream);
                    if rc1 != 0 {
                        let _ = (self.api.nccl_group_end)();
                        return Err(ComputeError::InvalidArgument("ncclSend(all_to_all_v) failed"));
                    }
                    soff += sc;
                }
                if rc_len > 0 {
                    let rptr = rbase.add(roff * bsz) as *mut c_void;
                    let rc2 =
                        (recv_fn)(rptr, rc_len, nccl_dt as c_int, peer as c_int, self.comm, stream);
                    if rc2 != 0 {
                        let _ = (self.api.nccl_group_end)();
                        return Err(ComputeError::InvalidArgument("ncclRecv(all_to_all_v) failed"));
                    }
                    roff += rc_len;
                }
            }
            let rc_e = (self.api.nccl_group_end)();
            self.api
                .check_rc(rc_e, "ncclGroupEnd")
                .map_err(|_| ComputeError::InvalidArgument("ncclGroupEnd failed"))?;
        }
        self.record_comm_done()
    }

    /// Point-to-point grouped Send+Recv (for Pipeline Parallelism 1F1B & Ring Attention CP).
    pub fn send_recv_async(
        &self,
        send_tensor: Option<(&DenseTensor, usize)>,
        recv_tensor: Option<(&DenseTensor, usize)>,
    ) -> ComputeResult<SpmdWorkHandle> {
        let send_fn = self.api.nccl_send.ok_or(ComputeError::InvalidArgument(
            "ncclSend unavailable in loaded libnccl.so.2",
        ))?;
        let recv_fn = self.api.nccl_recv.ok_or(ComputeError::InvalidArgument(
            "ncclRecv unavailable in loaded libnccl.so.2",
        ))?;
        self.ctx.require_cuda_device()?.bind_current_ctx()?;
        self.handshake_compute_to_comm()?;
        let stream = self.raw_comm_stream()?;
        unsafe {
            let rc_s = (self.api.nccl_group_start)();
            self.api
                .check_rc(rc_s, "ncclGroupStart")
                .map_err(|_| ComputeError::InvalidArgument("ncclGroupStart failed"))?;
            if let Some((t, peer)) = send_tensor {
                if peer >= self.world_size {
                    let _ = (self.api.nccl_group_end)();
                    return Err(ComputeError::InvalidArgument("send peer out of range"));
                }
                let nccl_dt = NcclDataType::for_raw_transfer(t.dtype())
                    .ok_or(ComputeError::InvalidArgument("unsupported DType for ncclSend"))?;
                let rc = (send_fn)(
                    t.buffer().raw_ptr() as *const c_void,
                    t.numel(),
                    nccl_dt as c_int,
                    peer as c_int,
                    self.comm,
                    stream,
                );
                if rc != 0 {
                    let _ = (self.api.nccl_group_end)();
                    return Err(ComputeError::InvalidArgument("ncclSend failed"));
                }
            }
            if let Some((t, peer)) = recv_tensor {
                if peer >= self.world_size {
                    let _ = (self.api.nccl_group_end)();
                    return Err(ComputeError::InvalidArgument("recv peer out of range"));
                }
                let nccl_dt = NcclDataType::for_raw_transfer(t.dtype())
                    .ok_or(ComputeError::InvalidArgument("unsupported DType for ncclRecv"))?;
                let rc = (recv_fn)(
                    t.buffer().raw_ptr() as *mut c_void,
                    t.numel(),
                    nccl_dt as c_int,
                    peer as c_int,
                    self.comm,
                    stream,
                );
                if rc != 0 {
                    let _ = (self.api.nccl_group_end)();
                    return Err(ComputeError::InvalidArgument("ncclRecv failed"));
                }
            }
            let rc_e = (self.api.nccl_group_end)();
            self.api
                .check_rc(rc_e, "ncclGroupEnd")
                .map_err(|_| ComputeError::InvalidArgument("ncclGroupEnd failed"))?;
        }
        self.record_comm_done()
    }
}

impl Drop for NcclSpmdCommunicator {
    fn drop(&mut self) {
        if !self.comm.is_null() {
            // SAFETY: `self.comm` was created by `ncclCommInitRank`, and `self.api` outlives `Drop`.
            unsafe {
                let _ = (self.api.nccl_comm_destroy)(self.comm);
            }
            self.comm = core::ptr::null_mut();
        }
    }
}
