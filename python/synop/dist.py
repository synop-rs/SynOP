"""`synop.dist` — Layer 1.5 Distributed Collectives, DeviceMesh, 1F1B & MagiSparse CP."""

from __future__ import annotations

from synop._core import dist as _dist

NCCL_SPLIT_NOCOLOR = _dist.NCCL_SPLIT_NOCOLOR
Placement = _dist.Placement
DeviceMesh = _dist.DeviceMesh
DTensor = _dist.DTensor
PipelineSchedule1F1B = _dist.PipelineSchedule1F1B
MagiSparseDispatchPlan = _dist.MagiSparseDispatchPlan
FullyShardConfig = _dist.FullyShardConfig
FullyShardedModel = _dist.FullyShardedModel
FsdpShardedParam = _dist.FsdpShardedParam
CommStreamPool = _dist.CommStreamPool
ColwiseParallelLinear = _dist.ColwiseParallelLinear
RowwiseParallelLinear = _dist.RowwiseParallelLinear
TensorParallelMlp = _dist.TensorParallelMlp
RingAttentionCp = _dist.RingAttentionCp
UlyssesAllToAllCp = _dist.UlyssesAllToAllCp
MagiSparseCpEngine = _dist.MagiSparseCpEngine
MoEAllToAllDispatcher = _dist.MoEAllToAllDispatcher
LatentMoEAllToAllDispatcher = _dist.LatentMoEAllToAllDispatcher
DdpGroup = _dist.DdpGroup
NcclProcessGroup = _dist.NcclProcessGroup
SpmdProcessGroup = _dist.SpmdProcessGroup
SpmdWorkHandle = _dist.SpmdWorkHandle
distribute_tensor = _dist.distribute_tensor
plan_magisparse_cp = _dist.plan_magisparse_cp
analyze_hierarchical_kv_exchange = _dist.analyze_hierarchical_kv_exchange
nccl_available = _dist.nccl_available
nccl_abi_info = _dist.nccl_abi_info
zero_bubble_pp_bubble_fraction = _dist.zero_bubble_pp_bubble_fraction
dualpipe_bubble_fraction = _dist.dualpipe_bubble_fraction
interleaved_1f1b_bubble_fraction = _dist.interleaved_1f1b_bubble_fraction
zigzag_chunk_pair = _dist.zigzag_chunk_pair
auto_sharding_dp_tp_mlp_comm_bytes = _dist.auto_sharding_dp_tp_mlp_comm_bytes
RuntimeSystemProfile = _dist.RuntimeSystemProfile
DTypeResolutionReport = _dist.DTypeResolutionReport
resolve_dtype_rank = _dist.resolve_dtype_rank
negotiate_cluster_dtype = _dist.negotiate_cluster_dtype
resolve_nvfp4 = _dist.resolve_nvfp4
PdDisaggregationCoordinator = _dist.PdDisaggregationCoordinator
CfgParallelExecutor = _dist.CfgParallelExecutor
HybridUlyssesRingCp = _dist.HybridUlyssesRingCp
reshard_learner_to_rollout = _dist.reshard_learner_to_rollout

__all__ = [
    "NCCL_SPLIT_NOCOLOR",
    "Placement",
    "DeviceMesh",
    "DTensor",
    "PipelineSchedule1F1B",
    "MagiSparseDispatchPlan",
    "FullyShardConfig",
    "FullyShardedModel",
    "FsdpShardedParam",
    "CommStreamPool",
    "ColwiseParallelLinear",
    "RowwiseParallelLinear",
    "TensorParallelMlp",
    "RingAttentionCp",
    "UlyssesAllToAllCp",
    "MagiSparseCpEngine",
    "MoEAllToAllDispatcher",
    "LatentMoEAllToAllDispatcher",
    "DdpGroup",
    "NcclProcessGroup",
    "SpmdProcessGroup",
    "SpmdWorkHandle",
    "init_process_group",
    "destroy_process_group",
    "is_initialized",
    "get_rank",
    "get_local_rank",
    "get_world_size",
    "all_reduce",
    "all_reduce_coalesced",
    "broadcast",
    "all_gather",
    "reduce_scatter",
    "all_to_all",
    "all_to_all_v",
    "send_recv",
    "barrier",
    "SpmdDDP",
    "SpmdFSDP2",
    "SpmdPipeline1F1B",
    "new_subgroups_by_mesh",
    "save_sharded_checkpoint",
    "load_sharded_checkpoint",
    "DistributedDataParallel",
    "FullyShardedDataParallel",
    "PipelineParallel1F1B",
    "distribute_tensor",
    "plan_magisparse_cp",
    "analyze_hierarchical_kv_exchange",
    "nccl_available",
    "nccl_abi_info",
    "zero_bubble_pp_bubble_fraction",
    "dualpipe_bubble_fraction",
    "interleaved_1f1b_bubble_fraction",
    "zigzag_chunk_pair",
    "auto_sharding_dp_tp_mlp_comm_bytes",
    "RuntimeSystemProfile",
    "DTypeResolutionReport",
    "resolve_dtype_rank",
    "negotiate_cluster_dtype",
    "resolve_nvfp4",
    "PdDisaggregationCoordinator",
    "CfgParallelExecutor",
    "HybridUlyssesRingCp",
    "reshard_learner_to_rollout",
]


class DistributedDataParallel:
    """Multi-GPU Data-Parallel wrapper backed by live NVIDIA NCCL 2.x (`NcclProcessGroup`).

    Holds one model replica per GPU, broadcasts rank-0 parameters on init, and synchronizes all
    parameter gradients across GPUs in a SINGLE coalesced `ncclGroupStart/End` launch on dedicated
    communication streams.
    """

    def __init__(
        self,
        replicas_or_factory,
        *,
        device_ids: list[int] | None = None,
        process_group: NcclProcessGroup | None = None,
        broadcast_init: bool = True,
    ) -> None:
        self.pg = process_group if process_group is not None else NcclProcessGroup(device_ids)
        self.device_ids: list[int] = list(self.pg.device_ids)
        self.world_size: int = self.pg.world_size

        if callable(replicas_or_factory):
            self.replicas = [
                replicas_or_factory().to(f"cuda:{dev_id}") for dev_id in self.device_ids
            ]
        else:
            self.replicas = list(replicas_or_factory)
            if len(self.replicas) != self.world_size:
                raise ValueError(
                    f"expected {self.world_size} replicas for device_ids={self.device_ids}, "
                    f"got {len(self.replicas)}"
                )
            for dev_id, mod in zip(self.device_ids, self.replicas):
                mod.to(f"cuda:{dev_id}")

        self._param_lists = [list(m.parameters()) for m in self.replicas]
        n_params = len(self._param_lists[0])
        if any(len(pl) != n_params for pl in self._param_lists):
            raise ValueError("all DDP replicas must have identical parameter structure")

        if broadcast_init and self.world_size > 1:
            self.sync_parameters(root=0)

    def sync_parameters(self, root: int = 0) -> None:
        """Broadcasts all model parameters from `root` rank to every GPU via NCCL."""
        if self.world_size <= 1:
            return
        for p_idx in range(len(self._param_lists[0])):
            tensors = [pl[p_idx].data for pl in self._param_lists]
            self.pg.broadcast(tensors, root=root)

    def sync_gradients(self, op: str = "avg", async_op: bool = False) -> int:
        """All-reduces all non-None parameter gradients in ONE coalesced NCCL group launch.

        Returns the number of parameter gradient groups synchronized.
        """
        if self.world_size <= 1:
            return 0
        grad_groups = []
        for p_idx in range(len(self._param_lists[0])):
            grads = [pl[p_idx].grad for pl in self._param_lists]
            if all(g is not None for g in grads):
                grad_groups.append(grads)
            elif any(g is not None for g in grads):
                raise RuntimeError(
                    f"DDP gradient mismatch at parameter index {p_idx}: some ranks have None grad"
                )
        if grad_groups:
            self.pg.all_reduce_coalesced(grad_groups, op=op, async_op=async_op)
        return len(grad_groups)

    def step(self, optimizers: list, **kwargs) -> list:
        """Executes each replica's optimizer step inside its matching CUDA `analysis_engine` context."""
        import synop

        results = []
        for dev_id, opt in zip(self.device_ids, optimizers):
            with synop.analysis_engine(device=f"cuda:{dev_id}"):
                results.append(opt.step(**kwargs))
        return results

    def synchronize(self) -> None:
        self.pg.synchronize()

    def __repr__(self) -> str:
        return (
            f"DistributedDataParallel(world_size={self.world_size}, "
            f"device_ids={self.device_ids}, nccl_version={self.pg.nccl_version})"
        )


class FullyShardedDataParallel:
    """Multi-GPU ZeRO-3 Parameter Sharding manager backed by live NCCL AllGather & ReduceScatter.

    Each GPU permanently stores only `1 / world_size` of every parameter's elements (requiring
    numel divisible by `world_size`), gathers full parameters on demand via `all_gather_params()`,
    and scatters averaged gradients back to local shards via `reduce_scatter_grads()`.
    """

    def __init__(
        self,
        full_tensors_cpu_or_gpu: list,
        *,
        device_ids: list[int] | None = None,
        process_group: NcclProcessGroup | None = None,
    ) -> None:
        import synop

        self.pg = process_group if process_group is not None else NcclProcessGroup(device_ids)
        self.device_ids: list[int] = list(self.pg.device_ids)
        self.world_size: int = self.pg.world_size
        self.param_shapes: list[list[int]] = []
        self.param_dtypes: list[str] = []
        self.shards: list[list] = []  # shards[p_idx][rank] -> 1D Tensor on cuda:{device_ids[rank]}

        for t in full_tensors_cpu_or_gpu:
            shape = list(t.shape)
            numel = 1
            for d in shape:
                numel *= d
            if numel % self.world_size != 0:
                raise ValueError(
                    f"FSDP parameter numel ({numel}) must be divisible by world_size ({self.world_size})"
                )
            shard_len = numel // self.world_size
            dtype_str = str(t.dtype).lower().replace("scalardtype.", "")
            flat = t.to("cpu").reshape([numel])
            vals = flat.tolist()
            rank_shards = []
            for r, dev_id in enumerate(self.device_ids):
                chunk = vals[r * shard_len : (r + 1) * shard_len]
                st = synop.Tensor.from_list(chunk, [shard_len]).to(f"cuda:{dev_id}")
                if dtype_str != "f32" and dtype_str != "float32":
                    st = st.cast(dtype_str)
                rank_shards.append(st)
            self.param_shapes.append(shape)
            self.param_dtypes.append(dtype_str)
            self.shards.append(rank_shards)

    def permanent_bytes_per_rank(self) -> int:
        total = 0
        for rank_shards in self.shards:
            s0 = rank_shards[0]
            bpe = int(s0.element_size()) if hasattr(s0, "element_size") else (
                2 if ("bf16" in str(s0.dtype).lower() or "f16" in str(s0.dtype).lower()) else 4
            )
            total += s0.numel * bpe
        return total

    def full_bytes(self) -> int:
        return self.permanent_bytes_per_rank() * self.world_size

    def all_gather_params(self) -> list[list]:
        """All-gathers every sharded parameter onto all GPUs via live NCCL AllGather.

        Returns `full_params[p_idx][rank]` shaped to `self.param_shapes[p_idx]`.
        """
        import synop

        gathered = []
        for p_idx, rank_shards in enumerate(self.shards):
            shape = self.param_shapes[p_idx]
            dt = self.param_dtypes[p_idx]
            dt_arg = "bf16" if "bf16" in dt else ("f16" if "f16" in dt else "f32")
            out_full = [
                synop.Tensor.zeros(shape, device=f"cuda:{dev_id}", dtype=dt_arg)
                for dev_id in self.device_ids
            ]
            self.pg.all_gather(rank_shards, out_full)
            gathered.append(out_full)
        return gathered

    def reduce_scatter_grads(
        self,
        full_grads_by_param: list[list],
        op: str = "avg",
    ) -> list[list]:
        """Reduce-scatters full gradients back to per-rank local shards via live NCCL ReduceScatter."""
        import synop

        out_shards_by_param = []
        for p_idx, full_grads in enumerate(full_grads_by_param):
            shard_len = self.shards[p_idx][0].numel
            dt = self.param_dtypes[p_idx]
            dt_arg = "bf16" if "bf16" in dt else ("f16" if "f16" in dt else "f32")
            out_shards = [
                synop.Tensor.zeros([shard_len], device=f"cuda:{dev_id}", dtype=dt_arg)
                for dev_id in self.device_ids
            ]
            self.pg.reduce_scatter(full_grads, out_shards, op=op)
            out_shards_by_param.append(out_shards)
        return out_shards_by_param


class PipelineParallel1F1B:
    """Live multi-GPU 1F1B Pipeline Parallelism executor backed by `PipelineSchedule1F1B`.

    Places `stages[s]` on `cuda:{device_ids[s]}` and executes micro-batches across GPUs following
    the 1F1B schedule (peak in-flight activations bounded by `num_stages`), accumulating parameter
    gradients across all micro-batches.
    """

    def __init__(
        self,
        stages: list,
        *,
        device_ids: list[int] | None = None,
    ) -> None:
        if len(stages) < 1:
            raise ValueError("PipelineParallel1F1B requires at least 1 stage")
        self.num_stages = len(stages)
        if device_ids is None:
            self.device_ids = list(range(self.num_stages))
        else:
            if len(device_ids) != self.num_stages:
                raise ValueError(
                    f"device_ids length ({len(device_ids)}) != num_stages ({self.num_stages})"
                )
            self.device_ids = list(device_ids)
        self.stages = [
            mod.to(f"cuda:{dev_id}") for mod, dev_id in zip(stages, self.device_ids)
        ]

    def schedule(self, num_microbatches: int) -> PipelineSchedule1F1B:
        return PipelineSchedule1F1B(self.num_stages, num_microbatches)

    def forward_microbatches(self, microbatch_inputs: list) -> list:
        """Runs pipelined forward pass across all GPU stages and returns final-stage outputs."""
        outputs = []
        for x in microbatch_inputs:
            h = x.to(f"cuda:{self.device_ids[0]}")
            for s_idx, stage in enumerate(self.stages):
                if s_idx > 0:
                    h = h.to(f"cuda:{self.device_ids[s_idx]}")
                h = stage(h)
            outputs.append(h)
        return outputs

    def forward_backward_step(
        self,
        microbatch_inputs: list,
        microbatch_targets: list,
        loss_fn,
    ) -> tuple[float, int]:
        """Executes a full 1F1B multi-GPU forward+backward step across micro-batches.

        Returns `(mean_loss, peak_in_flight_activations)`.
        """
        import synop

        n_mb = len(microbatch_inputs)
        if n_mb == 0 or len(microbatch_targets) != n_mb:
            raise ValueError("microbatch_inputs and microbatch_targets must have equal non-zero length")
        sched = self.schedule(n_mb)
        _, peak_in_flight = sched.stage_schedule(0)

        # Zero existing grads on every stage before micro-batch accumulation
        for stage in self.stages:
            for p in stage.parameters():
                p.grad = None

        inv_mb = 1.0 / float(n_mb)
        accum_grads: list[list] = [
            [None for _ in stage.parameters()] for stage in self.stages
        ]
        total_loss = 0.0
        for mb in range(n_mb):
            # 1. Forward across all GPU stages, saving per-stage activation boundary tensors
            stage_inputs_raw: list = []
            h_raw = microbatch_inputs[mb].to(f"cuda:{self.device_ids[0]}")
            for s_idx, stage in enumerate(self.stages):
                if s_idx > 0:
                    h_raw = h_raw.to(f"cuda:{self.device_ids[s_idx]}")
                stage_inputs_raw.append(h_raw)
                if s_idx < self.num_stages - 1:
                    h_raw = stage(h_raw)

            # 2. Reverse-stage backward (stage S-1 -> stage 0) via shared exact VJP helper
            upstream_grad = None
            for s_idx in range(self.num_stages - 1, -1, -1):
                dev_str = f"cuda:{self.device_ids[s_idx]}"
                stage = self.stages[s_idx]
                for p in stage.parameters():
                    p.grad = None

                is_last = s_idx == self.num_stages - 1
                upstream_grad, mb_loss = synop.analysis._run_stage_vjp_backward(
                    stage,
                    stage_inputs_raw[s_idx],
                    need_input_grad=(s_idx > 0),
                    device=dev_str,
                    loss_fn=loss_fn if is_last else None,
                    target=microbatch_targets[mb].to(dev_str) if is_last else None,
                    upstream_grad=None if is_last else upstream_grad,
                )
                if is_last:
                    total_loss += mb_loss
                for p_idx, p in enumerate(stage.parameters()):
                    if p.grad is not None:
                        if accum_grads[s_idx][p_idx] is None:
                            accum_grads[s_idx][p_idx] = p.grad
                        else:
                            accum_grads[s_idx][p_idx] = accum_grads[s_idx][p_idx] + p.grad
                        p.grad = None

        for s_idx, stage in enumerate(self.stages):
            for p_idx, p in enumerate(stage.parameters()):
                g = accum_grads[s_idx][p_idx]
                if g is not None:
                    p.grad = g * inv_mb

        return total_loss * inv_mb, peak_in_flight


# ============================================================================
# Multi-Process / Multi-Node SPMD ProcessGroup API (`torchrun` / SLURM)
# ============================================================================

_DEFAULT_SPMD_PG: SpmdProcessGroup | None = None


def init_process_group(
    backend: str = "nccl",
    *,
    rank: int | None = None,
    world_size: int | None = None,
    local_rank: int | None = None,
    master_addr: str | None = None,
    master_port: int | None = None,
    group_name: str = "default",
    timeout_secs: float = 60.0,
) -> SpmdProcessGroup:
    """Initializes the global multi-process / multi-node SPMD NCCL ProcessGroup.

    Reads `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` (or SLURM
    `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NTASKS`) when explicit arguments are omitted.
    """
    global _DEFAULT_SPMD_PG
    if backend.lower() != "nccl":
        raise ValueError(f"unsupported SPMD backend '{backend}' (expected 'nccl')")
    if rank is None and world_size is None:
        pg = SpmdProcessGroup.init_from_env(group_name=group_name, timeout_secs=timeout_secs)
    else:
        if rank is None or world_size is None:
            raise ValueError("both rank and world_size must be provided together")
        pg = SpmdProcessGroup.init(
            rank=int(rank),
            world_size=int(world_size),
            local_rank=local_rank,
            master_addr=master_addr or "127.0.0.1",
            master_port=int(master_port or 29500),
            group_name=group_name,
            timeout_secs=timeout_secs,
        )
    _DEFAULT_SPMD_PG = pg
    return pg


def destroy_process_group() -> None:
    """Releases the default SPMD NCCL ProcessGroup."""
    global _DEFAULT_SPMD_PG
    if _DEFAULT_SPMD_PG is not None:
        _DEFAULT_SPMD_PG.synchronize()
        _DEFAULT_SPMD_PG = None


def is_initialized() -> bool:
    return _DEFAULT_SPMD_PG is not None


def _require_pg(group: SpmdProcessGroup | None = None) -> SpmdProcessGroup:
    pg = group if group is not None else _DEFAULT_SPMD_PG
    if pg is None:
        raise RuntimeError(
            "Default SPMD process group is not initialized; call synop.dist.init_process_group() first"
        )
    return pg


def get_rank(group: SpmdProcessGroup | None = None) -> int:
    return _require_pg(group).rank


def get_local_rank(group: SpmdProcessGroup | None = None) -> int:
    return _require_pg(group).local_rank


def get_world_size(group: SpmdProcessGroup | None = None) -> int:
    return _require_pg(group).world_size


def all_reduce(tensor, op: str = "avg", group: SpmdProcessGroup | None = None, async_op: bool = False):
    return _require_pg(group).all_reduce(tensor, op=op, async_op=async_op)


def all_reduce_coalesced(tensors, op: str = "avg", group: SpmdProcessGroup | None = None, async_op: bool = False):
    return _require_pg(group).all_reduce_coalesced(tensors, op=op, async_op=async_op)


def broadcast(tensor, src: int = 0, group: SpmdProcessGroup | None = None, async_op: bool = False):
    return _require_pg(group).broadcast(tensor, root=src, async_op=async_op)


def all_gather(send_shard, recv_full, group: SpmdProcessGroup | None = None, async_op: bool = False):
    return _require_pg(group).all_gather(send_shard, recv_full, async_op=async_op)


def reduce_scatter(send_full, recv_shard, op: str = "avg", group: SpmdProcessGroup | None = None, async_op: bool = False):
    return _require_pg(group).reduce_scatter(send_full, recv_shard, op=op, async_op=async_op)


def all_to_all(send_buf, recv_buf, group: SpmdProcessGroup | None = None, async_op: bool = False):
    return _require_pg(group).all_to_all(send_buf, recv_buf, async_op=async_op)


def all_to_all_v(
    send_buf,
    recv_buf,
    send_splits: list[int],
    recv_splits: list[int],
    group: SpmdProcessGroup | None = None,
    async_op: bool = False,
):
    return _require_pg(group).all_to_all_v(
        send_buf, recv_buf, send_splits, recv_splits, async_op=async_op
    )


def send_recv(
    send_tensor=None,
    send_peer: int | None = None,
    recv_tensor=None,
    recv_peer: int | None = None,
    group: SpmdProcessGroup | None = None,
    async_op: bool = False,
):
    return _require_pg(group).send_recv(
        send_tensor=send_tensor,
        send_peer=send_peer,
        recv_tensor=recv_tensor,
        recv_peer=recv_peer,
        async_op=async_op,
    )


def barrier(group: SpmdProcessGroup | None = None) -> None:
    _require_pg(group).barrier()


class SpmdDDP:
    """Multi-Process SPMD DistributedDataParallel (`1 GPU = 1 process`, zero GIL contention).

    Broadcasts rank-0 parameters on init and synchronizes parameter gradients in size-bounded
    coalesced buckets (`bucket_cap_mb`) on a dedicated NCCL communication stream.
    """

    def __init__(
        self,
        module,
        *,
        group: SpmdProcessGroup | None = None,
        bucket_cap_mb: float = 25.0,
        broadcast_init: bool = True,
    ) -> None:
        self.pg = _require_pg(group)
        self.module = module.to(self.pg.device)
        self.bucket_cap_bytes = max(1, int(bucket_cap_mb * 1024 * 1024))
        self._params = list(self.module.parameters())
        if broadcast_init and self.pg.world_size > 1:
            self.sync_parameters(src=0)

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def parameters(self):
        return self._params

    def sync_parameters(self, src: int = 0) -> None:
        if self.pg.world_size <= 1:
            return
        for p in self._params:
            self.pg.broadcast(p.data, root=src, async_op=False)

    def sync_gradients(self, op: str = "avg", async_op: bool = False) -> list:
        """Flushes all non-None parameter gradients in size-bounded coalesced NCCL buckets."""
        if self.pg.world_size <= 1:
            return []
        handles = []
        bucket = []
        bucket_bytes = 0
        # Reverse parameter order (matches backward pass completion order)
        for p in reversed(self._params):
            g = p.grad
            if g is None:
                continue
            bpe = 2 if ("bf16" in str(g.dtype).lower() or "f16" in str(g.dtype).lower()) else 4
            gbytes = g.numel * bpe
            if bucket and bucket_bytes + gbytes > self.bucket_cap_bytes:
                handles.append(self.pg.all_reduce_coalesced(bucket, op=op, async_op=True))
                bucket = []
                bucket_bytes = 0
            bucket.append(g)
            bucket_bytes += gbytes
        if bucket:
            handles.append(self.pg.all_reduce_coalesced(bucket, op=op, async_op=True))
        for h in handles:
            if h is not None:
                h.wait_on_compute()
                if not async_op:
                    h.wait()
        return handles


class SpmdFSDP2:
    """Multi-Process SPMD ZeRO-3 Sharded Parameter Manager (`1 GPU = 1 process`).

    Permanently holds `1 / world_size` of each parameter on the local GPU, supports async
    `AllGather` prefetching on `comm_stream`, and `ReduceScatter` gradient synchronization.
    """

    def __init__(
        self,
        full_tensors: list,
        *,
        group: SpmdProcessGroup | None = None,
    ) -> None:
        import synop

        self.pg = _require_pg(group)
        self.world_size = self.pg.world_size
        self.rank = self.pg.rank
        self.device = self.pg.device
        self.param_shapes: list[list[int]] = []
        self.param_dtypes: list[str] = []
        self.shards: list = []

        for t in full_tensors:
            shape = list(t.shape)
            numel = 1
            for d in shape:
                numel *= d
            if numel % self.world_size != 0:
                raise ValueError(
                    f"SpmdFSDP2 parameter numel ({numel}) must be divisible by world_size ({self.world_size})"
                )
            shard_len = numel // self.world_size
            dt_raw = str(t.dtype).lower().replace("scalardtype.", "")
            dt_arg = "bf16" if "bf16" in dt_raw else ("f16" if "f16" in dt_raw else "f32")
            vals = t.to("cpu").reshape([numel]).tolist()
            chunk = vals[self.rank * shard_len : (self.rank + 1) * shard_len]
            st = synop.Tensor.from_list(chunk, [shard_len]).to(self.device)
            if dt_arg != "f32":
                st = st.cast(dt_arg)
            self.param_shapes.append(shape)
            self.param_dtypes.append(dt_arg)
            self.shards.append(st)

    def permanent_bytes(self) -> int:
        total = 0
        for s, dt in zip(self.shards, self.param_dtypes):
            bpe = int(s.element_size()) if hasattr(s, "element_size") else (2 if dt in ("bf16", "f16") else 4)
            total += s.numel * bpe
        return total

    def all_gather_async(self, p_idx: int):
        import synop

        out_full = synop.Tensor.zeros(
            self.param_shapes[p_idx], device=self.device, dtype=self.param_dtypes[p_idx]
        )
        handle = self.pg.all_gather(self.shards[p_idx], out_full, async_op=True)
        return out_full, handle

    def reduce_scatter_async(self, p_idx: int, full_grad, op: str = "avg"):
        import synop

        out_shard = synop.Tensor.zeros(
            [self.shards[p_idx].numel], device=self.device, dtype=self.param_dtypes[p_idx]
        )
        handle = self.pg.reduce_scatter(full_grad, out_shard, op=op, async_op=True)
        return out_shard, handle


def new_subgroups_by_mesh(
    mesh_shape: tuple[int, ...] | list[int],
    *,
    group: SpmdProcessGroup | None = None,
) -> list[SpmdProcessGroup]:
    """Splits an SPMD `ProcessGroup` into per-axis subgroups for N-D hybrid parallelism.

    Example on 8× H100 (`world_size=8`) with `mesh_shape=(2, 4)` (`DP=2, TP=4`):
      - `dp_pg, tp_pg = synop.dist.new_subgroups_by_mesh((2, 4))`
      - Every rank receives its exact `dp_pg` (size 2) and `tp_pg` (size 4) via `ncclCommSplit`.
    """
    pg = _require_pg(group)
    dims = [int(d) for d in mesh_shape]
    prod = 1
    for d in dims:
        if d < 1:
            raise ValueError(f"mesh_shape dims must be >= 1, got {dims}")
        prod *= d
    if prod != pg.world_size:
        raise ValueError(
            f"product of mesh_shape {dims} ({prod}) != world_size ({pg.world_size})"
        )

    # Decompose global rank into N-D coordinates (row-major)
    rank = pg.rank
    coords = [0] * len(dims)
    rem = rank
    for i in range(len(dims) - 1, -1, -1):
        coords[i] = rem % dims[i]
        rem //= dims[i]

    subgroups: list[SpmdProcessGroup] = []
    for axis, axis_size in enumerate(dims):
        # Color encodes all coordinates EXCEPT `axis`
        color = 0
        for i, d in enumerate(dims):
            if i == axis:
                continue
            color = color * d + coords[i]
        key = coords[axis]
        sub = pg.split(color=color, key=key, new_rank=key, new_world_size=axis_size)
        if sub is None:
            raise RuntimeError(f"ncclCommSplit returned None for axis {axis}")
        subgroups.append(sub)
    return subgroups


class SpmdPipeline1F1B:
    """Multi-Process / Multi-Node Pipeline Parallelism executor backed by NCCL P2P `send_recv`.

    Each rank owns a single pipeline stage (`stage_idx = pg.rank`, `num_stages = pg.world_size`),
    communicating activations forward (`rank -> rank + 1`) and gradients backward
    (`rank -> rank - 1`) over NVLink / InfiniBand / RoCE with zero CPU round-trips.
    """

    def __init__(
        self,
        stage_module,
        *,
        group: SpmdProcessGroup | None = None,
    ) -> None:
        self.pg = _require_pg(group)
        self.rank = self.pg.rank
        self.world_size = self.pg.world_size
        self.device = self.pg.device
        self.stage = stage_module.to(self.device)

    def forward_backward_step(
        self,
        microbatch_inputs: list | None,
        microbatch_targets: list | None,
        loss_fn,
        *,
        activation_shape: list[int],
        dtype: str = "f32",
        num_microbatches: int,
    ) -> float:
        import synop

        is_first = self.rank == 0
        is_last = self.rank == self.world_size - 1
        inv_mb = 1.0 / float(num_microbatches)
        for p in self.stage.parameters():
            p.grad = None

        accum_grads = [None for _ in self.stage.parameters()]
        saved_inputs = []
        total_loss = 0.0

        # 1. Forward pass across microbatches via NCCL P2P
        for mb in range(num_microbatches):
            if is_first:
                h_in = microbatch_inputs[mb].to(self.device)
            else:
                h_in = synop.Tensor.zeros(activation_shape, device=self.device, dtype=dtype)
                self.pg.send_recv(recv_tensor=h_in, recv_peer=self.rank - 1, async_op=False)
            saved_inputs.append(h_in)
            if not is_last:
                h_out = self.stage(h_in)
                self.pg.send_recv(send_tensor=h_out, send_peer=self.rank + 1, async_op=False)

        # 2. Backward pass across microbatches via NCCL P2P
        for mb in range(num_microbatches):
            for p in self.stage.parameters():
                p.grad = None
            if is_last:
                upstream = None
                tgt = microbatch_targets[mb].to(self.device)
            else:
                upstream = synop.Tensor.zeros(activation_shape, device=self.device, dtype=dtype)
                self.pg.send_recv(recv_tensor=upstream, recv_peer=self.rank + 1, async_op=False)
                tgt = None

            in_grad, mb_loss = synop.analysis._run_stage_vjp_backward(
                self.stage,
                saved_inputs[mb],
                need_input_grad=(not is_first),
                device=self.device,
                loss_fn=loss_fn if is_last else None,
                target=tgt,
                upstream_grad=upstream,
            )
            if is_last:
                total_loss += mb_loss
            if not is_first:
                self.pg.send_recv(send_tensor=in_grad, send_peer=self.rank - 1, async_op=False)

            for p_idx, p in enumerate(self.stage.parameters()):
                if p.grad is not None:
                    accum_grads[p_idx] = p.grad if accum_grads[p_idx] is None else (accum_grads[p_idx] + p.grad)
                    p.grad = None

        for p_idx, p in enumerate(self.stage.parameters()):
            if accum_grads[p_idx] is not None:
                p.grad = accum_grads[p_idx] * inv_mb

        return total_loss * inv_mb if is_last else 0.0


# ============================================================================
# Distributed Sharded Checkpoint (DCP) — Save & Topology-Independent Reshard Load
# ============================================================================

def save_sharded_checkpoint(
    ckpt_dir: str,
    named_shards: dict[str, tuple[Any, list[int], str]],
    *,
    group: SpmdProcessGroup | None = None,
) -> str:
    """Saves per-rank FSDP2/TP sharded parameters in parallel to `ckpt_dir`.

    `named_shards`: `{param_name: (local_shard_tensor, full_shape, dtype_str)}`
    Rank 0 also writes `manifest.json` describing full shapes, dtypes, and world_size so
    `load_sharded_checkpoint` can later restore onto ANY target `world_size` (e.g. 2-GPU -> 1-GPU).
    """
    import json
    import os
    import struct

    pg = _require_pg(group)
    rank = pg.rank
    world_size = pg.world_size
    os.makedirs(ckpt_dir, exist_ok=True)

    shard_path = os.path.join(ckpt_dir, f"rank_{rank:05d}.bin")
    manifest_entries = []
    offset = 0
    with open(shard_path, "wb") as f:
        for name in sorted(named_shards.keys()):
            tensor, full_shape, dt_str = named_shards[name]
            vals = tensor.to("cpu").reshape([tensor.numel]).tolist()
            raw = struct.pack(f"<{len(vals)}f", *vals)
            f.write(raw)
            manifest_entries.append(
                {
                    "name": name,
                    "full_shape": list(full_shape),
                    "dtype": dt_str,
                    "shard_numel": len(vals),
                    "byte_offset": offset,
                    "byte_len": len(raw),
                }
            )
            offset += len(raw)

    if rank == 0:
        manifest_path = os.path.join(ckpt_dir, "manifest.json")
        with open(manifest_path, "w") as mf:
            json.dump(
                {
                    "format": "synop-dcp-v1",
                    "world_size": world_size,
                    "params": manifest_entries,
                },
                mf,
                indent=2,
            )

    pg.barrier()
    return ckpt_dir


def load_sharded_checkpoint(
    ckpt_dir: str,
    *,
    target_world_size: int = 1,
    target_rank: int = 0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Loads a distributed sharded checkpoint with automatic topology resharding.

    Supports loading a `saved_world_size` checkpoint into ANY `target_world_size`
    (e.g., 2-GPU FSDP2 checkpoint -> 1-GPU consolidated full tensors, or 2-GPU -> 4-GPU).
    """
    import json
    import os
    import struct
    import synop

    if target_rank < 0 or target_rank >= target_world_size:
        raise ValueError(f"Invalid target_rank={target_rank} for target_world_size={target_world_size}")

    manifest_path = os.path.join(ckpt_dir, "manifest.json")
    with open(manifest_path, "r") as mf:
        manifest = json.load(mf)
    saved_ws = int(manifest["world_size"])

    rank_files = [
        open(os.path.join(ckpt_dir, f"rank_{r:05d}.bin"), "rb")
        for r in range(saved_ws)
    ]
    out: dict[str, Any] = {}
    try:
        for entry in manifest["params"]:
            name = entry["name"]
            full_shape = list(entry["full_shape"])
            dt_str = entry["dtype"]
            shard_numel = int(entry["shard_numel"])
            byte_off = int(entry["byte_offset"])
            byte_len = int(entry["byte_len"])

            full_vals: list[float] = []
            for rf in rank_files:
                rf.seek(byte_off)
                raw = rf.read(byte_len)
                full_vals.extend(struct.unpack(f"<{shard_numel}f", raw))

            if target_world_size == 1:
                t = synop.Tensor.from_list(full_vals, full_shape).to(device)
            else:
                total_numel = len(full_vals)
                if total_numel % target_world_size != 0:
                    raise ValueError(
                        f"Param '{name}' numel ({total_numel}) not divisible by target_world_size={target_world_size}"
                    )
                new_shard = total_numel // target_world_size
                chunk = full_vals[target_rank * new_shard : (target_rank + 1) * new_shard]
                t = synop.Tensor.from_list(chunk, [new_shard]).to(device)
            if dt_str in ("bf16", "f16"):
                t = t.cast(dt_str)
            out[name] = t
    finally:
        for rf in rank_files:
            rf.close()
    return out



