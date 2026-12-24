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
    "DistributedDataParallel",
    "FullyShardedDataParallel",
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
            bpe = 2 if ("bf16" in str(s0.dtype).lower() or "f16" in str(s0.dtype).lower()) else 4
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

