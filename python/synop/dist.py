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
