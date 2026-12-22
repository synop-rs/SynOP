"""`synop.dist` — Layer 1.5 Distributed Collectives, DeviceMesh, 1F1B & MagiSparse CP."""

from __future__ import annotations

from synop._core import dist as _d

NCCL_SPLIT_NOCOLOR = _d.NCCL_SPLIT_NOCOLOR
Placement = _d.Placement
DeviceMesh = _d.DeviceMesh
DTensor = _d.DTensor
PipelineSchedule1F1B = _d.PipelineSchedule1F1B
MagiSparseDispatchPlan = _d.MagiSparseDispatchPlan
FullyShardConfig = _d.FullyShardConfig
FullyShardedModel = _d.FullyShardedModel
FsdpShardedParam = _d.FsdpShardedParam
CommStreamPool = _d.CommStreamPool
ColwiseParallelLinear = _d.ColwiseParallelLinear
RowwiseParallelLinear = _d.RowwiseParallelLinear
TensorParallelMlp = _d.TensorParallelMlp
RingAttentionCp = _d.RingAttentionCp
UlyssesAllToAllCp = _d.UlyssesAllToAllCp
MagiSparseCpEngine = _d.MagiSparseCpEngine
MoEAllToAllDispatcher = _d.MoEAllToAllDispatcher
LatentMoEAllToAllDispatcher = _d.LatentMoEAllToAllDispatcher
DdpGroup = _d.DdpGroup
distribute_tensor = _d.distribute_tensor
plan_magisparse_cp = _d.plan_magisparse_cp
analyze_hierarchical_kv_exchange = _d.analyze_hierarchical_kv_exchange
nccl_available = _d.nccl_available
nccl_abi_info = _d.nccl_abi_info
zero_bubble_pp_bubble_fraction = _d.zero_bubble_pp_bubble_fraction
dualpipe_bubble_fraction = _d.dualpipe_bubble_fraction
interleaved_1f1b_bubble_fraction = _d.interleaved_1f1b_bubble_fraction
zigzag_chunk_pair = _d.zigzag_chunk_pair
auto_sharding_dp_tp_mlp_comm_bytes = _d.auto_sharding_dp_tp_mlp_comm_bytes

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
]
