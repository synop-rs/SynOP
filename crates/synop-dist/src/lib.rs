//! # `synop-dist`
//!
//! SynOP L1.5 Multi-GPU / Multi-Device Distributed Collectives, N-D `DeviceMesh`, `DTensor`,
//! PyTorch 2.x FSDP2 / 2D HSDP (`fully_shard`), and Composable N-D Parallelism (TP/SP, CP, EP, PP):
//! - [`nccl_sys`]: Zero-compile-time-link runtime `libnccl.so.2` dynamic loader (`ncclCommSplit`,
//!   `ncclSend`/`ncclRecv`, FP8 dtypes, `SYNOP_NCCL_PATH` override, RFC 1857 drop order)
//! - [`backend`]: Pluggable async [`CollectiveBackend`] SPI (`NcclCollectiveBackend`,
//!   `InProcessCollectiveBackend`), dedicated [`CommStreamPool`], non-blocking [`CommWorkHandle`],
//!   coalesced `AllGather`/`ReduceScatter`, `AllToAll`, and ring P2P
//! - [`mesh`]: N-D [`DeviceMesh`] (`init_device_mesh`, `submesh`, `flatten`, per-axis subgroups)
//! - [`dtensor`]: Per-parameter [`DTensor`] (`Placement::{Shard, Replicate, Partial}`,
//!   `distribute_tensor`, uneven-dim auto-padding, minimum-comm `redistribute`)
//! - [`fsdp2`]: PyTorch 2.x [`fully_shard`] / [`FullyShardedModel`] (1D FSDP2 & 2D HSDP,
//!   forward/backward async prefetch & ReduceScatter overlap, coalesced bucketing,
//!   [`MixedPrecisionPolicy`], [`ReshardAfterForwardPolicy`], [`CpuOffloadPolicy`], `no_sync`)
//! - [`parallel`]: Composable N-D parallelism — Tensor/Sequence Parallel ([`TensorParallelMlp`]),
//!   Context Parallel ([`RingAttentionCp`], [`UlyssesAllToAllCp`]), Expert Parallel
//!   ([`MoEAllToAllDispatcher`]), and Pipeline Parallel ([`PipelineSchedule1F1B`])
//! - [`ddp`] & [`fsdp`]: Legacy 1D [`DdpGroup`] & [`FsdpShardedParam`] preserved for full compatibility

pub mod auto_parallel;
pub mod backend;
pub mod ddp;
pub mod dist_controller;
pub mod domain_parallel;
pub mod dtensor;
pub mod dtype_compat;
pub mod fsdp;
pub mod fsdp2;
pub mod llm_parallel;
pub mod magisparse;
pub mod mesh;
pub mod nccl_sys;
pub mod parallel;
pub mod spmd;
pub mod subcubic_comm;
pub mod tape_boundary;

pub use auto_parallel::{
    AutoShardingPropagator, AxisInterconnectSpec, CollectiveKind, InterconnectCostModel, IrOpKind,
    RedistributeInsertion, ShardingGraphNode, ShardingPlan,
};
pub use backend::{
    CollectiveBackend, CommStreamPool, CommWorkHandle, InProcessCollectiveBackend,
    NcclCollectiveBackend, NcclSpmdCommunicator, ReduceOp, SpmdWorkHandle,
};
pub use ddp::DdpGroup;
pub use dist_controller::{
    DistributedAuditReport, DistributedParamAudit, DistributedTensorController, ShardedParamSpec,
};
pub use domain_parallel::{
    CfgParallelExecutor, DistriFusionPatchCache, DynamicAxialParallelPair, ModalityMeshPlanner,
    ModalityPlacementPlan, RolloutLearnerResharder, SpatialHaloExchange,
};
pub use dtensor::{distribute_tensor, DTensor, DTensorSpec, Placement};
pub use dtype_compat::{
    DTypeCompatibilityResolver, DTypeConflictReason, DTypeFallbackPolicy, DTypeResolutionReport,
    RuntimeSystemProfile,
};
pub use fsdp::FsdpShardedParam;
pub use fsdp2::{
    fully_shard, CpuOffloadPolicy, Fsdp2StepTelemetry, Fsdp2UnitState, FullyShardConfig,
    FullyShardedModel, MixedPrecisionPolicy, MlpBlockUnit, ReshardAfterForwardPolicy,
    ShardableUnit, UnitParamSpec, UnitSavedCtx,
};
pub use llm_parallel::{
    AdvancedPpAction, AsyncTensorParallelLinear, DpAttnEpFfnRouter, DualPipeSchedule,
    HybridUlyssesRingCp, Interleaved1F1BSchedule, KvTransferPacket, PdDisaggregationCoordinator,
    ZeroBubblePpSchedule, ZeroBubbleVariant, ZigZagRingAttentionCp,
};
pub use magisparse::{
    FragmentCausalBound, HierarchicalExchangeMode, HierarchicalExchangeStats,
    HierarchicalKvExchange, KvClipStats, MagiSparseBalancePolicy, MagiSparseCpEngine,
    MagiSparseDispatchPlan, MagiSparseDispatcher, MaskAwareKvClipper, SeqChunkSlice,
};
pub use mesh::{init_device_mesh, DeviceMesh, MeshAxisGroup};
pub use nccl_sys::{NcclApiVTable, NcclDataType, NcclRedOp, NcclUniqueId, NCCL_SPLIT_NOCOLOR};
pub use parallel::{
    ColwiseParallelLinear, LatentEpCommStats, LatentMoEAllToAllDispatcher, MoEAllToAllDispatcher,
    PipelineAction, PipelineSchedule1F1B, RingAttentionCp, RowwiseParallelLinear,
    TensorParallelMlp, UlyssesAllToAllCp,
};
pub use spmd::{SpmdEnv, TcpStoreClient, TcpStoreServer};
pub use subcubic_comm::{
    subcubic_tp_allreduce_overlapped, subcubic_tp_allreduce_overlapped_all_ranks,
    AllRanksQuadrantTiles, CommOverlapTelemetry, CommWarpDescriptor, DispatchedQuadrantCollective,
    SubCubicCommQueue, SubCubicTileInterleaver, SwOutputDependencyGraph, SwOutputQuadrant,
    SwSubProductId, TileInterleaveStats, TileOpStep,
};
pub use tape_boundary::{
    all_reduce_on_tapes, connect_pipeline_stage, connect_pipeline_stage_p2p,
    sync_grad_maps_all_reduce,
};
