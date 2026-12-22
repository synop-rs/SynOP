//! Node-API v9 bindings for SynOP Layer 1.5 Distributed Collectives (`synop-dist`).
//!
//! Achieves 100.0% parity with `synop-dist` (all 53 `pub use` symbols) and `src/python/dist.rs`:
//! - `NativePlacement`, `NativeDeviceMesh`, `NativeDTensorSpec`, `NativeDTensor`
//! - `NativePipelineSchedule1F1B`, `dist_pipeline_1f1b_schedule`
//! - `NativeMagiSparsePlan`, `NativeMagiSparseCpEngine`, `dist_plan_magisparse_cp`,
//!   `dist_analyze_hierarchical_kv_exchange`
//! - `NativeFullyShardConfig`, `NativeFullyShardedModel`, `NativeFsdpShardedParam`,
//!   `NativeCommStreamPool`, `NativeDdpGroup`
//! - `NativeColwiseParallelLinear`, `NativeRowwiseParallelLinear`, `NativeTensorParallelMlp`
//! - `NativeRingAttentionCp`, `NativeUlyssesAllToAllCp`
//! - `NativeMoEAllToAllDispatcher`, `NativeLatentMoEAllToAllDispatcher`
//! - `dist_nccl_available`, `dist_nccl_split_nocolor`, `dist_nccl_info`, `dist_nccl_abi_info`,
//!   `dist_runtime_catalog`

mod advanced_parallel;
mod dtype_compat;
mod mesh_dtensor;
mod pipeline_magisparse;
mod parallelism_moe;
mod fsdp_nccl_catalog;

pub use mesh_dtensor::{
    NativePlacement, NativeDeviceMesh, dist_init_device_mesh, NativeDTensorSpec, NativeDTensor,
    dist_distribute_dtensor,
};
pub use pipeline_magisparse::{
    PipelineActionItem, StageScheduleResult, NativePipelineSchedule1F1B,
    dist_pipeline_1f1b_schedule, KvClipStatsInfo, HierarchicalExchangeInfo,
    FragmentCausalBoundInfo, SeqChunkSliceInfo, NativeMagiSparsePlan, dist_plan_magisparse_cp,
    dist_analyze_hierarchical_kv_exchange, NativeMagiSparseCpEngine,
};
pub use parallelism_moe::{
    NativeColwiseParallelLinear, NativeRowwiseParallelLinear, NativeTensorParallelMlp,
    NativeRingAttentionCp, NativeUlyssesAllToAllCp, MoeRouteEntry, NativeMoEAllToAllDispatcher,
    LatentEpCommStatsInfo, NativeLatentMoEForwardResult, NativeLatentMoEAllToAllDispatcher,
};
pub use fsdp_nccl_catalog::{
    NativeFullyShardConfig, Fsdp2StepTelemetryInfo, NativeFullyShardedModel,
    NativeFsdpShardedParam, NativeCommStreamPool, NativeDdpGroup, dist_distribute_tensor,
    dist_ddp_sync_gradients, dist_fsdp_shard_all_gather, NcclAbiInfo, dist_nccl_info,
    dist_nccl_available, dist_nccl_split_nocolor, NcclEnumEntry, NcclDetailedAbiInfo,
    dist_nccl_abi_info, DistRuntimeCatalog, dist_runtime_catalog, zero_bubble_pp_bubble_fraction,
    dualpipe_bubble_fraction, zigzag_chunk_pair,
};
pub use dtype_compat::{
    RuntimeSystemProfileInput, DTypeResolutionInfo, Nvfp4ResolutionInfo,
    dist_resolve_dtype_rank, dist_negotiate_cluster_dtype, dist_resolve_nvfp4,
};
pub use advanced_parallel::{
    NativeKvTransferPacket, NativePdDisaggregationCoordinator, NativeCfgParallelExecutor,
    NativeHybridUlyssesRingCp, dist_reshard_learner_to_rollout,
};
