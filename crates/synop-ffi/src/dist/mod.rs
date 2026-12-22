//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 1.5 Distributed Collectives (`synop-dist`).
//!
//! Exports 100.0% of `synop-dist`'s Rust `pub use` surface (all 53 symbols) across the C99 / C++20
//! boundary behind `crate::firewall::ffi_guard`, `NonNull` / `CStr` pointer validation, fixed-size
//! POD structs, and 10 opaque 8-byte RAII handles:
//! - `SynopDeviceMeshHandle`, `SynopPlacementHandle`, `SynopDTensorHandle`
//! - `SynopColwiseParallelLinearHandle`, `SynopRowwiseParallelLinearHandle`,
//!   `SynopTensorParallelMlpHandle`
//! - `SynopFullyShardConfigHandle`, `SynopFullyShardedModelHandle`
//! - `SynopMagiSparsePlanHandle`, `SynopDdpGroupHandle`

mod types;
mod advanced_parallel;
mod dtype_compat;
mod mesh_dtensor;
mod parallel;
mod pipeline_nccl;

pub use types::{
    SYNOP_PLACEMENT_SHARD, SYNOP_PLACEMENT_REPLICATE, SYNOP_PLACEMENT_PARTIAL,
    SynopDistRuntimeCatalog, SynopDeviceMeshHandle, SynopPlacementHandle, SynopDTensorHandle,
    SynopColwiseParallelLinearHandle, SynopRowwiseParallelLinearHandle,
    SynopTensorParallelMlpHandle, SynopFullyShardConfigHandle, SynopFullyShardedModelHandle,
    SynopMagiSparsePlanHandle, SynopDdpGroupHandle,
};
pub use mesh_dtensor::{
    synop_dist_device_mesh_new, synop_dist_device_mesh_free, synop_dist_device_mesh_ndim,
    synop_dist_device_mesh_world_size, synop_dist_device_mesh_dim_size,
    synop_dist_device_mesh_coord_of, synop_dist_device_mesh_global_rank_at,
    synop_dist_device_mesh_axis_group_ranks, synop_dist_placement_shard,
    synop_dist_placement_replicate, synop_dist_placement_partial, synop_dist_placement_free,
    synop_dist_placement_kind, synop_dist_placement_shard_dim, synop_dist_distribute_dtensor,
    synop_dist_dtensor_free, synop_dist_dtensor_local_bytes_per_rank,
    synop_dist_dtensor_shard_count, synop_dist_dtensor_local_shard_at,
};
pub use parallel::{
    synop_dist_colwise_linear_from_full_weight, synop_dist_colwise_linear_free,
    synop_dist_colwise_linear_out_features_local, synop_dist_colwise_linear_forward,
    synop_dist_rowwise_linear_from_full_weight, synop_dist_rowwise_linear_free,
    synop_dist_rowwise_linear_in_features_local, synop_dist_rowwise_linear_forward,
    synop_dist_tp_mlp_from_full_weights, synop_dist_tp_mlp_free, synop_dist_tp_mlp_forward,
    synop_dist_fully_shard_config_new, synop_dist_fully_shard_config_free,
    synop_dist_fully_sharded_model_new, synop_dist_fully_sharded_model_free,
    synop_dist_fully_sharded_model_shard_mlp_unit, synop_dist_fully_sharded_model_num_units,
    synop_dist_fully_sharded_model_is_hsdp_2d, synop_dist_ddp_group_new, synop_dist_ddp_group_free,
    synop_dist_ddp_group_sync_gradients, synop_dist_fsdp_shard_all_gather,
};
pub use pipeline_nccl::{
    synop_dist_pipeline_1f1b_schedule_len, synop_dist_plan_magisparse_cp,
    synop_dist_magisparse_plan_free, synop_dist_magisparse_plan_cp_size,
    synop_dist_magisparse_plan_total_tokens, synop_dist_magisparse_plan_flop_imbalance_ratio,
    synop_dist_nccl_available, synop_dist_nccl_split_nocolor, synop_dist_runtime_catalog,
    synop_dist_zero_bubble_pp_bubble_fraction, synop_dist_dualpipe_bubble_fraction,
    synop_dist_interleaved_1f1b_bubble_fraction, synop_dist_zigzag_chunk_pair,
    synop_dist_auto_sharding_dp_tp_mlp_comm_bytes,
};
pub use dtype_compat::{
    SYNOP_PROFILE_CPU, SYNOP_PROFILE_CUDA, SYNOP_PROFILE_METAL, SYNOP_PROFILE_ROCM,
    SYNOP_DTYPE_POLICY_AUTO_FALLBACK, SYNOP_DTYPE_POLICY_STRICT_ERROR,
    SynopRuntimeSystemProfile, SynopDTypeResolutionReport,
    synop_dist_resolve_dtype_rank, synop_dist_negotiate_cluster_dtype, synop_dist_resolve_nvfp4,
};
pub use advanced_parallel::{
    SynopPdCoordinatorHandle, SynopCfgParallelHandle, SynopHybridCpHandle,
    synop_dist_pd_coordinator_new, synop_dist_pd_coordinator_free,
    synop_dist_pd_transfer_kv_block, synop_dist_cfg_parallel_new, synop_dist_cfg_parallel_free,
    synop_dist_cfg_parallel_combine, synop_dist_hybrid_cp_new, synop_dist_hybrid_cp_free,
    synop_dist_hybrid_cp_forward, synop_dist_reshard_learner_to_rollout,
};
