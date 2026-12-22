/* Pure ISO C99 ABI subheader for SynOP Layer 1.5 Distributed Collectives
 * (`synop-dist`, 53/53 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `synop_abi.h` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_DIST_H_
#define SYNOP_C_DIST_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop/synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Placement kind discriminants matching `crates/synop-ffi/src/dist.rs`. */
#define SYNOP_PLACEMENT_SHARD     0u
#define SYNOP_PLACEMENT_REPLICATE 1u
#define SYNOP_PLACEMENT_PARTIAL   2u

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopDeviceMeshHandle SynopDeviceMeshHandle;
typedef struct SynopPlacementHandle SynopPlacementHandle;
typedef struct SynopDTensorHandle SynopDTensorHandle;
typedef struct SynopColwiseParallelLinearHandle SynopColwiseParallelLinearHandle;
typedef struct SynopRowwiseParallelLinearHandle SynopRowwiseParallelLinearHandle;
typedef struct SynopTensorParallelMlpHandle SynopTensorParallelMlpHandle;
typedef struct SynopFullyShardConfigHandle SynopFullyShardConfigHandle;
typedef struct SynopFullyShardedModelHandle SynopFullyShardedModelHandle;
typedef struct SynopMagiSparsePlanHandle SynopMagiSparsePlanHandle;
typedef struct SynopDdpGroupHandle SynopDdpGroupHandle;

/* Fixed-layout POD struct matching `crates/synop-ffi/src/dist.rs` `#[repr(C)]` exact byte size. */
typedef struct SynopDistRuntimeCatalog {
    uint32_t pub_use_symbol_count;
    int32_t nccl_split_nocolor;
    uint32_t nccl_unique_id_bytes;
    uint32_t nccl_vtable_bytes;
    uint32_t reduce_op_count;
    uint32_t parallelism_mode_count;
    uint8_t nccl_available;
    uint8_t _pad0[3];
} SynopDistRuntimeCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopDistRuntimeCatalog) == 28, "SynopDistRuntimeCatalog size");

/* 1. N-D DeviceMesh */
SynopStatus synop_dist_device_mesh_new(
    const uint32_t* mesh_shape,
    const char* const* dim_names,
    size_t ndim,
    SynopDeviceMeshHandle** out_handle
);
void synop_dist_device_mesh_free(SynopDeviceMeshHandle* handle);
SynopStatus synop_dist_device_mesh_ndim(
    const SynopDeviceMeshHandle* handle,
    uint32_t* out_ndim
);
SynopStatus synop_dist_device_mesh_world_size(
    const SynopDeviceMeshHandle* handle,
    uint32_t* out_world_size
);
SynopStatus synop_dist_device_mesh_dim_size(
    const SynopDeviceMeshHandle* handle,
    const char* dim_name,
    uint32_t* out_size
);
SynopStatus synop_dist_device_mesh_coord_of(
    const SynopDeviceMeshHandle* handle,
    uint32_t global_rank,
    uint32_t* out_coords,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_dist_device_mesh_global_rank_at(
    const SynopDeviceMeshHandle* handle,
    const uint32_t* coords,
    size_t ndim,
    uint32_t* out_rank
);
SynopStatus synop_dist_device_mesh_axis_group_ranks(
    const SynopDeviceMeshHandle* handle,
    const char* dim_name,
    uint32_t* out_flat_ranks,
    size_t cap,
    size_t* out_num_groups,
    size_t* out_group_size
);

/* 2. Placement */
SynopStatus synop_dist_placement_shard(
    uint32_t dim,
    SynopPlacementHandle** out_handle
);
SynopStatus synop_dist_placement_replicate(SynopPlacementHandle** out_handle);
SynopStatus synop_dist_placement_partial(
    const char* reduce_op_cstr,
    SynopPlacementHandle** out_handle
);
void synop_dist_placement_free(SynopPlacementHandle* handle);
SynopStatus synop_dist_placement_kind(
    const SynopPlacementHandle* handle,
    uint32_t* out_kind
);
SynopStatus synop_dist_placement_shard_dim(
    const SynopPlacementHandle* handle,
    uint32_t* out_dim,
    bool* out_is_shard
);

/* 3. DTensor */
SynopStatus synop_dist_distribute_dtensor(
    const SynopDeviceMeshHandle* mesh,
    const SynopTensorHandle* global_tensor,
    const SynopPlacementHandle* const* placements,
    size_t num_placements,
    SynopDTensorHandle** out_handle
);
void synop_dist_dtensor_free(SynopDTensorHandle* handle);
SynopStatus synop_dist_dtensor_local_bytes_per_rank(
    const SynopDTensorHandle* handle,
    uint64_t* out_bytes
);
SynopStatus synop_dist_dtensor_shard_count(
    const SynopDTensorHandle* handle,
    size_t* out_count
);
SynopStatus synop_dist_dtensor_local_shard_at(
    const SynopDTensorHandle* handle,
    size_t rank_idx,
    SynopTensorHandle** out_tensor
);

/* 4. Tensor Parallelism (Colwise / Rowwise / TP MLP) */
SynopStatus synop_dist_colwise_linear_from_full_weight(
    const SynopDeviceMeshHandle* mesh,
    const char* tp_dim_name,
    const float* w_full,
    size_t w_len,
    uint32_t out_features,
    uint32_t in_features,
    bool sequence_parallel_input,
    SynopColwiseParallelLinearHandle** out_handle
);
void synop_dist_colwise_linear_free(SynopColwiseParallelLinearHandle* handle);
SynopStatus synop_dist_colwise_linear_out_features_local(
    const SynopColwiseParallelLinearHandle* handle,
    uint32_t* out_features
);
SynopStatus synop_dist_colwise_linear_forward(
    const SynopColwiseParallelLinearHandle* handle,
    const SynopTensorHandle* const* inputs,
    size_t count,
    SynopTensorHandle** out_tensors
);

SynopStatus synop_dist_rowwise_linear_from_full_weight(
    const SynopDeviceMeshHandle* mesh,
    const char* tp_dim_name,
    const float* w_full,
    size_t w_len,
    uint32_t out_features,
    uint32_t in_features,
    bool sequence_parallel_output,
    SynopRowwiseParallelLinearHandle** out_handle
);
void synop_dist_rowwise_linear_free(SynopRowwiseParallelLinearHandle* handle);
SynopStatus synop_dist_rowwise_linear_in_features_local(
    const SynopRowwiseParallelLinearHandle* handle,
    uint32_t* out_features
);
SynopStatus synop_dist_rowwise_linear_forward(
    const SynopRowwiseParallelLinearHandle* handle,
    const SynopTensorHandle* const* sharded_inputs,
    size_t count,
    SynopTensorHandle** out_tensors
);

SynopStatus synop_dist_tp_mlp_from_full_weights(
    const SynopDeviceMeshHandle* mesh,
    const char* tp_dim_name,
    const float* w1_full,
    size_t w1_len,
    const float* w2_full,
    size_t w2_len,
    uint32_t hidden_dim,
    uint32_t ffn_dim,
    bool sequence_parallel,
    SynopTensorParallelMlpHandle** out_handle
);
void synop_dist_tp_mlp_free(SynopTensorParallelMlpHandle* handle);
SynopStatus synop_dist_tp_mlp_forward(
    const SynopTensorParallelMlpHandle* handle,
    const SynopTensorHandle* const* inputs,
    size_t count,
    SynopTensorHandle** out_tensors
);

/* 5. FSDP2 / 2D HSDP */
SynopStatus synop_dist_fully_shard_config_new(
    bool reshard_after_forward,
    bool cpu_offload,
    bool coalesce_all_gather,
    bool coalesce_reduce_scatter,
    uint32_t prefetch_depth,
    SynopFullyShardConfigHandle** out_handle
);
void synop_dist_fully_shard_config_free(SynopFullyShardConfigHandle* handle);

SynopStatus synop_dist_fully_sharded_model_new(
    const SynopDeviceMeshHandle* mesh,
    const SynopFullyShardConfigHandle* root_cfg,
    SynopFullyShardedModelHandle** out_handle
);
void synop_dist_fully_sharded_model_free(SynopFullyShardedModelHandle* handle);
SynopStatus synop_dist_fully_sharded_model_shard_mlp_unit(
    SynopFullyShardedModelHandle* handle,
    const char* name_cstr,
    uint32_t hidden_dim,
    uint32_t ffn_dim,
    const float* w1_init,
    size_t w1_len,
    const float* w2_init,
    size_t w2_len,
    const SynopFullyShardConfigHandle* cfg
);
SynopStatus synop_dist_fully_sharded_model_num_units(
    const SynopFullyShardedModelHandle* handle,
    uint32_t* out_units
);
SynopStatus synop_dist_fully_sharded_model_is_hsdp_2d(
    const SynopFullyShardedModelHandle* handle,
    bool* out_is_hsdp
);

/* 6. Legacy 1D DDP & FSDP */
SynopStatus synop_dist_ddp_group_new(
    uint32_t world_size,
    SynopDdpGroupHandle** out_handle
);
void synop_dist_ddp_group_free(SynopDdpGroupHandle* handle);
SynopStatus synop_dist_ddp_group_sync_gradients(
    const SynopDdpGroupHandle* handle,
    const SynopTensorHandle* const* per_rank_grads,
    size_t count,
    SynopTensorHandle** out_synced
);
SynopStatus synop_dist_fsdp_shard_all_gather(
    uint32_t world_size,
    const int64_t* full_dims,
    size_t rank,
    const float* init_data,
    size_t data_len,
    SynopTensorHandle** out_gathered,
    size_t out_cap
);

/* 7. 1F1B Pipeline Schedule & MagiSparse Context Parallelism */
SynopStatus synop_dist_pipeline_1f1b_schedule_len(
    uint32_t num_stages,
    uint32_t num_microbatches,
    uint32_t stage_idx,
    size_t* out_len,
    size_t* out_peak_in_flight
);
SynopStatus synop_dist_plan_magisparse_cp(
    const uint32_t* doc_lengths,
    size_t num_docs,
    uint32_t chunk_size,
    uint32_t cp_size,
    const char* policy_cstr,
    uint32_t ranks_per_node,
    SynopMagiSparsePlanHandle** out_handle
);
void synop_dist_magisparse_plan_free(SynopMagiSparsePlanHandle* handle);
SynopStatus synop_dist_magisparse_plan_cp_size(
    const SynopMagiSparsePlanHandle* handle,
    uint32_t* out_cp_size
);
SynopStatus synop_dist_magisparse_plan_total_tokens(
    const SynopMagiSparsePlanHandle* handle,
    uint32_t* out_total_tokens
);
SynopStatus synop_dist_magisparse_plan_flop_imbalance_ratio(
    const SynopMagiSparsePlanHandle* handle,
    double* out_ratio
);

/* 8. NCCL Runtime Probe & 82-Symbol Runtime Catalog */
bool synop_dist_nccl_available(void);
int32_t synop_dist_nccl_split_nocolor(void);
SynopStatus synop_dist_runtime_catalog(SynopDistRuntimeCatalog* out);

/* 9. Next-Gen LLM, Domain & Auto-Sharding Parallelism */
SynopStatus synop_dist_zero_bubble_pp_bubble_fraction(
    uint32_t num_stages,
    uint32_t num_microbatches,
    uint32_t variant,
    double* out_bubble
);
SynopStatus synop_dist_dualpipe_bubble_fraction(
    uint32_t num_stages,
    uint32_t num_microbatches,
    double* out_bubble
);
SynopStatus synop_dist_interleaved_1f1b_bubble_fraction(
    uint32_t num_stages,
    uint32_t num_microbatches,
    uint32_t num_virtual_chunks,
    double* out_bubble
);
SynopStatus synop_dist_zigzag_chunk_pair(
    uint32_t rank_pos,
    uint32_t cp_size,
    uint32_t* out_early,
    uint32_t* out_late
);
SynopStatus synop_dist_auto_sharding_dp_tp_mlp_comm_bytes(
    uint32_t dp,
    uint32_t tp,
    uint32_t batch,
    uint32_t d_model,
    uint32_t d_ff,
    uint64_t* out_comm_bytes,
    uint32_t* out_insertions
);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_DIST_H_ */
