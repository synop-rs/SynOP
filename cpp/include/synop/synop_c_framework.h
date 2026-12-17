/* Pure ISO C99 ABI subheader for SynOP Layer 6 Core Training Framework
 * (`synop-framework::core`, 17/17 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `SynopTensorHandle` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_FRAMEWORK_H_
#define SYNOP_C_FRAMEWORK_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopTrainConfigHandle SynopTrainConfigHandle;
typedef struct SynopGradAccumHandle SynopGradAccumHandle;
typedef struct SynopMetricMapHandle SynopMetricMapHandle;
typedef struct SynopCheckpointStoreHandle SynopCheckpointStoreHandle;
typedef struct SynopCheckpointSnapshotHandle SynopCheckpointSnapshotHandle;
typedef struct SynopHistoryCallbackHandle SynopHistoryCallbackHandle;
typedef struct SynopCallbackChainHandle SynopCallbackChainHandle;
typedef struct SynopStepSummaryHandle SynopStepSummaryHandle;
typedef struct SynopTrainRunSummaryHandle SynopTrainRunSummaryHandle;

/* Fixed-width callback action tags (no raw C enum >= 0x80000000). */
#define SYNOP_CALLBACK_ACTION_CONTINUE 0u
#define SYNOP_CALLBACK_ACTION_STOP     1u

/* Fixed-layout POD structs matching `crates/synop-ffi/src/framework.rs` exact sizes. */

typedef struct SynopTrainConfigInfo {
    uint64_t max_steps;
    uint64_t grad_accum_steps;
    double learning_rate;
    double max_grad_norm;
    uint64_t seed;
    uint64_t log_every;
    uint64_t eval_every;
    uint64_t checkpoint_every;
    uint64_t weight_sync_every;
    uint8_t has_max_grad_norm;
    uint8_t has_eval_every;
    uint8_t has_checkpoint_every;
    uint8_t has_weight_sync_every;
    uint8_t _pad0[4];
} SynopTrainConfigInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopTrainConfigInfo) == 80, "SynopTrainConfigInfo size");

typedef struct SynopMetricEntry {
    double value;
    char key[64];
} SynopMetricEntry;
SYNOP_STATIC_ASSERT(sizeof(SynopMetricEntry) == 72, "SynopMetricEntry size");

typedef struct SynopCheckpointMetaInfo {
    uint64_t step;
    uint64_t weight_generation;
    uint32_t param_count;
    uint32_t metric_count;
    uint32_t extra_count;
    uint32_t _pad0;
    char tag[128];
} SynopCheckpointMetaInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopCheckpointMetaInfo) == 160, "SynopCheckpointMetaInfo size");

typedef struct SynopStepSummaryInfo {
    uint64_t step;
    double loss;
    double grad_norm;
    uint64_t weight_generation;
    uint32_t metric_count;
    uint32_t _pad0;
} SynopStepSummaryInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopStepSummaryInfo) == 40, "SynopStepSummaryInfo size");

typedef struct SynopTrainRunSummaryInfo {
    uint64_t total_steps;
    double final_loss;
    uint64_t final_weight_generation;
    uint32_t metric_count;
    uint8_t stopped_early;
    uint8_t _pad0[3];
} SynopTrainRunSummaryInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopTrainRunSummaryInfo) == 32, "SynopTrainRunSummaryInfo size");

typedef struct SynopFrameworkCatalog {
    uint32_t pub_use_symbol_count;
    uint32_t callback_action_count;
    uint32_t train_event_kind_count;
    uint32_t train_config_bytes;
    uint32_t grad_accum_bytes;
    uint32_t step_summary_bytes;
    uint32_t train_run_summary_bytes;
    uint32_t checkpoint_meta_bytes;
} SynopFrameworkCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopFrameworkCatalog) == 32, "SynopFrameworkCatalog size");

/* 1. TrainConfig */
SynopStatus synop_framework_train_config_default_info(SynopTrainConfigInfo* out_info);
SynopStatus synop_framework_train_config_new(
    const SynopTrainConfigInfo* info,
    SynopTrainConfigHandle** out_handle
);
void synop_framework_train_config_free(SynopTrainConfigHandle* handle);
SynopStatus synop_framework_train_config_info(
    const SynopTrainConfigHandle* handle,
    SynopTrainConfigInfo* out_info
);
SynopStatus synop_framework_train_config_validate(const SynopTrainConfigHandle* handle);

/* 2. GradAccumController & L2 Gradient Clipping */
SynopStatus synop_framework_grad_accum_new(
    size_t accum_steps,
    SynopGradAccumHandle** out_handle
);
void synop_framework_grad_accum_free(SynopGradAccumHandle* handle);
SynopStatus synop_framework_grad_accum_record_micro_step(
    SynopGradAccumHandle* handle,
    bool* out_should_step
);
SynopStatus synop_framework_grad_accum_optimizer_step(
    const SynopGradAccumHandle* handle,
    size_t* out_step
);
SynopStatus synop_framework_grad_accum_scale(
    const SynopGradAccumHandle* handle,
    float* out_scale
);
SynopStatus synop_framework_clip_grad_norm_l2(
    float* grads,
    size_t len,
    double max_norm,
    double* out_norm
);

/* 3. MetricMap */
SynopStatus synop_framework_metric_map_new(SynopMetricMapHandle** out_handle);
void synop_framework_metric_map_free(SynopMetricMapHandle* handle);
SynopStatus synop_framework_metric_map_insert(
    SynopMetricMapHandle* handle,
    const char* key_cstr,
    double value
);
SynopStatus synop_framework_metric_map_get(
    const SynopMetricMapHandle* handle,
    const char* key_cstr,
    double* out_value,
    bool* out_found
);
SynopStatus synop_framework_metric_map_len(
    const SynopMetricMapHandle* handle,
    size_t* out_len
);
SynopStatus synop_framework_metric_map_entry_at(
    const SynopMetricMapHandle* handle,
    size_t index,
    SynopMetricEntry* out_entry
);
SynopStatus synop_framework_metric_map_extend_with_prefix(
    SynopMetricMapHandle* handle,
    const char* prefix_cstr,
    const SynopMetricMapHandle* other
);

/* 4. InMemoryCheckpointStore & CheckpointSnapshot */
SynopStatus synop_framework_checkpoint_store_new(SynopCheckpointStoreHandle** out_handle);
void synop_framework_checkpoint_store_free(SynopCheckpointStoreHandle* handle);
SynopStatus synop_framework_checkpoint_store_save(
    const SynopCheckpointStoreHandle* handle,
    const char* tag_cstr,
    size_t step,
    uint64_t weight_generation,
    const char* const* param_names,
    const float* const* param_ptrs,
    const size_t* param_lens,
    size_t param_count,
    const char* const* metric_keys,
    const double* metric_vals,
    size_t metric_count,
    char* out_tag_buf,
    size_t out_tag_cap,
    size_t* out_tag_len
);
SynopStatus synop_framework_checkpoint_store_load(
    const SynopCheckpointStoreHandle* handle,
    const char* tag_cstr,
    SynopCheckpointSnapshotHandle** out_snapshot
);
SynopStatus synop_framework_checkpoint_store_list_tags_count(
    const SynopCheckpointStoreHandle* handle,
    size_t* out_count
);
SynopStatus synop_framework_checkpoint_store_list_tag_at(
    const SynopCheckpointStoreHandle* handle,
    size_t index,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
void synop_framework_checkpoint_snapshot_free(SynopCheckpointSnapshotHandle* handle);
SynopStatus synop_framework_checkpoint_snapshot_meta(
    const SynopCheckpointSnapshotHandle* handle,
    SynopCheckpointMetaInfo* out_meta
);
SynopStatus synop_framework_checkpoint_snapshot_param_name_at(
    const SynopCheckpointSnapshotHandle* handle,
    size_t index,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_framework_checkpoint_snapshot_param_copy_at(
    const SynopCheckpointSnapshotHandle* handle,
    size_t index,
    float* out_data,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_framework_checkpoint_snapshot_metric_at(
    const SynopCheckpointSnapshotHandle* handle,
    size_t index,
    SynopMetricEntry* out_entry
);

/* 5. HistoryCallback & CallbackChain */
SynopStatus synop_framework_history_callback_new(SynopHistoryCallbackHandle** out_handle);
void synop_framework_history_callback_free(SynopHistoryCallbackHandle* handle);
SynopStatus synop_framework_history_callback_record_step(
    const SynopHistoryCallbackHandle* handle,
    size_t step,
    double loss,
    const char* const* metric_keys,
    const double* metric_vals,
    size_t metric_count
);
SynopStatus synop_framework_history_callback_step_count(
    const SynopHistoryCallbackHandle* handle,
    size_t* out_count
);
SynopStatus synop_framework_history_callback_step_info_at(
    const SynopHistoryCallbackHandle* handle,
    size_t index,
    size_t* out_step,
    size_t* out_metric_count
);
SynopStatus synop_framework_history_callback_step_metric_at(
    const SynopHistoryCallbackHandle* handle,
    size_t step_index,
    size_t metric_index,
    SynopMetricEntry* out_entry
);
SynopStatus synop_framework_history_callback_sync_count(
    const SynopHistoryCallbackHandle* handle,
    size_t* out_count
);
SynopStatus synop_framework_history_callback_checkpoint_count(
    const SynopHistoryCallbackHandle* handle,
    size_t* out_count
);
SynopStatus synop_framework_callback_chain_new(SynopCallbackChainHandle** out_handle);
void synop_framework_callback_chain_free(SynopCallbackChainHandle* handle);
SynopStatus synop_framework_callback_chain_push_history(
    SynopCallbackChainHandle* chain,
    const SynopHistoryCallbackHandle* history
);
SynopStatus synop_framework_callback_chain_is_empty(
    const SynopCallbackChainHandle* chain,
    bool* out_empty
);
SynopStatus synop_framework_callback_chain_emit_step_end(
    const SynopCallbackChainHandle* chain,
    size_t step,
    double loss,
    const char* const* metric_keys,
    const double* metric_vals,
    size_t metric_count,
    uint32_t* out_action
);
SynopStatus synop_framework_callback_chain_emit_weight_sync(
    const SynopCallbackChainHandle* chain,
    size_t step,
    uint64_t generation,
    uint32_t* out_action
);
SynopStatus synop_framework_callback_chain_emit_checkpoint_saved(
    const SynopCallbackChainHandle* chain,
    size_t step,
    const char* tag_cstr,
    uint32_t* out_action
);

/* 6. StepSummary & TrainRunSummary */
SynopStatus synop_framework_step_summary_new(
    size_t step,
    double loss,
    double grad_norm,
    uint64_t weight_generation,
    const char* const* metric_keys,
    const double* metric_vals,
    size_t metric_count,
    SynopStepSummaryHandle** out_handle
);
void synop_framework_step_summary_free(SynopStepSummaryHandle* handle);
SynopStatus synop_framework_step_summary_info(
    const SynopStepSummaryHandle* handle,
    SynopStepSummaryInfo* out_info
);
SynopStatus synop_framework_step_summary_metric_at(
    const SynopStepSummaryHandle* handle,
    size_t index,
    SynopMetricEntry* out_entry
);
SynopStatus synop_framework_train_run_summary_new(
    size_t total_steps,
    bool stopped_early,
    double final_loss,
    uint64_t final_weight_generation,
    const char* const* metric_keys,
    const double* metric_vals,
    size_t metric_count,
    SynopTrainRunSummaryHandle** out_handle
);
void synop_framework_train_run_summary_free(SynopTrainRunSummaryHandle* handle);
SynopStatus synop_framework_train_run_summary_info(
    const SynopTrainRunSummaryHandle* handle,
    SynopTrainRunSummaryInfo* out_info
);
SynopStatus synop_framework_train_run_summary_metric_at(
    const SynopTrainRunSummaryHandle* handle,
    size_t index,
    SynopMetricEntry* out_entry
);

/* 7. Full 17-Symbol Runtime Catalog */
SynopStatus synop_framework_runtime_catalog(SynopFrameworkCatalog* out_catalog);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_FRAMEWORK_H_ */
