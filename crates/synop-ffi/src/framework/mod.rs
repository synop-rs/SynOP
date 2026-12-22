//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 6 Core Training Framework
//! (`synop-framework::core`, 17/17 `pub use` parity).
//!
//! Exposes `TrainConfig`, `GradAccumController`, `clip_grad_norm_l2`, `MetricMap`,
//! `InMemoryCheckpointStore`, `CheckpointSnapshot`, `HistoryCallback`, `CallbackChain`,
//! `StepSummary`, `TrainRunSummary`, and `framework_runtime_catalog` behind
//! `crate::firewall::ffi_guard`, `NonNull` / `CStr` / slice validation, fixed-layout
//! `#[repr(C)]` POD structs, and 8-byte opaque RAII handles.

mod types;
mod config_metrics;
mod checkpoint;
mod callbacks_summary;
mod diagnostics_cb;

pub use types::{
    SYNOP_CALLBACK_ACTION_CONTINUE, SYNOP_CALLBACK_ACTION_STOP, SynopTrainConfigInfo,
    SynopMetricEntry, SynopCheckpointMetaInfo, SynopStepSummaryInfo, SynopTrainRunSummaryInfo,
    SynopFrameworkCatalog, SynopTrainConfigHandle, SynopGradAccumHandle, SynopMetricMapHandle,
    SynopCheckpointStoreHandle, SynopCheckpointSnapshotHandle, SynopHistoryCallbackHandle,
    SynopCallbackChainHandle, SynopStepSummaryHandle, SynopTrainRunSummaryHandle,
};
pub use config_metrics::{
    synop_framework_train_config_default_info, synop_framework_train_config_new,
    synop_framework_train_config_free, synop_framework_train_config_info,
    synop_framework_train_config_validate, synop_framework_grad_accum_new,
    synop_framework_grad_accum_free, synop_framework_grad_accum_record_micro_step,
    synop_framework_grad_accum_optimizer_step, synop_framework_grad_accum_scale,
    synop_framework_clip_grad_norm_l2, synop_framework_metric_map_new,
    synop_framework_metric_map_free, synop_framework_metric_map_insert,
    synop_framework_metric_map_get, synop_framework_metric_map_len,
    synop_framework_metric_map_entry_at, synop_framework_metric_map_extend_with_prefix,
};
pub use checkpoint::{
    synop_framework_checkpoint_store_new, synop_framework_checkpoint_store_free,
    synop_framework_checkpoint_store_save, synop_framework_checkpoint_store_load,
    synop_framework_checkpoint_store_list_tags_count, synop_framework_checkpoint_store_list_tag_at,
    synop_framework_checkpoint_snapshot_free, synop_framework_checkpoint_snapshot_meta,
    synop_framework_checkpoint_snapshot_param_name_at,
    synop_framework_checkpoint_snapshot_param_copy_at,
    synop_framework_checkpoint_snapshot_metric_at,
};
pub use callbacks_summary::{
    synop_framework_history_callback_new, synop_framework_history_callback_free,
    synop_framework_history_callback_record_step, synop_framework_history_callback_step_count,
    synop_framework_history_callback_step_info_at, synop_framework_history_callback_step_metric_at,
    synop_framework_history_callback_sync_count, synop_framework_history_callback_checkpoint_count,
    synop_framework_callback_chain_new, synop_framework_callback_chain_free,
    synop_framework_callback_chain_push_history, synop_framework_callback_chain_is_empty,
    synop_framework_callback_chain_emit_step_end, synop_framework_callback_chain_emit_weight_sync,
    synop_framework_callback_chain_emit_checkpoint_saved, synop_framework_step_summary_new,
    synop_framework_step_summary_free, synop_framework_step_summary_info,
    synop_framework_step_summary_metric_at, synop_framework_train_run_summary_new,
    synop_framework_train_run_summary_free, synop_framework_train_run_summary_info,
    synop_framework_train_run_summary_metric_at, synop_framework_runtime_catalog,
};
pub use diagnostics_cb::{
    SynopDiagnosticsCallbackHandle, synop_framework_diagnostics_callback_new,
    synop_framework_diagnostics_callback_free, synop_framework_diagnostics_callback_on_step,
    synop_framework_diagnostics_callback_export_latest_json,
    synop_framework_diagnostics_callback_export_latest_html,
};
