//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 5 Pure Inference Serving Engine
//! (`synop-serve`, 122/122 `pub use` parity).
//!
//! Exposes all Layer 5 serving subsystems behind `crate::firewall::ffi_guard`,
//! `NonNull` / `CStr` / slice validation, fixed-layout `#[repr(C)]` POD structs,
//! and 8-byte opaque RAII handles:
//! - Stateless Philox sampling, constrained grammar FSM, logit processor chain, stop criteria,
//!   and streaming UTF-8 byte-vocab detokenizer
//! - Real `DenseTensor`-backed `PagedKvPool`, `KvCacheManager`, and 4-tuple `PrefixRadixCache`
//! - Continuous batching (`ContinuousBatchScheduler`, `TokenBudgetPlanner`, `EngineCoreQueue`),
//!   CUDA-graph decode bucketing (`DecodeGraphBucketRunner`), preemption (`PreemptionCoordinator`),
//!   and WFQ tenant governance (`AdmissionGovernanceController`)
//! - Host-RAM 4 KB FP8 sparse KV offload prefetcher (`OffloadedSparseKvPrefetcher`)
//! - Hybrid SSM/recurrent state pool (`PagedStatePool`), online sequence state table,
//!   and online subgraph RecSys hook (`OnlineSubgraphRecSysHook`)
//! - Lock-free 256-bucket HDR histogram, bounded Vyukov MPSC telemetry ring, and live telemetry sidecar
//! - Disaggregated P/D KV transfer (`DisaggConfig`, `InProcessKvTransferBackend`,
//!   `DisaggregatedKvTransferPort`), zero-copy frame transport (`InMemoryFrameTransport`)
//! - Self-contained serving runtime bundle, weight hot-swap (`WeightHotSwapCoordinator`),
//!   Multi-LoRA SGMV (`MultiLoraBatchDispatcher`), speculative decoding
//!   (`SpeculativeDecodeCoordinator` & `FrontierSpeculativeBridge`), 6-paradigm `PipelineRegistry`,
//!   and top-level `ServingEngine`


mod types;
mod handles;
mod sampling;
mod kv_cache;
mod scheduler;
mod telemetry_disagg;
mod runtime_catalog;
mod decision;

pub use types::{
    SYNOP_SERVE_DISAGG_DECODE, SYNOP_SERVE_DISAGG_HYBRID, SYNOP_SERVE_DISAGG_PREFILL,
    SYNOP_SERVE_ESCALATE_HIGH_ENTROPY, SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION,
    SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE, SYNOP_SERVE_ESCALATE_NARROW_MARGIN,
    SYNOP_SERVE_PIPELINE_AUTOREGRESSIVE, SYNOP_SERVE_PIPELINE_CUSTOM,
    SYNOP_SERVE_PIPELINE_DENOISING_FLOW, SYNOP_SERVE_PIPELINE_DISCRETE_DIFFUSION,
    SYNOP_SERVE_PIPELINE_ENCODER, SYNOP_SERVE_PIPELINE_REALTIME_CONTROL,
    SYNOP_SERVE_PIPELINE_WORLD_ROLLOUT, SYNOP_SERVE_POOLING_CLS, SYNOP_SERVE_POOLING_LAST,
    SYNOP_SERVE_POOLING_MEAN, SYNOP_SERVE_PREEMPT_ADAPTIVE, SYNOP_SERVE_PREEMPT_RECOMPUTE,
    SYNOP_SERVE_PREEMPT_SWAP, SYNOP_SERVE_RECURRENT_KV_LAST_LOOP,
    SYNOP_SERVE_RECURRENT_KV_PER_LOOP, SYNOP_SERVE_STOP_CANCELLED, SYNOP_SERVE_STOP_EOS_TOKEN,
    SYNOP_SERVE_STOP_GRAMMAR_CLOSED, SYNOP_SERVE_STOP_MAX_NEW_TOKENS,
    SYNOP_SERVE_STOP_NOT_STOPPED, SYNOP_SERVE_STOP_PEER_ABORTED,
    SYNOP_SERVE_STOP_SEQUENCE_MATCHED, SynopServeCalibrationMetrics, SynopServeCatalogInfo,
    SynopServeCoalescedPageRun, SynopServeDecisionSummary, SynopServeDecodeBucketStats,
    SynopServeDisaggConfig, SynopServeEscalationResult, SynopServeKvLayerTelemetryRec,
    SynopServeKvQuantDescInfo, SynopServeKvRewindInfo, SynopServeMinMaxUs,
    SynopServeOffloadPrefetchStats, SynopServePreemptionAction, SynopServePreemptionCandidate,
    SynopServePrefixCacheMetrics, SynopServePrefixMatchInfo, SynopServeResponseInfo,
    SynopServeSampledTokenInfo, SynopServeSamplingParams, SynopServeSloSnapshot,
    SynopServeStateSlotHandle, SynopServeStepPlanInfo, SynopServeSubmittedIds,
    SynopServeTokenBudgetPlanner, SynopServeTokenStreamFrame, SynopServeWeightSwapReceipt,
};

pub use handles::{
    SynopServeDecodeBucketRunnerHandle, SynopServeDetokenizerHandle, SynopServeDisaggPortHandle,
    SynopServeEngineHandle, SynopServeFrameTransportHandle, SynopServeFrontierBridgeHandle,
    SynopServeGovernanceHandle, SynopServeGrammarFsmHandle, SynopServeHdrHistogramHandle,
    SynopServeInProcessTransferBackendHandle, SynopServeKvCacheManagerHandle,
    SynopServeKvQuantDescHandle, SynopServeLogitProcessorChainHandle,
    SynopServeMultiLoraDispatcherHandle, SynopServeOffloadPrefetcherHandle,
    SynopServeOnlineStateTableHandle, SynopServePagedKvPoolHandle,
    SynopServePagedStatePoolHandle, SynopServePipelineRegistryHandle,
    SynopServePreemptionCoordHandle, SynopServePrefixRadixCacheHandle,
    SynopServeRecSysHookHandle, SynopServeRuntimeBundleHandle, SynopServeSchedulerHandle,
    SynopServeSpeculativeCoordHandle, SynopServeStopCriteriaHandle,
    SynopServeTelemetryRingHandle, SynopServeTelemetrySidecarHandle,
    SynopServeTokenSamplerHandle, SynopServeWeightHotSwapHandle,
    synop_serve_decode_bucket_runner_free, synop_serve_detokenizer_free,
    synop_serve_disagg_port_free, synop_serve_engine_free, synop_serve_frame_transport_free,
    synop_serve_frontier_bridge_free, synop_serve_governance_free, synop_serve_grammar_fsm_free,
    synop_serve_hdr_histogram_free, synop_serve_inprocess_transfer_backend_free,
    synop_serve_kv_cache_manager_free, synop_serve_kv_quant_desc_free,
    synop_serve_logit_chain_free, synop_serve_multi_lora_dispatcher_free,
    synop_serve_offload_prefetcher_free, synop_serve_online_state_table_free,
    synop_serve_paged_kv_pool_free, synop_serve_paged_state_pool_free,
    synop_serve_pipeline_registry_free, synop_serve_preemption_coord_free,
    synop_serve_prefix_radix_cache_free, synop_serve_recsys_hook_free,
    synop_serve_runtime_bundle_free, synop_serve_scheduler_free,
    synop_serve_speculative_coord_free, synop_serve_stop_criteria_free,
    synop_serve_telemetry_ring_free, synop_serve_telemetry_sidecar_free,
    synop_serve_token_sampler_free, synop_serve_weight_hotswap_free,
};

pub use sampling::{
    synop_serve_apply_no_repeat_ngram, synop_serve_detokenizer_flush,
    synop_serve_detokenizer_new, synop_serve_detokenizer_push_token,
    synop_serve_grammar_fsm_apply_mask, synop_serve_grammar_fsm_from_allowed,
    synop_serve_logit_chain_add_epsilon_warper, synop_serve_logit_chain_add_eta_warper,
    synop_serve_logit_chain_add_no_repeat_ngram, synop_serve_logit_chain_add_typical_warper,
    synop_serve_logit_chain_new, synop_serve_logit_chain_process,
    synop_serve_logit_chain_stage_count, synop_serve_monotonic_now_ns,
    synop_serve_sampling_params_greedy, synop_serve_sampling_params_stochastic,
    synop_serve_sampling_params_validate, synop_serve_stop_criteria_add_sequence,
    synop_serve_stop_criteria_evaluate, synop_serve_stop_criteria_new,
    synop_serve_token_sampler_new, synop_serve_token_sampler_step,
};

pub use kv_cache::{
    synop_serve_kv_cache_allocate_sequence, synop_serve_kv_cache_free_sequence,
    synop_serve_kv_cache_manager_new, synop_serve_kv_cache_manager_stats,
    synop_serve_kv_cache_read_page_tensors, synop_serve_kv_cache_rewind_sequence,
    synop_serve_kv_cache_set_token_len, synop_serve_kv_cache_write_page_tensors,
    synop_serve_kv_quant_desc_dense_f32, synop_serve_kv_quant_desc_info,
    synop_serve_paged_kv_pool_new, synop_serve_paged_kv_pool_stats,
    synop_serve_prefix_radix_cache_new, synop_serve_prefix_radix_insert_pages,
    synop_serve_prefix_radix_match, synop_serve_prefix_radix_metrics,
    synop_serve_recurrent_kv_effective_slots, synop_subcubic_dyadic_eviction_order,
};

pub use scheduler::{
    synop_serve_decode_bucket_mark_captured, synop_serve_decode_bucket_runner_new,
    synop_serve_decode_bucket_select, synop_serve_decode_bucket_snapshot_stats,
    synop_serve_governance_check_and_reserve, synop_serve_governance_fairness_score,
    synop_serve_governance_new, synop_serve_governance_release,
    synop_serve_governance_set_tenant_policy, synop_serve_offload_prefetcher_new,
    synop_serve_offload_prefetcher_offload_block,
    synop_serve_offload_prefetcher_schedule_lookahead, synop_serve_offload_prefetcher_stats,
    synop_serve_online_state_table_new, synop_serve_online_state_table_register,
    synop_serve_online_state_table_remove, synop_serve_paged_state_pool_alloc_ssm,
    synop_serve_paged_state_pool_available, synop_serve_paged_state_pool_cow_snapshot,
    synop_serve_paged_state_pool_free_slot, synop_serve_paged_state_pool_new,
    synop_serve_preemption_coord_new, synop_serve_preemption_plan,
    synop_serve_scheduler_active_sequence_count, synop_serve_scheduler_commit_step_progress,
    synop_serve_scheduler_new, synop_serve_scheduler_plan_next_step,
    synop_serve_scheduler_submit_request, synop_serve_token_budget_planner_default,
};

pub use telemetry_disagg::{
    synop_serve_disagg_coalesce_page_runs, synop_serve_disagg_config_default,
    synop_serve_disagg_port_new, synop_serve_disagg_port_role,
    synop_serve_frame_transport_drain_outbound, synop_serve_frame_transport_inject_token,
    synop_serve_frame_transport_new, synop_serve_frame_transport_push_outbound,
    synop_serve_frontier_bridge_new_mtp, synop_serve_frontier_bridge_strategy,
    synop_serve_hdr_histogram_new, synop_serve_hdr_histogram_percentile_us,
    synop_serve_hdr_histogram_record_us, synop_serve_hdr_histogram_summary,
    synop_serve_inprocess_transfer_backend_new,
    synop_serve_inprocess_transfer_backend_register_peer, synop_serve_recsys_hook_is_cpu,
    synop_serve_recsys_hook_new, synop_serve_telemetry_ring_drain_batch,
    synop_serve_telemetry_ring_new, synop_serve_telemetry_ring_stats,
    synop_serve_telemetry_ring_try_push, synop_serve_telemetry_sidecar_new,
    synop_serve_telemetry_sidecar_record_counters,
    synop_serve_telemetry_sidecar_record_latencies, synop_serve_telemetry_sidecar_snapshot,
};

pub use runtime_catalog::{
    synop_serve_catalog, synop_serve_engine_active_weight_gen,
    synop_serve_engine_graceful_drain, synop_serve_engine_model_id, synop_serve_engine_new,
    synop_serve_engine_slo_snapshot, synop_serve_multi_lora_adapter_count,
    synop_serve_multi_lora_dispatcher_new, synop_serve_pipeline_execute_tensor,
    synop_serve_pipeline_register_autoregressive, synop_serve_pipeline_register_denoising_flow,
    synop_serve_pipeline_register_discrete_diffusion, synop_serve_pipeline_register_encoder,
    synop_serve_pipeline_register_realtime_control, synop_serve_pipeline_register_world_rollout,
    synop_serve_pipeline_registry_new, synop_serve_pipeline_registry_route_count,
    synop_serve_pipeline_registry_route_kind, synop_serve_runtime_bundle_from_json,
    synop_serve_speculative_coord_is_ready, synop_serve_speculative_coord_new,
    synop_serve_weight_hotswap_commit, synop_serve_weight_hotswap_current_gen,
    synop_serve_weight_hotswap_new, synop_serve_weight_hotswap_push_cutover,
    synop_serve_weight_hotswap_rollback,
};

pub use decision::{
    synop_serve_compute_calibration_metrics, synop_serve_evaluate_escalation_gate,
    synop_serve_fit_temperature_newton, synop_serve_score_decision_candidates,
};
