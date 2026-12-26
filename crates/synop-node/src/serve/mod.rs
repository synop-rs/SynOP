//! Layer 5 (`synop-serve`) Node-API v9 bindings (100% Rust `pub use` & Python parity):
//! - Batch-invariant stateless Philox sampler (`NativeSamplingParams`, `NativeStatelessTokenSampler`,
//!   `NativeStopCriteriaEvaluator`, `NativeLogitProcessorChain`, `serve_apply_no_repeat_ngram`,
//!   `NativeGrammarBitmaskFsm`, `NativeByteVocabDetokenizer`)
//! - Paged KV-cache pool, `NativeKvCacheManager` & 4-tuple isolated `NativePrefixRadixCache`
//! - `NativeContinuousBatchScheduler`, `NativeTokenBudgetPlanner`, `NativeDecodeGraphBucketRunner`
//! - `NativePagedStatePool`, `NativeOnlineSequenceStateTable`, `NativeOnlineSubgraphRecSysHook`
//! - `NativePreemptionCoordinator`, `NativeAdmissionGovernanceController`, `NativeOffloadedSparseKvPrefetcher`
//! - Lock-free 256-bucket HDR histogram (`NativeLockFreeHdrHistogram`), `NativeLiveTelemetrySidecar`,
//!   & `NativeBoundedTelemetryRing`
//! - Disaggregated P/D KV transfer (`NativeDisaggConfig`, `NativeInProcessKvTransferBackend`,
//!   `NativeDisaggregatedKvTransferPort`)
//! - Hot-swap weights, Multi-LoRA SGMV, Speculative decoding & Frontier bridge
//!   (`NativeWeightHotSwapCoordinator`, `NativeMultiLoraBatchDispatcher`,
//!   `NativeSpeculativeDecodeCoordinator`, `NativeFrontierSpeculativeBridge`)
//! - Zero-copy wire transport, 6-paradigm `NativePipelineRegistry`, top-level `NativeServingEngine`,
//!   & `serve_enum_catalog`

mod sampling;
mod kv_cache;
mod scheduler;
mod disagg_spec;
mod engine_catalog;
mod decision;

pub use sampling::{
    serve_monotonic_now_ns, NativeSamplingParams, NativeStopCriteriaEvaluator, SampledTokenInfo,
    NativeStatelessTokenSampler, serve_apply_no_repeat_ngram, GrammarMaskResult,
    NativeGrammarBitmaskFsm,
};
pub use kv_cache::{
    NativeKvBlockQuantDesc, NativePagedKvPool, PrefixMatchInfo, PrefixCacheMetricsInfo,
    NativePrefixRadixCache, KvRewindInfo, NativeKvCacheManager,
    serve_recurrent_kv_effective_slots, serve_subcubic_dyadic_eviction_order,
};
pub use scheduler::{
    SubmittedIds, StepPlanInfo, NativeTokenBudgetPlanner, NativeContinuousBatchScheduler,
    DecodeBucketStatsInfo, NativeDecodeGraphBucketRunner, NativeByteVocabDetokenizer,
    NativeAdmissionGovernanceController, OffloadPrefetchStatsInfo,
    NativeOffloadedSparseKvPrefetcher, NativeStateSlotHandle, NativePagedStatePool,
    PreemptionCandidateInput, PreemptionPlanResult, NativePreemptionCoordinator, MinMaxUsInfo,
    NativeLockFreeHdrHistogram, ServingSloSnapshotInfo, NativeLiveTelemetrySidecar,
};
pub use disagg_spec::{
    NativeLogitProcessorChain, NativeOnlineSequenceStateTable, NativeDisaggConfig,
    NativeInProcessKvTransferBackend, CoalescedPageRunInfo, NativeDisaggregatedKvTransferPort,
    WeightSwapReceiptInfo, NativeWeightHotSwapCoordinator, NativeMultiLoraBatchDispatcher,
    NativeSpeculativeDecodeCoordinator, NativeFrontierSpeculativeBridge, TokenStreamFrameInfo,
    NativeInMemoryFrameTransport, NativeOnlineSubgraphRecSysHook,
};
pub use engine_catalog::{
    ServingResponseInfo, NativePipelineRegistry, NativeServingEngine, KvLayerTelemetryRecInfo,
    NativeBoundedTelemetryRing, ServeEnumCatalogInfo, serve_enum_catalog,
};
pub use decision::{
    DecisionScoreInfo, CalibrationMetricsInfo, EscalationGateResult,
    serve_score_decision_candidates, serve_compute_calibration_metrics,
    serve_fit_temperature_newton, serve_evaluate_escalation_gate,
};
