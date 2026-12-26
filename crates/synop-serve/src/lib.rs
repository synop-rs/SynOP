//! # `synop-serve` (Layer 5: Pure Inference Serving Engine — Classes `161`–`169`)
//!
//! Strictly pure inference (ZERO training loops, optimizers, or Layer 6 `synop-framework` imports — INV-5),
//! zero external crates, zero hardcoded CUDA/device branches (runs seamlessly on CPU, RTX 6000 Ada GPU, and OOT devices):
//!
//! - [`core::sched`] (`161`): Pure leaf — `EngineCoreQueue`, `ContinuousBatchScheduler`, 48B `TokenBudgetPlanner`, `PreemptionCoordinator`, `ServeError`
//! - [`core::kv`] (`162`): Real CPU/GPU `DenseTensor`-backed `PagedKvPool` & `KvCacheManager`, RAII `PageLeaseGuard`, 64B `SeqLayerReady`, 48B `KvBlockQuantDesc`, 32B `KvRewindReceipt`
//! - [`core::prefix_radix`] (`163`): Collision-proof 4-tuple `RadixEdgeKey` (with L4 32B `ModalityHash`), `PrefixRadixCache` (OOM prio 8 FIRST), `RadixEvictionGuard`, 64B `PrefixCacheMetrics`
//! - [`core::state_and_online`] (`164`): `PagedStatePool` wrapping L4 `ModelStateSlot`, O(1) CoW `StateSnapshotToken`, `OnlineSequenceStateTable`, `OnlineSubgraphRecSysHook` (L2 `CsrMatrix` + L4)
//! - [`core::decode`] (`165`): Stateless L0 `Philox4x32` sampler, 32x L0 `BitPackedWord` `GrammarBitmaskFsm`, `LogitProcessorChain`, `StopCriteriaEvaluator`, pure-Rust UTF-8 `StreamingDetokenizer`
//! - [`exec::telemetry`] (`168`): Pure `exec/` leaf — 256-bucket `LockFreeHdrHistogram`, Vyukov MPSC `BoundedTelemetryRing` (32B `KvLayerTelemetryRec`), `LiveTelemetrySidecar` (1-load bypass into L3b `synop-inspect`), `ServingSloSnapshot`
//! - [`exec::disagg`] (`166`): Open `KvTransferBackend` SPI + `InProcessKvTransferBackend`, 32B `CoalescedPageRun`, `DisaggregatedKvTransferPort`, peer-isolated `handle_peer_abort`
//! - [`exec::spec_and_lora`] (`167`): `SpeculativeDecodeCoordinator` (L4 Draft/Target + Philox rejection + dual KV/SSM rollback) & `MultiLoraBatchDispatcher` (48B `SgmvSegmentEntry`, 1x frozen base GEMM + heterogeneous LoRA/DoRA/Steering)
//! - [`exec::gov_and_transport`] (`169`): Top-level `ServingEngine` facade, 48B `TenantSlaPolicy` WFQ `AdmissionGovernanceController`, `WeightHotSwapCoordinator` (48B `WeightSwapReceipt`), `ServingTransportPort`, `InMemoryFrameTransport`, 32B `TokenStreamFrame`

pub mod core;
pub mod exec;
pub mod offload_kv;
pub mod speculative_bridge;

pub use crate::offload_kv::{
    LookaheadPrefetchTicket, OffloadPrefetchStats, OffloadedKvPage, OffloadedSparseKvPrefetcher,
    MSA2_OFFLOAD_BLOCK_TOKENS, MSA2_OFFLOAD_HEAD_DIM, MSA2_OFFLOAD_PAGE_BYTES,
};
pub use crate::speculative_bridge::FrontierSpeculativeBridge;

pub use crate::core::decode::{
    compile_action_chunk_fsm, ActionConstraintMode, ByteVocabDetokenizer, CompiledGrammarFsm,
    EpsilonLogitsWarper, EtaLogitsWarper, GrammarBitmaskFsm, GrammarCompiler, JsonSchemaField,
    JsonSchemaNode, LogitProcessor, LogitProcessorChain, NoRepeatNGramLogitsProcessor,
    SampledTokenOutcome, SamplingParams, StatelessTokenSampler, StopCriteriaEvaluator, StopReason,
    StreamingDetokenizer, ToolSchemaDef, TypicalLogitsWarper,
};
pub use crate::core::kv::{
    KvBlockQuantDesc, KvBlockTable, KvCacheManager, KvPageEntry, KvQuantKind, KvRewindReceipt,
    PageLeaseGuard, PageLeaseKind, PagedBlockId, PagedBlockLease, PagedKvBlockTable, PagedKvPool,
    SeqLayerReady,
};
pub use crate::core::prefix_radix::{
    PrefixCacheMetrics, PrefixMatchResult, PrefixRadixCache, RadixEdgeKey, RadixEvictionGuard,
};
pub use crate::core::sched::{
    monotonic_now_ns, AdmissionRequest, AsyncWakeHandle, ContinuousBatchScheduler, DecodeStepItem,
    EngineCoreQueue, PreemptionActionItem, PreemptionCandidate, PreemptionCoordinator,
    PreemptionPolicy, PrefillChunkItem, RemoteKvAdmitItem, ReqId, RequestId, SeqExecPhase, SeqId,
    ServeError, ServeResult, StepSchedulePlan, TokenBudgetPlanner, WaitOutcome,
};
pub use crate::core::state_and_online::{
    HybridSequenceState, OnlineSeqRecord, OnlineSequenceStateTable, OnlineSubgraphRecSysHook,
    PagedStatePool, RecurrentStateKind, StateSlotHandle, StateSnapshotToken,
};
pub use crate::exec::compiled_step::{CompiledServingRunner, ServingPdCoordinator};
pub use crate::exec::cross_loop::{
    CdbStats, CdbStepReport, ContinuousDepthBatcher, CrossLoopBatchScheduler,
    CrossLoopCompactionReport, CrossLoopSchedulerStats, CrossLoopTokenSlot, CrossLoopWave,
    DynamicHaltingCompactor, GpuL2HardwareProfile, HaltDecision, LoopCacheAlignedBatch,
    LoopCacheCycleBatcher, LoopCacheTokenRole, LoopFoldEntry, LoopFoldPlanner, LoopFoldSchedule,
    LoopFoldWave, LoopedExecutionStrategy, LoopedL2Plan, LoopedL2ResidencyPlanner,
    LoopedRooflineInput, LoopedRooflineReport, LoopedTpsRooflineEstimator, LoopedWorkingSetSpec,
    PendingDepthToken,
};
pub use crate::exec::decision::{
    compute_calibration_metrics, evaluate_from_candidate_log_scores, BinaryDecision,
    CalibrationMetrics, CandidateScoreVector, CandidateSuffixTrie, ChoiceDecision,
    DecisionEvalReport, DecisionGateTelemetry, DecisionGateTelemetrySnapshot, DecisionOutput,
    DecisionPrimitive, DecisionRuntime, EscalationDecision, EscalationPolicy, EscalationReason,
    OrdinalScoreDecision, TemperatureScaler, TrieNode,
};
pub use crate::exec::disagg::{
    CoalescedPageRun, DisaggConfig, DisaggError, DisaggRole, DisaggregatedKvTransferPort,
    IDisaggregatedKvTransfer, InFlightKvTransfer, InProcessKvTransferBackend,
    KvLayerTransferRequest, KvTransferBackend, KvTransportKind, PeerAbortReport, TcpKvTelemetry,
    TcpKvTransferBackend, TcpKvTransferServer, VerifiedRemoteSlabGrant,
};
pub use crate::exec::gov_and_transport::{
    AdmissionGovernanceController, InMemoryFrameTransport, ServingEngine, ServingTransportPort,
    TenantSlaPolicy, TokenStreamFrame, WeightHotSwapCoordinator, WeightSwapReceipt,
};
pub use crate::exec::model_binding::{
    BranchDescriptor, CapabilityInvokeOutput, CapabilityInvokeRequest, CapabilityKind,
    CapabilityMetadata, CoWBranchCoordinator, PolicySlotBinding, PolicySlotCoordinator,
    ServingCapabilityProvider, UnifiedRuntimeHub,
};
pub use crate::exec::multimodal_runtime::{
    AcousticFrame, ActionSafetySpec, AsrControllerTelemetry, AsrExecutionMode, AsrFramePushReport,
    AsrStreamSession, AsrVadState, AsyncDualSystemCoordinator, DecoupledVisionPrefillPipeline,
    DiffusionCachePolicy, DiffusionCacheTelemetry, DiffusionStepCacheRuntime, DualSystemTelemetry,
    DualSystemTickOutput, DvDTelemetry, FramePackConfig, FramePackContextCompressor,
    RollingVideoContextStats, RollingVideoKvCache, RtcChunkConfig, System2LatentPlan,
    TdtEmittedToken, UnifiedAsrStreamController, VideoFrameSlot, VisionEncodeTicket,
};
pub use crate::exec::composable_kv::{
    AttentionExecutionMode, BlockSparseConfig, ComposableKvCache, ComposableKvStats,
    DuoHeadProfile, DuoLayerHeadSpec, FastKvTspConfig, KvCompressionCodec, KvPruningPolicy,
    KvScorePoolMode, LayerKvConfig, MlaLatentKvCache, MlaLatentKvStats, OffloadedKvSequence,
    OffloadedMlaSequence, OffloadedRecurrentSequence, RecurrentKvCacheMode, RecurrentLayerState,
    RecurrentSeqSnapshot, RecurrentStatePool, ServingComboSpec, SnapKvConfig,
};
pub use crate::exec::pipeline::{
    AutoregressivePipeline, DenoisingFlowPipeline, DiscreteDiffusionMode,
    DiscreteDiffusionPipeline, EncoderPipeline, EncoderPoolingMode, PipelineKind, PipelineRegistry,
    RealtimeControlPipeline, ServingPipeline, ServingRequest, ServingResponse, WorldRolloutPipeline,
};
pub use crate::exec::serving_attn::{
    DecodeBucketStats, DecodeGraphBucketRunner, DefaultServingAttentionEngine, PagedDecodeRequest,
    ServingAttentionBackend, ServingAttnStrategy,
};
pub use crate::exec::spec_and_lora::{
    MultiLoraBatchDispatcher, SgmvBatchDescriptor, SgmvSegmentEntry, SpecDraftStrategy,
    SpecTreeCandidate, SpecVerifyOutcome, SpeculativeDecodeCoordinator,
};
pub use crate::exec::subcubic_kv::{
    dyadic_eviction_order, CubicFallbackReason, EvictionReceipt, IwStreamDescriptor,
    LayerGroupResidence, SubCubicControllerTelemetry, SubCubicExecutionChoice,
    SubCubicKvControllerConfig, SubCubicKvIwState, SubCubicRooflineParams,
    SubCubicWeightKvController, DEFAULT_SW1_FLOP_FACTOR, DEFAULT_SW2_FLOP_FACTOR,
};
pub use crate::exec::telemetry::{
    BoundedTelemetryRing, KvLayerTelemetryRec, LiveTelemetrySidecar, LockFreeHdrHistogram,
    ServingSloSnapshot, TelemetryConfig,
};
