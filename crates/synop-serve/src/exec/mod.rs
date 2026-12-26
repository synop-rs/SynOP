//! Layer 5 Serving Execution & Governance (`166`–`169`):
//! - [`telemetry`] (`168`): Pure `exec/` leaf — 256-bucket `LockFreeHdrHistogram`, Vyukov MPSC `BoundedTelemetryRing` (32B `KvLayerTelemetryRec`), `LiveTelemetrySidecar` (1-load bypass into L3b `synop-inspect`), `ServingSloSnapshot`
//! - [`disagg`] (`166`): Open `KvTransferBackend` SPI + `DisaggregatedKvTransferPort`, 32B `CoalescedPageRun`, dual-side `PageLeaseGuard`, 64B `SeqLayerReady` CQ delivery, peer-isolated `handle_peer_abort`
//! - [`spec_and_lora`] (`167`): `SpeculativeDecodeCoordinator` (real L4 Draft/Target execution + Philox rejection + dual KV/SSM rollback) & `MultiLoraBatchDispatcher` (48B `SgmvSegmentEntry`, 1x frozen base GEMM + multi-tenant LoRA/DoRA/Steering on CPU/GPU)
//! - [`gov_and_transport`] (`169`): Top-level `ServingEngine` facade, 48B `TenantSlaPolicy` WFQ `AdmissionGovernanceController`, `WeightHotSwapCoordinator` (48B `WeightSwapReceipt`), `ServingTransportPort` & 32B `TokenStreamFrame`
//! - [`decision`]: Model-agnostic calibrated decision runtime (`CandidateSuffixTrie`, `DecisionPrimitive`, `CalibrationMetrics`, `TemperatureScaler`, `EscalationPolicy`, `DecisionRuntime`)
//! - [`cross_loop`]: 4-Pillar Hardware-Aware Looped Transformer TPS Acceleration Engine (`LoopedL2ResidencyPlanner`, `CrossLoopBatchScheduler`, `ContinuousDepthBatcher`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `LoopedTpsRooflineEstimator`)
//! - [`multimodal_runtime`]: Phase 2 Multimodal, Looped Diffusion, Intern DvD, Physical AI Dual-System + RTC, and Unified Streaming ASR runtime (`RollingVideoKvCache`, `DiffusionStepCacheRuntime`, `DecoupledVisionPrefillPipeline`, `AsyncDualSystemCoordinator`, `UnifiedAsrStreamController`)
//! - [`subcubic_kv`]: SubCubic-LLM Pillar 4 — Weight Input-Sum ($I^W$) caching, 4-state KV↔$I^W$ dynamic memory FSM, dyadic eviction order, and roofline Cubic Cut-Off (`SubCubicWeightKvController`, `SubCubicKvIwState`, `dyadic_eviction_order`, `SubCubicRooflineParams`, `SubCubicExecutionChoice`)

pub mod compiled_step;
pub mod composable_kv;
pub mod cross_loop;
pub mod decision;
pub mod disagg;
pub mod gov_and_transport;
pub mod model_binding;
pub mod multimodal_runtime;
pub mod pipeline;
pub mod serving_attn;
pub mod spec_and_lora;
pub mod subcubic_kv;
pub mod telemetry;

pub use disagg::{TcpKvTelemetry, TcpKvTransferBackend, TcpKvTransferServer};
pub use subcubic_kv::{
    dyadic_eviction_order, CubicFallbackReason, EvictionReceipt, IwStreamDescriptor,
    LayerGroupResidence, SubCubicControllerTelemetry, SubCubicExecutionChoice,
    SubCubicKvControllerConfig, SubCubicKvIwState, SubCubicRooflineParams,
    SubCubicWeightKvController, DEFAULT_SW1_FLOP_FACTOR, DEFAULT_SW2_FLOP_FACTOR,
};
