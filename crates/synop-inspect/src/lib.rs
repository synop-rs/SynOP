//! # `synop-inspect` (Layer 3b: Zero-Overhead General Introspection & Forensics — Classes `142`–`154`)
//!
//! Strictly downward DAG (`0` upward dep on `synop-model`, `0` external crates):
//! - [`session`] (`142`–`145`): Zero-cost `ActiveSessionRegistry` (1-load 0.0% bypass), RAII `ProbeSession`,
//!   0-unsafe 32B Seqlock `StepBoundaryMarker`, bounded drop-on-full `ProbeSessionStream`, 4th-order `OnlineWelfordState`
//! - [`telemetry_reports`] (`146`–`148`): 48B `HwTelemetrySample`, `TelemetryCollector`, `InspectReport`
//! - [`param_grad`] (`149`–`150`): 64B `ParamGeometryConfig`, `ParamMatrixSpectralAnalyzer` (ESD/MP/Hill-alpha),
//!   `ParamDistributionAnalyzer`, `ParamSnapshotDeltaAnalyzer` (principal angles), 32B `GradTap`,
//!   `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, INV-5 read-only `scan_non_finite`
//! - [`ext`] (`151`–`154`): `HessianSpectrumProbe`, `ActivationDistributionProbe` + SmoothQuant `ChannelEqualizationPlan`,
//!   `RepresentationSimilarityProbe` (Linear CKA & Orthogonal Procrustes), `QuantSensitivityForensics`
//!   (N-Shadow O(1) SQNR across all 26 `QuantScheme`s), Domain Forensics (Attention/MoE/SNN), `AnalyzerPlugin`

#![forbid(unsafe_code)]

pub mod ext;
pub mod param_grad;
pub mod session;
pub mod telemetry_reports;

pub use ext::{
    analyze_attention_weights, analyze_moe_routing, analyze_spike_rates, ActivationDistributionProbe,
    ActivationStatsRecord, AnalyzerPlugin, AnalyzerPluginId, AttentionForensics,
    ChannelEqualizationPlan, CustomQuantMetrics, HessianSpectrumProbe, HessianSpectrumReport,
    LayerQuantMetrics, MoeRoutingForensics, PluginRegistry, QuantPathRecommendation,
    QuantRecommendationReport, QuantSensitivityForensics, RepresentationSimilarityProbe,
    SpikeForensics,
};
pub use param_grad::{
    scan_non_finite, GradConflictAnalyzer, GradConflictMetrics, GradScaleAndSnrAnalyzer,
    GradSnrMetrics, GradTap, ParamDeltaMetrics, ParamDistributionAnalyzer,
    ParamDistributionMetrics, ParamGeometryConfig, ParamMatrixSpectralAnalyzer,
    ParamSnapshotDeltaAnalyzer, ParamSpectralMetrics,
};
pub use session::{
    ActiveProbeSignature, ActiveSessionRegistry, GradSyncStage, InspectError, InspectResult,
    OnlineWelfordState, ProbePointKind, ProbeSession, ProbeSessionId, ProbeSessionStream,
    ProbeStreamRecord, ProbeTapSink, ProbeWeaveDirective, ProbeWeavePlan, StepBoundaryMarker,
};
pub use telemetry_reports::{
    DiagnosticFinding, HwTelemetrySample, InspectReport, SeverityLevel, TelemetryCollector,
};
