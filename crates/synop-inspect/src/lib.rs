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

//! - [`jacobian_lens`]: Exact Jacobi SVD & matrix-free JVP/VJP `JacobianLens`, dynamical isometry
//!   profiles, Hutchinson Frobenius/stable-rank estimation, and directional sensitivity maps
//! - [`grad_checker`]: 4-mode `GradientChecker` (Forward 1st, Central 2nd, Richardson 4th finite
//!   differences, $O(1)$ matrix-free VJP-JVP adjoint test, Hessian symmetry & `gradgradcheck`, determinism)
//! - [`norm_checker`]: Multi-norm `NormChecker` (L1/L2/Linf/RMS/Spectral/StableRank, update-to-weight &
//!   grad-to-weight ratios, adjacent-layer flow ratios, FP8/BF16 headroom, Welford spike alerts)
//! - [`diagnostics`]: Unified `DiagnosticsSuite` & zero-dep RFC 8259 JSON / Markdown / interactive SVG HTML exporters

#![forbid(unsafe_code)]

pub mod diagnostics;
pub mod ext;
pub mod grad_checker;
pub mod jacobian_lens;
pub mod norm_checker;
pub mod numeric_healer;
pub mod param_grad;
pub mod session;
pub mod telemetry_reports;

pub use diagnostics::{
    DiagnosticsSnapshot, DiagnosticsSuite, GradCheckSummary, JacobianLayerSummary,
    NormLayerSummary,
};
pub use ext::{
    analyze_attention_weights, analyze_logit_entropy, analyze_moe_routing, analyze_spike_rates,
    ActivationDistributionProbe, ActivationStatsRecord, AnalyzerPlugin, AnalyzerPluginId,
    AttentionForensics, ChannelEqualizationPlan, CustomQuantMetrics, HessianSpectrumProbe,
    HessianSpectrumReport, LayerQuantMetrics, LogitEntropyConfig, LogitEntropyForensics,
    MoeRoutingForensics, PluginRegistry, QuantPathRecommendation, QuantRecommendationReport,
    QuantSensitivityForensics, RepresentationSimilarityProbe, SpikeForensics,
};
pub use grad_checker::{
    AdjointCheckReport, DeterminismCheckReport, FiniteDiffMethod, GradCheckConfig,
    GradCheckReport, GradientChecker, HessianSymmetryReport,
};
pub use jacobian_lens::{
    DynamicalIsometryProfile, JacobianLens, JacobianLensConfig, JacobianSpectrumReport,
    LayerIsometryRecord, LayerJacobianSpec, LinearMapFn, SensitivityMap,
};
pub use norm_checker::{
    LayerFlowRatio, LayerNormHealth, LayerNormInput, NormCheckReport, NormChecker,
    NormCheckerConfig, TensorNormMetrics, BF16_MIN_NORMAL, FP8_E4M3_MAX_FINITE,
};
pub use numeric_healer::{
    HealReceipt, HealStrategy, NumericHealthAuditor, NumericHealthConfig, TensorHealthAudit,
    WeightHealer,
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
    env_warn_non_finite_enabled, DiagnosticFinding, HwTelemetrySample, InspectReport,
    SeverityLevel, TelemetryCollector,
};
