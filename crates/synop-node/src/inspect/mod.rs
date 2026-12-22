//! Layer 3b (`synop-inspect`) Node-API v9 bindings:
//! - Non-finite scanner (`inspect_scan_non_finite`)
//! - Parameter spectral, distribution, and snapshot-delta geometry
//! - Hessian eigenspectrum & representation similarity (`inspect_linear_cka`, `inspect_orthogonal_procrustes`)
//! - Activation Welford + SmoothQuant channel equalization (`NativeActivationDistributionProbe`,
//!   `inspect_compute_channel_equalization`)
//! - Gradient conflict, SNR & gradient tap (`NativeGradConflictAnalyzer`,
//!   `NativeGradScaleAndSnrAnalyzer`, `NativeGradTap`)
//! - N-Shadow quantization sensitivity forensics (`NativeQuantSensitivityForensics`,
//!   `inspect_recommend_precision_map`)
//! - Domain forensics (`inspect_analyze_attention_weights`, `inspect_analyze_moe_routing`,
//!   `inspect_analyze_spike_rates`)
//! - Streaming telemetry, plugins & live probe session registry (`NativeOnlineWelfordState`,
//!   `NativeTelemetryCollector`, `NativeInspectReport`, `NativeProbeWeaveDirective`,
//!   `NativeProbeSessionStream`, `NativeProbeSession`, `NativeActiveSessionRegistry`,
//!   `NativePluginRegistry`)
//! - Runtime capability catalog (`inspect_runtime_catalog`)

mod analysis;
mod forensics;
mod session;

pub use analysis::{
    NonFiniteCounts,
    inspect_scan_non_finite,
    ParamSpectralInfo,
    inspect_analyze_param_spectral,
    ParamDistributionInfo,
    inspect_analyze_param_distribution,
    ParamDeltaInfo,
    inspect_analyze_param_delta,
    HessianSpectrumInfo,
    inspect_analyze_hessian_matrix,
    inspect_linear_cka,
    inspect_orthogonal_procrustes,
    ActivationStatsInfo,
    ChannelEqualizationInfo,
    NativeActivationDistributionProbe,
    GradConflictInfo,
    NativeGradConflictAnalyzer,
    GradSnrInfo,
    NativeGradScaleAndSnrAnalyzer,
    LayerQuantMetricsInfo,
    QuantPathRecInfo,
    QuantRecommendationInfo,
    NativeQuantSensitivityForensics,
};
pub use forensics::{
    AttentionForensicsInfo,
    inspect_analyze_attention_weights,
    MoeRoutingForensicsInfo,
    inspect_analyze_moe_routing,
    SpikeForensicsInfo,
    inspect_analyze_spike_rates,
    LogitEntropyForensicsInfo,
    inspect_analyze_logit_entropy,
    NativeOnlineWelfordState,
    HwTelemetrySampleInfo,
    NativeTelemetryCollector,
    NativeInspectReport,
    NativeProbeWeaveDirective,
    ProbeStreamRecordInfo,
    NativeProbeSessionStream,
};
pub use session::{
    NativeProbeSession,
    NativeActiveSessionRegistry,
    PluginSummaryInfo,
    NativePluginRegistry,
    NativeGradTap,
    inspect_compute_channel_equalization,
    inspect_recommend_precision_map,
    InspectRuntimeCatalog,
    inspect_runtime_catalog,
};
