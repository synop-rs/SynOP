//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 3b Introspection & Forensics
//! (`synop-inspect`, 53/53 `pub use` parity).
//!
//! Exposes read-only non-finite scanning, parameter spectral/distribution/delta geometry,
//! Hessian eigenspectrum & Linear CKA / Orthogonal Procrustes representation similarity,
//! activation Welford + SmoothQuant channel equalization, gradient conflict & SNR analyzers,
//! N-Shadow quantization sensitivity forensics, domain forensics (Attention/MoE/SNN),
//! 4th-order `OnlineWelfordState`, `TelemetryCollector`, `InspectReport`, zero-overhead
//! `ActiveSessionRegistry` / `ProbeSession` / `ProbeSessionStream`, `GradTap`,
//! `ProbeWeaveDirective`, `StepBoundaryMarker`, and `PluginRegistry` behind
//! `crate::firewall::ffi_guard`, `NonNull` / `CStr` / slice validation, fixed-layout
//! `#[repr(C)]` POD structs, and 8-byte opaque RAII handles.

mod types;
mod geometry_probes;
mod grad_quant;
mod telemetry_report;
mod sessions_catalog;

pub use self::types::{
    SynopActivationProbeHandle, SynopActivationStatsInfo, SynopActiveSessionRegistryHandle,
    SynopAttentionForensicsInfo, SynopChannelEqualizationInfo, SynopGradConflictAnalyzerHandle,
    SynopGradConflictInfo, SynopGradSnrAnalyzerHandle, SynopGradSnrInfo, SynopGradTapInfo,
    SynopHessianSpectrumInfo, SynopHwTelemetrySampleInfo, SynopInspectReportHandle,
    SynopInspectRuntimeCatalog, SynopLayerQuantMetricsInfo, SynopLogitEntropyForensicsInfo,
    SynopMoeRoutingForensicsInfo, SynopNonFiniteCounts, SynopOnlineWelfordHandle,
    SynopParamDeltaInfo, SynopParamDistributionInfo, SynopParamSpectralInfo,
    SynopPluginRegistryHandle, SynopPluginSummaryInfo, SynopProbeSessionHandle,
    SynopProbeSessionStreamHandle, SynopProbeStreamRecordInfo, SynopProbeWeaveDirectiveInfo,
    SynopQuantForensicsHandle, SynopQuantPathRecInfo, SynopQuantRecommendationHeader,
    SynopSpikeForensicsInfo, SynopStepBoundaryMarkerInfo, SynopTelemetryCollectorHandle,
};
pub use self::geometry_probes::{
    synop_inspect_activation_probe_channel_equalization,
    synop_inspect_activation_probe_finalize_path, synop_inspect_activation_probe_free,
    synop_inspect_activation_probe_new, synop_inspect_activation_probe_observe,
    synop_inspect_analyze_hessian_matrix, synop_inspect_analyze_param_delta,
    synop_inspect_analyze_param_distribution, synop_inspect_analyze_param_spectral,
    synop_inspect_linear_cka, synop_inspect_orthogonal_procrustes, synop_inspect_scan_non_finite,
};
pub use self::grad_quant::{
    synop_inspect_analyze_attention_weights, synop_inspect_analyze_logit_entropy,
    synop_inspect_analyze_moe_routing, synop_inspect_analyze_spike_rates,
    synop_inspect_grad_conflict_copy_results, synop_inspect_grad_conflict_finalize_task,
    synop_inspect_grad_conflict_free, synop_inspect_grad_conflict_new,
    synop_inspect_grad_conflict_submit, synop_inspect_grad_snr_finalize_path,
    synop_inspect_grad_snr_free, synop_inspect_grad_snr_new, synop_inspect_grad_snr_observe,
    synop_inspect_grad_tap_validate, synop_inspect_quant_forensics_free,
    synop_inspect_quant_forensics_metrics_for, synop_inspect_quant_forensics_new,
    synop_inspect_quant_forensics_observe, synop_inspect_quant_forensics_recommend,
};
pub use self::telemetry_report::{
    synop_inspect_report_count_by_severity, synop_inspect_report_emit_warnings_stderr,
    synop_inspect_report_format_warnings, synop_inspect_report_free,
    synop_inspect_report_has_critical, synop_inspect_report_new, synop_inspect_report_push_finding,
    synop_inspect_telemetry_free, synop_inspect_telemetry_max_peak_bytes,
    synop_inspect_telemetry_new, synop_inspect_telemetry_record, synop_inspect_telemetry_snapshot,
    synop_inspect_welford_count, synop_inspect_welford_excess_kurtosis, synop_inspect_welford_free,
    synop_inspect_welford_l2_norm, synop_inspect_welford_mean, synop_inspect_welford_new,
    synop_inspect_welford_skewness, synop_inspect_welford_std, synop_inspect_welford_update_f32,
    synop_inspect_welford_variance,
};
pub use self::sessions_catalog::{
    synop_inspect_plugin_registry_free, synop_inspect_plugin_registry_new,
    synop_inspect_plugin_registry_summaries, synop_inspect_registry_active_session_count,
    synop_inspect_registry_attach_global, synop_inspect_registry_emit_tap,
    synop_inspect_registry_free, synop_inspect_registry_is_detached,
    synop_inspect_registry_latest_step_boundary, synop_inspect_registry_new,
    synop_inspect_registry_push_step_boundary, synop_inspect_runtime_catalog,
    synop_inspect_session_active_signature_bits, synop_inspect_session_detach,
    synop_inspect_session_free, synop_inspect_session_id, synop_inspect_session_stream,
    synop_inspect_stream_active_signature_bits, synop_inspect_stream_copy_drained_records,
    synop_inspect_stream_drain_records, synop_inspect_stream_dropped_count,
    synop_inspect_stream_free, synop_inspect_stream_is_closed, synop_inspect_stream_publish_record,
    synop_inspect_stream_published_count, synop_inspect_stream_session_id,
};
