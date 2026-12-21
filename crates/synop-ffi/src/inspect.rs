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

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::sync::{Arc, Mutex};

use synop_inspect::{
    analyze_attention_weights as rust_analyze_attention_weights,
    analyze_logit_entropy as rust_analyze_logit_entropy,
    analyze_moe_routing as rust_analyze_moe_routing,
    analyze_spike_rates as rust_analyze_spike_rates, scan_non_finite as rust_scan_non_finite,
    ActivationDistributionProbe, ActivationStatsRecord, ActiveProbeSignature,
    ActiveSessionRegistry, AnalyzerPlugin, AnalyzerPluginId, AttentionForensics,
    ChannelEqualizationPlan, CustomQuantMetrics, DiagnosticFinding, GradConflictAnalyzer,
    GradConflictMetrics, GradScaleAndSnrAnalyzer, GradSnrMetrics, GradSyncStage, GradTap,
    HessianSpectrumProbe, HessianSpectrumReport, HwTelemetrySample, InspectError, InspectReport,
    InspectResult, LayerQuantMetrics, LogitEntropyConfig, LogitEntropyForensics,
    MoeRoutingForensics, OnlineWelfordState, ParamDeltaMetrics, ParamDistributionAnalyzer,
    ParamDistributionMetrics, ParamGeometryConfig, ParamMatrixSpectralAnalyzer,
    ParamSnapshotDeltaAnalyzer, ParamSpectralMetrics, PluginRegistry, ProbePointKind, ProbeSession,
    ProbeSessionId, ProbeSessionStream, ProbeStreamRecord, ProbeTapSink, ProbeWeaveDirective,
    ProbeWeavePlan, QuantPathRecommendation, QuantRecommendationReport, QuantSensitivityForensics,
    RepresentationSimilarityProbe, SeverityLevel, SpikeForensics, StepBoundaryMarker,
    TelemetryCollector,
};
use synop_tensor::{DenseLinearOperator, Tensor as L2Tensor};

use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut, FfiResult,
    SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};
use crate::foundation::{parse_dtype, parse_quant_scheme};
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn map_inspect_err(e: InspectError) -> (SynopStatus, String) {
    match e {
        InspectError::InvalidArgument(_)
        | InspectError::InvalidArgumentDetail(_)
        | InspectError::EmptyObservation(_)
        | InspectError::ExplicitDequantRequired { .. }
        | InspectError::SessionLimitExceeded { .. } => (SYNOP_ERR_INVALID_ARG, e.to_string()),
        InspectError::Compute(_) | InspectError::Tensor(_) => (SYNOP_ERR_COMPUTE, e.to_string()),
    }
}

#[inline]
fn to_l2(h: &SynopTensorHandle) -> L2Tensor {
    L2Tensor::from_dense(h.as_dense().clone())
}

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
    let mut buf = [0u8; N];
    if N == 0 {
        return buf;
    }
    let mut copy_len = s.len().min(N - 1);
    while copy_len > 0 && !s.is_char_boundary(copy_len) {
        copy_len -= 1;
    }
    buf[..copy_len].copy_from_slice(&s.as_bytes()[..copy_len]);
    buf[copy_len] = 0;
    buf
}

#[inline]
fn parse_grad_stage_tag(tag: u8) -> FfiResult<GradSyncStage> {
    match tag {
        0 => Ok(GradSyncStage::PreSync),
        1 => Ok(GradSyncStage::PostSync),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown GradSyncStage tag {other} (expected 0=PreSync, 1=PostSync)"),
        )),
    }
}

#[inline]
fn parse_severity_tag(tag: u8) -> FfiResult<SeverityLevel> {
    match tag {
        0 => Ok(SeverityLevel::Info),
        1 => Ok(SeverityLevel::Warn),
        2 => Ok(SeverityLevel::Critical),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown SeverityLevel tag {other} (expected 0=Info, 1=Warn, 2=Critical)"),
        )),
    }
}

#[inline]
fn parse_probe_point_kind_tag(tag: u8) -> FfiResult<ProbePointKind> {
    match tag {
        0 => Ok(ProbePointKind::Forward),
        1 => Ok(ProbePointKind::BackwardPreSync),
        2 => Ok(ProbePointKind::BackwardPostSync),
        3 => Ok(ProbePointKind::ParamSnapshot),
        4 => Ok(ProbePointKind::StepBoundary),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown ProbePointKind tag {other} (expected 0..=4)"),
        )),
    }
}

#[inline]
fn probe_point_kind_to_tag(k: ProbePointKind) -> u8 {
    match k {
        ProbePointKind::Forward => 0,
        ProbePointKind::BackwardPreSync => 1,
        ProbePointKind::BackwardPostSync => 2,
        ProbePointKind::ParamSnapshot => 3,
        ProbePointKind::StepBoundary => 4,
    }
}

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD output of `scan_non_finite` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNonFiniteCounts {
    pub nan_count: u64,
    pub inf_count: u64,
}

/// C99 POD parameter matrix spectral metrics (`88` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopParamSpectralInfo {
    pub sigma_max: f64,
    pub sigma_min: f64,
    pub condition_number: f64,
    pub frobenius_norm: f64,
    pub stable_rank: f64,
    pub effective_rank: f64,
    pub orthogonality_error: f64,
    pub heavy_tail_alpha: f64,
    pub mp_lambda_plus: f64,
    pub path_id: u32,
    pub rows: u32,
    pub cols: u32,
    pub mp_outlier_count: u32,
}

/// C99 POD parameter distribution metrics (`88` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopParamDistributionInfo {
    pub numel: u64,
    pub non_finite_count: u64,
    pub mean: f64,
    pub std_dev: f64,
    pub skewness: f64,
    pub excess_kurtosis: f64,
    pub l1_norm: f64,
    pub l2_norm: f64,
    pub linf_norm: f64,
    pub near_zero_ratio: f64,
    pub path_id: u32,
    pub dead_channels: u32,
}

/// C99 POD parameter snapshot delta metrics (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopParamDeltaInfo {
    pub step_a: u64,
    pub step_b: u64,
    pub delta_fro_norm: f64,
    pub relative_update_ratio: f64,
    pub cosine_similarity: f64,
    pub path_id: u32,
    pub angle_count: u32,
}

/// C99 POD Hessian eigenspectrum summary (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopHessianSpectrumInfo {
    pub sharpness_lambda_max: f64,
    pub hutchinson_trace: f64,
    pub negative_curvature_count: u32,
    pub eigenvalue_count: u32,
}

/// C99 POD activation statistics summary (`64` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopActivationStatsInfo {
    pub count: u64,
    pub non_finite_count: u64,
    pub mean: f64,
    pub std_dev: f64,
    pub min_val: f64,
    pub max_val: f64,
    pub outlier_ratio: f64,
    pub path_id: u32,
    pub _pad0: u32,
}

/// C99 POD SmoothQuant channel equalization header (`24` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopChannelEqualizationInfo {
    pub path_id: u32,
    pub guarded_zero_channels: u32,
    pub scale_count: u32,
    pub migration_alpha: f32,
    pub eps_guard: f32,
    pub _pad0: u32,
}

/// C99 POD pairwise gradient conflict metric (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopGradConflictInfo {
    pub cosine_similarity: f64,
    pub lhs_path_id: u32,
    pub rhs_path_id: u32,
    pub is_conflicting: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD streaming gradient SNR metric (`40` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopGradSnrInfo {
    pub mean_grad_l2: f64,
    pub noise_std_l2: f64,
    pub snr: f64,
    pub update_to_weight_ratio: f64,
    pub path_id: u32,
    pub sample_count: u32,
}

/// C99 POD per-layer N-Shadow quantization SQNR metric (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopLayerQuantMetricsInfo {
    pub sqnr_db: f64,
    pub max_abs_err: f64,
    pub signal_energy: f64,
    pub noise_energy: f64,
    pub sample_count: u64,
    pub path_id: u32,
    pub _pad0: u32,
}

/// C99 POD per-path precision recommendation (`80` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopQuantPathRecInfo {
    pub measured_sqnr_db: f64,
    pub path_id: u32,
    pub _pad0: u32,
    pub recommended_format: [u8; 64],
}

/// C99 POD header for `QuantRecommendationReport` (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopQuantRecommendationHeader {
    pub report_epoch: u64,
    pub fingerprint: u64,
    pub min_safe_sqnr_db: f64,
    pub recommendation_count: u32,
    pub _pad0: u32,
}

/// C99 POD attention weight forensics (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopAttentionForensicsInfo {
    pub mean_entropy_nats: f64,
    pub sink_token_mass_pos0: f64,
    pub collapsed_head_count: u32,
    pub _pad0: u32,
}

/// C99 POD MoE routing load-balance forensics (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopMoeRoutingForensicsInfo {
    pub load_cv: f64,
    pub gini_coefficient: f64,
    pub num_experts: u32,
    pub dead_expert_count: u32,
}

/// C99 POD SNN spike-rate forensics (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopSpikeForensicsInfo {
    pub mean_firing_rate: f64,
    pub silent_neuron_ratio: f64,
    pub saturated_neuron_ratio: f64,
}

/// C99 POD LLM output-logit Shannon entropy & overflow forensics (`120` bytes, `align(8)`, 0-pad).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopLogitEntropyForensicsInfo {
    pub mean_entropy_nats: f64,
    pub min_entropy_nats: f64,
    pub max_entropy_nats: f64,
    pub normalized_entropy: f64,
    pub perplexity: f64,
    pub mean_top1_prob: f64,
    pub mean_top1_top2_margin: f64,
    pub max_abs_logit: f64,
    pub z_loss_mean: f64,
    pub non_finite_count: u64,
    pub overflow_risk_positions: u64,
    pub low_entropy_positions: u64,
    pub high_entropy_positions: u64,
    pub num_positions: u64,
    pub vocab_size: u64,
}

/// C99 POD hardware telemetry sample (`40` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopHwTelemetrySampleInfo {
    pub timestamp_ns: u64,
    pub allocated_bytes: u64,
    pub peak_bytes: u64,
    pub kernel_launches: u64,
    pub elapsed_us: u64,
}

/// C99 POD `ProbeWeaveDirective` (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopProbeWeaveDirectiveInfo {
    pub field_mask: u64,
    pub sink_tag: u64,
    pub target_path_id: u32,
    pub directive_id: u32,
    pub sample_every_n: u16,
    pub point_kind: u8,
    pub flags: u8,
    pub _pad0: [u8; 4],
}

/// C99 POD `GradTap` descriptor (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopGradTapInfo {
    pub field_mask: u64,
    pub sink_tag: u64,
    pub grad_path_id: u32,
    pub ir_anchor_node: u32,
    pub directive_id: u32,
    pub stage: u8,
    pub capture_tier: u8,
    pub tap_flags: u16,
}

/// C99 POD bounded streaming telemetry record (`88` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopProbeStreamRecordInfo {
    pub seq: u64,
    pub step_index: u64,
    pub sink_tag: u64,
    pub non_finite_count: u64,
    pub mean: f64,
    pub std_dev: f64,
    pub l2_norm: f64,
    pub min_val: f64,
    pub max_val: f64,
    pub path_id: u32,
    pub payload_bytes: u32,
    pub point_kind: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD 32-byte Seqlock `StepBoundaryMarker` (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopStepBoundaryMarkerInfo {
    pub step_index: u64,
    pub micro_batch_idx: u64,
    pub epoch: u64,
    pub flags: u64,
}

/// C99 POD analyzer plugin summary (`192` bytes, `align(1)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopPluginSummaryInfo {
    pub name: [u8; 64],
    pub description: [u8; 128],
}

/// C99 POD Layer 3b introspection capability catalog (`24` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopInspectRuntimeCatalog {
    pub exported_symbol_count: u32,
    pub grad_tap_bytes: u32,
    pub probe_weave_directive_bytes: u32,
    pub step_boundary_marker_bytes: u32,
    pub hw_telemetry_sample_bytes: u32,
    pub param_geometry_config_bytes: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopNonFiniteCounts>() == 16);
    assert!(!core::mem::needs_drop::<SynopNonFiniteCounts>());
    assert!(core::mem::size_of::<SynopParamSpectralInfo>() == 88);
    assert!(!core::mem::needs_drop::<SynopParamSpectralInfo>());
    assert!(core::mem::size_of::<SynopParamDistributionInfo>() == 88);
    assert!(!core::mem::needs_drop::<SynopParamDistributionInfo>());
    assert!(core::mem::size_of::<SynopParamDeltaInfo>() == 48);
    assert!(!core::mem::needs_drop::<SynopParamDeltaInfo>());
    assert!(core::mem::size_of::<SynopHessianSpectrumInfo>() == 24);
    assert!(!core::mem::needs_drop::<SynopHessianSpectrumInfo>());
    assert!(core::mem::size_of::<SynopActivationStatsInfo>() == 64);
    assert!(!core::mem::needs_drop::<SynopActivationStatsInfo>());
    assert!(core::mem::size_of::<SynopChannelEqualizationInfo>() == 24);
    assert!(!core::mem::needs_drop::<SynopChannelEqualizationInfo>());
    assert!(core::mem::size_of::<SynopGradConflictInfo>() == 24);
    assert!(!core::mem::needs_drop::<SynopGradConflictInfo>());
    assert!(core::mem::size_of::<SynopGradSnrInfo>() == 40);
    assert!(!core::mem::needs_drop::<SynopGradSnrInfo>());
    assert!(core::mem::size_of::<SynopLayerQuantMetricsInfo>() == 48);
    assert!(!core::mem::needs_drop::<SynopLayerQuantMetricsInfo>());
    assert!(core::mem::size_of::<SynopQuantPathRecInfo>() == 80);
    assert!(!core::mem::needs_drop::<SynopQuantPathRecInfo>());
    assert!(core::mem::size_of::<SynopQuantRecommendationHeader>() == 32);
    assert!(!core::mem::needs_drop::<SynopQuantRecommendationHeader>());
    assert!(core::mem::size_of::<SynopAttentionForensicsInfo>() == 24);
    assert!(!core::mem::needs_drop::<SynopAttentionForensicsInfo>());
    assert!(core::mem::size_of::<SynopMoeRoutingForensicsInfo>() == 24);
    assert!(!core::mem::needs_drop::<SynopMoeRoutingForensicsInfo>());
    assert!(core::mem::size_of::<SynopSpikeForensicsInfo>() == 24);
    assert!(!core::mem::needs_drop::<SynopSpikeForensicsInfo>());
    assert!(core::mem::size_of::<SynopLogitEntropyForensicsInfo>() == 120);
    assert!(!core::mem::needs_drop::<SynopLogitEntropyForensicsInfo>());
    assert!(core::mem::size_of::<SynopHwTelemetrySampleInfo>() == 40);
    assert!(!core::mem::needs_drop::<SynopHwTelemetrySampleInfo>());
    assert!(core::mem::size_of::<SynopProbeWeaveDirectiveInfo>() == 32);
    assert!(!core::mem::needs_drop::<SynopProbeWeaveDirectiveInfo>());
    assert!(core::mem::size_of::<SynopGradTapInfo>() == 32);
    assert!(!core::mem::needs_drop::<SynopGradTapInfo>());
    assert!(core::mem::size_of::<SynopProbeStreamRecordInfo>() == 88);
    assert!(!core::mem::needs_drop::<SynopProbeStreamRecordInfo>());
    assert!(core::mem::size_of::<SynopStepBoundaryMarkerInfo>() == 32);
    assert!(!core::mem::needs_drop::<SynopStepBoundaryMarkerInfo>());
    assert!(core::mem::size_of::<SynopPluginSummaryInfo>() == 192);
    assert!(!core::mem::needs_drop::<SynopPluginSummaryInfo>());
    assert!(core::mem::size_of::<SynopInspectRuntimeCatalog>() == 24);
    assert!(!core::mem::needs_drop::<SynopInspectRuntimeCatalog>());
};

// ============================================================================
// Opaque 8-Byte RAII Handles
// ============================================================================

/// Opaque 8-byte C handle owning an `ActivationDistributionProbe`.
pub struct SynopActivationProbeHandle {
    inner: ActivationDistributionProbe,
}

impl SynopActivationProbeHandle {
    fn into_raw(inner: ActivationDistributionProbe) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `GradConflictAnalyzer` + last finalized conflict batch.
pub struct SynopGradConflictAnalyzerHandle {
    inner: GradConflictAnalyzer,
    last_results: Mutex<Vec<GradConflictMetrics>>,
}

impl SynopGradConflictAnalyzerHandle {
    fn into_raw(inner: GradConflictAnalyzer) -> *mut Self {
        Box::into_raw(Box::new(Self {
            inner,
            last_results: Mutex::new(Vec::new()),
        }))
    }
}

/// Opaque 8-byte C handle owning a `GradScaleAndSnrAnalyzer`.
pub struct SynopGradSnrAnalyzerHandle {
    inner: GradScaleAndSnrAnalyzer,
}

impl SynopGradSnrAnalyzerHandle {
    fn into_raw(inner: GradScaleAndSnrAnalyzer) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `QuantSensitivityForensics` engine.
pub struct SynopQuantForensicsHandle {
    inner: QuantSensitivityForensics,
}

impl SynopQuantForensicsHandle {
    fn into_raw(inner: QuantSensitivityForensics) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning an `OnlineWelfordState`.
pub struct SynopOnlineWelfordHandle {
    inner: OnlineWelfordState,
}

impl SynopOnlineWelfordHandle {
    fn into_raw(inner: OnlineWelfordState) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `TelemetryCollector`.
pub struct SynopTelemetryCollectorHandle {
    inner: TelemetryCollector,
}

impl SynopTelemetryCollectorHandle {
    fn into_raw(inner: TelemetryCollector) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning an `InspectReport`.
pub struct SynopInspectReportHandle {
    inner: InspectReport,
}

impl SynopInspectReportHandle {
    fn into_raw(inner: InspectReport) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning an `Arc<ProbeSessionStream>` + drained staging buffer.
pub struct SynopProbeSessionStreamHandle {
    inner: Arc<ProbeSessionStream>,
    last_drained: Mutex<Vec<ProbeStreamRecord>>,
}

impl SynopProbeSessionStreamHandle {
    fn into_raw(inner: Arc<ProbeSessionStream>) -> *mut Self {
        Box::into_raw(Box::new(Self {
            inner,
            last_drained: Mutex::new(Vec::new()),
        }))
    }
}

/// Opaque 8-byte C handle owning an RAII `ProbeSession`.
pub struct SynopProbeSessionHandle {
    inner: Option<ProbeSession>,
}

impl SynopProbeSessionHandle {
    fn into_raw(inner: ProbeSession) -> *mut Self {
        Box::into_raw(Box::new(Self { inner: Some(inner) }))
    }
}

/// Opaque 8-byte C handle owning an `Arc<ActiveSessionRegistry>`.
pub struct SynopActiveSessionRegistryHandle {
    inner: Arc<ActiveSessionRegistry>,
}

impl SynopActiveSessionRegistryHandle {
    fn into_raw(inner: Arc<ActiveSessionRegistry>) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `PluginRegistry`.
pub struct SynopPluginRegistryHandle {
    inner: PluginRegistry,
}

impl SynopPluginRegistryHandle {
    fn into_raw(inner: PluginRegistry) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

// ============================================================================
// 1. Non-Finite Scanner & Parameter Geometry (Spectral, Distribution, Delta)
// ============================================================================

/// Read-only INV-5 non-finite scanner (`NaN` / `±Inf` counts without mutating tensor storage).
#[no_mangle]
pub extern "C" fn synop_inspect_scan_non_finite(
    tensor: *const SynopTensorHandle,
    out: *mut SynopNonFiniteCounts,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(tensor, "tensor")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let (nan_count, inf_count) =
            rust_scan_non_finite(&ctx, &to_l2(h)).map_err(map_inspect_err)?;
        *out_ref = SynopNonFiniteCounts {
            nan_count,
            inf_count,
        };
        Ok(())
    })
}

/// Computes matrix spectral geometry (SVD, ESD, Marchenko-Pastur, Hill heavy-tail alpha).
#[no_mangle]
pub extern "C" fn synop_inspect_analyze_param_spectral(
    weight: *const SynopTensorHandle,
    path_id: u32,
    seed: u64,
    out: *mut SynopParamSpectralInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(weight, "weight")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let analyzer = ParamMatrixSpectralAnalyzer::new(ParamGeometryConfig::new(seed));
        let m = analyzer
            .analyze_param(&ctx, path_id, &to_l2(h))
            .map_err(map_inspect_err)?;
        *out_ref = SynopParamSpectralInfo {
            sigma_max: m.sigma_max,
            sigma_min: m.sigma_min,
            condition_number: m.condition_number,
            frobenius_norm: m.frobenius_norm,
            stable_rank: m.stable_rank,
            effective_rank: m.effective_rank,
            orthogonality_error: m.orthogonality_error,
            heavy_tail_alpha: m.heavy_tail_alpha,
            mp_lambda_plus: m.mp_lambda_plus,
            path_id: m.path_id,
            rows: m.rows,
            cols: m.cols,
            mp_outlier_count: m.mp_outlier_count,
        };
        Ok(())
    })
}

/// Computes parameter distribution moments, norms, near-zero ratio, and dead channels.
#[no_mangle]
pub extern "C" fn synop_inspect_analyze_param_distribution(
    weight: *const SynopTensorHandle,
    path_id: u32,
    seed: u64,
    out: *mut SynopParamDistributionInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(weight, "weight")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let analyzer = ParamDistributionAnalyzer::new(ParamGeometryConfig::new(seed));
        let m = analyzer
            .analyze_param(&ctx, path_id, &to_l2(h))
            .map_err(map_inspect_err)?;
        *out_ref = SynopParamDistributionInfo {
            numel: m.numel,
            non_finite_count: m.non_finite_count,
            mean: m.mean,
            std_dev: m.std,
            skewness: m.skewness,
            excess_kurtosis: m.excess_kurtosis,
            l1_norm: m.l1_norm,
            l2_norm: m.l2_norm,
            linf_norm: m.linf_norm,
            near_zero_ratio: m.near_zero_ratio,
            path_id: m.path_id,
            dead_channels: m.dead_channels,
        };
        Ok(())
    })
}

/// Computes parameter snapshot delta metrics and subspace principal angles (radians).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_inspect_analyze_param_delta(
    weight_a: *const SynopTensorHandle,
    weight_b: *const SynopTensorHandle,
    path_id: u32,
    step_a: u64,
    step_b: u64,
    seed: u64,
    out_info: *mut SynopParamDeltaInfo,
    out_angles: *mut f64,
    angles_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(weight_a, "weight_a")?;
        let hb = require_non_null(weight_b, "weight_b")?;
        let out_ref = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let analyzer = ParamSnapshotDeltaAnalyzer::new(ParamGeometryConfig::new(seed));
        let m = analyzer
            .analyze_delta_pair(&ctx, path_id, &to_l2(ha), &to_l2(hb), step_a, step_b)
            .map_err(map_inspect_err)?;
        *out_ref = SynopParamDeltaInfo {
            step_a: m.step_a,
            step_b: m.step_b,
            delta_fro_norm: m.delta_fro_norm,
            relative_update_ratio: m.relative_update_ratio,
            cosine_similarity: m.cosine_similarity,
            path_id: m.path_id,
            angle_count: m.principal_angles_rad.len() as u32,
        };
        if !(out_angles.is_null() && angles_cap == 0) {
            let dst = require_slice_mut(out_angles, angles_cap, "out_angles")?;
            let n = m.principal_angles_rad.len().min(angles_cap);
            dst[..n].copy_from_slice(&m.principal_angles_rad[..n]);
        }
        Ok(())
    })
}

// ============================================================================
// 2. Hessian Eigenspectrum & Representation Similarity (CKA / Procrustes)
// ============================================================================

/// Computes top-k Hessian eigenvalues, sharpness `lambda_max`, and Hutchinson trace.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_inspect_analyze_hessian_matrix(
    hessian_matrix: *const SynopTensorHandle,
    top_k: usize,
    trace_samples: usize,
    seed: u64,
    out_info: *mut SynopHessianSpectrumInfo,
    out_eigenvalues: *mut f64,
    eigs_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let hh = require_non_null(hessian_matrix, "hessian_matrix")?;
        let out_ref = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let op = DenseLinearOperator::new(to_l2(hh), true, false)
            .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("DenseLinearOperator: {e:?}")))?;
        let probe = HessianSpectrumProbe {
            trace_samples,
            seed,
            ..HessianSpectrumProbe::default()
        };
        let rep = probe.analyze(&ctx, &op, top_k).map_err(map_inspect_err)?;
        *out_ref = SynopHessianSpectrumInfo {
            sharpness_lambda_max: rep.sharpness_lambda_max,
            hutchinson_trace: rep.hutchinson_trace,
            negative_curvature_count: rep.negative_curvature_count as u32,
            eigenvalue_count: rep.top_eigenvalues.len() as u32,
        };
        if !(out_eigenvalues.is_null() && eigs_cap == 0) {
            let dst = require_slice_mut(out_eigenvalues, eigs_cap, "out_eigenvalues")?;
            let n = rep.top_eigenvalues.len().min(eigs_cap);
            dst[..n].copy_from_slice(&rep.top_eigenvalues[..n]);
        }
        Ok(())
    })
}

/// Computes Linear Centered Kernel Alignment (CKA) similarity in `[0, 1]` between `x` and `y`.
#[no_mangle]
pub extern "C" fn synop_inspect_linear_cka(
    x: *const SynopTensorHandle,
    y: *const SynopTensorHandle,
    eps_guard: f64,
    out_cka: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hy = require_non_null(y, "y")?;
        let out = require_non_null_mut(out_cka, "out_cka")?;
        let ctx = cpu_ctx()?;
        let probe = RepresentationSimilarityProbe::new(eps_guard);
        *out = probe
            .linear_cka(&ctx, &to_l2(hx), &to_l2(hy))
            .map_err(map_inspect_err)?;
        Ok(())
    })
}

/// Computes Orthogonal Procrustes dissimilarity between representation matrices `x` and `y`.
#[no_mangle]
pub extern "C" fn synop_inspect_orthogonal_procrustes(
    x: *const SynopTensorHandle,
    y: *const SynopTensorHandle,
    eps_guard: f64,
    out_dist: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hy = require_non_null(y, "y")?;
        let out = require_non_null_mut(out_dist, "out_dist")?;
        let ctx = cpu_ctx()?;
        let probe = RepresentationSimilarityProbe::new(eps_guard);
        *out = probe
            .orthogonal_procrustes(&ctx, &to_l2(hx), &to_l2(hy))
            .map_err(map_inspect_err)?;
        Ok(())
    })
}

// ============================================================================
// 3. Activation Distribution Probe & SmoothQuant Channel Equalization
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_inspect_activation_probe_new(
    outlier_sigma: f64,
    migration_alpha: f32,
    eps_guard: f32,
    out_handle: *mut *mut SynopActivationProbeHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopActivationProbeHandle::into_raw(ActivationDistributionProbe::new(
            outlier_sigma,
            migration_alpha,
            eps_guard,
        ));
        Ok(())
    })
}

/// Frees a `SynopActivationProbeHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_activation_probe_free(handle: *mut SynopActivationProbeHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopActivationProbeHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_activation_probe_observe(
    handle: *const SynopActivationProbeHandle,
    path_id: u32,
    activation: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ha = require_non_null(activation, "activation")?;
        let ctx = cpu_ctx()?;
        h.inner
            .observe_activation(&ctx, path_id, &to_l2(ha))
            .map_err(map_inspect_err)
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_activation_probe_finalize_path(
    handle: *const SynopActivationProbeHandle,
    path_id: u32,
    out: *mut SynopActivationStatsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let r: ActivationStatsRecord = h.inner.finalize_path(path_id).map_err(map_inspect_err)?;
        *out_ref = SynopActivationStatsInfo {
            count: r.count,
            non_finite_count: r.non_finite_count,
            mean: r.mean,
            std_dev: r.std,
            min_val: r.min_val,
            max_val: r.max_val,
            outlier_ratio: r.outlier_ratio,
            path_id: r.path_id,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Computes SmoothQuant channel equalization scales for `path_id` + `weight`.
/// Passing `out_scales == NULL && scales_cap == 0` queries `out_info->scale_count`.
#[no_mangle]
pub extern "C" fn synop_inspect_activation_probe_channel_equalization(
    handle: *const SynopActivationProbeHandle,
    path_id: u32,
    weight: *const SynopTensorHandle,
    out_info: *mut SynopChannelEqualizationInfo,
    out_scales: *mut f32,
    scales_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hw = require_non_null(weight, "weight")?;
        let out_ref = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let p: ChannelEqualizationPlan = h
            .inner
            .compute_channel_equalization(&ctx, path_id, &to_l2(hw))
            .map_err(map_inspect_err)?;
        *out_ref = SynopChannelEqualizationInfo {
            path_id: p.path_id,
            guarded_zero_channels: p.guarded_zero_channels,
            scale_count: p.channel_scales_f32.len() as u32,
            migration_alpha: p.migration_alpha,
            eps_guard: p.eps_guard,
            _pad0: 0,
        };
        if !(out_scales.is_null() && scales_cap == 0) {
            let dst = require_slice_mut(out_scales, scales_cap, "out_scales")?;
            if scales_cap < p.channel_scales_f32.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "out_scales cap {scales_cap} < channel count {}",
                        p.channel_scales_f32.len()
                    ),
                ));
            }
            dst[..p.channel_scales_f32.len()].copy_from_slice(&p.channel_scales_f32);
        }
        Ok(())
    })
}

// ============================================================================
// 4. Gradient Conflict Barrier, Streaming SNR & GradTap Validator
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_inspect_grad_conflict_new(
    stage_tag: u8,
    eps: f64,
    out_handle: *mut *mut SynopGradConflictAnalyzerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let st = parse_grad_stage_tag(stage_tag)?;
        *out_slot = SynopGradConflictAnalyzerHandle::into_raw(GradConflictAnalyzer::new(st, eps));
        Ok(())
    })
}

/// Frees a `SynopGradConflictAnalyzerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_grad_conflict_free(handle: *mut SynopGradConflictAnalyzerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopGradConflictAnalyzerHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_grad_conflict_submit(
    handle: *const SynopGradConflictAnalyzerHandle,
    task_id: u64,
    path_id: u32,
    stage_tag: u8,
    grad: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hg = require_non_null(grad, "grad")?;
        let st = parse_grad_stage_tag(stage_tag)?;
        let ctx = cpu_ctx()?;
        h.inner
            .submit_grad(&ctx, task_id, path_id, st, &to_l2(hg))
            .map_err(map_inspect_err)
    })
}

/// Finalizes all gradients for `task_id`, caches pairwise results, and writes count to `*out_count`.
#[no_mangle]
pub extern "C" fn synop_inspect_grad_conflict_finalize_task(
    handle: *const SynopGradConflictAnalyzerHandle,
    task_id: u64,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let res = h.inner.finalize_task(task_id);
        *out = res.len();
        let mut guard = h.last_results.lock().unwrap_or_else(|e| e.into_inner());
        *guard = res;
        Ok(())
    })
}

/// Copies the last finalized conflict results into `out_items[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_inspect_grad_conflict_copy_results(
    handle: *const SynopGradConflictAnalyzerHandle,
    out_items: *mut SynopGradConflictInfo,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let guard = h.last_results.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = guard.len();
            }
        }
        if out_items.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_items, cap, "out_items")?;
        if cap < guard.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_items cap {cap} < result count {}", guard.len()),
            ));
        }
        for (slot, m) in dst.iter_mut().zip(guard.iter()) {
            *slot = SynopGradConflictInfo {
                cosine_similarity: m.cosine_similarity,
                lhs_path_id: m.lhs_path_id,
                rhs_path_id: m.rhs_path_id,
                is_conflicting: u8::from(m.is_conflicting),
                _pad0: [0u8; 7],
            };
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_grad_snr_new(
    eps: f64,
    out_handle: *mut *mut SynopGradSnrAnalyzerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopGradSnrAnalyzerHandle::into_raw(GradScaleAndSnrAnalyzer::new(eps));
        Ok(())
    })
}

/// Frees a `SynopGradSnrAnalyzerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_grad_snr_free(handle: *mut SynopGradSnrAnalyzerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopGradSnrAnalyzerHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_grad_snr_observe(
    handle: *const SynopGradSnrAnalyzerHandle,
    path_id: u32,
    grad: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hg = require_non_null(grad, "grad")?;
        let ctx = cpu_ctx()?;
        h.inner
            .observe_microbatch_grad(&ctx, path_id, &to_l2(hg))
            .map_err(map_inspect_err)
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_grad_snr_finalize_path(
    handle: *const SynopGradSnrAnalyzerHandle,
    path_id: u32,
    param_l2_norm: f64,
    lr_hint: f64,
    out: *mut SynopGradSnrInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let m: GradSnrMetrics = h
            .inner
            .finalize_path(path_id, param_l2_norm, lr_hint)
            .map_err(map_inspect_err)?;
        *out_ref = SynopGradSnrInfo {
            mean_grad_l2: m.mean_grad_l2,
            noise_std_l2: m.noise_std_l2,
            snr: m.snr,
            update_to_weight_ratio: m.update_to_weight_ratio,
            path_id: m.path_id,
            sample_count: m.sample_count as u32,
        };
        Ok(())
    })
}

/// Validates and round-trips a 32-byte `GradTap` POD descriptor through Rust's `GradTap`.
#[no_mangle]
pub extern "C" fn synop_inspect_grad_tap_validate(
    input: *const SynopGradTapInfo,
    out: *mut SynopGradTapInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let inp = require_non_null(input, "input")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let st = parse_grad_stage_tag(inp.stage)?;
        let tap = GradTap {
            field_mask: inp.field_mask,
            sink_tag: inp.sink_tag,
            grad_path_id: inp.grad_path_id,
            ir_anchor_node: inp.ir_anchor_node,
            directive_id: inp.directive_id,
            stage: st,
            capture_tier: inp.capture_tier,
            tap_flags: inp.tap_flags,
        };
        *out_ref = SynopGradTapInfo {
            field_mask: tap.field_mask,
            sink_tag: tap.sink_tag,
            grad_path_id: tap.grad_path_id,
            ir_anchor_node: tap.ir_anchor_node,
            directive_id: tap.directive_id,
            stage: match tap.stage {
                GradSyncStage::PreSync => 0,
                GradSyncStage::PostSync => 1,
            },
            capture_tier: tap.capture_tier,
            tap_flags: tap.tap_flags,
        };
        Ok(())
    })
}

// ============================================================================
// 5. N-Shadow Quantization Sensitivity Forensics
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_inspect_quant_forensics_new(
    candidate_schemes: *const *const c_char,
    scheme_count: usize,
    fallback_dtype_cstr: *const c_char,
    min_safe_sqnr_db: f32,
    out_handle: *mut *mut SynopQuantForensicsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ptrs = require_slice(candidate_schemes, scheme_count, "candidate_schemes")?;
        let mut schemes = Vec::with_capacity(scheme_count);
        for (i, &sp) in ptrs.iter().enumerate() {
            let s = require_cstr(sp, &format!("candidate_schemes[{i}]"))?;
            schemes.push(parse_quant_scheme(s)?);
        }
        let fb_str = require_cstr(fallback_dtype_cstr, "fallback_dtype_cstr")?;
        let fb = parse_dtype(fb_str)?;
        let inner = QuantSensitivityForensics::new(schemes, fb, min_safe_sqnr_db)
            .map_err(map_inspect_err)?;
        *out_slot = SynopQuantForensicsHandle::into_raw(inner);
        Ok(())
    })
}

/// Frees a `SynopQuantForensicsHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_quant_forensics_free(handle: *mut SynopQuantForensicsHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopQuantForensicsHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_quant_forensics_observe(
    handle: *const SynopQuantForensicsHandle,
    path_id: u32,
    clean_tensor: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ht = require_non_null(clean_tensor, "clean_tensor")?;
        let ctx = cpu_ctx()?;
        h.inner
            .observe_n_shadow_dense_tap(&ctx, path_id, ht.as_dense())
            .map_err(map_inspect_err)
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_quant_forensics_metrics_for(
    handle: *const SynopQuantForensicsHandle,
    path_id: u32,
    scheme_cstr: *const c_char,
    out_metrics: *mut SynopLayerQuantMetricsInfo,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let scheme = require_cstr(scheme_cstr, "scheme_cstr")?;
        let out_ref = require_non_null_mut(out_metrics, "out_metrics")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        let qs = parse_quant_scheme(scheme)?;
        match h.inner.metrics_for(path_id, qs) {
            Some(m) => {
                *out_ref = SynopLayerQuantMetricsInfo {
                    sqnr_db: m.sqnr_db,
                    max_abs_err: m.max_abs_err,
                    signal_energy: m.signal_energy,
                    noise_energy: m.noise_energy,
                    sample_count: m.sample_count,
                    path_id: m.path_id,
                    _pad0: 0,
                };
                *found_ref = true;
            }
            None => {
                *out_ref = SynopLayerQuantMetricsInfo::default();
                *found_ref = false;
            }
        }
        Ok(())
    })
}

/// Generates a precision map recommendation report.
/// Passing `out_recs == NULL && recs_cap == 0` queries `out_header->recommendation_count`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_inspect_quant_forensics_recommend(
    handle: *const SynopQuantForensicsHandle,
    has_min_sqnr_override: bool,
    min_safe_sqnr_db: f32,
    report_epoch: u64,
    out_header: *mut SynopQuantRecommendationHeader,
    out_recs: *mut SynopQuantPathRecInfo,
    recs_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hdr_ref = require_non_null_mut(out_header, "out_header")?;
        let override_sqnr = if has_min_sqnr_override {
            Some(min_safe_sqnr_db)
        } else {
            None
        };
        let rep: QuantRecommendationReport =
            h.inner.recommend_precision_map(override_sqnr, report_epoch);
        *hdr_ref = SynopQuantRecommendationHeader {
            report_epoch: rep.report_epoch,
            fingerprint: rep.fingerprint,
            min_safe_sqnr_db: rep.min_safe_sqnr_db as f64,
            recommendation_count: rep.recommendations.len() as u32,
            _pad0: 0,
        };
        if !(out_recs.is_null() && recs_cap == 0) {
            let dst = require_slice_mut(out_recs, recs_cap, "out_recs")?;
            if recs_cap < rep.recommendations.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "out_recs cap {recs_cap} < recommendation count {}",
                        rep.recommendations.len()
                    ),
                ));
            }
            for (slot, r) in dst.iter_mut().zip(rep.recommendations.into_iter()) {
                let rec: QuantPathRecommendation = r;
                let fmt_text = format!("{:?}", rec.recommended_format);
                *slot = SynopQuantPathRecInfo {
                    measured_sqnr_db: rec.measured_sqnr_db,
                    path_id: rec.path_id,
                    _pad0: 0,
                    recommended_format: copy_str_buf(&fmt_text),
                };
            }
        }
        Ok(())
    })
}

// ============================================================================
// 6. Domain Forensics (Attention / MoE / SNN)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_inspect_analyze_attention_weights(
    attn_probs: *const SynopTensorHandle,
    out: *mut SynopAttentionForensicsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(attn_probs, "attn_probs")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let f: AttentionForensics =
            rust_analyze_attention_weights(&ctx, &to_l2(h)).map_err(map_inspect_err)?;
        *out_ref = SynopAttentionForensicsInfo {
            mean_entropy_nats: f.mean_entropy_nats,
            sink_token_mass_pos0: f.sink_token_mass_pos0,
            collapsed_head_count: f.collapsed_head_count,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_analyze_moe_routing(
    expert_token_counts: *const u64,
    count: usize,
    out: *mut SynopMoeRoutingForensicsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let counts = require_slice(expert_token_counts, count, "expert_token_counts")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let f: MoeRoutingForensics = rust_analyze_moe_routing(counts).map_err(map_inspect_err)?;
        *out_ref = SynopMoeRoutingForensicsInfo {
            load_cv: f.load_cv,
            gini_coefficient: f.gini_coefficient,
            num_experts: f.num_experts as u32,
            dead_expert_count: f.dead_expert_count as u32,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_analyze_spike_rates(
    spikes: *const SynopTensorHandle,
    out: *mut SynopSpikeForensicsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(spikes, "spikes")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let f: SpikeForensics =
            rust_analyze_spike_rates(&ctx, &to_l2(h)).map_err(map_inspect_err)?;
        *out_ref = SynopSpikeForensicsInfo {
            mean_firing_rate: f.mean_firing_rate,
            silent_neuron_ratio: f.silent_neuron_ratio,
            saturated_neuron_ratio: f.saturated_neuron_ratio,
        };
        Ok(())
    })
}

/// Analyzes LLM output logits `[..., vocab_size]` for exact Shannon entropy, normalized entropy,
/// distribution perplexity, top-1 probability/margin, z-loss mean, and `NaN`/`±Inf`/overflow alerts.
#[no_mangle]
pub extern "C" fn synop_inspect_analyze_logit_entropy(
    logits: *const SynopTensorHandle,
    overflow_logit_threshold: f64,
    low_entropy_ratio_threshold: f64,
    high_entropy_ratio_threshold: f64,
    out: *mut SynopLogitEntropyForensicsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(logits, "logits")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let cfg = LogitEntropyConfig {
            overflow_logit_threshold,
            low_entropy_ratio_threshold,
            high_entropy_ratio_threshold,
        };
        let f: LogitEntropyForensics =
            rust_analyze_logit_entropy(&ctx, &to_l2(h), cfg).map_err(map_inspect_err)?;
        *out_ref = SynopLogitEntropyForensicsInfo {
            mean_entropy_nats: f.mean_entropy_nats,
            min_entropy_nats: f.min_entropy_nats,
            max_entropy_nats: f.max_entropy_nats,
            normalized_entropy: f.normalized_entropy,
            perplexity: f.perplexity,
            mean_top1_prob: f.mean_top1_prob,
            mean_top1_top2_margin: f.mean_top1_top2_margin,
            max_abs_logit: f.max_abs_logit,
            z_loss_mean: f.z_loss_mean,
            non_finite_count: f.non_finite_count,
            overflow_risk_positions: f.overflow_risk_positions,
            low_entropy_positions: f.low_entropy_positions,
            high_entropy_positions: f.high_entropy_positions,
            num_positions: f.num_positions,
            vocab_size: f.vocab_size,
        };
        Ok(())
    })
}

// ============================================================================
// 7. Online Welford, TelemetryCollector & InspectReport
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_inspect_welford_new(
    out_handle: *mut *mut SynopOnlineWelfordHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopOnlineWelfordHandle::into_raw(OnlineWelfordState::new());
        Ok(())
    })
}

/// Frees a `SynopOnlineWelfordHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_welford_free(handle: *mut SynopOnlineWelfordHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopOnlineWelfordHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_update_f32(
    handle: *mut SynopOnlineWelfordHandle,
    values: *const f32,
    len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let vals = require_slice(values, len, "values")?;
        h.inner.update_slice(vals);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_count(
    handle: *const SynopOnlineWelfordHandle,
    out_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.count;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_mean(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.mean;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_variance(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.variance();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_std(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.std();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_l2_norm(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.l2_norm();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_skewness(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.skewness();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_excess_kurtosis(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.excess_kurtosis();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_telemetry_new(
    max_samples: usize,
    out_handle: *mut *mut SynopTelemetryCollectorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopTelemetryCollectorHandle::into_raw(TelemetryCollector::new(max_samples));
        Ok(())
    })
}

/// Frees a `SynopTelemetryCollectorHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_telemetry_free(handle: *mut SynopTelemetryCollectorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopTelemetryCollectorHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_telemetry_record(
    handle: *const SynopTelemetryCollectorHandle,
    allocated_bytes: u64,
    peak_bytes: u64,
    kernel_launches: u64,
    elapsed_us: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        let _ = h.inner.record(
            ctx.device().handle(),
            allocated_bytes,
            peak_bytes,
            kernel_launches,
            elapsed_us,
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_telemetry_max_peak_bytes(
    handle: *const SynopTelemetryCollectorHandle,
    out_peak: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_peak, "out_peak")?;
        *out = h.inner.max_peak_bytes();
        Ok(())
    })
}

/// Copies telemetry ring snapshot into `out_samples[0..cap]`.
/// Passing `out_samples == NULL && cap == 0` queries `*out_count`.
#[no_mangle]
pub extern "C" fn synop_inspect_telemetry_snapshot(
    handle: *const SynopTelemetryCollectorHandle,
    out_samples: *mut SynopHwTelemetrySampleInfo,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let snap: Vec<HwTelemetrySample> = h.inner.snapshot();
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = snap.len();
            }
        }
        if out_samples.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_samples, cap, "out_samples")?;
        if cap < snap.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_samples cap {cap} < sample count {}", snap.len()),
            ));
        }
        for (slot, s) in dst.iter_mut().zip(snap.into_iter()) {
            *slot = SynopHwTelemetrySampleInfo {
                timestamp_ns: s.timestamp_ns,
                allocated_bytes: s.allocated_bytes,
                peak_bytes: s.peak_bytes,
                kernel_launches: s.kernel_launches,
                elapsed_us: s.elapsed_us,
            };
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_report_new(
    step_index: u64,
    out_handle: *mut *mut SynopInspectReportHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopInspectReportHandle::into_raw(InspectReport::new(step_index));
        Ok(())
    })
}

/// Frees a `SynopInspectReportHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_report_free(handle: *mut SynopInspectReportHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopInspectReportHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_report_push_finding(
    handle: *mut SynopInspectReportHandle,
    severity_tag: u8,
    path_id: u32,
    message_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let sev = parse_severity_tag(severity_tag)?;
        let msg = require_cstr(message_cstr, "message_cstr")?;
        h.inner
            .push_finding(sev, "ffi_diagnostic", path_id, msg.to_string());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_report_has_critical(
    handle: *const SynopInspectReportHandle,
    out_has_critical: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_has_critical, "out_has_critical")?;
        *out = h.inner.has_critical();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_report_count_by_severity(
    handle: *const SynopInspectReportHandle,
    severity_tag: u8,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let sev = parse_severity_tag(severity_tag)?;
        *out = h.inner.count_by_severity(sev);
        Ok(())
    })
}

/// Formats warnings at or above `min_severity_tag` into `out_buf` (UTF-8, NUL-terminated when space allows).
/// When `out_buf == NULL` or `buf_cap == 0`, writes the required byte length (excluding NUL) to `*out_len`.
#[no_mangle]
pub extern "C" fn synop_inspect_report_format_warnings(
    handle: *const SynopInspectReportHandle,
    min_severity_tag: u8,
    out_buf: *mut u8,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let len_slot = require_non_null_mut(out_len, "out_len")?;
        let sev = parse_severity_tag(min_severity_tag)?;
        let text = h.inner.format_warnings(sev);
        let bytes = text.as_bytes();
        *len_slot = bytes.len();
        if !out_buf.is_null() && buf_cap > 0 {
            let dst = require_slice_mut(out_buf, buf_cap, "out_buf")?;
            let copy_len = bytes.len().min(buf_cap.saturating_sub(1));
            dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
            dst[copy_len] = 0;
        }
        Ok(())
    })
}

/// Emits formatted warnings at or above `min_severity_tag` to `stderr`, returning the emitted count.
#[no_mangle]
pub extern "C" fn synop_inspect_report_emit_warnings_stderr(
    handle: *const SynopInspectReportHandle,
    min_severity_tag: u8,
    out_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let sev = parse_severity_tag(min_severity_tag)?;
        *out = h.inner.emit_warnings_stderr(sev) as u64;
        Ok(())
    })
}

// ============================================================================
// 8. ActiveSessionRegistry, ProbeSession, ProbeSessionStream & PluginRegistry
// ============================================================================

/// Frees a `SynopProbeSessionStreamHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_stream_free(handle: *mut SynopProbeSessionStreamHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopProbeSessionStreamHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_session_id(
    handle: *const SynopProbeSessionStreamHandle,
    out_id: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_id, "out_id")?;
        let sid: ProbeSessionId = h.inner.session_id();
        *out = sid.raw();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_is_closed(
    handle: *const SynopProbeSessionStreamHandle,
    out_closed: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_closed, "out_closed")?;
        *out = h.inner.is_closed();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_active_signature_bits(
    handle: *const SynopProbeSessionStreamHandle,
    out_bits: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_bits, "out_bits")?;
        *out = h.inner.active_signature().0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_published_count(
    handle: *const SynopProbeSessionStreamHandle,
    out_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.published_count();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_dropped_count(
    handle: *const SynopProbeSessionStreamHandle,
    out_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.dropped_count();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_publish_record(
    handle: *const SynopProbeSessionStreamHandle,
    rec: *const SynopProbeStreamRecordInfo,
    out_accepted: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null(rec, "rec")?;
        let acc = require_non_null_mut(out_accepted, "out_accepted")?;
        let pk = parse_probe_point_kind_tag(r.point_kind)?;
        let record = ProbeStreamRecord {
            seq: r.seq,
            step_index: r.step_index,
            path_id: r.path_id,
            sink_tag: r.sink_tag,
            point_kind: pk,
            mean: r.mean,
            std: r.std_dev,
            l2_norm: r.l2_norm,
            min_val: r.min_val,
            max_val: r.max_val,
            non_finite_count: r.non_finite_count,
            payload_bytes: r.payload_bytes as usize,
        };
        *acc = h.inner.publish_record(record);
        Ok(())
    })
}

/// Drains records from the stream into the handle's staging buffer and writes count to `*out_count`.
#[no_mangle]
pub extern "C" fn synop_inspect_stream_drain_records(
    handle: *const SynopProbeSessionStreamHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let drained = h.inner.drain_records();
        *out = drained.len();
        let mut guard = h.last_drained.lock().unwrap_or_else(|e| e.into_inner());
        *guard = drained;
        Ok(())
    })
}

/// Copies staged drained records into `out_records[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_inspect_stream_copy_drained_records(
    handle: *const SynopProbeSessionStreamHandle,
    out_records: *mut SynopProbeStreamRecordInfo,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let guard = h.last_drained.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = guard.len();
            }
        }
        if out_records.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_records, cap, "out_records")?;
        if cap < guard.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_records cap {cap} < drained count {}", guard.len()),
            ));
        }
        for (slot, r) in dst.iter_mut().zip(guard.iter()) {
            *slot = SynopProbeStreamRecordInfo {
                seq: r.seq,
                step_index: r.step_index,
                sink_tag: r.sink_tag,
                non_finite_count: r.non_finite_count,
                mean: r.mean,
                std_dev: r.std,
                l2_norm: r.l2_norm,
                min_val: r.min_val,
                max_val: r.max_val,
                path_id: r.path_id,
                payload_bytes: r.payload_bytes as u32,
                point_kind: probe_point_kind_to_tag(r.point_kind),
                _pad0: [0u8; 7],
            };
        }
        Ok(())
    })
}

/// Frees a `SynopProbeSessionHandle`, automatically detaching if still live (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_session_free(handle: *mut SynopProbeSessionHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopProbeSessionHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_session_id(
    handle: *const SynopProbeSessionHandle,
    out_id: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_id, "out_id")?;
        let s = h.inner.as_ref().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ProbeSession already detached".to_string(),
            )
        })?;
        *out = s.id().raw();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_session_active_signature_bits(
    handle: *const SynopProbeSessionHandle,
    out_bits: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_bits, "out_bits")?;
        let s = h.inner.as_ref().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ProbeSession already detached".to_string(),
            )
        })?;
        *out = s.active_signature().0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_session_stream(
    handle: *const SynopProbeSessionHandle,
    out_stream: *mut *mut SynopProbeSessionStreamHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_stream, "out_stream")?;
        let s = h.inner.as_ref().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ProbeSession already detached".to_string(),
            )
        })?;
        *out_slot = SynopProbeSessionStreamHandle::into_raw(Arc::clone(s.stream()));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_session_detach(
    handle: *mut SynopProbeSessionHandle,
    out_published_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let s = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ProbeSession already detached".to_string(),
            )
        })?;
        let stream = s.detach();
        if let Some(op) = NonNull::new(out_published_count) {
            // SAFETY: `op` is non-null and writable per C API contract.
            unsafe {
                *op.as_ptr() = stream.published_count();
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_new(
    out_handle: *mut *mut SynopActiveSessionRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopActiveSessionRegistryHandle::into_raw(ActiveSessionRegistry::new());
        Ok(())
    })
}

/// Frees a `SynopActiveSessionRegistryHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_registry_free(handle: *mut SynopActiveSessionRegistryHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopActiveSessionRegistryHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_is_detached(
    handle: *const SynopActiveSessionRegistryHandle,
    out_detached: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_detached, "out_detached")?;
        *out = h.inner.is_detached();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_active_session_count(
    handle: *const SynopActiveSessionRegistryHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.active_session_count();
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_inspect_registry_attach_global(
    handle: *const SynopActiveSessionRegistryHandle,
    signature_bits: u64,
    directives: *const SynopProbeWeaveDirectiveInfo,
    directive_count: usize,
    max_records: usize,
    max_bytes: usize,
    out_session: *mut *mut SynopProbeSessionHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_session, "out_session")?;
        let dir_slice = require_slice(directives, directive_count, "directives")?;
        let mut dirs = Vec::with_capacity(directive_count);
        for d in dir_slice {
            dirs.push(ProbeWeaveDirective {
                field_mask: d.field_mask,
                sink_tag: d.sink_tag,
                target_path_id: d.target_path_id,
                directive_id: d.directive_id,
                sample_every_n: d.sample_every_n,
                point_kind: parse_probe_point_kind_tag(d.point_kind)?,
                flags: d.flags,
                _pad: [0u8; 4],
            });
        }
        let plan = ProbeWeavePlan::new(ActiveProbeSignature(signature_bits), dirs);
        let sess: InspectResult<ProbeSession> = h.inner.attach_global(plan, max_records, max_bytes);
        *out_slot = SynopProbeSessionHandle::into_raw(sess.map_err(map_inspect_err)?);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_emit_tap(
    handle: *const SynopActiveSessionRegistryHandle,
    required_sig_bits: u64,
    rec: *const SynopProbeStreamRecordInfo,
    out_delivered: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null(rec, "rec")?;
        let out = require_non_null_mut(out_delivered, "out_delivered")?;
        let pk = parse_probe_point_kind_tag(r.point_kind)?;
        let record = ProbeStreamRecord {
            seq: r.seq,
            step_index: r.step_index,
            path_id: r.path_id,
            sink_tag: r.sink_tag,
            point_kind: pk,
            mean: r.mean,
            std: r.std_dev,
            l2_norm: r.l2_norm,
            min_val: r.min_val,
            max_val: r.max_val,
            non_finite_count: r.non_finite_count,
            payload_bytes: r.payload_bytes as usize,
        };
        *out = h
            .inner
            .emit_tap(ActiveProbeSignature(required_sig_bits), record);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_push_step_boundary(
    handle: *const SynopActiveSessionRegistryHandle,
    marker: *const SynopStepBoundaryMarkerInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let m = require_non_null(marker, "marker")?;
        h.inner.push_step_boundary(StepBoundaryMarker {
            step_index: m.step_index,
            micro_batch_idx: m.micro_batch_idx,
            epoch: m.epoch,
            flags: m.flags,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_latest_step_boundary(
    handle: *const SynopActiveSessionRegistryHandle,
    out_marker: *mut SynopStepBoundaryMarkerInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_marker, "out_marker")?;
        let m = h.inner.latest_step_boundary();
        *out = SynopStepBoundaryMarkerInfo {
            step_index: m.step_index,
            micro_batch_idx: m.micro_batch_idx,
            epoch: m.epoch,
            flags: m.flags,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_plugin_registry_new(
    out_handle: *mut *mut SynopPluginRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopPluginRegistryHandle::into_raw(PluginRegistry::new());
        Ok(())
    })
}

/// Frees a `SynopPluginRegistryHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_plugin_registry_free(handle: *mut SynopPluginRegistryHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopPluginRegistryHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Copies registered plugin summaries into `out_summaries[0..cap]`.
/// Passing `out_summaries == NULL && cap == 0` queries `*out_count`.
#[no_mangle]
pub extern "C" fn synop_inspect_plugin_registry_summaries(
    handle: *const SynopPluginRegistryHandle,
    out_summaries: *mut SynopPluginSummaryInfo,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sums = h.inner.summaries();
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = sums.len();
            }
        }
        if out_summaries.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_summaries, cap, "out_summaries")?;
        if cap < sums.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_summaries cap {cap} < plugin count {}", sums.len()),
            ));
        }
        for (slot, (name, desc)) in dst.iter_mut().zip(sums.into_iter()) {
            *slot = SynopPluginSummaryInfo {
                name: copy_str_buf(name),
                description: copy_str_buf(desc.as_str()),
            };
        }
        Ok(())
    })
}

// ============================================================================
// 9. Live 53-Symbol Runtime Capability Catalog
// ============================================================================

/// Populates `SynopInspectRuntimeCatalog` with compile-time witness over all 53 `synop-inspect`
/// `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_inspect_runtime_catalog(
    out: *mut SynopInspectRuntimeCatalog,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let _type_witness: Option<(
            (
                ActivationStatsRecord,
                AttentionForensics,
                ChannelEqualizationPlan,
                CustomQuantMetrics,
                DiagnosticFinding,
                GradConflictMetrics,
                GradSnrMetrics,
                HessianSpectrumReport,
                HwTelemetrySample,
                InspectResult<()>,
            ),
            (
                LayerQuantMetrics,
                MoeRoutingForensics,
                ParamDeltaMetrics,
                ParamDistributionMetrics,
                ParamSpectralMetrics,
                QuantPathRecommendation,
                QuantRecommendationReport,
                SpikeForensics,
                AnalyzerPluginId,
                Box<dyn AnalyzerPlugin>,
                Box<dyn ProbeTapSink>,
            ),
        )> = None;
        *out_ref = SynopInspectRuntimeCatalog {
            exported_symbol_count: 53,
            grad_tap_bytes: core::mem::size_of::<GradTap>() as u32,
            probe_weave_directive_bytes: core::mem::size_of::<ProbeWeaveDirective>() as u32,
            step_boundary_marker_bytes: core::mem::size_of::<StepBoundaryMarker>() as u32,
            hw_telemetry_sample_bytes: core::mem::size_of::<HwTelemetrySample>() as u32,
            param_geometry_config_bytes: core::mem::size_of::<ParamGeometryConfig>() as u32,
        };
        Ok(())
    })
}
