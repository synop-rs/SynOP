use core::ffi::{
    CStr, c_char,
};
use core::ptr::NonNull;
use std::sync::{
    Arc, Mutex,
};

use synop_inspect::{
    ActivationDistributionProbe, ActiveSessionRegistry, GradConflictAnalyzer, GradConflictMetrics,
    GradScaleAndSnrAnalyzer, GradSyncStage, InspectError, InspectReport, OnlineWelfordState,
    PluginRegistry, ProbePointKind, ProbeSession, ProbeSessionStream, ProbeStreamRecord,
    QuantSensitivityForensics, SeverityLevel, TelemetryCollector,
};
use synop_tensor::Tensor as L2Tensor;

use crate::SynopTensorHandle;
use crate::firewall::{
    FfiResult, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus,
};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
pub(super) fn map_inspect_err(e: InspectError) -> (SynopStatus, String) {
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
pub(super) fn to_l2(h: &SynopTensorHandle) -> L2Tensor {
    L2Tensor::from_dense(h.as_dense().clone())
}

#[inline]
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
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
pub(super) fn parse_grad_stage_tag(tag: u8) -> FfiResult<GradSyncStage> {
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
pub(super) fn parse_severity_tag(tag: u8) -> FfiResult<SeverityLevel> {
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
pub(super) fn parse_probe_point_kind_tag(tag: u8) -> FfiResult<ProbePointKind> {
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
pub(super) fn probe_point_kind_to_tag(k: ProbePointKind) -> u8 {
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
    pub(super) inner: ActivationDistributionProbe,
}

impl SynopActivationProbeHandle {
    pub(super) fn into_raw(inner: ActivationDistributionProbe) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `GradConflictAnalyzer` + last finalized conflict batch.
pub struct SynopGradConflictAnalyzerHandle {
    pub(super) inner: GradConflictAnalyzer,
    pub(super) last_results: Mutex<Vec<GradConflictMetrics>>,
}

impl SynopGradConflictAnalyzerHandle {
    pub(super) fn into_raw(inner: GradConflictAnalyzer) -> *mut Self {
        Box::into_raw(Box::new(Self {
            inner,
            last_results: Mutex::new(Vec::new()),
        }))
    }
}

/// Opaque 8-byte C handle owning a `GradScaleAndSnrAnalyzer`.
pub struct SynopGradSnrAnalyzerHandle {
    pub(super) inner: GradScaleAndSnrAnalyzer,
}

impl SynopGradSnrAnalyzerHandle {
    pub(super) fn into_raw(inner: GradScaleAndSnrAnalyzer) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `QuantSensitivityForensics` engine.
pub struct SynopQuantForensicsHandle {
    pub(super) inner: QuantSensitivityForensics,
}

impl SynopQuantForensicsHandle {
    pub(super) fn into_raw(inner: QuantSensitivityForensics) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning an `OnlineWelfordState`.
pub struct SynopOnlineWelfordHandle {
    pub(super) inner: OnlineWelfordState,
}

impl SynopOnlineWelfordHandle {
    pub(super) fn into_raw(inner: OnlineWelfordState) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `TelemetryCollector`.
pub struct SynopTelemetryCollectorHandle {
    pub(super) inner: TelemetryCollector,
}

impl SynopTelemetryCollectorHandle {
    pub(super) fn into_raw(inner: TelemetryCollector) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning an `InspectReport`.
pub struct SynopInspectReportHandle {
    pub(super) inner: InspectReport,
}

impl SynopInspectReportHandle {
    pub(super) fn into_raw(inner: InspectReport) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning an `Arc<ProbeSessionStream>` + drained staging buffer.
pub struct SynopProbeSessionStreamHandle {
    pub(super) inner: Arc<ProbeSessionStream>,
    pub(super) last_drained: Mutex<Vec<ProbeStreamRecord>>,
}

impl SynopProbeSessionStreamHandle {
    pub(super) fn into_raw(inner: Arc<ProbeSessionStream>) -> *mut Self {
        Box::into_raw(Box::new(Self {
            inner,
            last_drained: Mutex::new(Vec::new()),
        }))
    }
}

/// Opaque 8-byte C handle owning an RAII `ProbeSession`.
pub struct SynopProbeSessionHandle {
    pub(super) inner: Option<ProbeSession>,
}

impl SynopProbeSessionHandle {
    pub(super) fn into_raw(inner: ProbeSession) -> *mut Self {
        Box::into_raw(Box::new(Self { inner: Some(inner) }))
    }
}

/// Opaque 8-byte C handle owning an `Arc<ActiveSessionRegistry>`.
pub struct SynopActiveSessionRegistryHandle {
    pub(super) inner: Arc<ActiveSessionRegistry>,
}

impl SynopActiveSessionRegistryHandle {
    pub(super) fn into_raw(inner: Arc<ActiveSessionRegistry>) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `PluginRegistry`.
pub struct SynopPluginRegistryHandle {
    pub(super) inner: PluginRegistry,
}

impl SynopPluginRegistryHandle {
    pub(super) fn into_raw(inner: PluginRegistry) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}
