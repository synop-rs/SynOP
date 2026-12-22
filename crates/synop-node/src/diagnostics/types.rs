use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_inspect::{
    AdjointCheckReport,
    DeterminismCheckReport,
    DiagnosticFinding,
    DynamicalIsometryProfile,
    GradCheckConfig,
    GradCheckReport,
    HessianSymmetryReport,
    JacobianLensConfig,
    JacobianSpectrumReport,
    LayerFlowRatio,
    LayerIsometryRecord,
    LayerNormHealth,
    NormCheckReport,
    NormCheckerConfig,
    SensitivityMap,
    SeverityLevel,
    TensorNormMetrics,
};

use super::interop::{inspect_err, parse_finite_diff_method, parse_seed, severity_to_string};

// ============================================================================
// N-API Config & Report Structs
// ============================================================================

#[napi(object)]
pub struct JacobianLensConfigInput {
    pub power_iters: Option<u32>,
    pub top_k: Option<u32>,
    pub hutchinson_probes: Option<u32>,
    pub seed: Option<Either<BigInt, f64>>,
    pub vanishing_threshold: Option<f64>,
    pub exploding_threshold: Option<f64>,
    pub ill_conditioned_threshold: Option<f64>,
    pub rank_collapse_ratio: Option<f64>,
}

pub(super) fn build_jacobian_config(cfg: Option<JacobianLensConfigInput>) -> Result<JacobianLensConfig> {
    let mut out = JacobianLensConfig::default();
    if let Some(c) = cfg {
        if let Some(v) = c.power_iters {
            out.power_iters = v as usize;
        }
        if let Some(v) = c.top_k {
            out.top_k = v as usize;
        }
        if let Some(v) = c.hutchinson_probes {
            out.hutchinson_probes = v as usize;
        }
        if c.seed.is_some() {
            out.seed = parse_seed(c.seed, out.seed)?;
        }
        if let Some(v) = c.vanishing_threshold {
            out.vanishing_threshold = v;
        }
        if let Some(v) = c.exploding_threshold {
            out.exploding_threshold = v;
        }
        if let Some(v) = c.ill_conditioned_threshold {
            out.ill_conditioned_threshold = v;
        }
        if let Some(v) = c.rank_collapse_ratio {
            out.rank_collapse_ratio = v;
        }
    }
    out.validate().map_err(inspect_err)?;
    Ok(out)
}

#[napi(object)]
pub struct JacobianSpectrumInfo {
    pub in_dim: u32,
    pub out_dim: u32,
    pub singular_values: Vec<f64>,
    pub sigma_max: f64,
    pub sigma_min: f64,
    pub condition_number: f64,
    pub frobenius_norm_sq: f64,
    pub frobenius_norm: f64,
    #[napi(js_name = "meanSquaredGainChi1")]
    pub mean_squared_gain_chi1: f64,
    pub stable_rank: f64,
    pub effective_rank: f64,
    pub is_exact: bool,
}

impl From<JacobianSpectrumReport> for JacobianSpectrumInfo {
    fn from(r: JacobianSpectrumReport) -> Self {
        Self {
            in_dim: r.in_dim as u32,
            out_dim: r.out_dim as u32,
            singular_values: r.singular_values,
            sigma_max: r.sigma_max,
            sigma_min: r.sigma_min,
            condition_number: r.condition_number,
            frobenius_norm_sq: r.frobenius_norm_sq,
            frobenius_norm: r.frobenius_norm,
            mean_squared_gain_chi1: r.mean_squared_gain_chi1,
            stable_rank: r.stable_rank,
            effective_rank: r.effective_rank,
            is_exact: r.is_exact,
        }
    }
}

impl From<&JacobianSpectrumInfo> for JacobianSpectrumReport {
    fn from(s: &JacobianSpectrumInfo) -> Self {
        Self {
            in_dim: s.in_dim as usize,
            out_dim: s.out_dim as usize,
            singular_values: s.singular_values.clone(),
            sigma_max: s.sigma_max,
            sigma_min: s.sigma_min,
            condition_number: s.condition_number,
            frobenius_norm_sq: s.frobenius_norm_sq,
            frobenius_norm: s.frobenius_norm,
            mean_squared_gain_chi1: s.mean_squared_gain_chi1,
            stable_rank: s.stable_rank,
            effective_rank: s.effective_rank,
            is_exact: s.is_exact,
        }
    }
}

#[napi(object)]
pub struct LayerIsometryRecordInfo {
    pub layer_index: u32,
    pub layer_name: String,
    pub in_dim: u32,
    pub out_dim: u32,
    pub sigma_max: f64,
    pub sigma_min: f64,
    pub condition_number: f64,
    #[napi(js_name = "meanSquaredGainChi1")]
    pub mean_squared_gain_chi1: f64,
    pub stable_rank: f64,
    pub log_sigma_max: f64,
    pub cumulative_log_gain: f64,
}

impl From<LayerIsometryRecord> for LayerIsometryRecordInfo {
    fn from(r: LayerIsometryRecord) -> Self {
        Self {
            layer_index: r.layer_index as u32,
            layer_name: r.layer_name,
            in_dim: r.in_dim as u32,
            out_dim: r.out_dim as u32,
            sigma_max: r.sigma_max,
            sigma_min: r.sigma_min,
            condition_number: r.condition_number,
            mean_squared_gain_chi1: r.mean_squared_gain_chi1,
            stable_rank: r.stable_rank,
            log_sigma_max: r.log_sigma_max,
            cumulative_log_gain: r.cumulative_log_gain,
        }
    }
}

#[napi(object)]
pub struct DynamicalIsometryProfileInfo {
    pub layers: Vec<LayerIsometryRecordInfo>,
    pub total_log_gain: f64,
    pub worst_vanishing_layer: Option<u32>,
    pub worst_exploding_layer: Option<u32>,
    pub worst_rank_collapse_layer: Option<u32>,
}

impl From<DynamicalIsometryProfile> for DynamicalIsometryProfileInfo {
    fn from(p: DynamicalIsometryProfile) -> Self {
        Self {
            layers: p.layers.into_iter().map(Into::into).collect(),
            total_log_gain: p.total_log_gain,
            worst_vanishing_layer: p.worst_vanishing_layer.map(|i| i as u32),
            worst_exploding_layer: p.worst_exploding_layer.map(|i| i as u32),
            worst_rank_collapse_layer: p.worst_rank_collapse_layer.map(|i| i as u32),
        }
    }
}

#[napi(object)]
pub struct TopInfluentialInputInfo {
    pub input_index: u32,
    #[napi(js_name = "l2Sensitivity")]
    pub l2_sensitivity: f64,
}

#[napi(object)]
pub struct SensitivityMapInfo {
    pub in_dim: u32,
    pub out_dim: u32,
    #[napi(js_name = "inputL2Sensitivities")]
    pub input_l2_sensitivities: Vec<f64>,
    #[napi(js_name = "outputL2Sensitivities")]
    pub output_l2_sensitivities: Vec<f64>,
    pub top_influential_inputs: Vec<TopInfluentialInputInfo>,
}

impl From<SensitivityMap> for SensitivityMapInfo {
    fn from(m: SensitivityMap) -> Self {
        Self {
            in_dim: m.in_dim as u32,
            out_dim: m.out_dim as u32,
            input_l2_sensitivities: m.input_l2_sensitivities,
            output_l2_sensitivities: m.output_l2_sensitivities,
            top_influential_inputs: m
                .top_influential_inputs
                .into_iter()
                .map(|(idx, val)| TopInfluentialInputInfo {
                    input_index: idx as u32,
                    l2_sensitivity: val,
                })
                .collect(),
        }
    }
}

#[napi(object)]
pub struct GradCheckConfigInput {
    pub method: Option<String>,
    pub eps: Option<f64>,
    pub rtol: Option<f64>,
    pub atol: Option<f64>,
    pub adjoint_probes: Option<u32>,
    pub determinism_trials: Option<u32>,
    pub seed: Option<Either<BigInt, f64>>,
}

pub(super) fn build_grad_check_config(cfg: Option<GradCheckConfigInput>) -> Result<GradCheckConfig> {
    let mut out = GradCheckConfig::default();
    if let Some(c) = cfg {
        if let Some(ref method_str) = c.method {
            let m = parse_finite_diff_method(method_str)?;
            out = GradCheckConfig::for_method(m);
        }
        if let Some(v) = c.eps {
            out.eps = v;
        }
        if let Some(v) = c.rtol {
            out.rtol = v;
        }
        if let Some(v) = c.atol {
            out.atol = v;
        }
        if let Some(v) = c.adjoint_probes {
            out.adjoint_probes = v as usize;
        }
        if let Some(v) = c.determinism_trials {
            out.determinism_trials = v as usize;
        }
        if c.seed.is_some() {
            out.seed = parse_seed(c.seed, out.seed)?;
        }
    }
    out.validate().map_err(inspect_err)?;
    Ok(out)
}

#[napi(object)]
pub struct GradCheckReportInfo {
    pub method: String,
    pub num_elements: u32,
    pub passed: bool,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub mean_abs_err: f64,
    pub worst_index: u32,
    pub analytic_at_worst: f64,
    pub numeric_at_worst: f64,
    pub non_finite_count: u32,
    pub numeric_grad: Vec<f64>,
}

impl From<GradCheckReport> for GradCheckReportInfo {
    fn from(r: GradCheckReport) -> Self {
        Self {
            method: r.method.name().to_owned(),
            num_elements: r.num_elements as u32,
            passed: r.passed,
            max_abs_err: r.max_abs_err,
            max_rel_err: r.max_rel_err,
            mean_abs_err: r.mean_abs_err,
            worst_index: r.worst_index as u32,
            analytic_at_worst: r.analytic_at_worst,
            numeric_at_worst: r.numeric_at_worst,
            non_finite_count: r.non_finite_count as u32,
            numeric_grad: r.numeric_grad,
        }
    }
}

#[napi(object)]
pub struct AdjointCheckReportInfo {
    pub num_probes: u32,
    pub passed: bool,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub worst_probe: u32,
    pub jvp_dot_at_worst: f64,
    pub vjp_dot_at_worst: f64,
    pub non_finite_count: u32,
}

impl From<AdjointCheckReport> for AdjointCheckReportInfo {
    fn from(r: AdjointCheckReport) -> Self {
        Self {
            num_probes: r.num_probes as u32,
            passed: r.passed,
            max_abs_err: r.max_abs_err,
            max_rel_err: r.max_rel_err,
            worst_probe: r.worst_probe as u32,
            jvp_dot_at_worst: r.jvp_dot_at_worst,
            vjp_dot_at_worst: r.vjp_dot_at_worst,
            non_finite_count: r.non_finite_count as u32,
        }
    }
}

#[napi(object)]
pub struct HessianSymmetryReportInfo {
    pub num_probes: u32,
    pub passed: bool,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub worst_probe: u32,
    #[napi(js_name = "uHvAtWorst")]
    pub u_h_v_at_worst: f64,
    #[napi(js_name = "vHuAtWorst")]
    pub v_h_u_at_worst: f64,
}

impl From<HessianSymmetryReport> for HessianSymmetryReportInfo {
    fn from(r: HessianSymmetryReport) -> Self {
        Self {
            num_probes: r.num_probes as u32,
            passed: r.passed,
            max_abs_err: r.max_abs_err,
            max_rel_err: r.max_rel_err,
            worst_probe: r.worst_probe as u32,
            u_h_v_at_worst: r.u_h_v_at_worst,
            v_h_u_at_worst: r.v_h_u_at_worst,
        }
    }
}

#[napi(object)]
pub struct DeterminismCheckReportInfo {
    pub trials: u32,
    pub bitwise_deterministic: bool,
    pub max_drift: f64,
    pub non_finite_count: u32,
    pub subnormal_count: u32,
}

impl From<DeterminismCheckReport> for DeterminismCheckReportInfo {
    fn from(r: DeterminismCheckReport) -> Self {
        Self {
            trials: r.trials as u32,
            bitwise_deterministic: r.bitwise_deterministic,
            max_drift: r.max_drift,
            non_finite_count: r.non_finite_count as u32,
            subnormal_count: r.subnormal_count as u32,
        }
    }
}

#[napi(object)]
pub struct NormCheckerConfigInput {
    pub update_weight_ratio_min: Option<f64>,
    pub update_weight_ratio_max: Option<f64>,
    pub update_weight_ratio_critical: Option<f64>,
    pub grad_weight_ratio_warn: Option<f64>,
    pub grad_weight_ratio_critical: Option<f64>,
    pub crest_factor_warn: Option<f64>,
    pub crest_factor_critical: Option<f64>,
    pub layer_flow_ratio_min: Option<f64>,
    pub layer_flow_ratio_max: Option<f64>,
    pub dead_fraction_warn: Option<f64>,
    pub z_score_spike_threshold: Option<f64>,
    pub spectral_power_iters: Option<u32>,
    pub eps: Option<f64>,
}

pub(super) fn build_norm_config(cfg: Option<NormCheckerConfigInput>) -> Result<NormCheckerConfig> {
    let mut out = NormCheckerConfig::default();
    if let Some(c) = cfg {
        if let Some(v) = c.update_weight_ratio_min {
            out.update_weight_ratio_min = v;
        }
        if let Some(v) = c.update_weight_ratio_max {
            out.update_weight_ratio_max = v;
        }
        if let Some(v) = c.update_weight_ratio_critical {
            out.update_weight_ratio_critical = v;
        }
        if let Some(v) = c.grad_weight_ratio_warn {
            out.grad_weight_ratio_warn = v;
        }
        if let Some(v) = c.grad_weight_ratio_critical {
            out.grad_weight_ratio_critical = v;
        }
        if let Some(v) = c.crest_factor_warn {
            out.crest_factor_warn = v;
        }
        if let Some(v) = c.crest_factor_critical {
            out.crest_factor_critical = v;
        }
        if let Some(v) = c.layer_flow_ratio_min {
            out.layer_flow_ratio_min = v;
        }
        if let Some(v) = c.layer_flow_ratio_max {
            out.layer_flow_ratio_max = v;
        }
        if let Some(v) = c.dead_fraction_warn {
            out.dead_fraction_warn = v;
        }
        if let Some(v) = c.z_score_spike_threshold {
            out.z_score_spike_threshold = v;
        }
        if let Some(v) = c.spectral_power_iters {
            out.spectral_power_iters = v as usize;
        }
        if let Some(v) = c.eps {
            out.eps = v;
        }
    }
    out.validate().map_err(inspect_err)?;
    Ok(out)
}

#[napi(object)]
pub struct TensorNormMetricsInfo {
    pub numel: u32,
    #[napi(js_name = "l1Norm")]
    pub l1_norm: f64,
    #[napi(js_name = "l2Norm")]
    pub l2_norm: f64,
    pub linf_norm: f64,
    pub rms_norm: f64,
    pub crest_factor: f64,
    pub zero_fraction: f64,
    pub subnormal_fraction: f64,
    pub nan_count: u32,
    pub pos_inf_count: u32,
    pub neg_inf_count: u32,
    #[napi(js_name = "fp8E4m3HeadroomDb")]
    pub fp8_e4m3_headroom_db: f64,
    #[napi(js_name = "bf16MinNormalMargin")]
    pub bf16_min_normal_margin: f64,
    pub spectral_norm: Option<f64>,
    pub stable_rank: Option<f64>,
    pub has_non_finite: bool,
}

impl From<TensorNormMetrics> for TensorNormMetricsInfo {
    fn from(m: TensorNormMetrics) -> Self {
        Self {
            numel: m.numel as u32,
            l1_norm: m.l1_norm,
            l2_norm: m.l2_norm,
            linf_norm: m.linf_norm,
            rms_norm: m.rms_norm,
            crest_factor: m.crest_factor,
            zero_fraction: m.zero_fraction,
            subnormal_fraction: m.subnormal_fraction,
            nan_count: m.nan_count as u32,
            pos_inf_count: m.pos_inf_count as u32,
            neg_inf_count: m.neg_inf_count as u32,
            fp8_e4m3_headroom_db: m.fp8_e4m3_headroom_db,
            bf16_min_normal_margin: m.bf16_min_normal_margin,
            spectral_norm: m.spectral_norm,
            stable_rank: m.stable_rank,
            has_non_finite: m.has_non_finite(),
        }
    }
}

#[napi(object)]
pub struct DiagnosticFindingInfo {
    pub severity: String,
    pub category: String,
    pub path_id: u32,
    pub message: String,
}

impl From<&DiagnosticFinding> for DiagnosticFindingInfo {
    fn from(f: &DiagnosticFinding) -> Self {
        Self {
            severity: severity_to_string(f.severity),
            category: f.category.to_owned(),
            path_id: f.path_id,
            message: f.message.clone(),
        }
    }
}

#[napi(object)]
pub struct LayerNormHealthInfo {
    pub path_id: u32,
    pub layer_name: String,
    pub weight_norms: TensorNormMetricsInfo,
    pub grad_norms: Option<TensorNormMetricsInfo>,
    pub activation_norms: Option<TensorNormMetricsInfo>,
    pub update_norms: Option<TensorNormMetricsInfo>,
    pub update_to_weight_ratio: Option<f64>,
    pub grad_to_weight_ratio: Option<f64>,
    pub grad_norm_z_score: Option<f64>,
    pub clip_saturated: bool,
}

impl From<LayerNormHealth> for LayerNormHealthInfo {
    fn from(h: LayerNormHealth) -> Self {
        Self {
            path_id: h.path_id,
            layer_name: h.layer_name,
            weight_norms: h.weight_norms.into(),
            grad_norms: h.grad_norms.map(Into::into),
            activation_norms: h.activation_norms.map(Into::into),
            update_norms: h.update_norms.map(Into::into),
            update_to_weight_ratio: h.update_to_weight_ratio,
            grad_to_weight_ratio: h.grad_to_weight_ratio,
            grad_norm_z_score: h.grad_norm_z_score,
            clip_saturated: h.clip_saturated,
        }
    }
}

#[napi(object)]
pub struct LayerFlowRatioInfo {
    pub from_layer: String,
    pub to_layer: String,
    pub grad_norm_ratio: f64,
}

impl From<LayerFlowRatio> for LayerFlowRatioInfo {
    fn from(fr: LayerFlowRatio) -> Self {
        Self {
            from_layer: fr.from_layer,
            to_layer: fr.to_layer,
            grad_norm_ratio: fr.grad_norm_ratio,
        }
    }
}

#[napi(object)]
pub struct NormCheckReportInfo {
    pub step: i64,
    pub layers: Vec<LayerNormHealthInfo>,
    pub flow_ratios: Vec<LayerFlowRatioInfo>,
    #[napi(js_name = "globalParamL2")]
    pub global_param_l2: f64,
    #[napi(js_name = "globalGradL2")]
    pub global_grad_l2: f64,
    pub clip_saturation_rate: f64,
    pub findings: Vec<DiagnosticFindingInfo>,
    pub has_critical: bool,
}

impl From<NormCheckReport> for NormCheckReportInfo {
    fn from(r: NormCheckReport) -> Self {
        let has_critical = r
            .inspect_report
            .findings
            .iter()
            .any(|f| f.severity == SeverityLevel::Critical);
        let findings = r
            .inspect_report
            .findings
            .iter()
            .map(DiagnosticFindingInfo::from)
            .collect();
        Self {
            step: r.step as i64,
            layers: r.layers.into_iter().map(Into::into).collect(),
            flow_ratios: r.flow_ratios.into_iter().map(Into::into).collect(),
            global_param_l2: r.global_param_l2,
            global_grad_l2: r.global_grad_l2,
            clip_saturation_rate: r.clip_saturation_rate,
            findings,
            has_critical,
        }
    }
}

// ============================================================================
