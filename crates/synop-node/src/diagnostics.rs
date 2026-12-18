//! Layer 3b Deep Diagnostics Suite (`synop_inspect`) Node-API v9 bindings:
//! - [`JacobianLens`]: exact Jacobi SVD, matrix-free JVP/VJP spectral analysis, multi-layer
//!   dynamical isometry profiling, and column/row $L_2$ sensitivity maps.
//! - [`GradientChecker`]: Forward 1st / Central 2nd / Richardson 4th finite-difference scalar &
//!   Jacobian checks, matrix-free VJP/JVP adjoint check, Hessian symmetry, gradgrad check, and
//!   bitwise determinism verification.
//! - [`NormChecker`]: exact tensor norm & dynamic-range metrics (`L1/L2/Linf/RMS/Crest`,
//!   FP8 E4M3 headroom, BF16 min-normal margin, 2D power-iteration spectral norm & stable rank)
//!   and stateful step-level norm health / update-to-weight / Welford spike monitoring.
//! - [`NativeDiagnosticsSuite`]: unified stateful orchestrator with RFC 8259 JSON, GitHub-Flavored
//!   Markdown, self-contained interactive SVG HTML exporters, and deterministic `dispose()` RAII.

use std::cell::RefCell;

use napi::bindgen_prelude::*;
use napi::{Env, JsFunction, JsObject, JsTypedArray, JsUnknown, NapiRaw, TypedArrayType, ValueType};
use napi_derive::napi;

use synop_inspect::{
    AdjointCheckReport, DeterminismCheckReport, DiagnosticFinding, DiagnosticsSuite,
    DynamicalIsometryProfile, FiniteDiffMethod, GradCheckConfig, GradCheckReport,
    GradCheckSummary, GradientChecker, HessianSymmetryReport, InspectError, InspectResult,
    JacobianLayerSummary, JacobianLens, JacobianLensConfig, JacobianSpectrumReport,
    LayerFlowRatio, LayerIsometryRecord, LayerJacobianSpec, LayerNormHealth, LayerNormInput,
    LinearMapFn, NormCheckReport, NormChecker, NormCheckerConfig, SensitivityMap, SeverityLevel,
    TensorNormMetrics,
};

// ============================================================================
// Error & JS Value Conversion Helpers
// ============================================================================

fn inspect_err(e: InspectError) -> Error {
    match e {
        InspectError::InvalidArgument(_)
        | InspectError::InvalidArgumentDetail(_)
        | InspectError::EmptyObservation(_) => Error::new(Status::InvalidArg, e.to_string()),
        _ => Error::new(Status::GenericFailure, e.to_string()),
    }
}

fn stash_cb_error(err_slot: &RefCell<Option<Error>>, err: Error) -> InspectError {
    let msg = err.reason.clone();
    let mut slot = err_slot.borrow_mut();
    if slot.is_none() {
        *slot = Some(err);
    }
    InspectError::InvalidArgumentDetail(msg)
}

fn finish_with_cb_error<T>(res: InspectResult<T>, err_slot: &RefCell<Option<Error>>) -> Result<T> {
    if let Some(js_err) = err_slot.borrow_mut().take() {
        return Err(js_err);
    }
    res.map_err(inspect_err)
}

fn slice_f64_to_js_unknown(env: Env, xs: &[f64]) -> Result<JsUnknown> {
    // SAFETY: `env` is the active N-API environment on the JS thread.
    let raw = unsafe { ToNapiValue::to_napi_value(env.raw(), xs.to_vec()) }?;
    // SAFETY: `raw` was freshly created in `env`.
    unsafe { JsUnknown::from_napi_value(env.raw(), raw) }
}

fn js_unknown_to_f64_vec(env: Env, val: JsUnknown, label: &str) -> Result<Vec<f64>> {
    // SAFETY: `val` is a valid N-API value handle in the active `env`.
    let raw = unsafe { val.raw() };
    if val.is_typedarray()? {
        // SAFETY: Verified `val` is a TypedArray in `env`.
        let ta = unsafe { JsTypedArray::from_napi_value(env.raw(), raw) }?;
        let ta_val = ta.into_value()?;
        return match ta_val.typedarray_type {
            TypedArrayType::Float64 => {
                // SAFETY: Verified `TypedArrayType::Float64`.
                let arr = unsafe { Float64Array::from_napi_value(env.raw(), raw) }?;
                Ok(arr.as_ref().to_vec())
            }
            TypedArrayType::Float32 => {
                // SAFETY: Verified `TypedArrayType::Float32`.
                let arr = unsafe { Float32Array::from_napi_value(env.raw(), raw) }?;
                Ok(arr.as_ref().iter().map(|&v| v as f64).collect())
            }
            other => Err(Error::new(
                Status::InvalidArg,
                format!("{label}: expected Float64Array, Float32Array, or number[], got {other:?}"),
            )),
        };
    }
    if val.is_array()? {
        // SAFETY: Verified `val` is a JS Array in `env`.
        return unsafe { Vec::<f64>::from_napi_value(env.raw(), raw) };
    }
    Err(Error::new(
        Status::InvalidArg,
        format!("{label}: expected Float64Array, Float32Array, or number[]"),
    ))
}

fn js_unknown_to_f32_vec(env: Env, val: JsUnknown, label: &str) -> Result<Vec<f32>> {
    // SAFETY: `val` is a valid N-API value handle in the active `env`.
    let raw = unsafe { val.raw() };
    if val.is_typedarray()? {
        // SAFETY: Verified `val` is a TypedArray in `env`.
        let ta = unsafe { JsTypedArray::from_napi_value(env.raw(), raw) }?;
        let ta_val = ta.into_value()?;
        return match ta_val.typedarray_type {
            TypedArrayType::Float32 => {
                // SAFETY: Verified `TypedArrayType::Float32`.
                let arr = unsafe { Float32Array::from_napi_value(env.raw(), raw) }?;
                Ok(arr.as_ref().to_vec())
            }
            TypedArrayType::Float64 => {
                // SAFETY: Verified `TypedArrayType::Float64`.
                let arr = unsafe { Float64Array::from_napi_value(env.raw(), raw) }?;
                Ok(arr.as_ref().iter().map(|&v| v as f32).collect())
            }
            other => Err(Error::new(
                Status::InvalidArg,
                format!("{label}: expected Float32Array, Float64Array, or number[], got {other:?}"),
            )),
        };
    }
    if val.is_array()? {
        // SAFETY: Verified `val` is a JS Array in `env`.
        let v = unsafe { Vec::<f64>::from_napi_value(env.raw(), raw) }?;
        return Ok(v.into_iter().map(|x| x as f32).collect());
    }
    Err(Error::new(
        Status::InvalidArg,
        format!("{label}: expected Float32Array, Float64Array, or number[]"),
    ))
}

fn opt_js_unknown_to_f32_vec(
    env: Env,
    val: Option<JsUnknown>,
    label: &str,
) -> Result<Option<Vec<f32>>> {
    match val {
        None => Ok(None),
        Some(v) => match v.get_type()? {
            ValueType::Null | ValueType::Undefined => Ok(None),
            _ => js_unknown_to_f32_vec(env, v, label).map(Some),
        },
    }
}

fn call_js_vec_fn(
    env: Env,
    func: &JsFunction,
    input: &[f64],
    label: &str,
    err_slot: &RefCell<Option<Error>>,
) -> InspectResult<Vec<f64>> {
    let arg = slice_f64_to_js_unknown(env, input).map_err(|e| stash_cb_error(err_slot, e))?;
    let ret: JsUnknown = func
        .call(None, &[arg])
        .map_err(|e| stash_cb_error(err_slot, e))?;
    js_unknown_to_f64_vec(env, ret, label).map_err(|e| stash_cb_error(err_slot, e))
}

fn call_js_scalar_fn(
    env: Env,
    func: &JsFunction,
    input: &[f64],
    label: &str,
    err_slot: &RefCell<Option<Error>>,
) -> InspectResult<f64> {
    let arg = slice_f64_to_js_unknown(env, input).map_err(|e| stash_cb_error(err_slot, e))?;
    let ret: JsUnknown = func
        .call(None, &[arg])
        .map_err(|e| stash_cb_error(err_slot, e))?;
    let ty = ret.get_type().map_err(|e| stash_cb_error(err_slot, e))?;
    if ty != ValueType::Number {
        return Err(stash_cb_error(
            err_slot,
            Error::new(Status::InvalidArg, format!("{label}: callback must return a number")),
        ));
    }
    // SAFETY: Verified `ValueType::Number`.
    unsafe { f64::from_napi_value(env.raw(), ret.raw()) }.map_err(|e| stash_cb_error(err_slot, e))
}

fn call_js_nullary_vec_fn(
    env: Env,
    func: &JsFunction,
    label: &str,
    err_slot: &RefCell<Option<Error>>,
) -> InspectResult<Vec<f64>> {
    let ret: JsUnknown = func
        .call_without_args(None)
        .map_err(|e| stash_cb_error(err_slot, e))?;
    js_unknown_to_f64_vec(env, ret, label).map_err(|e| stash_cb_error(err_slot, e))
}

fn parse_seed(seed: Option<Either<BigInt, f64>>, default_seed: u64) -> Result<u64> {
    match seed {
        None => Ok(default_seed),
        Some(Either::A(bi)) => Ok(bi.get_u64().1),
        Some(Either::B(n)) => {
            if !n.is_finite() || n < 0.0 {
                return Err(Error::new(
                    Status::InvalidArg,
                    "seed must be a non-negative finite integer or bigint",
                ));
            }
            Ok(n as u64)
        }
    }
}

fn parse_step(step: i64) -> Result<u64> {
    if step < 0 {
        return Err(Error::new(Status::InvalidArg, "step must be >= 0"));
    }
    Ok(step as u64)
}

fn parse_finite_diff_method(method: &str) -> Result<FiniteDiffMethod> {
    match method.to_ascii_lowercase().as_str() {
        "forward1st" | "forward_1st" | "forward" => Ok(FiniteDiffMethod::Forward1st),
        "central2nd" | "central_2nd" | "central" => Ok(FiniteDiffMethod::Central2nd),
        "richardson4th" | "richardson_4th" | "richardson" => Ok(FiniteDiffMethod::Richardson4th),
        other => Err(Error::new(
            Status::InvalidArg,
            format!(
                "unknown finite-difference method '{other}'; expected 'forward1st', 'central2nd', or 'richardson4th'"
            ),
        )),
    }
}

fn severity_to_string(sev: SeverityLevel) -> String {
    match sev {
        SeverityLevel::Info => "INFO".to_owned(),
        SeverityLevel::Warn => "WARN".to_owned(),
        SeverityLevel::Critical => "CRITICAL".to_owned(),
    }
}

fn require_js_fn(env: Env, obj: &JsObject, prop: &str, ctx: &str) -> Result<JsFunction> {
    if !obj.has_named_property(prop)? {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{ctx}: missing required function property '{prop}'"),
        ));
    }
    let val: JsUnknown = obj.get_named_property(prop)?;
    if val.get_type()? != ValueType::Function {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{ctx}: property '{prop}' must be a function"),
        ));
    }
    // SAFETY: Verified `ValueType::Function`.
    unsafe { JsFunction::from_napi_value(env.raw(), val.raw()) }
}

fn get_opt_u32_prop(obj: &JsObject, prop: &str) -> Result<Option<u32>> {
    if !obj.has_named_property(prop)? {
        return Ok(None);
    }
    let val: JsUnknown = obj.get_named_property(prop)?;
    match val.get_type()? {
        ValueType::Null | ValueType::Undefined => Ok(None),
        ValueType::Number => obj.get_named_property::<u32>(prop).map(Some),
        _ => Err(Error::new(
            Status::InvalidArg,
            format!("property '{prop}' must be a number"),
        )),
    }
}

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

fn build_jacobian_config(cfg: Option<JacobianLensConfigInput>) -> Result<JacobianLensConfig> {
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

fn build_grad_check_config(cfg: Option<GradCheckConfigInput>) -> Result<GradCheckConfig> {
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

fn build_norm_config(cfg: Option<NormCheckerConfigInput>) -> Result<NormCheckerConfig> {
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
// 1. JacobianLens Free Functions
// ============================================================================

/// Exact Jacobian singular-value spectrum via cyclic Jacobi SVD on the smaller Gram matrix.
#[napi]
pub fn diag_jacobian_exact_matrix(
    jac_row_major: Vec<f64>,
    out_dim: u32,
    in_dim: u32,
) -> Result<JacobianSpectrumInfo> {
    let report =
        JacobianLens::analyze_exact_matrix(&jac_row_major, out_dim as usize, in_dim as usize)
            .map_err(inspect_err)?;
    Ok(report.into())
}

/// Matrix-free Jacobian spectral analysis invoking synchronous JS `jvpFn` and `vjpFn` callbacks
/// on the N-API thread (Hutchinson Frobenius estimator + MGS2 subspace iteration + Rayleigh-Ritz).
#[napi]
pub fn diag_jacobian_matrix_free(
    env: Env,
    in_dim: u32,
    out_dim: u32,
    jvp_fn: JsFunction,
    vjp_fn: JsFunction,
    config: Option<JacobianLensConfigInput>,
) -> Result<JacobianSpectrumInfo> {
    let cfg = build_jacobian_config(config)?;
    let lens = JacobianLens::new(cfg).map_err(inspect_err)?;
    let err_slot = RefCell::new(None);

    let res = lens.analyze_matrix_free(
        in_dim as usize,
        out_dim as usize,
        |v| call_js_vec_fn(env, &jvp_fn, v, "diagJacobianMatrixFree jvpFn", &err_slot),
        |u| call_js_vec_fn(env, &vjp_fn, u, "diagJacobianMatrixFree vjpFn", &err_slot),
    );
    finish_with_cb_error(res, &err_slot).map(Into::into)
}

/// Multi-layer dynamical isometry profiler accepting layer specs
/// `{ layerName (or name), inDim, outDim, jvpFn, vjpFn }` with synchronous JS callbacks.
#[napi]
pub fn diag_jacobian_dynamical_isometry(
    env: Env,
    layers: Vec<JsObject>,
    config: Option<JacobianLensConfigInput>,
) -> Result<DynamicalIsometryProfileInfo> {
    let cfg = build_jacobian_config(config)?;
    let lens = JacobianLens::new(cfg).map_err(inspect_err)?;
    let err_slot = RefCell::new(None);

    struct ParsedLayer {
        name: String,
        in_dim: usize,
        out_dim: usize,
        jvp: JsFunction,
        vjp: JsFunction,
    }

    let mut parsed = Vec::with_capacity(layers.len());
    for (idx, obj) in layers.into_iter().enumerate() {
        let ctx = format!("diagJacobianDynamicalIsometry layers[{idx}]");
        let name: String = if obj.has_named_property("layerName")? {
            obj.get_named_property("layerName")?
        } else if obj.has_named_property("name")? {
            obj.get_named_property("name")?
        } else {
            return Err(Error::new(
                Status::InvalidArg,
                format!("{ctx}: missing 'layerName' (or 'name') string property"),
            ));
        };
        let in_dim: u32 = obj.get_named_property("inDim")?;
        let out_dim: u32 = obj.get_named_property("outDim")?;
        let jvp = require_js_fn(env, &obj, "jvpFn", &ctx)?;
        let vjp = require_js_fn(env, &obj, "vjpFn", &ctx)?;
        parsed.push(ParsedLayer {
            name,
            in_dim: in_dim as usize,
            out_dim: out_dim as usize,
            jvp,
            vjp,
        });
    }

    type BoxedLinearMap<'a> = Box<dyn Fn(&[f64]) -> InspectResult<Vec<f64>> + 'a>;
    let mut closures: Vec<(BoxedLinearMap<'_>, BoxedLinearMap<'_>)> =
        Vec::with_capacity(parsed.len());
    for layer in &parsed {
        let jvp_ref = &layer.jvp;
        let vjp_ref = &layer.vjp;
        let jvp_cb: BoxedLinearMap<'_> = Box::new(|v: &[f64]| {
            call_js_vec_fn(env, jvp_ref, v, "dynamicalIsometry jvpFn", &err_slot)
        });
        let vjp_cb: BoxedLinearMap<'_> = Box::new(|u: &[f64]| {
            call_js_vec_fn(env, vjp_ref, u, "dynamicalIsometry vjpFn", &err_slot)
        });
        closures.push((jvp_cb, vjp_cb));
    }

    let specs: Vec<LayerJacobianSpec<'_>> = parsed
        .iter()
        .zip(closures.iter())
        .map(|(layer, (jvp_cb, vjp_cb))| {
            let jvp_fn: LinearMapFn<'_> = jvp_cb.as_ref();
            let vjp_fn: LinearMapFn<'_> = vjp_cb.as_ref();
            (layer.name.as_str(), layer.in_dim, layer.out_dim, jvp_fn, vjp_fn)
        })
        .collect();

    let res = lens.analyze_dynamical_isometry(&specs);
    finish_with_cb_error(res, &err_slot).map(Into::into)
}

/// Column/row $L_2$ input-output sensitivity map of a row-major `outDim x inDim` Jacobian.
#[napi]
pub fn diag_jacobian_sensitivity(
    jac_row_major: Vec<f64>,
    out_dim: u32,
    in_dim: u32,
    top_k: Option<u32>,
) -> Result<SensitivityMapInfo> {
    let k = top_k.unwrap_or(in_dim) as usize;
    let map = JacobianLens::sensitivity_from_matrix(
        &jac_row_major,
        out_dim as usize,
        in_dim as usize,
        k,
    )
    .map_err(inspect_err)?;
    Ok(map.into())
}

// ============================================================================
// 2. GradientChecker Free Functions
// ============================================================================

/// Finite-difference verification (`forward1st` / `central2nd` / `richardson4th`) of a scalar
/// function `f: R^n -> R` against its analytic gradient.
#[napi]
pub fn diag_grad_check_scalar(
    env: Env,
    x: Vec<f64>,
    analytic_grad: Vec<f64>,
    f_fn: JsFunction,
    config: Option<GradCheckConfigInput>,
) -> Result<GradCheckReportInfo> {
    let cfg = build_grad_check_config(config)?;
    let checker = GradientChecker::new(cfg);
    let err_slot = RefCell::new(None);

    let res = checker.check_scalar_grad(&x, &analytic_grad, |pt| {
        call_js_scalar_fn(env, &f_fn, pt, "diagGradCheckScalar fFn", &err_slot)
    });
    finish_with_cb_error(res, &err_slot).map(Into::into)
}

/// Finite-difference verification of an analytic row-major Jacobian `outDim x inDim` against
/// a vector-valued function `fVec: R^n -> R^m`.
#[napi]
pub fn diag_grad_check_jacobian(
    env: Env,
    x: Vec<f64>,
    out_dim: u32,
    analytic_jac_row_major: Vec<f64>,
    f_vec_fn: JsFunction,
    config: Option<GradCheckConfigInput>,
) -> Result<GradCheckReportInfo> {
    let cfg = build_grad_check_config(config)?;
    let checker = GradientChecker::new(cfg);
    let err_slot = RefCell::new(None);

    let res = checker.check_jacobian(&x, out_dim as usize, &analytic_jac_row_major, |pt| {
        call_js_vec_fn(env, &f_vec_fn, pt, "diagGradCheckJacobian fVecFn", &err_slot)
    });
    finish_with_cb_error(res, &err_slot).map(Into::into)
}

/// Matrix-free $O(1)$ adjoint consistency check verifying `<J v, u> == <v, J^T u>` across
/// deterministic `PhiloxRng` Gaussian probes.
#[napi]
pub fn diag_grad_check_adjoint(
    env: Env,
    in_dim: u32,
    out_dim: u32,
    jvp_fn: JsFunction,
    vjp_fn: JsFunction,
    config: Option<GradCheckConfigInput>,
) -> Result<AdjointCheckReportInfo> {
    let cfg = build_grad_check_config(config)?;
    let checker = GradientChecker::new(cfg);
    let err_slot = RefCell::new(None);

    let res = checker.check_adjoint_vjp_jvp(
        in_dim as usize,
        out_dim as usize,
        |v| call_js_vec_fn(env, &jvp_fn, v, "diagGradCheckAdjoint jvpFn", &err_slot),
        |u| call_js_vec_fn(env, &vjp_fn, u, "diagGradCheckAdjoint vjpFn", &err_slot),
    );
    finish_with_cb_error(res, &err_slot).map(Into::into)
}

/// Matrix-free Hessian symmetry check verifying `<u, H v> == <v, H u>`.
#[napi]
pub fn diag_grad_check_hessian_symmetry(
    env: Env,
    dim: u32,
    hvp_fn: JsFunction,
    config: Option<GradCheckConfigInput>,
) -> Result<HessianSymmetryReportInfo> {
    let cfg = build_grad_check_config(config)?;
    let checker = GradientChecker::new(cfg);
    let err_slot = RefCell::new(None);

    let res = checker.check_hessian_symmetry(dim as usize, |v| {
        call_js_vec_fn(env, &hvp_fn, v, "diagGradCheckHessianSymmetry hvpFn", &err_slot)
    });
    finish_with_cb_error(res, &err_slot).map(Into::into)
}

/// Verifies an analytic Hessian-vector product `H(x) v` against directional finite differences
/// of `gradFn(x + t v)`.
#[napi]
pub fn diag_grad_check_gradgrad(
    env: Env,
    x: Vec<f64>,
    v: Vec<f64>,
    analytic_hvp: Vec<f64>,
    grad_fn: JsFunction,
    config: Option<GradCheckConfigInput>,
) -> Result<GradCheckReportInfo> {
    let cfg = build_grad_check_config(config)?;
    let checker = GradientChecker::new(cfg);
    let err_slot = RefCell::new(None);

    let res = checker.check_gradgrad(&x, &v, &analytic_hvp, |pt| {
        call_js_vec_fn(env, &grad_fn, pt, "diagGradCheckGradgrad gradFn", &err_slot)
    });
    finish_with_cb_error(res, &err_slot).map(Into::into)
}

/// Repeatedly evaluates `evalFn()` to check exact IEEE-754 bitwise determinism, drift,
/// non-finite values, and subnormal counts.
#[napi]
pub fn diag_grad_check_determinism(
    env: Env,
    eval_fn: JsFunction,
    config: Option<GradCheckConfigInput>,
) -> Result<DeterminismCheckReportInfo> {
    let cfg = build_grad_check_config(config)?;
    let checker = GradientChecker::new(cfg);
    let err_slot = RefCell::new(None);

    let res = checker.check_determinism_and_finiteness(|| {
        call_js_nullary_vec_fn(env, &eval_fn, "diagGradCheckDeterminism evalFn", &err_slot)
    });
    finish_with_cb_error(res, &err_slot).map(Into::into)
}

// ============================================================================
// 3. NormChecker Free Function & Stateful Class
// ============================================================================

fn resolve_matrix_shape(rows: Option<u32>, cols: Option<u32>) -> Result<Option<(usize, usize)>> {
    match (rows, cols) {
        (Some(r), Some(c)) => Ok(Some((r as usize, c as usize))),
        (None, None) => Ok(None),
        _ => Err(Error::new(
            Status::InvalidArg,
            "rows and cols must either both be provided or both be omitted",
        )),
    }
}

/// Computes exact L1/L2/Linf/RMS/Crest, sparsity, non-finite counts, FP8 E4M3 & BF16 headroom,
/// and (when `rows` & `cols` are supplied) 2D power-iteration spectral norm & stable rank.
///
/// Accepts `Float32Array`, `Float64Array`, or `number[]`.
#[napi]
pub fn diag_tensor_norms(
    env: Env,
    data: JsUnknown,
    rows: Option<u32>,
    cols: Option<u32>,
    power_iters: Option<u32>,
) -> Result<TensorNormMetricsInfo> {
    let values = js_unknown_to_f32_vec(env, data, "diagTensorNorms data")?;
    let shape = resolve_matrix_shape(rows, cols)?;
    let mut cfg = NormCheckerConfig::default();
    if let Some(iters) = power_iters {
        cfg.spectral_power_iters = iters as usize;
    }
    let checker = NormChecker::new(cfg).map_err(inspect_err)?;
    Ok(checker.compute_tensor_norms(&values, shape).into())
}

struct OwnedLayerNormInput {
    path_id: u32,
    layer_name: String,
    weights: Vec<f32>,
    weight_shape: Option<(usize, usize)>,
    grads: Option<Vec<f32>>,
    activations: Option<Vec<f32>>,
    updates: Option<Vec<f32>>,
}

impl OwnedLayerNormInput {
    fn as_borrowed(&self) -> LayerNormInput<'_> {
        let mut inp = LayerNormInput::new(self.path_id, &self.layer_name, &self.weights);
        if let Some((r, c)) = self.weight_shape {
            inp = inp.with_weight_shape(r, c);
        }
        if let Some(ref g) = self.grads {
            inp = inp.with_grads(g);
        }
        if let Some(ref a) = self.activations {
            inp = inp.with_activations(a);
        }
        if let Some(ref u) = self.updates {
            inp = inp.with_updates(u);
        }
        inp
    }
}

fn parse_layer_norm_object(
    env: Env,
    obj: &JsObject,
    default_path_id: u32,
    ctx: &str,
) -> Result<OwnedLayerNormInput> {
    let layer_name: String = if obj.has_named_property("layerName")? {
        obj.get_named_property("layerName")?
    } else if obj.has_named_property("name")? {
        obj.get_named_property("name")?
    } else {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{ctx}: missing 'layerName' (or 'name') property"),
        ));
    };
    let path_id = get_opt_u32_prop(obj, "pathId")?.unwrap_or(default_path_id);
    if !obj.has_named_property("weights")? {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{ctx}: missing required 'weights' buffer"),
        ));
    }
    let weights_val: JsUnknown = obj.get_named_property("weights")?;
    let weights = js_unknown_to_f32_vec(env, weights_val, &format!("{ctx}.weights"))?;

    let rows = get_opt_u32_prop(obj, "rows")?;
    let cols = get_opt_u32_prop(obj, "cols")?;
    let weight_shape = resolve_matrix_shape(rows, cols)?;

    let grads = if obj.has_named_property("grads")? {
        let v: JsUnknown = obj.get_named_property("grads")?;
        opt_js_unknown_to_f32_vec(env, Some(v), &format!("{ctx}.grads"))?
    } else {
        None
    };
    let activations = if obj.has_named_property("activations")? {
        let v: JsUnknown = obj.get_named_property("activations")?;
        opt_js_unknown_to_f32_vec(env, Some(v), &format!("{ctx}.activations"))?
    } else {
        None
    };
    let updates = if obj.has_named_property("updates")? {
        let v: JsUnknown = obj.get_named_property("updates")?;
        opt_js_unknown_to_f32_vec(env, Some(v), &format!("{ctx}.updates"))?
    } else {
        None
    };

    Ok(OwnedLayerNormInput {
        path_id,
        layer_name,
        weights,
        weight_shape,
        grads,
        activations,
        updates,
    })
}

/// Stateful layer-wise norm, update-to-weight ratio, spectral rank, gradient flow, and
/// Welford z-score spike monitor with deterministic `dispose()` RAII.
#[napi]
pub struct NativeNormChecker {
    inner: Option<NormChecker>,
}

impl NativeNormChecker {
    fn inner_ref(&self) -> Result<&NormChecker> {
        self.inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("NormChecker has already been disposed"))
    }

    fn inner_mut(&mut self) -> Result<&mut NormChecker> {
        self.inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("NormChecker has already been disposed"))
    }
}

#[napi]
impl NativeNormChecker {
    #[napi(constructor)]
    pub fn new(config: Option<NormCheckerConfigInput>) -> Result<Self> {
        let cfg = build_norm_config(config)?;
        let checker = NormChecker::new(cfg).map_err(inspect_err)?;
        Ok(Self {
            inner: Some(checker),
        })
    }

    #[napi]
    pub fn compute_tensor_norms(
        &self,
        env: Env,
        data: JsUnknown,
        rows: Option<u32>,
        cols: Option<u32>,
    ) -> Result<TensorNormMetricsInfo> {
        let checker = self.inner_ref()?;
        let values = js_unknown_to_f32_vec(env, data, "NormChecker.computeTensorNorms data")?;
        let shape = resolve_matrix_shape(rows, cols)?;
        Ok(checker.compute_tensor_norms(&values, shape).into())
    }

    #[napi]
    pub fn observe_step(
        &mut self,
        env: Env,
        step: i64,
        layers: Vec<JsObject>,
        grad_clip_threshold: Option<f64>,
    ) -> Result<NormCheckReportInfo> {
        let step_u64 = parse_step(step)?;
        let mut owned = Vec::with_capacity(layers.len());
        for (idx, obj) in layers.iter().enumerate() {
            owned.push(parse_layer_norm_object(
                env,
                obj,
                idx as u32,
                &format!("NormChecker.observeStep layers[{idx}]"),
            )?);
        }
        let borrowed: Vec<LayerNormInput<'_>> =
            owned.iter().map(OwnedLayerNormInput::as_borrowed).collect();
        let report = self
            .inner_mut()?
            .observe_step(step_u64, &borrowed, grad_clip_threshold)
            .map_err(inspect_err)?;
        Ok(report.into())
    }

    #[napi]
    pub fn global_clip_saturation_rate(&self) -> Result<f64> {
        Ok(self.inner_ref()?.global_clip_saturation_rate())
    }

    #[napi]
    pub fn reset(&mut self) -> Result<()> {
        self.inner_mut()?.reset();
        Ok(())
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self) {
        self.inner = None;
    }
}

// ============================================================================
// 4. Unified DiagnosticsSuite Class
// ============================================================================

struct SuiteInner {
    suite: DiagnosticsSuite,
    jac_config: JacobianLensConfig,
    grad_config: GradCheckConfig,
    current_step: u64,
    next_path_id: u32,
    pending_layers: Vec<OwnedLayerNormInput>,
    pending_jacobians: Vec<JacobianLayerSummary>,
    pending_grad_checks: Vec<GradCheckSummary>,
    pending_grad_clip: Option<f64>,
    dirty: bool,
}

impl SuiteInner {
    fn alloc_path_id(&mut self, explicit: Option<u32>) -> u32 {
        match explicit {
            Some(id) => {
                if id >= self.next_path_id {
                    self.next_path_id = id.saturating_add(1);
                }
                id
            }
            None => {
                let id = self.next_path_id;
                self.next_path_id = self.next_path_id.saturating_add(1);
                id
            }
        }
    }

    fn ensure_snapshot(&mut self) -> Result<()> {
        if !self.dirty && self.suite.latest().is_some() {
            return Ok(());
        }
        let borrowed: Vec<LayerNormInput<'_>> = self
            .pending_layers
            .iter()
            .map(OwnedLayerNormInput::as_borrowed)
            .collect();
        self.suite
            .run_step(
                self.current_step,
                &borrowed,
                self.pending_grad_clip,
                self.pending_jacobians.clone(),
                self.pending_grad_checks.clone(),
                Vec::new(),
            )
            .map_err(inspect_err)?;
        self.dirty = false;
        Ok(())
    }
}

/// Unified stateful diagnostics suite aggregating layer norms, Jacobian spectra, and GradCheck
/// results with RFC 8259 JSON, Markdown, and self-contained interactive SVG HTML exporters.
#[napi]
pub struct NativeDiagnosticsSuite {
    inner: Option<SuiteInner>,
}

impl NativeDiagnosticsSuite {
    fn inner_ref(&self) -> Result<&SuiteInner> {
        self.inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("DiagnosticsSuite has already been disposed"))
    }

    fn inner_mut(&mut self) -> Result<&mut SuiteInner> {
        self.inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DiagnosticsSuite has already been disposed"))
    }
}

#[napi]
impl NativeDiagnosticsSuite {
    #[napi(constructor)]
    pub fn new(
        model_name: String,
        norm_config: Option<NormCheckerConfigInput>,
        jac_config: Option<JacobianLensConfigInput>,
        grad_config: Option<GradCheckConfigInput>,
    ) -> Result<Self> {
        let norm_cfg = build_norm_config(norm_config)?;
        let jac_cfg = build_jacobian_config(jac_config)?;
        let grad_cfg = build_grad_check_config(grad_config)?;
        let suite = DiagnosticsSuite::new(model_name, norm_cfg).map_err(inspect_err)?;
        Ok(Self {
            inner: Some(SuiteInner {
                suite,
                jac_config: jac_cfg,
                grad_config: grad_cfg,
                current_step: 0,
                next_path_id: 0,
                pending_layers: Vec::new(),
                pending_jacobians: Vec::new(),
                pending_grad_checks: Vec::new(),
                pending_grad_clip: None,
                dirty: true,
            }),
        })
    }

    #[napi(getter)]
    pub fn model_name(&self) -> Result<String> {
        Ok(self.inner_ref()?.suite.model_name().to_owned())
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    /// Deterministically releases all Rust-side diagnostic buffers and history (idempotent).
    #[napi]
    pub fn dispose(&mut self) {
        self.inner = None;
    }

    /// Sets the active step index for the pending snapshot.
    #[napi]
    pub fn set_step(&mut self, step: i64) -> Result<()> {
        let step_u64 = parse_step(step)?;
        let inner = self.inner_mut()?;
        inner.current_step = step_u64;
        inner.dirty = true;
        Ok(())
    }

    /// Sets an optional gradient-clipping threshold for clip-saturation detection.
    #[napi]
    pub fn set_grad_clip_threshold(&mut self, threshold: Option<f64>) -> Result<()> {
        let inner = self.inner_mut()?;
        inner.pending_grad_clip = threshold;
        inner.dirty = true;
        Ok(())
    }

    /// Records a layer's weights (and optional 2D shape, gradients, activations, parameter updates)
    /// into the current diagnostics step.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn observe_layer(
        &mut self,
        env: Env,
        layer_name: String,
        weights: JsUnknown,
        path_id: Option<u32>,
        rows: Option<u32>,
        cols: Option<u32>,
        grads: Option<JsUnknown>,
        activations: Option<JsUnknown>,
        updates: Option<JsUnknown>,
    ) -> Result<()> {
        let weights_vec = js_unknown_to_f32_vec(env, weights, "observeLayer weights")?;
        let weight_shape = resolve_matrix_shape(rows, cols)?;
        let grads_vec = opt_js_unknown_to_f32_vec(env, grads, "observeLayer grads")?;
        let acts_vec = opt_js_unknown_to_f32_vec(env, activations, "observeLayer activations")?;
        let updates_vec = opt_js_unknown_to_f32_vec(env, updates, "observeLayer updates")?;

        let inner = self.inner_mut()?;
        let pid = inner.alloc_path_id(path_id);
        inner.pending_layers.push(OwnedLayerNormInput {
            path_id: pid,
            layer_name,
            weights: weights_vec,
            weight_shape,
            grads: grads_vec,
            activations: acts_vec,
            updates: updates_vec,
        });
        inner.dirty = true;
        Ok(())
    }

    /// Records a layer's [`JacobianSpectrumInfo`] into the current diagnostics step.
    #[napi]
    pub fn record_jacobian(
        &mut self,
        layer_name: String,
        spectrum: JacobianSpectrumInfo,
        path_id: Option<u32>,
    ) -> Result<()> {
        let inner = self.inner_mut()?;
        let pid = inner.alloc_path_id(path_id);
        let report: JacobianSpectrumReport = (&spectrum).into();
        let summary =
            JacobianLayerSummary::from_spectrum(pid, layer_name, &report, &inner.jac_config);
        inner.pending_jacobians.push(summary);
        inner.dirty = true;
        Ok(())
    }

    /// Records all layers from a [`DynamicalIsometryProfileInfo`] into the current step.
    #[napi]
    pub fn record_isometry_profile(
        &mut self,
        profile: DynamicalIsometryProfileInfo,
        start_path_id: Option<u32>,
    ) -> Result<()> {
        let inner = self.inner_mut()?;
        let mut next_explicit = start_path_id;
        for rec_info in profile.layers {
            let pid = inner.alloc_path_id(next_explicit);
            if let Some(ref mut cur) = next_explicit {
                *cur = cur.saturating_add(1);
            }
            let rec = LayerIsometryRecord {
                layer_index: rec_info.layer_index as usize,
                layer_name: rec_info.layer_name,
                in_dim: rec_info.in_dim as usize,
                out_dim: rec_info.out_dim as usize,
                sigma_max: rec_info.sigma_max,
                sigma_min: rec_info.sigma_min,
                condition_number: rec_info.condition_number,
                mean_squared_gain_chi1: rec_info.mean_squared_gain_chi1,
                stable_rank: rec_info.stable_rank,
                log_sigma_max: rec_info.log_sigma_max,
                cumulative_log_gain: rec_info.cumulative_log_gain,
            };
            let summary = JacobianLayerSummary::from_isometry_record(pid, &rec, &inner.jac_config);
            inner.pending_jacobians.push(summary);
        }
        inner.dirty = true;
        Ok(())
    }

    /// Records a [`GradCheckReportInfo`] into the current diagnostics step.
    #[napi]
    pub fn record_grad_check(
        &mut self,
        name: String,
        report: GradCheckReportInfo,
        path_id: Option<u32>,
    ) -> Result<()> {
        let method = parse_finite_diff_method(&report.method)?;
        let inner = self.inner_mut()?;
        let pid = inner.alloc_path_id(path_id);
        let rust_rep = GradCheckReport {
            method,
            num_elements: report.num_elements as usize,
            passed: report.passed,
            max_abs_err: report.max_abs_err,
            max_rel_err: report.max_rel_err,
            mean_abs_err: report.mean_abs_err,
            worst_index: report.worst_index as usize,
            analytic_at_worst: report.analytic_at_worst,
            numeric_at_worst: report.numeric_at_worst,
            non_finite_count: report.non_finite_count as usize,
            numeric_grad: report.numeric_grad,
        };
        let summary = GradCheckSummary::from_grad_report(pid, name, &rust_rep, &inner.grad_config);
        inner.pending_grad_checks.push(summary);
        inner.dirty = true;
        Ok(())
    }

    /// Records an [`AdjointCheckReportInfo`] into the current diagnostics step.
    #[napi]
    pub fn record_adjoint_check(
        &mut self,
        name: String,
        report: AdjointCheckReportInfo,
        path_id: Option<u32>,
    ) -> Result<()> {
        let inner = self.inner_mut()?;
        let pid = inner.alloc_path_id(path_id);
        let rust_rep = AdjointCheckReport {
            num_probes: report.num_probes as usize,
            passed: report.passed,
            max_abs_err: report.max_abs_err,
            max_rel_err: report.max_rel_err,
            worst_probe: report.worst_probe as usize,
            jvp_dot_at_worst: report.jvp_dot_at_worst,
            vjp_dot_at_worst: report.vjp_dot_at_worst,
            non_finite_count: report.non_finite_count as usize,
        };
        let summary =
            GradCheckSummary::from_adjoint_report(pid, name, &rust_rep, &inner.grad_config);
        inner.pending_grad_checks.push(summary);
        inner.dirty = true;
        Ok(())
    }

    /// Commits the current pending observations as a snapshot and clears staging buffers for
    /// the next step.
    #[napi]
    pub fn flush_step(&mut self, next_step: Option<i64>) -> Result<()> {
        let next_u64 = match next_step {
            Some(s) => Some(parse_step(s)?),
            None => None,
        };
        let inner = self.inner_mut()?;
        inner.ensure_snapshot()?;
        inner.pending_layers.clear();
        inner.pending_jacobians.clear();
        inner.pending_grad_checks.clear();
        inner.current_step = next_u64.unwrap_or_else(|| inner.current_step.saturating_add(1));
        inner.dirty = false;
        Ok(())
    }

    /// Exports the latest diagnostics snapshot as strictly valid RFC 8259 JSON.
    #[napi]
    pub fn to_json(&mut self) -> Result<String> {
        let inner = self.inner_mut()?;
        inner.ensure_snapshot()?;
        inner.suite.export_latest_json().map_err(inspect_err)
    }

    /// Exports the latest diagnostics snapshot as GitHub-Flavored Markdown.
    #[napi]
    pub fn to_markdown(&mut self) -> Result<String> {
        let inner = self.inner_mut()?;
        inner.ensure_snapshot()?;
        inner.suite.export_latest_markdown().map_err(inspect_err)
    }

    /// Exports the latest diagnostics snapshot as a self-contained interactive SVG HTML5 dashboard.
    #[napi]
    pub fn to_html(&mut self) -> Result<String> {
        let inner = self.inner_mut()?;
        inner.ensure_snapshot()?;
        inner.suite.export_latest_html().map_err(inspect_err)
    }

    /// Returns `true` if any finding in the latest diagnostics snapshot has `CRITICAL` severity.
    #[napi]
    pub fn has_critical(&mut self) -> Result<bool> {
        let inner = self.inner_mut()?;
        inner.ensure_snapshot()?;
        Ok(inner
            .suite
            .latest()
            .is_some_and(|snap| snap.has_critical()))
    }
}
