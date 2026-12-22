use std::cell::RefCell;
use napi::bindgen_prelude::*;
use napi::{Env, JsFunction, JsObject, JsUnknown};
use napi_derive::napi;
use synop_inspect::{
    GradientChecker,
    InspectResult,
    JacobianLens,
    LayerJacobianSpec,
    LayerNormInput,
    LinearMapFn,
    NormChecker,
    NormCheckerConfig,
};

use super::interop::{
    call_js_nullary_vec_fn,
    call_js_scalar_fn,
    call_js_vec_fn,
    finish_with_cb_error,
    get_opt_u32_prop,
    inspect_err,
    js_unknown_to_f32_vec,
    opt_js_unknown_to_f32_vec,
    parse_step,
    require_js_fn,
};
use super::types::{
    AdjointCheckReportInfo,
    DeterminismCheckReportInfo,
    DynamicalIsometryProfileInfo,
    GradCheckConfigInput,
    GradCheckReportInfo,
    HessianSymmetryReportInfo,
    JacobianLensConfigInput,
    JacobianSpectrumInfo,
    NormCheckReportInfo,
    NormCheckerConfigInput,
    SensitivityMapInfo,
    TensorNormMetricsInfo,
    build_grad_check_config,
    build_jacobian_config,
    build_norm_config,
};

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

pub(super) fn resolve_matrix_shape(rows: Option<u32>, cols: Option<u32>) -> Result<Option<(usize, usize)>> {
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

pub(super) struct OwnedLayerNormInput {
    pub(super) path_id: u32,
    pub(super) layer_name: String,
    pub(super) weights: Vec<f32>,
    pub(super) weight_shape: Option<(usize, usize)>,
    pub(super) grads: Option<Vec<f32>>,
    pub(super) activations: Option<Vec<f32>>,
    pub(super) updates: Option<Vec<f32>>,
}

impl OwnedLayerNormInput {
    pub(super) fn as_borrowed(&self) -> LayerNormInput<'_> {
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
