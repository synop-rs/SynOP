//! PyO3 bindings for `synop-inspect` Deep Diagnostics Suite exposed on `synop._core.inspect`:
//! - [`PyJacobianLens`] (`JacobianLens`): exact Jacobi SVD, JVP materialization, matrix-free
//!   Hutchinson/Rayleigh-Ritz spectral analysis, multi-layer dynamical isometry, and sensitivity maps.
//! - [`PyGradientChecker`] (`GradientChecker`): 1st/2nd/4th-order Richardson finite-difference
//!   scalar & Jacobian checks, matrix-free VJP-JVP adjoint test, Hessian symmetry, grad-of-grad
//!   (HVP), and bitwise determinism checks.
//! - [`PyNormChecker`] (`NormChecker`): multi-norm tensor statistics, FP8/BF16 headroom, 2D
//!   spectral norm / stable rank, update-to-weight & grad-to-weight ratios, adjacent-layer flow,
//!   and online Welford spike alerts.
//! - [`PyDiagnosticsSuite`] (`DiagnosticsSuite`): unified step/layer diagnostics aggregator with
//!   RFC 8259 JSON, Markdown, self-contained SVG HTML, and Jupyter `_repr_html_()` support.

use std::cell::RefCell;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use synop_inspect::{
    AdjointCheckReport, DeterminismCheckReport, DiagnosticFinding, DiagnosticsSnapshot,
    DiagnosticsSuite, DynamicalIsometryProfile, FiniteDiffMethod, GradCheckConfig, GradCheckReport,
    GradCheckSummary, GradientChecker, HessianSymmetryReport, InspectError, InspectResult,
    JacobianLayerSummary, JacobianLens, JacobianLensConfig, JacobianSpectrumReport, LayerFlowRatio,
    LayerIsometryRecord, LayerJacobianSpec, LayerNormHealth, LayerNormInput, NormCheckReport,
    NormChecker, NormCheckerConfig, SensitivityMap, SeverityLevel, TensorNormMetrics,
};

// ============================================================================
// Error & Conversion Helpers
// ============================================================================

fn inspect_err(e: InspectError) -> PyErr {
    match e {
        InspectError::InvalidArgument(_)
        | InspectError::InvalidArgumentDetail(_)
        | InspectError::EmptyObservation(_) => PyValueError::new_err(e.to_string()),
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

fn severity_to_str(sev: SeverityLevel) -> &'static str {
    match sev {
        SeverityLevel::Info => "info",
        SeverityLevel::Warn => "warn",
        SeverityLevel::Critical => "critical",
    }
}

fn parse_fd_method(name: &str) -> PyResult<FiniteDiffMethod> {
    match name.to_ascii_lowercase().as_str() {
        "forward1st" | "forward" | "forward_1st" => Ok(FiniteDiffMethod::Forward1st),
        "central2nd" | "central" | "central_2nd" => Ok(FiniteDiffMethod::Central2nd),
        "richardson4th" | "richardson" | "richardson_4th" => Ok(FiniteDiffMethod::Richardson4th),
        other => Err(PyValueError::new_err(format!(
            "unknown finite-difference method '{other}' (expected 'forward1st', 'central2nd', or 'richardson4th')"
        ))),
    }
}

fn call_vec_to_vec(
    py: Python<'_>,
    cb: &Py<PyAny>,
    input: &[f64],
    err_slot: &RefCell<Option<PyErr>>,
) -> InspectResult<Vec<f64>> {
    let py_list = PyList::new(py, input);
    let arg = match py_list {
        Ok(l) => l,
        Err(e) => {
            *err_slot.borrow_mut() = Some(e);
            return Err(InspectError::Compute(
                "failed to construct Python input list".to_string(),
            ));
        }
    };
    match cb.bind(py).call1((arg,)).and_then(|res| res.extract::<Vec<f64>>()) {
        Ok(v) => Ok(v),
        Err(e) => {
            if err_slot.borrow().is_none() {
                *err_slot.borrow_mut() = Some(e);
            }
            Err(InspectError::Compute(
                "Python callback failed".to_string(),
            ))
        }
    }
}

fn call_vec_to_scalar(
    py: Python<'_>,
    cb: &Py<PyAny>,
    input: &[f64],
    err_slot: &RefCell<Option<PyErr>>,
) -> InspectResult<f64> {
    let py_list = PyList::new(py, input);
    let arg = match py_list {
        Ok(l) => l,
        Err(e) => {
            *err_slot.borrow_mut() = Some(e);
            return Err(InspectError::Compute(
                "failed to construct Python input list".to_string(),
            ));
        }
    };
    match cb.bind(py).call1((arg,)).and_then(|res| res.extract::<f64>()) {
        Ok(v) => Ok(v),
        Err(e) => {
            if err_slot.borrow().is_none() {
                *err_slot.borrow_mut() = Some(e);
            }
            Err(InspectError::Compute(
                "Python scalar callback failed".to_string(),
            ))
        }
    }
}

fn call_nullary_to_vec(
    py: Python<'_>,
    cb: &Py<PyAny>,
    err_slot: &RefCell<Option<PyErr>>,
) -> InspectResult<Vec<f64>> {
    match cb.bind(py).call0().and_then(|res| res.extract::<Vec<f64>>()) {
        Ok(v) => Ok(v),
        Err(e) => {
            if err_slot.borrow().is_none() {
                *err_slot.borrow_mut() = Some(e);
            }
            Err(InspectError::Compute(
                "Python determinism callback failed".to_string(),
            ))
        }
    }
}

fn ensure_callable(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Py<PyAny>> {
    if !obj.is_callable() {
        return Err(PyTypeError::new_err(format!("{name} must be callable")));
    }
    Ok(obj.clone().unbind())
}

// ============================================================================
// Dict Serializers
// ============================================================================

fn spectrum_to_dict<'py>(
    py: Python<'py>,
    rep: &JacobianSpectrumReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("in_dim", rep.in_dim)?;
    d.set_item("out_dim", rep.out_dim)?;
    d.set_item("singular_values", &rep.singular_values)?;
    d.set_item("sigma_max", rep.sigma_max)?;
    d.set_item("sigma_min", rep.sigma_min)?;
    d.set_item("condition_number", rep.condition_number)?;
    d.set_item("frobenius_norm_sq", rep.frobenius_norm_sq)?;
    d.set_item("frobenius_norm", rep.frobenius_norm)?;
    d.set_item("mean_squared_gain_chi1", rep.mean_squared_gain_chi1)?;
    d.set_item("stable_rank", rep.stable_rank)?;
    d.set_item("effective_rank", rep.effective_rank)?;
    d.set_item("is_exact", rep.is_exact)?;
    Ok(d)
}

fn isometry_record_to_dict<'py>(
    py: Python<'py>,
    rec: &LayerIsometryRecord,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("layer_index", rec.layer_index)?;
    d.set_item("layer_name", &rec.layer_name)?;
    d.set_item("in_dim", rec.in_dim)?;
    d.set_item("out_dim", rec.out_dim)?;
    d.set_item("sigma_max", rec.sigma_max)?;
    d.set_item("sigma_min", rec.sigma_min)?;
    d.set_item("condition_number", rec.condition_number)?;
    d.set_item("mean_squared_gain_chi1", rec.mean_squared_gain_chi1)?;
    d.set_item("stable_rank", rec.stable_rank)?;
    d.set_item("log_sigma_max", rec.log_sigma_max)?;
    d.set_item("cumulative_log_gain", rec.cumulative_log_gain)?;
    Ok(d)
}

fn isometry_profile_to_dict<'py>(
    py: Python<'py>,
    profile: &DynamicalIsometryProfile,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let layers: Vec<Bound<'py, PyDict>> = profile
        .layers
        .iter()
        .map(|rec| isometry_record_to_dict(py, rec))
        .collect::<PyResult<Vec<_>>>()?;
    d.set_item("layers", layers)?;
    d.set_item("total_log_gain", profile.total_log_gain)?;
    d.set_item("worst_vanishing_layer", profile.worst_vanishing_layer)?;
    d.set_item("worst_exploding_layer", profile.worst_exploding_layer)?;
    d.set_item("worst_rank_collapse_layer", profile.worst_rank_collapse_layer)?;
    Ok(d)
}

fn sensitivity_to_dict<'py>(
    py: Python<'py>,
    map: &SensitivityMap,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("in_dim", map.in_dim)?;
    d.set_item("out_dim", map.out_dim)?;
    d.set_item("input_l2_sensitivities", &map.input_l2_sensitivities)?;
    d.set_item("output_l2_sensitivities", &map.output_l2_sensitivities)?;
    d.set_item("top_influential_inputs", &map.top_influential_inputs)?;
    Ok(d)
}

fn grad_check_report_to_dict<'py>(
    py: Python<'py>,
    rep: &GradCheckReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("method", rep.method.name())?;
    d.set_item("num_elements", rep.num_elements)?;
    d.set_item("passed", rep.passed)?;
    d.set_item("max_abs_err", rep.max_abs_err)?;
    d.set_item("max_rel_err", rep.max_rel_err)?;
    d.set_item("mean_abs_err", rep.mean_abs_err)?;
    d.set_item("worst_index", rep.worst_index)?;
    d.set_item("analytic_at_worst", rep.analytic_at_worst)?;
    d.set_item("numeric_at_worst", rep.numeric_at_worst)?;
    d.set_item("non_finite_count", rep.non_finite_count)?;
    d.set_item("numeric_grad", &rep.numeric_grad)?;
    Ok(d)
}

fn adjoint_report_to_dict<'py>(
    py: Python<'py>,
    rep: &AdjointCheckReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("num_probes", rep.num_probes)?;
    d.set_item("passed", rep.passed)?;
    d.set_item("max_abs_err", rep.max_abs_err)?;
    d.set_item("max_rel_err", rep.max_rel_err)?;
    d.set_item("worst_probe", rep.worst_probe)?;
    d.set_item("jvp_dot_at_worst", rep.jvp_dot_at_worst)?;
    d.set_item("vjp_dot_at_worst", rep.vjp_dot_at_worst)?;
    d.set_item("non_finite_count", rep.non_finite_count)?;
    Ok(d)
}

fn hessian_sym_report_to_dict<'py>(
    py: Python<'py>,
    rep: &HessianSymmetryReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("num_probes", rep.num_probes)?;
    d.set_item("passed", rep.passed)?;
    d.set_item("max_abs_err", rep.max_abs_err)?;
    d.set_item("max_rel_err", rep.max_rel_err)?;
    d.set_item("worst_probe", rep.worst_probe)?;
    d.set_item("u_h_v_at_worst", rep.u_h_v_at_worst)?;
    d.set_item("v_h_u_at_worst", rep.v_h_u_at_worst)?;
    Ok(d)
}

fn determinism_report_to_dict<'py>(
    py: Python<'py>,
    rep: &DeterminismCheckReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("trials", rep.trials)?;
    d.set_item("bitwise_deterministic", rep.bitwise_deterministic)?;
    d.set_item("max_drift", rep.max_drift)?;
    d.set_item("non_finite_count", rep.non_finite_count)?;
    d.set_item("subnormal_count", rep.subnormal_count)?;
    Ok(d)
}

fn tensor_norms_to_dict<'py>(
    py: Python<'py>,
    m: &TensorNormMetrics,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("numel", m.numel)?;
    d.set_item("l1_norm", m.l1_norm)?;
    d.set_item("l2_norm", m.l2_norm)?;
    d.set_item("linf_norm", m.linf_norm)?;
    d.set_item("rms_norm", m.rms_norm)?;
    d.set_item("crest_factor", m.crest_factor)?;
    d.set_item("zero_fraction", m.zero_fraction)?;
    d.set_item("subnormal_fraction", m.subnormal_fraction)?;
    d.set_item("nan_count", m.nan_count)?;
    d.set_item("pos_inf_count", m.pos_inf_count)?;
    d.set_item("neg_inf_count", m.neg_inf_count)?;
    d.set_item("has_non_finite", m.has_non_finite())?;
    d.set_item("non_finite_count", m.non_finite_count())?;
    d.set_item("fp8_e4m3_headroom_db", m.fp8_e4m3_headroom_db)?;
    d.set_item("bf16_min_normal_margin", m.bf16_min_normal_margin)?;
    d.set_item("spectral_norm", m.spectral_norm)?;
    d.set_item("stable_rank", m.stable_rank)?;
    Ok(d)
}

fn layer_health_to_dict<'py>(
    py: Python<'py>,
    h: &LayerNormHealth,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("path_id", h.path_id)?;
    d.set_item("layer_name", &h.layer_name)?;
    d.set_item("weight_norms", tensor_norms_to_dict(py, &h.weight_norms)?)?;
    match &h.grad_norms {
        Some(g) => d.set_item("grad_norms", tensor_norms_to_dict(py, g)?)?,
        None => d.set_item("grad_norms", py.None())?,
    }
    match &h.activation_norms {
        Some(a) => d.set_item("activation_norms", tensor_norms_to_dict(py, a)?)?,
        None => d.set_item("activation_norms", py.None())?,
    }
    match &h.update_norms {
        Some(u) => d.set_item("update_norms", tensor_norms_to_dict(py, u)?)?,
        None => d.set_item("update_norms", py.None())?,
    }
    d.set_item("update_to_weight_ratio", h.update_to_weight_ratio)?;
    d.set_item("grad_to_weight_ratio", h.grad_to_weight_ratio)?;
    d.set_item("grad_norm_z_score", h.grad_norm_z_score)?;
    d.set_item("clip_saturated", h.clip_saturated)?;
    Ok(d)
}

fn finding_to_dict<'py>(
    py: Python<'py>,
    f: &DiagnosticFinding,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("severity", severity_to_str(f.severity))?;
    d.set_item("category", f.category)?;
    d.set_item("path_id", f.path_id)?;
    d.set_item("message", &f.message)?;
    Ok(d)
}

fn norm_report_to_dict<'py>(
    py: Python<'py>,
    rep: &NormCheckReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("step", rep.step)?;
    let layers: Vec<Bound<'py, PyDict>> = rep
        .layers
        .iter()
        .map(|h| layer_health_to_dict(py, h))
        .collect::<PyResult<Vec<_>>>()?;
    d.set_item("layers", layers)?;
    let flows: Vec<Bound<'py, PyDict>> = rep
        .flow_ratios
        .iter()
        .map(|fr| {
            let fd = PyDict::new(py);
            fd.set_item("from_layer", &fr.from_layer)?;
            fd.set_item("to_layer", &fr.to_layer)?;
            fd.set_item("grad_norm_ratio", fr.grad_norm_ratio)?;
            Ok(fd)
        })
        .collect::<PyResult<Vec<_>>>()?;
    d.set_item("flow_ratios", flows)?;
    d.set_item("global_param_l2", rep.global_param_l2)?;
    d.set_item("global_grad_l2", rep.global_grad_l2)?;
    d.set_item("clip_saturation_rate", rep.clip_saturation_rate)?;
    d.set_item("has_critical", rep.inspect_report.has_critical())?;
    let findings: Vec<Bound<'py, PyDict>> = rep
        .inspect_report
        .findings
        .iter()
        .map(|f| finding_to_dict(py, f))
        .collect::<PyResult<Vec<_>>>()?;
    d.set_item("findings", findings)?;
    Ok(d)
}

struct OwnedLayerInput {
    path_id: u32,
    layer_name: String,
    weights: Vec<f32>,
    weight_shape: Option<(usize, usize)>,
    grads: Option<Vec<f32>>,
    activations: Option<Vec<f32>>,
    updates: Option<Vec<f32>>,
}

impl OwnedLayerInput {
    fn from_py_dict(idx: usize, d: &Bound<'_, PyDict>) -> PyResult<Self> {
        let path_id: u32 = match d.get_item("path_id")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => idx as u32,
        };
        let layer_name: String = match d.get_item("layer_name")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => match d.get_item("name")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "layer dict at index {idx} is missing required key 'layer_name'"
                    )));
                }
            },
        };
        let weights: Vec<f32> = match d.get_item("weights")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "layer dict '{layer_name}' is missing required key 'weights'"
                )));
            }
        };
        let weight_shape: Option<(usize, usize)> = match d.get_item("weight_shape")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => match d.get_item("shape")? {
                Some(v) if !v.is_none() => Some(v.extract()?),
                _ => None,
            },
        };
        let grads: Option<Vec<f32>> = match d.get_item("grads")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let activations: Option<Vec<f32>> = match d.get_item("activations")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let updates: Option<Vec<f32>> = match d.get_item("updates")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        Ok(Self {
            path_id,
            layer_name,
            weights,
            weight_shape,
            grads,
            activations,
            updates,
        })
    }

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

// ============================================================================
// 1. JacobianLens
// ============================================================================

/// Exact and matrix-free Jacobian spectral analyzer and dynamical isometry profiler.
#[pyclass(name = "JacobianLens")]
pub struct PyJacobianLens {
    inner: JacobianLens,
}

#[pymethods]
impl PyJacobianLens {
    #[new]
    #[pyo3(signature = (
        power_iters=32,
        top_k=8,
        hutchinson_probes=32,
        seed=0x51A0_7AC0,
        vanishing_threshold=1e-3,
        exploding_threshold=1e2,
        ill_conditioned_threshold=1e4,
        rank_collapse_ratio=0.15
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        power_iters: usize,
        top_k: usize,
        hutchinson_probes: usize,
        seed: u64,
        vanishing_threshold: f64,
        exploding_threshold: f64,
        ill_conditioned_threshold: f64,
        rank_collapse_ratio: f64,
    ) -> PyResult<Self> {
        let cfg = JacobianLensConfig {
            power_iters,
            top_k,
            hutchinson_probes,
            seed,
            vanishing_threshold,
            exploding_threshold,
            ill_conditioned_threshold,
            rank_collapse_ratio,
        };
        let inner = JacobianLens::new(cfg).map_err(inspect_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn analyze_exact_matrix<'py>(
        py: Python<'py>,
        jac_row_major: Vec<f64>,
        out_dim: usize,
        in_dim: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rep = JacobianLens::analyze_exact_matrix(&jac_row_major, out_dim, in_dim)
            .map_err(inspect_err)?;
        spectrum_to_dict(py, &rep)
    }

    #[staticmethod]
    fn analyze_exact_from_jvp<'py>(
        py: Python<'py>,
        in_dim: usize,
        out_dim: usize,
        jvp_fn: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cb = ensure_callable(&jvp_fn, "jvp_fn")?;
        let err_slot = RefCell::new(None);
        let res = JacobianLens::analyze_exact_from_jvp(in_dim, out_dim, |v| {
            call_vec_to_vec(py, &cb, v, &err_slot)
        });
        if let Some(py_err) = err_slot.into_inner() {
            return Err(py_err);
        }
        let rep = res.map_err(inspect_err)?;
        spectrum_to_dict(py, &rep)
    }

    fn analyze_matrix_free<'py>(
        &self,
        py: Python<'py>,
        in_dim: usize,
        out_dim: usize,
        jvp_fn: Bound<'py, PyAny>,
        vjp_fn: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let jvp_cb = ensure_callable(&jvp_fn, "jvp_fn")?;
        let vjp_cb = ensure_callable(&vjp_fn, "vjp_fn")?;
        let err_slot = RefCell::new(None);
        let res = self.inner.analyze_matrix_free(
            in_dim,
            out_dim,
            |v| call_vec_to_vec(py, &jvp_cb, v, &err_slot),
            |u| call_vec_to_vec(py, &vjp_cb, u, &err_slot),
        );
        if let Some(py_err) = err_slot.into_inner() {
            return Err(py_err);
        }
        let rep = res.map_err(inspect_err)?;
        spectrum_to_dict(py, &rep)
    }

    fn analyze_dynamical_isometry<'py>(
        &self,
        py: Python<'py>,
        layers: Vec<(String, usize, usize, Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut owned: Vec<(String, usize, usize, Py<PyAny>, Py<PyAny>)> =
            Vec::with_capacity(layers.len());
        for (name, in_dim, out_dim, jvp_obj, vjp_obj) in layers {
            let jvp_cb = ensure_callable(&jvp_obj, "jvp_fn")?;
            let vjp_cb = ensure_callable(&vjp_obj, "vjp_fn")?;
            owned.push((name, in_dim, out_dim, jvp_cb, vjp_cb));
        }

        let err_slot = RefCell::new(None);
        let mut jvp_closures: Vec<Box<dyn Fn(&[f64]) -> InspectResult<Vec<f64>> + '_>> =
            Vec::with_capacity(owned.len());
        let mut vjp_closures: Vec<Box<dyn Fn(&[f64]) -> InspectResult<Vec<f64>> + '_>> =
            Vec::with_capacity(owned.len());

        for (_, _, _, jvp_cb, vjp_cb) in &owned {
            jvp_closures.push(Box::new(|v: &[f64]| call_vec_to_vec(py, jvp_cb, v, &err_slot)));
            vjp_closures.push(Box::new(|u: &[f64]| call_vec_to_vec(py, vjp_cb, u, &err_slot)));
        }

        let mut specs: Vec<LayerJacobianSpec<'_>> = Vec::with_capacity(owned.len());
        for i in 0..owned.len() {
            let (ref name, in_dim, out_dim, _, _) = owned[i];
            specs.push((
                name.as_str(),
                in_dim,
                out_dim,
                jvp_closures[i].as_ref(),
                vjp_closures[i].as_ref(),
            ));
        }

        let res = self.inner.analyze_dynamical_isometry(&specs);
        drop(specs);
        drop(jvp_closures);
        drop(vjp_closures);
        if let Some(py_err) = err_slot.into_inner() {
            return Err(py_err);
        }
        let profile = res.map_err(inspect_err)?;
        isometry_profile_to_dict(py, &profile)
    }

    #[staticmethod]
    #[pyo3(signature = (jac_row_major, out_dim, in_dim, top_k=8))]
    fn sensitivity_from_matrix<'py>(
        py: Python<'py>,
        jac_row_major: Vec<f64>,
        out_dim: usize,
        in_dim: usize,
        top_k: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let map = JacobianLens::sensitivity_from_matrix(&jac_row_major, out_dim, in_dim, top_k)
            .map_err(inspect_err)?;
        sensitivity_to_dict(py, &map)
    }
}

// ============================================================================
// 2. GradientChecker
// ============================================================================

/// Higher-order numerical gradient, Jacobian, adjoint (VJP/JVP), Hessian symmetry,
/// grad-of-grad (HVP), and bitwise determinism verifier.
#[pyclass(name = "GradientChecker")]
pub struct PyGradientChecker {
    inner: GradientChecker,
}

#[pymethods]
impl PyGradientChecker {
    #[new]
    #[pyo3(signature = (
        method="richardson4th",
        eps=None,
        rtol=1e-4,
        atol=1e-5,
        adjoint_probes=16,
        determinism_trials=4,
        seed=GradCheckConfig::DEFAULT_SEED
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        method: &str,
        eps: Option<f64>,
        rtol: f64,
        atol: f64,
        adjoint_probes: usize,
        determinism_trials: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let fd_method = parse_fd_method(method)?;
        let cfg = GradCheckConfig {
            method: fd_method,
            eps: eps.unwrap_or_else(|| fd_method.default_eps()),
            rtol,
            atol,
            adjoint_probes,
            determinism_trials,
            seed,
        };
        cfg.validate().map_err(inspect_err)?;
        Ok(Self {
            inner: GradientChecker::new(cfg),
        })
    }

    #[getter]
    fn method(&self) -> &'static str {
        self.inner.config().method.name()
    }

    #[getter]
    fn eps(&self) -> f64 {
        self.inner.config().eps
    }

    #[getter]
    fn rtol(&self) -> f64 {
        self.inner.config().rtol
    }

    #[getter]
    fn atol(&self) -> f64 {
        self.inner.config().atol
    }

    fn check_scalar_grad<'py>(
        &self,
        py: Python<'py>,
        x: Vec<f64>,
        analytic_grad: Vec<f64>,
        f: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cb = ensure_callable(&f, "f")?;
        let err_slot = RefCell::new(None);
        let res = self.inner.check_scalar_grad(&x, &analytic_grad, |pt| {
            call_vec_to_scalar(py, &cb, pt, &err_slot)
        });
        if let Some(py_err) = err_slot.into_inner() {
            return Err(py_err);
        }
        let rep = res.map_err(inspect_err)?;
        grad_check_report_to_dict(py, &rep)
    }

    fn check_jacobian<'py>(
        &self,
        py: Python<'py>,
        x: Vec<f64>,
        out_dim: usize,
        analytic_jac_row_major: Vec<f64>,
        f_vec: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cb = ensure_callable(&f_vec, "f_vec")?;
        let err_slot = RefCell::new(None);
        let res = self
            .inner
            .check_jacobian(&x, out_dim, &analytic_jac_row_major, |pt| {
                call_vec_to_vec(py, &cb, pt, &err_slot)
            });
        if let Some(py_err) = err_slot.into_inner() {
            return Err(py_err);
        }
        let rep = res.map_err(inspect_err)?;
        grad_check_report_to_dict(py, &rep)
    }

    fn check_adjoint_vjp_jvp<'py>(
        &self,
        py: Python<'py>,
        in_dim: usize,
        out_dim: usize,
        jvp_fn: Bound<'py, PyAny>,
        vjp_fn: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let jvp_cb = ensure_callable(&jvp_fn, "jvp_fn")?;
        let vjp_cb = ensure_callable(&vjp_fn, "vjp_fn")?;
        let err_slot = RefCell::new(None);
        let res = self.inner.check_adjoint_vjp_jvp(
            in_dim,
            out_dim,
            |v| call_vec_to_vec(py, &jvp_cb, v, &err_slot),
            |u| call_vec_to_vec(py, &vjp_cb, u, &err_slot),
        );
        if let Some(py_err) = err_slot.into_inner() {
            return Err(py_err);
        }
        let rep = res.map_err(inspect_err)?;
        adjoint_report_to_dict(py, &rep)
    }

    fn check_hessian_symmetry<'py>(
        &self,
        py: Python<'py>,
        dim: usize,
        hvp_fn: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cb = ensure_callable(&hvp_fn, "hvp_fn")?;
        let err_slot = RefCell::new(None);
        let res = self
            .inner
            .check_hessian_symmetry(dim, |v| call_vec_to_vec(py, &cb, v, &err_slot));
        if let Some(py_err) = err_slot.into_inner() {
            return Err(py_err);
        }
        let rep = res.map_err(inspect_err)?;
        hessian_sym_report_to_dict(py, &rep)
    }

    fn check_gradgrad<'py>(
        &self,
        py: Python<'py>,
        x: Vec<f64>,
        v: Vec<f64>,
        analytic_hvp: Vec<f64>,
        grad_fn: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cb = ensure_callable(&grad_fn, "grad_fn")?;
        let err_slot = RefCell::new(None);
        let res = self
            .inner
            .check_gradgrad(&x, &v, &analytic_hvp, |pt| {
                call_vec_to_vec(py, &cb, pt, &err_slot)
            });
        if let Some(py_err) = err_slot.into_inner() {
            return Err(py_err);
        }
        let rep = res.map_err(inspect_err)?;
        grad_check_report_to_dict(py, &rep)
    }

    fn check_determinism<'py>(
        &self,
        py: Python<'py>,
        eval_fn: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cb = ensure_callable(&eval_fn, "eval_fn")?;
        let err_slot = RefCell::new(None);
        let res = self
            .inner
            .check_determinism_and_finiteness(|| call_nullary_to_vec(py, &cb, &err_slot));
        if let Some(py_err) = err_slot.into_inner() {
            return Err(py_err);
        }
        let rep = res.map_err(inspect_err)?;
        determinism_report_to_dict(py, &rep)
    }
}

// ============================================================================
// 3. NormChecker
// ============================================================================

/// Stateful layer-wise tensor norm, dynamic-range headroom, spectral rank,
/// gradient flow ratio, and online Welford spike detector.
#[pyclass(name = "NormChecker")]
pub struct PyNormChecker {
    inner: NormChecker,
}

#[pymethods]
impl PyNormChecker {
    #[new]
    #[pyo3(signature = (
        update_weight_ratio_min=1e-5,
        update_weight_ratio_max=1e-2,
        update_weight_ratio_critical=1e-1,
        grad_weight_ratio_warn=1.0,
        grad_weight_ratio_critical=10.0,
        crest_factor_warn=15.0,
        crest_factor_critical=50.0,
        layer_flow_ratio_min=1e-2,
        layer_flow_ratio_max=1e2,
        dead_fraction_warn=0.5,
        z_score_spike_threshold=4.0,
        spectral_power_iters=20,
        eps=1e-12
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        update_weight_ratio_min: f64,
        update_weight_ratio_max: f64,
        update_weight_ratio_critical: f64,
        grad_weight_ratio_warn: f64,
        grad_weight_ratio_critical: f64,
        crest_factor_warn: f64,
        crest_factor_critical: f64,
        layer_flow_ratio_min: f64,
        layer_flow_ratio_max: f64,
        dead_fraction_warn: f64,
        z_score_spike_threshold: f64,
        spectral_power_iters: usize,
        eps: f64,
    ) -> PyResult<Self> {
        let cfg = NormCheckerConfig {
            update_weight_ratio_min,
            update_weight_ratio_max,
            update_weight_ratio_critical,
            grad_weight_ratio_warn,
            grad_weight_ratio_critical,
            crest_factor_warn,
            crest_factor_critical,
            layer_flow_ratio_min,
            layer_flow_ratio_max,
            dead_fraction_warn,
            z_score_spike_threshold,
            spectral_power_iters,
            eps,
        };
        let inner = NormChecker::new(cfg).map_err(inspect_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (data, matrix_shape=None))]
    fn compute_tensor_norms<'py>(
        &self,
        py: Python<'py>,
        data: Vec<f32>,
        matrix_shape: Option<(usize, usize)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let metrics = self.inner.compute_tensor_norms(&data, matrix_shape);
        tensor_norms_to_dict(py, &metrics)
    }

    #[pyo3(signature = (step, layers, grad_clip_threshold=None))]
    fn observe_step<'py>(
        &mut self,
        py: Python<'py>,
        step: u64,
        layers: Vec<Bound<'py, PyDict>>,
        grad_clip_threshold: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let owned: Vec<OwnedLayerInput> = layers
            .iter()
            .enumerate()
            .map(|(i, d)| OwnedLayerInput::from_py_dict(i, d))
            .collect::<PyResult<Vec<_>>>()?;
        let borrowed: Vec<LayerNormInput<'_>> =
            owned.iter().map(OwnedLayerInput::as_borrowed).collect();
        let rep = self
            .inner
            .observe_step(step, &borrowed, grad_clip_threshold)
            .map_err(inspect_err)?;
        norm_report_to_dict(py, &rep)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn global_clip_saturation_rate(&self) -> f64 {
        self.inner.global_clip_saturation_rate()
    }
}

// ============================================================================
// 4. DiagnosticsSuite
// ============================================================================

/// Unified training & numerical diagnostics suite exporting RFC 8259 JSON,
/// Markdown, and self-contained interactive SVG HTML (including Jupyter `_repr_html_()`).
#[pyclass(name = "DiagnosticsSuite")]
pub struct PyDiagnosticsSuite {
    suite: DiagnosticsSuite,
    jac_config: JacobianLensConfig,
    grad_config: GradCheckConfig,
    current_step: u64,
    current_norm_report: Option<NormCheckReport>,
    jacobian_layers: Vec<JacobianLayerSummary>,
    grad_checks: Vec<GradCheckSummary>,
}

impl PyDiagnosticsSuite {
    fn build_snapshot(&self) -> DiagnosticsSnapshot {
        let mut extra_findings: Vec<DiagnosticFinding> = Vec::new();

        for j in &self.jacobian_layers {
            if j.is_exploding {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Warn,
                    category: "jacobian_exploding",
                    path_id: j.path_id,
                    message: format!(
                        "layer '{}' Jacobian sigma_max={:.3e} (log={:+.3}) indicates exploding gain",
                        j.layer_name, j.sigma_max, j.log_sigma_max
                    ),
                });
            } else if j.is_vanishing {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Warn,
                    category: "jacobian_vanishing",
                    path_id: j.path_id,
                    message: format!(
                        "layer '{}' Jacobian sigma_max={:.3e} (log={:+.3}) indicates vanishing gain",
                        j.layer_name, j.sigma_max, j.log_sigma_max
                    ),
                });
            }
        }

        for g in &self.grad_checks {
            if !g.passed {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Critical,
                    category: "gradcheck_failed",
                    path_id: g.path_id,
                    message: format!(
                        "gradcheck '{}' failed ({}/{} elements, max_rel_err={:.3e}, cosine={:.6})",
                        g.name, g.num_failed, g.num_checked, g.max_rel_error, g.cosine_similarity
                    ),
                });
            }
        }

        let mut snap = DiagnosticsSnapshot::new(self.current_step, self.suite.model_name());
        if let Some(ref rep) = self.current_norm_report {
            snap = snap.with_norm_report(rep.clone());
        }
        snap.with_jacobian_layers(self.jacobian_layers.clone())
            .with_grad_checks(self.grad_checks.clone())
            .with_findings(extra_findings)
    }
}

#[pymethods]
impl PyDiagnosticsSuite {
    #[new]
    #[pyo3(signature = (model_name="synop_model"))]
    fn new(model_name: &str) -> Self {
        Self {
            suite: DiagnosticsSuite::with_defaults(model_name),
            jac_config: JacobianLensConfig::default(),
            grad_config: GradCheckConfig::default(),
            current_step: 0,
            current_norm_report: None,
            jacobian_layers: Vec::new(),
            grad_checks: Vec::new(),
        }
    }

    #[getter]
    fn model_name(&self) -> &str {
        self.suite.model_name()
    }

    #[getter]
    fn has_critical(&self) -> bool {
        self.build_snapshot().has_critical()
    }

    #[pyo3(signature = (
        step,
        path_id,
        layer_name,
        weights,
        shape=None,
        grads=None,
        updates=None,
        clip_threshold=None,
        activations=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn observe_layer<'py>(
        &mut self,
        py: Python<'py>,
        step: u64,
        path_id: u32,
        layer_name: &str,
        weights: Vec<f32>,
        shape: Option<(usize, usize)>,
        grads: Option<Vec<f32>>,
        updates: Option<Vec<f32>>,
        clip_threshold: Option<f64>,
        activations: Option<Vec<f32>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut input = LayerNormInput::new(path_id, layer_name, &weights);
        if let Some((r, c)) = shape {
            input = input.with_weight_shape(r, c);
        }
        if let Some(ref g) = grads {
            input = input.with_grads(g);
        }
        if let Some(ref u) = updates {
            input = input.with_updates(u);
        }
        if let Some(ref a) = activations {
            input = input.with_activations(a);
        }

        let single_rep = self
            .suite
            .norm_checker_mut()
            .observe_step(step, &[input], clip_threshold)
            .map_err(inspect_err)?;

        let eps = self.suite.norm_checker().config().eps;
        let flow_min = self.suite.norm_checker().config().layer_flow_ratio_min;
        let flow_max = self.suite.norm_checker().config().layer_flow_ratio_max;

        let new_layer = single_rep.layers[0].clone();
        match &mut self.current_norm_report {
            Some(prev) if prev.step == step => {
                // Compute adjacent flow ratio from previous finite-grad layer if applicable.
                if let Some(ref new_gn) = new_layer.grad_norms {
                    if !new_gn.has_non_finite() && new_gn.l2_norm.is_finite() {
                        if let Some((from_name, from_id, from_l2)) =
                            prev.layers.iter().rev().find_map(|l| {
                                let gn = l.grad_norms.as_ref()?;
                                if !gn.has_non_finite() && gn.l2_norm.is_finite() {
                                    Some((l.layer_name.clone(), l.path_id, gn.l2_norm))
                                } else {
                                    None
                                }
                            })
                        {
                            let denom = if new_gn.l2_norm > eps {
                                new_gn.l2_norm
                            } else {
                                eps
                            };
                            let ratio = from_l2 / denom;
                            prev.flow_ratios.push(LayerFlowRatio {
                                from_layer: from_name.clone(),
                                to_layer: new_layer.layer_name.clone(),
                                grad_norm_ratio: ratio,
                            });
                            let severe_min = flow_min * 0.1;
                            let severe_max = flow_max * 10.0;
                            if ratio < severe_min || ratio > severe_max {
                                let kind = if ratio < severe_min {
                                    "vanishing"
                                } else {
                                    "exploding"
                                };
                                prev.inspect_report.push_finding(
                                    SeverityLevel::Critical,
                                    "gradient_flow",
                                    from_id,
                                    format!(
                                        "severe {kind} gradient flow '{}' -> '{}': ratio={:.3e} (bounds [{:.1e}, {:.1e}])",
                                        from_name, new_layer.layer_name, ratio, flow_min, flow_max
                                    ),
                                );
                            } else if ratio < flow_min || ratio > flow_max {
                                let kind = if ratio < flow_min {
                                    "vanishing"
                                } else {
                                    "exploding"
                                };
                                prev.inspect_report.push_finding(
                                    SeverityLevel::Warn,
                                    "gradient_flow",
                                    from_id,
                                    format!(
                                        "{kind} gradient flow '{}' -> '{}': ratio={:.3e} (bounds [{:.1e}, {:.1e}])",
                                        from_name, new_layer.layer_name, ratio, flow_min, flow_max
                                    ),
                                );
                            }
                        }
                    }
                }

                prev.layers.push(new_layer.clone());
                prev.global_param_l2 = prev.global_param_l2.hypot(single_rep.global_param_l2);
                prev.global_grad_l2 = prev.global_grad_l2.hypot(single_rep.global_grad_l2);
                let with_grads = prev
                    .layers
                    .iter()
                    .filter(|l| l.grad_norms.is_some())
                    .count();
                let clipped = prev.layers.iter().filter(|l| l.clip_saturated).count();
                prev.clip_saturation_rate = if with_grads > 0 {
                    (clipped as f64) / (with_grads as f64)
                } else {
                    0.0
                };
                prev.inspect_report
                    .findings
                    .extend(single_rep.inspect_report.findings.iter().cloned());
            }
            _ => {
                self.current_step = step;
                self.current_norm_report = Some(single_rep.clone());
            }
        }

        let out = layer_health_to_dict(py, &new_layer)?;
        out.set_item("step", step)?;
        out.set_item("has_critical", single_rep.inspect_report.has_critical())?;
        let findings: Vec<Bound<'py, PyDict>> = single_rep
            .inspect_report
            .findings
            .iter()
            .map(|f| finding_to_dict(py, f))
            .collect::<PyResult<Vec<_>>>()?;
        out.set_item("findings", findings)?;
        Ok(out)
    }

    fn record_jacobian(
        &mut self,
        path_id: u32,
        layer_name: String,
        spectrum_dict: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let sigma_max: f64 = spectrum_dict
            .get_item("sigma_max")?
            .ok_or_else(|| PyValueError::new_err("spectrum_dict missing 'sigma_max'"))?
            .extract()?;
        let sigma_min: f64 = match spectrum_dict.get_item("sigma_min")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 0.0,
        };
        let condition_number: f64 = match spectrum_dict.get_item("condition_number")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => {
                if sigma_min > 0.0 {
                    sigma_max / sigma_min
                } else {
                    f64::INFINITY
                }
            }
        };
        let frobenius_norm: f64 = match spectrum_dict.get_item("frobenius_norm")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => {
                let chi1: Option<f64> = match spectrum_dict.get_item("mean_squared_gain_chi1")? {
                    Some(v) if !v.is_none() => Some(v.extract()?),
                    _ => None,
                };
                let in_dim: Option<usize> = match spectrum_dict.get_item("in_dim")? {
                    Some(v) if !v.is_none() => Some(v.extract()?),
                    _ => None,
                };
                match (chi1, in_dim) {
                    (Some(c), Some(n)) => (c * (n as f64)).max(0.0).sqrt(),
                    _ => sigma_max,
                }
            }
        };
        let stable_rank: f64 = match spectrum_dict.get_item("stable_rank")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 1.0,
        };
        let effective_rank: f64 = match spectrum_dict.get_item("effective_rank")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => stable_rank,
        };
        let is_vanishing: bool = match spectrum_dict.get_item("is_vanishing")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => !sigma_max.is_finite() || sigma_max < self.jac_config.vanishing_threshold,
        };
        let is_exploding: bool = match spectrum_dict.get_item("is_exploding")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => !sigma_max.is_finite() || sigma_max > self.jac_config.exploding_threshold,
        };

        let summary = JacobianLayerSummary::new(
            path_id,
            layer_name,
            sigma_max,
            sigma_min,
            condition_number,
            frobenius_norm,
            stable_rank,
            effective_rank,
            is_vanishing,
            is_exploding,
        );
        self.jacobian_layers.push(summary);
        Ok(())
    }

    fn record_grad_check(
        &mut self,
        path_id: u32,
        name: String,
        report_dict: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let passed: bool = report_dict
            .get_item("passed")?
            .ok_or_else(|| PyValueError::new_err("report_dict missing 'passed'"))?
            .extract()?;
        let max_abs_error: f64 = match report_dict.get_item("max_abs_err")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => match report_dict.get_item("max_abs_error")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 0.0,
            },
        };
        let max_rel_error: f64 = match report_dict.get_item("max_rel_err")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => match report_dict.get_item("max_rel_error")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 0.0,
            },
        };
        let num_checked: usize = match report_dict.get_item("num_elements")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => match report_dict.get_item("num_probes")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => match report_dict.get_item("num_checked")? {
                    Some(v) if !v.is_none() => v.extract()?,
                    _ => 1,
                },
            },
        };
        let non_finite_count: usize = match report_dict.get_item("non_finite_count")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 0,
        };
        let num_failed: usize = match report_dict.get_item("num_failed")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => {
                if passed {
                    0
                } else {
                    non_finite_count.max(1)
                }
            }
        };
        let cosine_similarity: f64 = match report_dict.get_item("cosine_similarity")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => {
                if passed {
                    1.0
                } else {
                    0.0
                }
            }
        };
        let rtol: f64 = match report_dict.get_item("rtol")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => self.grad_config.rtol,
        };
        let atol: f64 = match report_dict.get_item("atol")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => self.grad_config.atol,
        };

        self.grad_checks.push(GradCheckSummary {
            path_id,
            name,
            passed,
            max_abs_error,
            max_rel_error,
            cosine_similarity,
            num_checked,
            num_failed,
            rtol,
            atol,
        });
        Ok(())
    }

    fn to_json(&self) -> String {
        self.build_snapshot().to_json()
    }

    fn to_markdown(&self) -> String {
        self.build_snapshot().to_markdown()
    }

    fn to_html(&self) -> String {
        self.build_snapshot().to_html()
    }

    fn _repr_html_(&self) -> String {
        self.to_html()
    }
}

// ============================================================================
// Submodule Registration
// ============================================================================

/// Registers Deep Diagnostics Suite classes onto the existing `synop._core.inspect` submodule.
pub fn register_diagnostics_into(
    _py: Python<'_>,
    inspect_module: &Bound<'_, PyModule>,
) -> PyResult<()> {
    inspect_module.add_class::<PyJacobianLens>()?;
    inspect_module.add_class::<PyGradientChecker>()?;
    inspect_module.add_class::<PyNormChecker>()?;
    inspect_module.add_class::<PyDiagnosticsSuite>()?;
    Ok(())
}
