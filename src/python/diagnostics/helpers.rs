//! Submodule `diagnostics::helpers` (split verbatim from `diagnostics.rs`).

use std::cell::RefCell;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use synop_inspect::{
    AdjointCheckReport,
    DeterminismCheckReport,
    DiagnosticFinding,
    DynamicalIsometryProfile,
    FiniteDiffMethod,
    GradCheckReport,
    HessianSymmetryReport,
    InspectError,
    InspectResult,
    JacobianSpectrumReport,
    LayerIsometryRecord,
    LayerNormHealth,
    LayerNormInput,
    NormCheckReport,
    SensitivityMap,
    SeverityLevel,
    TensorNormMetrics,
};

pub(super) fn inspect_err(e: InspectError) -> PyErr {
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

pub(super) fn parse_fd_method(name: &str) -> PyResult<FiniteDiffMethod> {
    match name.to_ascii_lowercase().as_str() {
        "forward1st" | "forward" | "forward_1st" => Ok(FiniteDiffMethod::Forward1st),
        "central2nd" | "central" | "central_2nd" => Ok(FiniteDiffMethod::Central2nd),
        "richardson4th" | "richardson" | "richardson_4th" => Ok(FiniteDiffMethod::Richardson4th),
        other => Err(PyValueError::new_err(format!(
            "unknown finite-difference method '{other}' (expected 'forward1st', 'central2nd', or 'richardson4th')"
        ))),
    }
}

pub(super) fn call_vec_to_vec(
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

pub(super) fn call_vec_to_scalar(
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

pub(super) fn call_nullary_to_vec(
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

pub(super) fn ensure_callable(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Py<PyAny>> {
    if !obj.is_callable() {
        return Err(PyTypeError::new_err(format!("{name} must be callable")));
    }
    Ok(obj.clone().unbind())
}

pub(super) fn spectrum_to_dict<'py>(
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

pub(super) fn isometry_profile_to_dict<'py>(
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

pub(super) fn sensitivity_to_dict<'py>(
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

pub(super) fn grad_check_report_to_dict<'py>(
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

pub(super) fn adjoint_report_to_dict<'py>(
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

pub(super) fn hessian_sym_report_to_dict<'py>(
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

pub(super) fn determinism_report_to_dict<'py>(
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

pub(super) fn tensor_norms_to_dict<'py>(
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

pub(super) fn layer_health_to_dict<'py>(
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

pub(super) fn finding_to_dict<'py>(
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

pub(super) fn norm_report_to_dict<'py>(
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

pub(super) struct OwnedLayerInput {
    path_id: u32,
    layer_name: String,
    weights: Vec<f32>,
    weight_shape: Option<(usize, usize)>,
    grads: Option<Vec<f32>>,
    activations: Option<Vec<f32>>,
    updates: Option<Vec<f32>>,
}

impl OwnedLayerInput {
    pub(super) fn from_py_dict(idx: usize, d: &Bound<'_, PyDict>) -> PyResult<Self> {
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
