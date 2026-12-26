//! Submodule `diagnostics::checkers` (split verbatim from `diagnostics.rs`).

use std::cell::RefCell;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_inspect::{
    GradCheckConfig,
    GradientChecker,
    InspectResult,
    JacobianLens,
    JacobianLensConfig,
    LayerJacobianSpec,
    LayerNormInput,
    NormChecker,
    NormCheckerConfig,
};

use super::{
    OwnedLayerInput,
    adjoint_report_to_dict,
    call_nullary_to_vec,
    call_vec_to_scalar,
    call_vec_to_vec,
    determinism_report_to_dict,
    ensure_callable,
    grad_check_report_to_dict,
    hessian_sym_report_to_dict,
    inspect_err,
    isometry_profile_to_dict,
    norm_report_to_dict,
    parse_fd_method,
    sensitivity_to_dict,
    spectrum_to_dict,
    tensor_norms_to_dict,
};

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

    #[allow(clippy::type_complexity)]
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
