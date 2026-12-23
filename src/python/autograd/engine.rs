//! PyO3 bindings for `synop_math::AnalysisEngine`, `GradPolicy`, `ParamId`, `GradMap`,
//! and numerical quadrature rules.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_math::{
    AnalysisEngine, ClipPolicy, GradMap, GradMode, GradPolicy, NodeId, NonFinitePolicy, ParamId,
    QuadratureRule, VerifiedGrads, quadrature_nodes_weights as rust_quadrature_nodes_weights,
};
use synop_compute::ComputeError;

use crate::python::PyTensor;

use super::compute_err;
use super::tape::{PyTape, PyTrackedTensor};

fn parse_grad_mode(s: &str) -> PyResult<GradMode> {
    match s.to_ascii_lowercase().as_str() {
        "train" => Ok(GradMode::Train),
        "no_grad" | "nograd" => Ok(GradMode::NoGrad),
        "inference" | "eval" => Ok(GradMode::Inference),
        "checkpointed" | "checkpoint" => Ok(GradMode::Checkpointed),
        other => Err(PyValueError::new_err(format!(
            "unknown grad mode '{other}' (expected 'train', 'no_grad', 'inference', 'checkpointed')"
        ))),
    }
}

fn format_grad_mode(m: GradMode) -> &'static str {
    match m {
        GradMode::Train => "train",
        GradMode::NoGrad => "no_grad",
        GradMode::Inference => "inference",
        GradMode::Checkpointed => "checkpointed",
    }
}

fn parse_non_finite_policy(s: &str) -> PyResult<NonFinitePolicy> {
    match s.to_ascii_lowercase().as_str() {
        "reject" | "reject_step" => Ok(NonFinitePolicy::RejectStep),
        "strict" | "strict_error" => Ok(NonFinitePolicy::StrictError),
        other => Err(PyValueError::new_err(format!(
            "unknown non_finite policy '{other}' (expected 'reject' or 'strict')"
        ))),
    }
}

fn format_non_finite_policy(p: NonFinitePolicy) -> &'static str {
    match p {
        NonFinitePolicy::RejectStep => "reject",
        NonFinitePolicy::StrictError => "strict",
    }
}

#[pyclass(name = "ParamId")]
#[derive(Clone, Copy)]
pub struct PyParamId {
    pub(crate) inner: ParamId,
}

#[pymethods]
impl PyParamId {
    #[new]
    #[pyo3(signature = (raw=None))]
    fn new(raw: Option<u64>) -> Self {
        let inner = match raw {
            Some(v) => ParamId::from_raw(v),
            None => ParamId::next(),
        };
        Self { inner }
    }

    #[staticmethod]
    fn next() -> Self {
        Self {
            inner: ParamId::next(),
        }
    }

    #[getter]
    fn value(&self) -> u64 {
        self.inner.as_u64()
    }

    fn __int__(&self) -> u64 {
        self.inner.as_u64()
    }

    fn __hash__(&self) -> u64 {
        self.inner.as_u64()
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!("ParamId({})", self.inner.as_u64())
    }
}

#[pyclass(name = "GradPolicy")]
#[derive(Clone)]
pub struct PyGradPolicy {
    pub(crate) inner: GradPolicy,
}

#[pymethods]
impl PyGradPolicy {
    #[new]
    #[pyo3(signature = (
        mode="train",
        non_finite="reject",
        clip_max_norm=None,
        accum_steps=1,
        use_grad_scaler=false,
        init_loss_scale=65536.0
    ))]
    fn new(
        mode: &str,
        non_finite: &str,
        clip_max_norm: Option<f32>,
        accum_steps: usize,
        use_grad_scaler: bool,
        init_loss_scale: f32,
    ) -> PyResult<Self> {
        let mut p = GradPolicy::default()
            .with_mode(parse_grad_mode(mode)?)
            .with_non_finite(parse_non_finite_policy(non_finite)?)
            .with_accum_steps(accum_steps)
            .map_err(compute_err)?
            .with_grad_scaler(use_grad_scaler, init_loss_scale);
        if let Some(norm) = clip_max_norm {
            p = p.with_clip_l2(norm).map_err(compute_err)?;
        }
        Ok(Self { inner: p })
    }

    #[getter]
    fn mode(&self) -> &'static str {
        format_grad_mode(self.inner.mode)
    }

    #[getter]
    fn non_finite(&self) -> &'static str {
        format_non_finite_policy(self.inner.non_finite)
    }

    #[getter]
    fn clip_max_norm(&self) -> Option<f32> {
        match self.inner.clip {
            ClipPolicy::None => None,
            ClipPolicy::GlobalL2(p) => Some(p.get()),
        }
    }

    #[getter]
    fn accum_steps(&self) -> usize {
        self.inner.accum_steps
    }

    #[getter]
    fn use_grad_scaler(&self) -> bool {
        self.inner.use_grad_scaler
    }

    fn __repr__(&self) -> String {
        format!(
            "GradPolicy(mode='{}', non_finite='{}', clip_max_norm={:?}, accum_steps={})",
            self.mode(),
            self.non_finite(),
            self.clip_max_norm(),
            self.inner.accum_steps
        )
    }
}

#[pyclass(name = "GradMap")]
#[derive(Clone)]
pub struct PyGradMap {
    pub(crate) inner: GradMap,
}

#[pymethods]
impl PyGradMap {
    #[new]
    fn new() -> Self {
        Self {
            inner: GradMap::new(),
        }
    }

    fn get(&self, param_id: u64) -> Option<PyTensor> {
        self.inner
            .get(ParamId::from_raw(param_id))
            .cloned()
            .map(|inner| PyTensor { inner })
    }

    fn set(&mut self, param_id: u64, grad: &PyTensor) {
        self.inner
            .insert(ParamId::from_raw(param_id), grad.inner.clone());
    }

    fn param_ids(&self) -> Vec<u64> {
        self.inner.iter().map(|(id, _)| id.as_u64()).collect()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

fn parse_quadrature_rule(s: &str) -> PyResult<QuadratureRule> {
    match s.to_ascii_lowercase().as_str() {
        "trapezoid" | "trap" => Ok(QuadratureRule::Trapezoid),
        "simpson" => Ok(QuadratureRule::Simpson),
        "gauss_legendre4" | "gl4" | "gauss" => Ok(QuadratureRule::GaussLegendre4),
        other => Err(PyValueError::new_err(format!(
            "unknown quadrature rule '{other}' (expected 'trapezoid', 'simpson', 'gauss_legendre4')"
        ))),
    }
}

#[pyfunction]
#[pyo3(signature = (a, b, n_panels=8, rule="gauss_legendre4"))]
pub fn quadrature_nodes_weights(
    a: f64,
    b: f64,
    n_panels: usize,
    rule: &str,
) -> PyResult<Vec<(f64, f64)>> {
    let qrule = parse_quadrature_rule(rule)?;
    rust_quadrature_nodes_weights(a, b, n_panels, qrule).map_err(compute_err)
}

#[pyclass(name = "AnalysisEngine")]
pub struct PyAnalysisEngine {
    inner: AnalysisEngine,
}

#[pymethods]
impl PyAnalysisEngine {
    #[new]
    #[pyo3(signature = (policy=None, device=None))]
    fn new(
        policy: Option<&PyGradPolicy>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ctx = crate::python::ctx_for_py_device(device)?;
        let inner = match policy {
            Some(p) => AnalysisEngine::with_policy(ctx, p.inner.clone()),
            None => AnalysisEngine::new(ctx),
        };
        Ok(Self { inner })
    }

    #[getter]
    fn policy(&self) -> PyGradPolicy {
        PyGradPolicy {
            inner: self.inner.policy().clone(),
        }
    }

    fn set_policy(&mut self, policy: &PyGradPolicy) {
        self.inner.set_policy(policy.inner.clone());
    }

    #[getter]
    fn step_count(&self) -> u64 {
        self.inner.step_count()
    }

    #[getter]
    fn skipped_non_finite(&self) -> u64 {
        self.inner.skipped_non_finite()
    }

    #[getter]
    fn current_micro_step(&self) -> usize {
        self.inner.current_micro_step()
    }

    fn zero_grad(&mut self) {
        self.inner.zero_grad();
    }

    fn new_tape(&self) -> PyTape {
        PyTape {
            inner: self.inner.new_tape(),
        }
    }

    fn backward_and_accumulate(
        &mut self,
        tape: &PyTape,
        loss_id: usize,
        bindings: Vec<(u64, PyTrackedTensor)>,
    ) -> PyResult<Option<PyGradMap>> {
        let rust_bindings: Vec<(ParamId, _)> = bindings
            .into_iter()
            .map(|(id, leaf)| (ParamId::from_raw(id), leaf.inner))
            .collect();
        let out = self
            .inner
            .backward_and_accumulate(&tape.inner, NodeId(loss_id), &rust_bindings)
            .map_err(compute_err)?;
        Ok(out.map(|inner| PyGradMap { inner }))
    }

    /// Runs Rust `VerifiedGrads` finite-value check + optional L2 clipping on `grad_map`
    /// strictly ordered by `param_ids`, enforcing `policy.non_finite`.
    #[pyo3(signature = (param_ids, grad_map, clip_max_norm_override=None))]
    fn verify_grads<'py>(
        &mut self,
        py: Python<'py>,
        param_ids: Vec<u64>,
        grad_map: &mut PyGradMap,
        clip_max_norm_override: Option<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        if matches!(
            self.inner.policy().mode,
            GradMode::NoGrad | GradMode::Inference
        ) {
            out.set_item("status", "no_grad")?;
            out.set_item("grad_norm", 0.0f32)?;
            out.set_item("grads", Vec::<PyTensor>::new())?;
            return Ok(out);
        }

        let target_ids: Vec<ParamId> = param_ids.into_iter().map(ParamId::from_raw).collect();
        let mut ordered = grad_map.inner.take_ordered(&target_ids).map_err(compute_err)?;

        let clip = if let Some(norm) = clip_max_norm_override {
            let pos = synop_dtype::PositiveF32::try_new(norm).map_err(|_| {
                PyValueError::new_err("clip_max_norm_override must be finite and > 0")
            })?;
            ClipPolicy::GlobalL2(pos)
        } else {
            self.inner.policy().clip
        };

        let ctx = self.inner.ctx();
        let res = match clip {
            ClipPolicy::None => VerifiedGrads::verify(ctx, &ordered),
            ClipPolicy::GlobalL2(max_norm) => {
                VerifiedGrads::clip_and_verify(ctx, &mut ordered, max_norm)
            }
        };

        match res {
            Ok(verified) => {
                let norm = verified.total_norm().get();
                drop(verified);
                let py_grads: Vec<PyTensor> = ordered
                    .into_iter()
                    .map(|inner| PyTensor { inner })
                    .collect();
                out.set_item("status", "ok")?;
                out.set_item("grad_norm", norm)?;
                out.set_item("grads", py_grads)?;
                Ok(out)
            }
            Err(ComputeError::NonFinite { op, index, kind }) => match self.inner.policy().non_finite {
                NonFinitePolicy::RejectStep => {
                    out.set_item("status", "skipped_non_finite")?;
                    out.set_item("grad_norm", f32::NAN)?;
                    out.set_item("grads", Vec::<PyTensor>::new())?;
                    Ok(out)
                }
                NonFinitePolicy::StrictError => {
                    Err(compute_err(ComputeError::NonFinite { op, index, kind }))
                }
            },
            Err(other) => Err(compute_err(other)),
        }
    }
}
