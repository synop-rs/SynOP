use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_autograd::{
    CosineAnnealingWarmRestarts, CosineWarmupScheduler, DiffLevelId, DualTensor, ExponentialLR,
    ForwardDualGuard, HvpLinearOperator, ImplicitIftSolver, LinearLR, LrScheduler, MultiStepLR,
    NeuralOdeAdjoint, OneCycleLR, OptimizerStateDict, ParamGroup, PolynomialLR,
    ReduceLROnPlateau, StepLR, jvp as rust_jvp,
    kth_directional_derivative as rust_kth_directional_derivative,
    pinn_pde_derivatives as rust_pinn_pde_derivatives,
};
use synop_compute::ComputeError;
use synop_tensor::{LinearOperator, Tensor as L2Tensor};

use crate::python::{PyTensor, cpu_ctx};

use super::compute_err;

// ============================================================================
// Complete 9-Scheduler Suite
// ============================================================================

#[pyclass(name = "CosineWarmupScheduler", frozen)]
#[derive(Clone, Copy)]
pub struct PyCosineWarmupScheduler {
    inner: CosineWarmupScheduler,
}

#[pymethods]
impl PyCosineWarmupScheduler {
    #[new]
    fn new(base_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            inner: CosineWarmupScheduler { base_lr, min_lr, warmup_steps, total_steps },
        }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "StepLR", frozen)]
#[derive(Clone, Copy)]
pub struct PyStepLR {
    inner: StepLR,
}

#[pymethods]
impl PyStepLR {
    #[new]
    fn new(base_lr: f32, step_size: usize, gamma: f32) -> Self {
        Self { inner: StepLR { base_lr, step_size, gamma } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "MultiStepLR", frozen)]
#[derive(Clone)]
pub struct PyMultiStepLR {
    inner: MultiStepLR,
}

#[pymethods]
impl PyMultiStepLR {
    #[new]
    fn new(base_lr: f32, milestones: Vec<usize>, gamma: f32) -> Self {
        Self { inner: MultiStepLR { base_lr, milestones, gamma } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "ExponentialLR", frozen)]
#[derive(Clone, Copy)]
pub struct PyExponentialLR {
    inner: ExponentialLR,
}

#[pymethods]
impl PyExponentialLR {
    #[new]
    fn new(base_lr: f32, gamma: f32) -> Self {
        Self { inner: ExponentialLR { base_lr, gamma } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "LinearLR", frozen)]
#[derive(Clone, Copy)]
pub struct PyLinearLR {
    inner: LinearLR,
}

#[pymethods]
impl PyLinearLR {
    #[new]
    #[pyo3(signature = (base_lr, start_factor=0.33333334, end_factor=1.0, total_iters=5))]
    fn new(base_lr: f32, start_factor: f32, end_factor: f32, total_iters: usize) -> Self {
        Self { inner: LinearLR { base_lr, start_factor, end_factor, total_iters } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "PolynomialLR", frozen)]
#[derive(Clone, Copy)]
pub struct PyPolynomialLR {
    inner: PolynomialLR,
}

#[pymethods]
impl PyPolynomialLR {
    #[new]
    #[pyo3(signature = (base_lr, end_lr=0.0, total_iters=100, power=1.0))]
    fn new(base_lr: f32, end_lr: f32, total_iters: usize, power: f32) -> Self {
        Self { inner: PolynomialLR { base_lr, end_lr, total_iters, power } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "OneCycleLR", frozen)]
#[derive(Clone, Copy)]
pub struct PyOneCycleLR {
    inner: OneCycleLR,
}

#[pymethods]
impl PyOneCycleLR {
    #[new]
    #[pyo3(signature = (max_lr, total_steps, pct_start=0.3, div_factor=25.0, final_div_factor=1e4))]
    fn new(
        max_lr: f32,
        total_steps: usize,
        pct_start: f32,
        div_factor: f32,
        final_div_factor: f32,
    ) -> Self {
        Self {
            inner: OneCycleLR { max_lr, total_steps, pct_start, div_factor, final_div_factor },
        }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "CosineAnnealingWarmRestarts", frozen)]
#[derive(Clone, Copy)]
pub struct PyCosineAnnealingWarmRestarts {
    inner: CosineAnnealingWarmRestarts,
}

#[pymethods]
impl PyCosineAnnealingWarmRestarts {
    #[new]
    #[pyo3(signature = (base_lr, t_0, t_mult=1, eta_min=0.0))]
    fn new(base_lr: f32, t_0: usize, t_mult: usize, eta_min: f32) -> Self {
        Self { inner: CosineAnnealingWarmRestarts { base_lr, eta_min, t_0, t_mult } }
    }
    fn lr_at(&self, step: usize) -> f32 { self.inner.lr_at(step) }
}

#[pyclass(name = "ReduceLROnPlateau")]
pub struct PyReduceLROnPlateau {
    inner: ReduceLROnPlateau,
}

#[pymethods]
impl PyReduceLROnPlateau {
    #[new]
    #[pyo3(signature = (initial_lr, factor=0.1, patience=10, min_lr=0.0))]
    fn new(initial_lr: f32, factor: f32, patience: usize, min_lr: f32) -> Self {
        Self { inner: ReduceLROnPlateau::new(initial_lr, factor, patience, min_lr) }
    }

    #[getter]
    fn lr(&self) -> f32 { self.inner.lr }

    fn step_metric(&mut self, metric: f32) -> f32 {
        self.inner.step_metric(metric)
    }
}

// ============================================================================
// Forward-Mode AD (DualTensor, jvp, kth_directional_derivative) & Implicit/ODE
// ============================================================================

#[pyclass(name = "DualTensor")]
#[derive(Clone)]
pub struct PyDualTensor {
    inner: DualTensor,
}

#[pymethods]
impl PyDualTensor {
    #[staticmethod]
    fn constant(primal: &PyTensor) -> Self {
        Self { inner: DualTensor::constant(primal.inner.clone()) }
    }

    #[staticmethod]
    #[pyo3(signature = (primal, tangent, level=1))]
    fn new_dual(primal: &PyTensor, tangent: &PyTensor, level: u32) -> PyResult<Self> {
        let lvl = DiffLevelId::new(level.max(1)).unwrap();
        Ok(Self {
            inner: DualTensor::new(primal.inner.clone(), lvl, tangent.inner.clone())
                .map_err(compute_err)?,
        })
    }

    #[getter]
    fn nesting_order(&self) -> usize {
        self.inner.nesting_order()
    }

    fn primal(&self) -> PyTensor {
        PyTensor { inner: self.inner.primal().clone() }
    }

    #[pyo3(signature = (level=1))]
    fn tangent(&self, level: u32) -> Option<PyTensor> {
        let lvl = DiffLevelId::new(level.max(1))?;
        self.inner.tangent_at(lvl).cloned().map(|inner| PyTensor { inner })
    }

    fn add(&self, rhs: &PyDualTensor) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.add(&ctx, &rhs.inner).map_err(compute_err)? })
    }
    fn sub(&self, rhs: &PyDualTensor) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.sub(&ctx, &rhs.inner).map_err(compute_err)? })
    }
    fn mul(&self, rhs: &PyDualTensor) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.mul(&ctx, &rhs.inner).map_err(compute_err)? })
    }
    fn div(&self, rhs: &PyDualTensor) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.div(&ctx, &rhs.inner).map_err(compute_err)? })
    }
    fn matmul(&self, rhs: &PyDualTensor) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.matmul(&ctx, &rhs.inner).map_err(compute_err)? })
    }
    fn scale(&self, s: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.scale(&ctx, s).map_err(compute_err)? })
    }
    fn sin(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.sin(&ctx).map_err(compute_err)? })
    }
    fn cos(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.cos(&ctx).map_err(compute_err)? })
    }
    fn exp(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.exp(&ctx).map_err(compute_err)? })
    }
    fn log(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.log(&ctx).map_err(compute_err)? })
    }
    fn sqrt(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.sqrt(&ctx).map_err(compute_err)? })
    }
    fn tanh(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.tanh(&ctx).map_err(compute_err)? })
    }
    fn sigmoid(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.sigmoid(&ctx).map_err(compute_err)? })
    }
    fn silu(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.silu(&ctx).map_err(compute_err)? })
    }
    fn gelu(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.gelu(&ctx).map_err(compute_err)? })
    }
    fn relu(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.relu(&ctx).map_err(compute_err)? })
    }
    fn pow_u32(&self, exp: u32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.pow_u32(&ctx, exp).map_err(compute_err)? })
    }
    fn sum_all(&self) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.sum_all(&ctx).map_err(compute_err)? })
    }
    fn __add__(&self, rhs: &PyDualTensor) -> PyResult<Self> { self.add(rhs) }
    fn __sub__(&self, rhs: &PyDualTensor) -> PyResult<Self> { self.sub(rhs) }
    fn __mul__(&self, rhs: &PyDualTensor) -> PyResult<Self> { self.mul(rhs) }
    fn __truediv__(&self, rhs: &PyDualTensor) -> PyResult<Self> { self.div(rhs) }
    fn __matmul__(&self, rhs: &PyDualTensor) -> PyResult<Self> { self.matmul(rhs) }
}

/// Forward-mode Jacobian-Vector Product `jvp(fn, primal, tangent) -> (out_primal, out_tangent)`.
#[pyfunction]
pub(super) fn jvp(
    func: &Bound<'_, PyAny>,
    primal: &PyTensor,
    tangent: &PyTensor,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let py_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
    let res = rust_jvp(
        &ctx,
        |_c, d| {
            let py_d = PyDualTensor { inner: d.clone() };
            match func
                .call1((py_d,))
                .and_then(|out| out.extract::<PyDualTensor>())
            {
                Ok(out_d) => Ok(out_d.inner),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument("jvp Python callback failed"))
                }
            }
        },
        &primal.inner,
        &tangent.inner,
    );
    if let Some(e) = py_err.into_inner() {
        return Err(e);
    }
    let (p, t) = res.map_err(compute_err)?;
    Ok((PyTensor { inner: p }, PyTensor { inner: t }))
}

/// Arbitrary k-th order directional derivative `D^order_v f(x)` via nested forward-mode `DualTensor`.
#[pyfunction]
#[pyo3(signature = (func, primal, direction, order=2))]
pub(super) fn kth_directional_derivative(
    func: &Bound<'_, PyAny>,
    primal: &PyTensor,
    direction: &PyTensor,
    order: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let py_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
    let res = rust_kth_directional_derivative(
        &ctx,
        |_c, d| {
            let py_d = PyDualTensor { inner: d.clone() };
            match func
                .call1((py_d,))
                .and_then(|out| out.extract::<PyDualTensor>())
            {
                Ok(out_d) => Ok(out_d.inner),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument(
                        "kth_directional_derivative Python callback failed",
                    ))
                }
            }
        },
        &primal.inner,
        &direction.inner,
        order,
    );
    if let Some(e) = py_err.into_inner() {
        return Err(e);
    }
    Ok(PyTensor { inner: res.map_err(compute_err)? })
}

/// Exact Physics-Informed Neural Network (PINN) derivatives `(u, du/dx, d^2u/dx^2)` along `direction`.
#[pyfunction]
pub(super) fn pinn_pde_derivatives(
    func: &Bound<'_, PyAny>,
    coords: &PyTensor,
    direction: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let py_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
    let res = rust_pinn_pde_derivatives(
        &ctx,
        |_c, d| {
            let py_d = PyDualTensor { inner: d.clone() };
            match func
                .call1((py_d,))
                .and_then(|out| out.extract::<PyDualTensor>())
            {
                Ok(out_d) => Ok(out_d.inner),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument(
                        "pinn_pde_derivatives Python callback failed",
                    ))
                }
            }
        },
        &coords.inner,
        &direction.inner,
    );
    if let Some(e) = py_err.into_inner() {
        return Err(e);
    }
    let (u, d1, d2) = res.map_err(compute_err)?;
    Ok((
        PyTensor { inner: u },
        PyTensor { inner: d1 },
        PyTensor { inner: d2 },
    ))
}

#[pyclass(name = "ImplicitIftSolver")]
pub struct PyImplicitIftSolver {
    inner: ImplicitIftSolver,
}

#[pymethods]
impl PyImplicitIftSolver {
    #[new]
    #[pyo3(signature = (max_fwd_iters=200, fwd_tol=1e-6))]
    fn new(max_fwd_iters: usize, fwd_tol: f64) -> Self {
        let mut inner = ImplicitIftSolver::default();
        inner.max_fwd_iters = max_fwd_iters;
        inner.fwd_tol = fwd_tol;
        Self { inner }
    }

    /// Finds fixed point `z* = g(z*)` returning `(z_star, iterations, residual)`.
    fn solve_fixed_point(
        &self,
        z0: &PyTensor,
        g_fn: &Bound<'_, PyAny>,
    ) -> PyResult<(PyTensor, usize, f64)> {
        let ctx = cpu_ctx()?;
        let py_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
        let res = self.inner.solve_fixed_point(&ctx, &z0.inner, |_c, z| {
            let py_z = PyTensor { inner: z.clone() };
            match g_fn.call1((py_z,)).and_then(|o| o.extract::<PyTensor>()) {
                Ok(out) => Ok(out.inner),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument("solve_fixed_point callback failed"))
                }
            }
        });
        if let Some(e) = py_err.into_inner() {
            return Err(e);
        }
        let (z_star, iters, diff) = res.map_err(compute_err)?;
        Ok((PyTensor { inner: z_star }, iters, diff))
    }
}

#[pyclass(name = "NeuralOdeAdjoint")]
pub struct PyNeuralOdeAdjoint {
    inner: NeuralOdeAdjoint,
}

#[pymethods]
impl PyNeuralOdeAdjoint {
    #[new]
    #[pyo3(signature = (num_steps=16))]
    fn new(num_steps: usize) -> Self {
        Self { inner: NeuralOdeAdjoint::new(num_steps) }
    }

    /// Integrates `dz/dt = f(z, t)` from `t0` to `t1` using RK4.
    fn integrate_rk4(
        &self,
        z0: &PyTensor,
        t0: f32,
        t1: f32,
        f_fn: &Bound<'_, PyAny>,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let py_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
        let res = self.inner.integrate_rk4(&ctx, &z0.inner, t0, t1, |_c, z, t| {
            let py_z = PyTensor { inner: z.clone() };
            match f_fn.call1((py_z, t)).and_then(|o| o.extract::<PyTensor>()) {
                Ok(out) => Ok(out.inner),
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    Err(ComputeError::InvalidArgument("integrate_rk4 callback failed"))
                }
            }
        });
        if let Some(e) = py_err.into_inner() {
            return Err(e);
        }
        Ok(PyTensor { inner: res.map_err(compute_err)? })
    }
}

/// Per-parameter-group LR / weight-decay specification (`synop_autograd::ParamGroup`).
#[pyclass(name = "ParamGroup")]
#[derive(Clone)]
pub struct PyParamGroup {
    inner: ParamGroup,
}

#[pymethods]
impl PyParamGroup {
    #[new]
    #[pyo3(signature = (param_indices, lr, weight_decay=0.0))]
    fn new(param_indices: Vec<usize>, lr: f32, weight_decay: f32) -> Self {
        Self {
            inner: ParamGroup {
                param_indices,
                lr,
                weight_decay,
            },
        }
    }

    #[getter]
    fn param_indices(&self) -> Vec<usize> {
        self.inner.param_indices.clone()
    }
    #[getter]
    fn lr(&self) -> f32 {
        self.inner.lr
    }
    #[getter]
    fn weight_decay(&self) -> f32 {
        self.inner.weight_decay
    }
}

/// Serializable optimizer state dictionary (`synop_autograd::OptimizerStateDict`).
#[pyclass(name = "OptimizerStateDict")]
#[derive(Clone)]
pub struct PyOptimizerStateDict {
    inner: OptimizerStateDict,
}

#[pymethods]
impl PyOptimizerStateDict {
    #[new]
    #[pyo3(signature = (optimizer_type, step_count=0))]
    fn new(optimizer_type: String, step_count: u32) -> Self {
        Self {
            inner: OptimizerStateDict {
                optimizer_type,
                step_count,
                tensors: std::collections::HashMap::new(),
            },
        }
    }

    #[getter]
    fn optimizer_type(&self) -> &str {
        &self.inner.optimizer_type
    }

    #[getter]
    fn step_count(&self) -> u32 {
        self.inner.step_count
    }

    fn tensor_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.inner.tensors.keys().cloned().collect();
        keys.sort();
        keys
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("optimizer_type", &self.inner.optimizer_type)?;
        d.set_item("step_count", self.inner.step_count)?;
        let td = PyDict::new(py);
        for (k, (shape, vals)) in &self.inner.tensors {
            td.set_item(k, (shape.clone(), vals.clone()))?;
        }
        d.set_item("tensors", td)?;
        Ok(d)
    }
}

/// Forward-mode nesting guard metadata (`synop_autograd::ForwardDualGuard`).
#[pyclass(name = "ForwardDualGuard", frozen)]
pub struct PyForwardDualGuard;

#[pymethods]
impl PyForwardDualGuard {
    #[staticmethod]
    fn max_nesting_depth() -> u16 {
        ForwardDualGuard::MAX_NESTING_DEPTH
    }

    /// Enters `depth` nested forward-AD dual levels and validates stack guard lifecycle.
    #[staticmethod]
    #[pyo3(signature = (depth=1))]
    fn verify_nested_enter(depth: usize) -> PyResult<usize> {
        let mut guards = Vec::with_capacity(depth);
        for _ in 0..depth {
            guards.push(ForwardDualGuard::enter().map_err(compute_err)?);
        }
        Ok(guards.len())
    }
}

/// Exact Hessian-vector product `H(x) @ v` via `synop_autograd::HvpLinearOperator`.
#[pyfunction]
pub(super) fn hvp(
    grad_fn: Py<PyAny>,
    point: &PyTensor,
    vector: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let err_slot: std::sync::Mutex<Option<PyErr>> = std::sync::Mutex::new(None);
    let op = HvpLinearOperator::new(point.inner.clone(), |_c, dual| {
        Python::with_gil(|py| {
            let py_d = PyDualTensor {
                inner: dual.clone(),
            };
            match grad_fn.bind(py).call1((py_d,)).and_then(|o| o.extract::<PyDualTensor>()) {
                Ok(out) => Ok(out.inner),
                Err(e) => {
                    *err_slot.lock().unwrap() = Some(e);
                    Err(ComputeError::InvalidArgument("hvp grad_fn callback failed"))
                }
            }
        })
    });
    let v_l2 = L2Tensor::from_dense(vector.inner.clone());
    let res = op.matvec(&ctx, &v_l2);
    if let Some(e) = err_slot.into_inner().unwrap() {
        return Err(e);
    }
    Ok(PyTensor {
        inner: res
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?
            .into_dense(),
    })
}

/// Zero-extra-pass fused gradient L2 norm + finite verification + optional in-place clipping.
#[pyfunction]
pub(super) fn clip_and_verify_grads(grads: Vec<PyRefMut<'_, PyTensor>>, max_norm: f32) -> PyResult<f32> {
    let ctx = cpu_ctx()?;
    let max_pos = synop_dtype::PositiveF32::try_new(max_norm)
        .map_err(|e| PyValueError::new_err(format!("clip_and_verify_grads max_norm: {e}")))?;
    let mut owned: Vec<synop_compute::DenseTensor> = grads.iter().map(|g| g.inner.clone()).collect();
    let verified = synop_autograd::VerifiedGrads::clip_and_verify(&ctx, &mut owned, max_pos)
        .map_err(|e| PyRuntimeError::new_err(format!("clip_and_verify_grads: {e}")))?;
    let total_norm = verified.total_norm().get();
    for (mut py_g, new_g) in grads.into_iter().zip(owned.into_iter()) {
        py_g.inner = new_g;
    }
    Ok(total_norm)
}
