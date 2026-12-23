//! Layer 3a (`synop-math`) PyO3 bindings exposed as `synop._core.autograd`:
//! - Reverse-mode `Tape`, `TrackedTensor`, `GradStore` (elementwise, norm, conv, pool, SDPA, SNN, SSM, losses)
//! - Complete 12-Optimizer Suite (`AdamW`, `Adam`, `Sgd`, `Rmsprop`, `Adagrad`, `Adadelta`,
//!   `NAdam`, `RAdam`, `Lion`, `Adafactor`, `Muon` + `muon_newton_schulz_5`, `Lbfgs`)
//! - `GradScaler`, `GradAccumulator`, `clip_grad_norm`
//! - Complete 9-Scheduler Suite (`CosineWarmupScheduler`, `StepLR`, `MultiStepLR`, `ExponentialLR`,
//!   `LinearLR`, `PolynomialLR`, `OneCycleLR`, `CosineAnnealingWarmRestarts`, `ReduceLROnPlateau`)
//! - Forward-mode AD (`DualTensor`, `jvp`, `kth_directional_derivative`)
//! - Implicit / Scientific AD (`ImplicitIftSolver`, `NeuralOdeAdjoint`)

mod algebra_geo;
mod analysis;
mod engine;
mod optimizers;
mod schedulers_ad;
mod tape;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_math::Optimizer;
use synop_compute::{ComputeError, DenseTensor, LossReduction};

use super::PyTensor;

use optimizers::{clip_grad_norm, muon_newton_schulz_5};
use schedulers_ad::{
    clip_and_verify_grads, hvp, jvp, kth_directional_derivative, pinn_pde_derivatives,
};

pub use algebra_geo::{
    PyMetricTensor, PyModRing, PyMorphismSpec, PyPrimeField, PySE3, PySO3, PySpaceSpec,
    py_fold_se3_chain, py_fold_so3_chain, py_verify_composition, py_wedge_product,
};
pub use analysis::{PyDomain, PyManifold, py_vector_distance, py_vector_norm};
pub use engine::{
    PyAnalysisEngine, PyGradMap, PyGradPolicy, PyParamId, quadrature_nodes_weights,
};
pub use optimizers::{
    PyAdadelta, PyAdafactor, PyAdagrad, PyAdam, PyAdamW, PyGradAccumulator, PyGradScaler,
    PyLbfgs, PyLion, PyMuon, PyNAdam, PyRAdam, PyRmsprop, PySgd,
};
pub use schedulers_ad::{
    PyCosineAnnealingWarmRestarts, PyCosineWarmupScheduler, PyDualTensor, PyExponentialLR,
    PyForwardDualGuard, PyImplicitIftSolver, PyLinearLR, PyMultiStepLR, PyNeuralOdeAdjoint,
    PyOneCycleLR, PyOptimizerStateDict, PyParamGroup, PyPolynomialLR, PyReduceLROnPlateau,
    PyStepLR,
};
pub use tape::{PyCalculusNodeInfo, PyGradStore, PyTape, PyTrackedTensor};

fn compute_err(e: ComputeError) -> PyErr {
    match e {
        ComputeError::InvalidArgument(_) => PyValueError::new_err(format!("{e:?}")),
        _ => PyRuntimeError::new_err(format!("{e:?}")),
    }
}

fn parse_reduction(name: &str) -> PyResult<LossReduction> {
    match name.to_ascii_lowercase().as_str() {
        "mean" => Ok(LossReduction::Mean),
        "sum" => Ok(LossReduction::Sum),
        "none" => Ok(LossReduction::None),
        other => Err(PyValueError::new_err(format!(
            "unknown reduction '{other}' (expected 'mean', 'sum', 'none')"
        ))),
    }
}

fn step_optimizer<O: Optimizer>(
    opt: &mut O,
    params: Vec<PyRef<'_, PyTensor>>,
    grads: Vec<PyRef<'_, PyTensor>>,
) -> PyResult<Vec<PyTensor>> {
    if params.len() != grads.len() {
        return Err(PyValueError::new_err("params and grads length mismatch"));
    }
    let mut owned: Vec<DenseTensor> = params.iter().map(|p| p.inner.clone()).collect();
    let grefs: Vec<&DenseTensor> = grads.iter().map(|g| &g.inner).collect();
    {
        let mut prefs: Vec<&mut DenseTensor> = owned.iter_mut().collect();
        opt.step(&mut prefs, &grefs).map_err(compute_err)?;
    }
    Ok(owned.into_iter().map(|inner| PyTensor { inner }).collect())
}

pub fn register_autograd_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "autograd")?;
    m.add_class::<PyPrimeField>()?;
    m.add_class::<PyModRing>()?;
    m.add_class::<PySO3>()?;
    m.add_class::<PySE3>()?;
    m.add_class::<PyMetricTensor>()?;
    m.add_class::<PySpaceSpec>()?;
    m.add_class::<PyMorphismSpec>()?;
    m.add_function(wrap_pyfunction!(py_verify_composition, &m)?)?;
    m.add_function(wrap_pyfunction!(py_fold_so3_chain, &m)?)?;
    m.add_function(wrap_pyfunction!(py_fold_se3_chain, &m)?)?;
    m.add_function(wrap_pyfunction!(py_wedge_product, &m)?)?;
    m.add_class::<PyDomain>()?;
    m.add_class::<PyManifold>()?;
    m.add_function(wrap_pyfunction!(py_vector_norm, &m)?)?;
    m.add_function(wrap_pyfunction!(py_vector_distance, &m)?)?;
    m.add_class::<PyParamId>()?;
    m.add_class::<PyGradPolicy>()?;
    m.add_class::<PyGradMap>()?;
    m.add_class::<PyAnalysisEngine>()?;
    m.add("CalculusEngine", m.getattr("AnalysisEngine")?)?;
    m.add("GradEngine", m.getattr("AnalysisEngine")?)?;
    m.add_function(wrap_pyfunction!(quadrature_nodes_weights, &m)?)?;
    m.add_class::<PyTrackedTensor>()?;
    m.add_class::<PyGradStore>()?;
    m.add_class::<PyTape>()?;
    m.add_class::<PyCalculusNodeInfo>()?;
    m.add_class::<PyParamGroup>()?;
    m.add_class::<PyOptimizerStateDict>()?;
    m.add_class::<PyForwardDualGuard>()?;
    m.add_class::<PyAdamW>()?;
    m.add_class::<PyAdam>()?;
    m.add_class::<PySgd>()?;
    m.add_class::<PyRmsprop>()?;
    m.add_class::<PyAdagrad>()?;
    m.add_class::<PyAdadelta>()?;
    m.add_class::<PyNAdam>()?;
    m.add_class::<PyRAdam>()?;
    m.add_class::<PyLion>()?;
    m.add_class::<PyAdafactor>()?;
    m.add_class::<PyMuon>()?;
    m.add_class::<PyLbfgs>()?;
    m.add_class::<PyGradScaler>()?;
    m.add_class::<PyGradAccumulator>()?;
    m.add_class::<optimizers::PyAsyncGradOffloader>()?;
    m.add_class::<optimizers::PySam>()?;
    m.add_class::<PyCosineWarmupScheduler>()?;
    m.add_class::<PyStepLR>()?;
    m.add_class::<PyMultiStepLR>()?;
    m.add_class::<PyExponentialLR>()?;
    m.add_class::<PyLinearLR>()?;
    m.add_class::<PyPolynomialLR>()?;
    m.add_class::<PyOneCycleLR>()?;
    m.add_class::<PyCosineAnnealingWarmRestarts>()?;
    m.add_class::<PyReduceLROnPlateau>()?;
    m.add_class::<PyDualTensor>()?;
    m.add_class::<PyImplicitIftSolver>()?;
    m.add_class::<PyNeuralOdeAdjoint>()?;
    m.add_function(wrap_pyfunction!(clip_grad_norm, &m)?)?;
    m.add_function(wrap_pyfunction!(clip_and_verify_grads, &m)?)?;
    m.add_function(wrap_pyfunction!(muon_newton_schulz_5, &m)?)?;
    m.add_function(wrap_pyfunction!(jvp, &m)?)?;
    m.add_function(wrap_pyfunction!(kth_directional_derivative, &m)?)?;
    m.add_function(wrap_pyfunction!(pinn_pde_derivatives, &m)?)?;
    m.add_function(wrap_pyfunction!(hvp, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
