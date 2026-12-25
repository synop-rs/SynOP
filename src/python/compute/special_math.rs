//! Native Rust special mathematical ops backed directly by `synop_math`
//! (`erf_f64`, `ln_gamma`, `digamma`, `symlog`, `symexp`).

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use synop_compute::DenseTensor;
use synop_math::probability::{digamma, erf_f64, ln_gamma};
use synop_math::{symexp, symlog};

use crate::python::{ctx_for_tensor, PyTensor};

fn map_f64_tensor<F: Fn(f64) -> f64>(x: &PyTensor, op: &str, f: F) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let vals = x
        .inner
        .to_f32_vec(&ctx)
        .map_err(|e| PyRuntimeError::new_err(format!("{op}: {e:?}")))?;
    let shape_i64: Vec<i64> = (0..x.inner.rank()).map(|i| x.inner.dims()[i] as i64).collect();
    let out: Vec<f32> = vals.into_iter().map(|v| f(v as f64) as f32).collect();
    let t = DenseTensor::from_f32_slice(&ctx, &shape_i64, &out)
        .map_err(|e| PyRuntimeError::new_err(format!("{op} out: {e:?}")))?;
    Ok(PyTensor { inner: t })
}

#[pyfunction]
pub(super) fn py_erf_tensor(x: &PyTensor) -> PyResult<PyTensor> {
    map_f64_tensor(x, "erf", |v| erf_f64(v).unwrap_or(f64::NAN))
}

#[pyfunction]
pub(super) fn py_erfc_tensor(x: &PyTensor) -> PyResult<PyTensor> {
    map_f64_tensor(x, "erfc", |v| 1.0 - erf_f64(v).unwrap_or(f64::NAN))
}

#[pyfunction]
pub(super) fn py_lgamma_tensor(x: &PyTensor) -> PyResult<PyTensor> {
    map_f64_tensor(x, "lgamma", |v| ln_gamma(v).unwrap_or(f64::NAN))
}

#[pyfunction]
pub(super) fn py_digamma_tensor(x: &PyTensor) -> PyResult<PyTensor> {
    map_f64_tensor(x, "digamma", |v| digamma(v).unwrap_or(f64::NAN))
}

#[pyfunction]
pub(super) fn py_symlog(x: f64) -> f64 {
    symlog(x)
}

#[pyfunction]
pub(super) fn py_symexp(x: f64) -> f64 {
    symexp(x)
}
