//! PyO3 bindings for `synop._core.fft` (GPU-native & parallel CPU 1D/2D FFT + Wirtinger backward).

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use super::{ctx_for_tensor, PyTensor};

fn fft_err(op: &str, e: impl std::fmt::Debug) -> PyErr {
    PyRuntimeError::new_err(format!("fft.{op}: {e:?}"))
}

#[pyfunction]
fn fft(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::fft_1d_tensor(&ctx, &x.inner, false).map_err(|e| fft_err("fft", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn ifft(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::fft_1d_tensor(&ctx, &x.inner, true).map_err(|e| fft_err("ifft", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn rfft(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::rfft_1d_tensor(&ctx, &x.inner).map_err(|e| fft_err("rfft", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, n=None))]
fn irfft(x: &PyTensor, n: Option<usize>) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::irfft_1d_tensor(&ctx, &x.inner, n).map_err(|e| fft_err("irfft", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn fft2(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::fft_2d_tensor(&ctx, &x.inner, false).map_err(|e| fft_err("fft2", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn ifft2(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::fft_2d_tensor(&ctx, &x.inner, true).map_err(|e| fft_err("ifft2", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn rfft2(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::rfft_2d_tensor(&ctx, &x.inner).map_err(|e| fft_err("rfft2", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, s=None))]
fn irfft2(x: &PyTensor, s: Option<&Bound<'_, PyAny>>) -> PyResult<PyTensor> {
    let w_opt: Option<usize> = match s {
        None => None,
        Some(obj) => {
            if let Ok(w) = obj.extract::<usize>() {
                Some(w)
            } else if let Ok(pair) = obj.extract::<(usize, usize)>() {
                Some(pair.1)
            } else if let Ok(v) = obj.extract::<Vec<usize>>() {
                v.last().copied()
            } else {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "irfft2: `s` must be None, int, or (H, W) sequence",
                ));
            }
        }
    };
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::irfft_2d_tensor(&ctx, &x.inner, w_opt).map_err(|e| fft_err("irfft2", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn fft_bwd(dy: &PyTensor, inverse: bool) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&dy.inner)?;
    let out = synop_compute::fft_1d_bwd(&ctx, &dy.inner, inverse).map_err(|e| fft_err("fft_bwd", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn rfft_bwd(dy: &PyTensor, n: usize) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&dy.inner)?;
    let out = synop_compute::rfft_1d_bwd(&ctx, &dy.inner, n).map_err(|e| fft_err("rfft_bwd", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn irfft_bwd(dy: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&dy.inner)?;
    let out = synop_compute::irfft_1d_bwd(&ctx, &dy.inner).map_err(|e| fft_err("irfft_bwd", e))?;
    Ok(PyTensor { inner: out })
}

pub(super) fn register_fft_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "fft")?;
    m.add_function(wrap_pyfunction!(fft, &m)?)?;
    m.add_function(wrap_pyfunction!(ifft, &m)?)?;
    m.add_function(wrap_pyfunction!(rfft, &m)?)?;
    m.add_function(wrap_pyfunction!(irfft, &m)?)?;
    m.add_function(wrap_pyfunction!(fft2, &m)?)?;
    m.add_function(wrap_pyfunction!(ifft2, &m)?)?;
    m.add_function(wrap_pyfunction!(rfft2, &m)?)?;
    m.add_function(wrap_pyfunction!(irfft2, &m)?)?;
    m.add_function(wrap_pyfunction!(fft_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(rfft_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(irfft_bwd, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
