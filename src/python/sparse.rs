//! PyO3 bindings for GPU-native & CPU sparse matrix ops (`synop._core.sparse`).

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use super::{ctx_for_tensor, PyTensor};

#[pyfunction]
fn csr_spmm(
    crow: &PyTensor,
    col_indices: &PyTensor,
    values: &PyTensor,
    rhs: &PyTensor,
    num_rows: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&rhs.inner)?;
    let out = synop_compute::csr_spmm(
        &ctx,
        &crow.inner,
        &col_indices.inner,
        &values.inner,
        &rhs.inner,
        num_rows,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("csr_spmm: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn coo_spmm(
    row_indices: &PyTensor,
    col_indices: &PyTensor,
    values: &PyTensor,
    rhs: &PyTensor,
    num_rows: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&rhs.inner)?;
    let out = synop_compute::coo_spmm(
        &ctx,
        &row_indices.inner,
        &col_indices.inner,
        &values.inner,
        &rhs.inner,
        num_rows,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("coo_spmm: {e:?}")))?;
    Ok(PyTensor { inner: out })
}

pub fn register_sparse_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "sparse")?;
    m.add_function(wrap_pyfunction!(csr_spmm, &m)?)?;
    m.add_function(wrap_pyfunction!(coo_spmm, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
