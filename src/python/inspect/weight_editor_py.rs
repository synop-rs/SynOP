//! PyO3 bindings for `synop_inspect::weight_editor` (`WeightAuditor` & `WeightEditor`).

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use synop_compute::DenseTensor;
use synop_inspect::{WeightAuditConfig, WeightAuditor, WeightEditReceipt, WeightEditor};

use crate::python::{ctx_for_tensor, PyTensor};

fn receipt_to_py(py: Python<'_>, r: &WeightEditReceipt) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &r.name)?;
    d.set_item("operation", &r.operation)?;
    d.set_item("modified_elements", r.modified_elements)?;
    d.set_item("pre_max_abs", r.pre_max_abs)?;
    d.set_item("post_max_abs", r.post_max_abs)?;
    d.set_item("max_delta", r.max_delta)?;
    d.set_item("post_all_finite", r.post_all_finite)?;
    Ok(d.unbind())
}

#[pyfunction]
#[pyo3(signature = (tensor, name="tensor", dead_row_eps=1e-7, max_abs_threshold=100.0, max_spectral_norm=10.0, collapse_cos_threshold=0.9995, spectral_power_iters=10, max_reported_indices=64))]
#[allow(clippy::too_many_arguments)]
pub(super) fn audit_weight_tensor(
    py: Python<'_>,
    tensor: &PyTensor,
    name: &str,
    dead_row_eps: f32,
    max_abs_threshold: f32,
    max_spectral_norm: f32,
    collapse_cos_threshold: f32,
    spectral_power_iters: usize,
    max_reported_indices: usize,
) -> PyResult<Py<PyDict>> {
    let ctx = ctx_for_tensor(&tensor.inner)?;
    let data = tensor
        .inner
        .to_f32_vec(&ctx)
        .map_err(|e| PyRuntimeError::new_err(format!("audit_weight_tensor: {e:?}")))?;
    let shape: Vec<usize> = (0..tensor.inner.rank()).map(|i| tensor.inner.dims()[i]).collect();
    let cfg = WeightAuditConfig {
        dead_row_eps,
        max_abs_threshold,
        max_spectral_norm,
        collapse_cos_threshold,
        spectral_power_iters,
        max_reported_indices,
    };
    let rep = WeightAuditor::audit_f32(name, &data, &shape, &cfg);
    let d = PyDict::new(py);
    d.set_item("name", rep.name)?;
    d.set_item("shape", rep.shape)?;
    d.set_item("numel", rep.numel)?;
    d.set_item("nan_count", rep.nan_count)?;
    d.set_item("pos_inf_count", rep.pos_inf_count)?;
    d.set_item("neg_inf_count", rep.neg_inf_count)?;
    d.set_item("nan_indices", rep.nan_indices)?;
    d.set_item("inf_indices", rep.inf_indices)?;
    d.set_item("dead_rows", rep.dead_rows)?;
    d.set_item("exploding_count", rep.exploding_count)?;
    d.set_item("exploding_indices", rep.exploding_indices)?;
    d.set_item("collapsed_rows", rep.collapsed_rows)?;
    d.set_item("estimated_spectral_norm", rep.estimated_spectral_norm)?;
    d.set_item("max_abs_finite", rep.max_abs_finite)?;
    d.set_item("is_clean", rep.is_clean)?;
    Ok(d.unbind())
}

#[pyfunction]
pub(super) fn edit_patch_indices(
    py: Python<'_>,
    tensor: &PyTensor,
    name: &str,
    indices: Vec<usize>,
    values: Vec<f32>,
) -> PyResult<(PyTensor, Py<PyDict>)> {
    let ctx = ctx_for_tensor(&tensor.inner)?;
    let mut data = tensor
        .inner
        .to_f32_vec(&ctx)
        .map_err(|e| PyRuntimeError::new_err(format!("edit_patch_indices: {e:?}")))?;
    let shape_i64: Vec<i64> = (0..tensor.inner.rank()).map(|i| tensor.inner.dims()[i] as i64).collect();
    let r = WeightEditor::patch_indices_f32(name, &mut data, &indices, &values);
    let out = DenseTensor::from_f32_slice(&ctx, &shape_i64, &data)
        .map_err(|e| PyRuntimeError::new_err(format!("edit_patch_indices out: {e:?}")))?;
    Ok((PyTensor { inner: out }, receipt_to_py(py, &r)?))
}

#[pyfunction]
pub(super) fn edit_reinit_rows(
    py: Python<'_>,
    tensor: &PyTensor,
    name: &str,
    rows: Vec<usize>,
    std: f32,
    seed: u64,
) -> PyResult<(PyTensor, Py<PyDict>)> {
    let ctx = ctx_for_tensor(&tensor.inner)?;
    let mut data = tensor
        .inner
        .to_f32_vec(&ctx)
        .map_err(|e| PyRuntimeError::new_err(format!("edit_reinit_rows: {e:?}")))?;
    let shape: Vec<usize> = (0..tensor.inner.rank()).map(|i| tensor.inner.dims()[i]).collect();
    let shape_i64: Vec<i64> = shape.iter().map(|&s| s as i64).collect();
    let r = WeightEditor::reinit_rows_f32(name, &mut data, &shape, &rows, std, seed);
    let out = DenseTensor::from_f32_slice(&ctx, &shape_i64, &data)
        .map_err(|e| PyRuntimeError::new_err(format!("edit_reinit_rows out: {e:?}")))?;
    Ok((PyTensor { inner: out }, receipt_to_py(py, &r)?))
}

#[pyfunction]
#[pyo3(signature = (tensor, name, max_sigma, iters=10))]
pub(super) fn edit_rescale_spectral(
    py: Python<'_>,
    tensor: &PyTensor,
    name: &str,
    max_sigma: f32,
    iters: usize,
) -> PyResult<(PyTensor, Py<PyDict>)> {
    let ctx = ctx_for_tensor(&tensor.inner)?;
    let mut data = tensor
        .inner
        .to_f32_vec(&ctx)
        .map_err(|e| PyRuntimeError::new_err(format!("edit_rescale_spectral: {e:?}")))?;
    let shape: Vec<usize> = (0..tensor.inner.rank()).map(|i| tensor.inner.dims()[i]).collect();
    let shape_i64: Vec<i64> = shape.iter().map(|&s| s as i64).collect();
    let r = WeightEditor::rescale_spectral_f32(name, &mut data, &shape, max_sigma, iters);
    let out = DenseTensor::from_f32_slice(&ctx, &shape_i64, &data)
        .map_err(|e| PyRuntimeError::new_err(format!("edit_rescale_spectral out: {e:?}")))?;
    Ok((PyTensor { inner: out }, receipt_to_py(py, &r)?))
}

#[pyfunction]
pub(super) fn edit_project_out_direction(
    py: Python<'_>,
    tensor: &PyTensor,
    name: &str,
    direction: Vec<f32>,
) -> PyResult<(PyTensor, Py<PyDict>)> {
    let ctx = ctx_for_tensor(&tensor.inner)?;
    let mut data = tensor
        .inner
        .to_f32_vec(&ctx)
        .map_err(|e| PyRuntimeError::new_err(format!("edit_project_out_direction: {e:?}")))?;
    let shape: Vec<usize> = (0..tensor.inner.rank()).map(|i| tensor.inner.dims()[i]).collect();
    let shape_i64: Vec<i64> = shape.iter().map(|&s| s as i64).collect();
    let r = WeightEditor::project_out_direction_f32(name, &mut data, &shape, &direction);
    let out = DenseTensor::from_f32_slice(&ctx, &shape_i64, &data)
        .map_err(|e| PyRuntimeError::new_err(format!("edit_project_out_direction out: {e:?}")))?;
    Ok((PyTensor { inner: out }, receipt_to_py(py, &r)?))
}
