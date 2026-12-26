//! Layer 1 FP8 scaled linear, fused decode micro-ops, GGUF block-quantized linear,
//! and Group-INT4 quantized linear PyO3 bindings (`synop._core.compute`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_dtype::QuantScheme;

use crate::python::{PyTensor, ctx_for_tensor};

use super::compute_err;

fn parse_gguf_scheme(scheme: &str) -> PyResult<QuantScheme> {
    match scheme.trim().to_ascii_lowercase().as_str() {
        "q4_0" | "gguf_q4_0" | "ggufq4_0" => Ok(QuantScheme::GgufQ4_0),
        "q8_0" | "gguf_q8_0" | "ggufq8_0" => Ok(QuantScheme::GgufQ8_0),
        "q4_k" | "q4_k_m" | "gguf_q4_k" | "ggufq4_k" => Ok(QuantScheme::GgufQ4_K),
        "q6_k" | "gguf_q6_k" | "ggufq6_k" => Ok(QuantScheme::GgufQ6_K),
        other => Err(PyValueError::new_err(format!(
            "unknown GGUF scheme '{other}' (expected 'q4_0', 'q8_0', 'q4_k', or 'q6_k')"
        ))),
    }
}

#[pyfunction(name = "quantize_fp8_e4m3")]
#[pyo3(signature = (w, per_channel=true))]
pub(super) fn py_quantize_fp8_e4m3(w: &PyTensor, per_channel: bool) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&w.inner)?;
    let (w_fp8, scale) =
        synop_compute::quantize_weight_to_fp8_e4m3(&ctx, &w.inner, per_channel).map_err(compute_err)?;
    Ok((PyTensor { inner: w_fp8 }, PyTensor { inner: scale }))
}

#[pyfunction(name = "quantize_fp8_e5m2")]
#[pyo3(signature = (w, per_channel=true))]
pub(super) fn py_quantize_fp8_e5m2(w: &PyTensor, per_channel: bool) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&w.inner)?;
    let (w_fp8, scale) =
        synop_compute::quantize_weight_to_fp8_e5m2(&ctx, &w.inner, per_channel).map_err(compute_err)?;
    Ok((PyTensor { inner: w_fp8 }, PyTensor { inner: scale }))
}

#[pyfunction(name = "fp8_scaled_linear")]
#[pyo3(signature = (x, w_fp8, w_scale, is_e5m2=false, bias=None))]
pub(super) fn py_fp8_scaled_linear(
    x: &PyTensor,
    w_fp8: &PyTensor,
    w_scale: &PyTensor,
    is_e5m2: bool,
    bias: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::fp8_scaled_linear(
        &ctx,
        &x.inner,
        &w_fp8.inner,
        &w_scale.inner,
        is_e5m2,
        bias.map(|b| &b.inner),
    )
    .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "fused_residual_rmsnorm")]
#[pyo3(signature = (residual, delta, weight, eps=1e-5))]
pub(super) fn py_fused_residual_rmsnorm(
    residual: &PyTensor,
    delta: &PyTensor,
    weight: &PyTensor,
    eps: f32,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&residual.inner)?;
    let (new_residual, normed) =
        synop_compute::fused_residual_rmsnorm(&ctx, &residual.inner, &delta.inner, &weight.inner, eps)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: new_residual }, PyTensor { inner: normed }))
}

#[pyfunction(name = "fused_silu_mul")]
pub(super) fn py_fused_silu_mul(gate: &PyTensor, up: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&gate.inner)?;
    let out = synop_compute::fused_silu_mul(&ctx, &gate.inner, &up.inner).map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "pack_gguf_q4_0")]
pub(super) fn py_pack_gguf_q4_0(w: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&w.inner)?;
    let out = synop_compute::pack_gguf_q4_0(&ctx, &w.inner).map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "pack_gguf_q8_0")]
pub(super) fn py_pack_gguf_q8_0(w: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&w.inner)?;
    let out = synop_compute::pack_gguf_q8_0(&ctx, &w.inner).map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "pack_gguf_q4_k")]
pub(super) fn py_pack_gguf_q4_k(w: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&w.inner)?;
    let out = synop_compute::pack_gguf_q4_k(&ctx, &w.inner).map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "pack_gguf_q6_k")]
pub(super) fn py_pack_gguf_q6_k(w: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&w.inner)?;
    let out = synop_compute::pack_gguf_q6_k(&ctx, &w.inner).map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "quantized_linear_gguf")]
#[pyo3(signature = (x, raw_blocks, out_features, in_features, scheme="q4_k", bias=None))]
pub(super) fn py_quantized_linear_gguf(
    x: &PyTensor,
    raw_blocks: &PyTensor,
    out_features: usize,
    in_features: usize,
    scheme: &str,
    bias: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    let quant_scheme = parse_gguf_scheme(scheme)?;
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::quantized_linear_gguf(
        &ctx,
        &x.inner,
        &raw_blocks.inner,
        out_features,
        in_features,
        quant_scheme,
        bias.map(|b| &b.inner),
    )
    .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "pack_group_int4_weights")]
#[pyo3(signature = (w, group_size=128, symmetric=false))]
pub(super) fn py_pack_group_int4_weights(
    w: &PyTensor,
    group_size: usize,
    symmetric: bool,
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = ctx_for_tensor(&w.inner)?;
    if symmetric {
        let (qweight, scales) =
            synop_compute::pack_group_int4_weights_symmetric(&ctx, &w.inner, group_size)
                .map_err(compute_err)?;
        Ok((PyTensor { inner: qweight }, PyTensor { inner: scales }, None))
    } else {
        let (qweight, scales, qzeros) =
            synop_compute::pack_group_int4_weights(&ctx, &w.inner, group_size)
                .map_err(compute_err)?;
        Ok((
            PyTensor { inner: qweight },
            PyTensor { inner: scales },
            Some(PyTensor { inner: qzeros }),
        ))
    }
}

#[pyfunction(name = "quantized_linear_group_int4")]
#[pyo3(signature = (x, qweight, scales, group_size=128, qzeros=None, bias=None))]
pub(super) fn py_quantized_linear_group_int4(
    x: &PyTensor,
    qweight: &PyTensor,
    scales: &PyTensor,
    group_size: usize,
    qzeros: Option<&PyTensor>,
    bias: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = synop_compute::quantized_linear_group_int4(
        &ctx,
        &x.inner,
        &qweight.inner,
        &scales.inner,
        qzeros.map(|qz| &qz.inner),
        group_size,
        bias.map(|b| &b.inner),
    )
    .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}
