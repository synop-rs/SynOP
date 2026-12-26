//! PyO3 bindings for Layer 1 6-domain multimodal, sparse video/spatiotemporal,
//! outlier-smoothed INT8 attention, TDT transducer, and DCT action codec primitives
//! (`synop._core.compute`).

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_compute::{
    fast_dct_action_decode, fast_dct_action_encode, radial_spatiotemporal_attn,
    sage_smooth_quant_attn, svg2_semantic_block_sparse_attn, tdt_greedy_decode,
    tdt_transducer_forward_loss, ComputeError,
};

use crate::python::{ctx_for_tensor, PyTensor};

fn mf_err(op: &str, e: ComputeError) -> PyErr {
    match e {
        ComputeError::InvalidArgument(_) => PyValueError::new_err(format!("{op}: {e:?}")),
        other => PyRuntimeError::new_err(format!("{op}: {other:?}")),
    }
}

#[pyfunction(name = "radial_spatiotemporal_attn")]
#[pyo3(signature = (q, k, v, frames, spatial_tokens, base_band_width, causal_temporal=false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_radial_spatiotemporal_attn(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    frames: usize,
    spatial_tokens: usize,
    base_band_width: usize,
    causal_temporal: bool,
) -> PyResult<(PyTensor, f32)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (out, density) = radial_spatiotemporal_attn(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        frames,
        spatial_tokens,
        base_band_width,
        causal_temporal,
    )
    .map_err(|e| mf_err("radial_spatiotemporal_attn", e))?;
    Ok((PyTensor { inner: out }, density))
}

#[pyfunction(name = "svg2_semantic_block_sparse_attn")]
#[pyo3(signature = (q, k, v, num_clusters, top_k_clusters, kmeans_iters=4, causal=false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_svg2_semantic_block_sparse_attn(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    num_clusters: usize,
    top_k_clusters: usize,
    kmeans_iters: usize,
    causal: bool,
) -> PyResult<(PyTensor, f32)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (out, density) = svg2_semantic_block_sparse_attn(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        num_clusters,
        top_k_clusters,
        kmeans_iters,
        causal,
    )
    .map_err(|e| mf_err("svg2_semantic_block_sparse_attn", e))?;
    Ok((PyTensor { inner: out }, density))
}

#[pyfunction(name = "sage_smooth_quant_attn")]
#[pyo3(signature = (q, k, v, block_size=16, causal=false))]
pub(super) fn py_sage_smooth_quant_attn(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    block_size: usize,
    causal: bool,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let out = sage_smooth_quant_attn(&ctx, &q.inner, &k.inner, &v.inner, block_size, causal)
        .map_err(|e| mf_err("sage_smooth_quant_attn", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "tdt_transducer_forward_loss")]
#[pyo3(signature = (token_logits, duration_logits, targets, input_lengths, durations, blank_id=0))]
pub(super) fn py_tdt_transducer_forward_loss(
    token_logits: &PyTensor,
    duration_logits: &PyTensor,
    targets: Vec<Vec<u32>>,
    input_lengths: Vec<usize>,
    durations: Vec<usize>,
    blank_id: u32,
) -> PyResult<f32> {
    let ctx = ctx_for_tensor(&token_logits.inner)?;
    tdt_transducer_forward_loss(
        &ctx,
        &token_logits.inner,
        &duration_logits.inner,
        &targets,
        &input_lengths,
        &durations,
        blank_id,
    )
    .map_err(|e| mf_err("tdt_transducer_forward_loss", e))
}

#[pyfunction(name = "tdt_greedy_decode")]
#[pyo3(signature = (token_logits, duration_logits, durations, blank_id=0, max_symbols_per_step=10))]
pub(super) fn py_tdt_greedy_decode(
    token_logits: &PyTensor,
    duration_logits: &PyTensor,
    durations: Vec<usize>,
    blank_id: u32,
    max_symbols_per_step: usize,
) -> PyResult<(Vec<u32>, Vec<usize>, usize)> {
    let ctx = ctx_for_tensor(&token_logits.inner)?;
    tdt_greedy_decode(
        &ctx,
        &token_logits.inner,
        &duration_logits.inner,
        &durations,
        blank_id,
        max_symbols_per_step,
    )
    .map_err(|e| mf_err("tdt_greedy_decode", e))
}

#[pyfunction(name = "fast_dct_action_encode")]
#[pyo3(signature = (actions, scale=10.0))]
pub(super) fn py_fast_dct_action_encode(
    actions: &PyTensor,
    scale: f32,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&actions.inner)?;
    let (tokens_i32, coeffs_f32) = fast_dct_action_encode(&ctx, &actions.inner, scale)
        .map_err(|e| mf_err("fast_dct_action_encode", e))?;
    Ok((
        PyTensor { inner: tokens_i32 },
        PyTensor { inner: coeffs_f32 },
    ))
}

#[pyfunction(name = "fast_dct_action_decode")]
#[pyo3(signature = (tokens, scale=10.0))]
pub(super) fn py_fast_dct_action_decode(tokens: &PyTensor, scale: f32) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&tokens.inner)?;
    let out = fast_dct_action_decode(&ctx, &tokens.inner, scale)
        .map_err(|e| mf_err("fast_dct_action_decode", e))?;
    Ok(PyTensor { inner: out })
}
