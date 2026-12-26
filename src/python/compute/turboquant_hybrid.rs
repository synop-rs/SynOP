//! PyO3 bindings for Layer 1 Decoupled TurboQuant Codec, Flash/Paged/Sink Attention,
//! and Model-Agnostic Hybrid Sequence Primitives (`synop._core.compute`).

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_compute::{
    adaln_rmsnorm, adaptive_delta_state_update, attention_sink_decode, causal_conv1d_silu,
    embedding_gather_f32, gated_deltanet_recurrence, gated_deltaproduct_recurrence, partial_mrope,
    rmsnorm_gated, rmsnorm_zero_centered, turboquant_dequantize_kv, turboquant_dequantize_slots,
    turboquant_flash_attention, turboquant_paged_attention_splitk, turboquant_paged_kv_scatter,
    turboquant_quantize_kv, turboquant_sink_attention, ComputeError, PagedAttentionParams,
    TurboQuantBits, TurboQuantCompressedTensor, TurboQuantConfig, TurboQuantPagedKvBuffers,
};

use crate::python::{ctx_for_py_device, ctx_for_tensor, PyTensor};

fn c_err<E: std::fmt::Debug>(op: &str, e: E) -> PyErr {
    PyRuntimeError::new_err(format!("{op}: {e:?}"))
}

fn hybrid_err(op: &str, e: ComputeError) -> PyErr {
    match e {
        ComputeError::InvalidArgument(_) => PyValueError::new_err(format!("{op}: {e:?}")),
        other => PyRuntimeError::new_err(format!("{op}: {other:?}")),
    }
}

fn make_tq_cfg(bits_k: u8, bits_v: u8, enable_qjl_k: bool, layer_idx: usize) -> PyResult<TurboQuantConfig> {
    let bk = TurboQuantBits::from_u8(bits_k).map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    let bv = TurboQuantBits::from_u8(bits_v).map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    Ok(TurboQuantConfig::for_layer(bk, bv, enable_qjl_k, layer_idx))
}

fn tq_from_dict(d: &Bound<'_, PyDict>, bits: u8, enable_qjl: bool) -> PyResult<TurboQuantCompressedTensor> {
    let packed: PyRef<'_, PyTensor> = d
        .get_item("packed")?
        .ok_or_else(|| PyValueError::new_err("missing 'packed'"))?
        .extract()?;
    let norms: PyRef<'_, PyTensor> = d
        .get_item("norms")?
        .ok_or_else(|| PyValueError::new_err("missing 'norms'"))?
        .extract()?;
    let qjl_signs = match d.get_item("qjl_signs")? {
        Some(v) if !v.is_none() => Some(v.extract::<PyRef<'_, PyTensor>>()?.inner.clone()),
        _ => None,
    };
    let qjl_gammas = match d.get_item("qjl_gammas")? {
        Some(v) if !v.is_none() => Some(v.extract::<PyRef<'_, PyTensor>>()?.inner.clone()),
        _ => None,
    };
    let pd = packed.inner.dims();
    let num_tokens: usize = d
        .get_item("num_tokens")?
        .map_or(Ok(pd[0]), |v| v.extract::<usize>())?;
    let num_heads: usize = d
        .get_item("num_heads")?
        .map_or(Ok(pd[1]), |v| v.extract::<usize>())?;
    let head_dim: usize = d
        .get_item("head_dim")?
        .ok_or_else(|| PyValueError::new_err("missing 'head_dim'"))?
        .extract()?;
    let b = TurboQuantBits::from_u8(bits).map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    Ok(TurboQuantCompressedTensor {
        num_tokens,
        num_heads,
        head_dim,
        bits: b,
        enable_qjl,
        packed: packed.inner.clone(),
        norms: norms.inner.clone(),
        qjl_signs,
        qjl_gammas,
    })
}

fn tq_to_dict<'py>(py: Python<'py>, t: TurboQuantCompressedTensor) -> PyResult<Bound<'py, PyDict>> {
    let total_bytes = t.total_bytes();
    let d = PyDict::new(py);
    d.set_item("num_tokens", t.num_tokens)?;
    d.set_item("num_heads", t.num_heads)?;
    d.set_item("head_dim", t.head_dim)?;
    d.set_item("bits", t.bits.bits())?;
    d.set_item("enable_qjl", t.enable_qjl)?;
    d.set_item("total_bytes", total_bytes)?;
    d.set_item("packed", Py::new(py, PyTensor { inner: t.packed })?)?;
    d.set_item("norms", Py::new(py, PyTensor { inner: t.norms })?)?;
    match t.qjl_signs {
        Some(s) => d.set_item("qjl_signs", Py::new(py, PyTensor { inner: s })?)?,
        None => d.set_item("qjl_signs", py.None())?,
    }
    match t.qjl_gammas {
        Some(g) => d.set_item("qjl_gammas", Py::new(py, PyTensor { inner: g })?)?,
        None => d.set_item("qjl_gammas", py.None())?,
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (k_new, v_new, bits_k=3, bits_v=3, enable_qjl_k=true, layer_idx=0))]
pub(super) fn py_turboquant_quantize_kv<'py>(
    py: Python<'py>,
    k_new: &PyTensor,
    v_new: &PyTensor,
    bits_k: u8,
    bits_v: u8,
    enable_qjl_k: bool,
    layer_idx: usize,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let ctx = ctx_for_tensor(&k_new.inner)?;
    let cfg = make_tq_cfg(bits_k, bits_v, enable_qjl_k, layer_idx)?;
    let (k_tq, v_tq) = turboquant_quantize_kv(&ctx, &k_new.inner, &v_new.inner, &cfg)
        .map_err(|e| c_err("turboquant_quantize_kv", e))?;
    Ok((tq_to_dict(py, k_tq)?, tq_to_dict(py, v_tq)?))
}

#[pyfunction]
#[pyo3(signature = (k_tq, v_tq, bits_k=3, bits_v=3, enable_qjl_k=true, layer_idx=0))]
pub(super) fn py_turboquant_dequantize_kv(
    k_tq: &Bound<'_, PyDict>,
    v_tq: &Bound<'_, PyDict>,
    bits_k: u8,
    bits_v: u8,
    enable_qjl_k: bool,
    layer_idx: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let kt = tq_from_dict(k_tq, bits_k, enable_qjl_k)?;
    let vt = tq_from_dict(v_tq, bits_v, false)?;
    let ctx = ctx_for_tensor(&kt.packed)?;
    let cfg = make_tq_cfg(bits_k, bits_v, enable_qjl_k, layer_idx)?;
    let (ko, vo) = turboquant_dequantize_kv(&ctx, &kt, &vt, &cfg)
        .map_err(|e| c_err("turboquant_dequantize_kv", e))?;
    Ok((PyTensor { inner: ko }, PyTensor { inner: vo }))
}

#[pyfunction]
#[pyo3(signature = (q, k_tq, v_tq, is_causal=true, scale=None, bits_k=3, bits_v=3, enable_qjl_k=true, layer_idx=0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_turboquant_flash_attention(
    q: &PyTensor,
    k_tq: &Bound<'_, PyDict>,
    v_tq: &Bound<'_, PyDict>,
    is_causal: bool,
    scale: Option<f32>,
    bits_k: u8,
    bits_v: u8,
    enable_qjl_k: bool,
    layer_idx: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let kt = tq_from_dict(k_tq, bits_k, enable_qjl_k)?;
    let vt = tq_from_dict(v_tq, bits_v, false)?;
    let cfg = make_tq_cfg(bits_k, bits_v, enable_qjl_k, layer_idx)?;
    let d = q.inner.dims()[3];
    let eff_scale = scale.unwrap_or_else(|| 1.0f32 / (d.max(1) as f32).sqrt());
    let (out, lse) = turboquant_flash_attention(&ctx, &q.inner, &kt, &vt, is_causal, eff_scale, &cfg)
        .map_err(|e| c_err("turboquant_flash_attention", e))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: lse }))
}

#[pyfunction]
#[pyo3(signature = (q, k_sink_fp32, v_sink_fp32, k_win_tq, v_win_tq, scale=None, bits_k=3, bits_v=3, enable_qjl_k=true, layer_idx=0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_turboquant_sink_attention(
    q: &PyTensor,
    k_sink_fp32: &PyTensor,
    v_sink_fp32: &PyTensor,
    k_win_tq: &Bound<'_, PyDict>,
    v_win_tq: &Bound<'_, PyDict>,
    scale: Option<f32>,
    bits_k: u8,
    bits_v: u8,
    enable_qjl_k: bool,
    layer_idx: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let kw = tq_from_dict(k_win_tq, bits_k, enable_qjl_k)?;
    let vw = tq_from_dict(v_win_tq, bits_v, false)?;
    let cfg = make_tq_cfg(bits_k, bits_v, enable_qjl_k, layer_idx)?;
    let d = q.inner.dims()[2];
    let eff_scale = scale.unwrap_or_else(|| 1.0f32 / (d.max(1) as f32).sqrt());
    let (out, lse) = turboquant_sink_attention(
        &ctx, &q.inner, &k_sink_fp32.inner, &v_sink_fp32.inner, &kw, &vw, eff_scale, &cfg,
    )
    .map_err(|e| c_err("turboquant_sink_attention", e))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: lse }))
}

#[pyfunction]
#[pyo3(signature = (q, k_sink, v_sink, k_win, v_win, scale=None))]
pub(super) fn py_attention_sink_decode(
    q: &PyTensor,
    k_sink: &PyTensor,
    v_sink: &PyTensor,
    k_win: &PyTensor,
    v_win: &PyTensor,
    scale: Option<f32>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let d = q.inner.dims()[2];
    let eff_scale = scale.unwrap_or_else(|| 1.0f32 / (d.max(1) as f32).sqrt());
    let (out, lse) = attention_sink_decode(
        &ctx, &q.inner, &k_sink.inner, &v_sink.inner, &k_win.inner, &v_win.inner, eff_scale,
    )
    .map_err(|e| c_err("attention_sink_decode", e))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: lse }))
}

#[pyfunction]
#[pyo3(signature = (num_blocks, block_size, num_kv_heads, head_dim, bits_k=3, bits_v=3, enable_qjl_k=true, layer_idx=0, device=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_turboquant_allocate_kv<'py>(
    py: Python<'py>,
    num_blocks: usize,
    block_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
    bits_k: u8,
    bits_v: u8,
    enable_qjl_k: bool,
    layer_idx: usize,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = ctx_for_py_device(device)?;
    let cfg = make_tq_cfg(bits_k, bits_v, enable_qjl_k, layer_idx)?;
    let bufs = TurboQuantPagedKvBuffers::allocate(&ctx, num_blocks, block_size, num_kv_heads, head_dim, cfg)
        .map_err(|e| c_err("turboquant_allocate_kv", e))?;
    let total_bytes = bufs.total_bytes();
    let ratio = cfg.compression_ratio_vs_bf16(head_dim);
    let d = PyDict::new(py);
    d.set_item("k_packed", Py::new(py, PyTensor { inner: bufs.k_packed })?)?;
    d.set_item("v_packed", Py::new(py, PyTensor { inner: bufs.v_packed })?)?;
    d.set_item("k_norms", Py::new(py, PyTensor { inner: bufs.k_norms })?)?;
    d.set_item("v_norms", Py::new(py, PyTensor { inner: bufs.v_norms })?)?;
    match bufs.k_qjl_signs {
        Some(t) => d.set_item("k_qjl_signs", Py::new(py, PyTensor { inner: t })?)?,
        None => d.set_item("k_qjl_signs", py.None())?,
    }
    match bufs.k_qjl_gammas {
        Some(t) => d.set_item("k_qjl_gammas", Py::new(py, PyTensor { inner: t })?)?,
        None => d.set_item("k_qjl_gammas", py.None())?,
    }
    d.set_item("total_bytes", total_bytes)?;
    d.set_item("compression_ratio_vs_bf16", ratio)?;
    d.set_item("effective_bits_per_elem", cfg.effective_bits_per_elem(head_dim))?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (k_new, v_new, slot_mapping, k_packed, v_packed, k_norms, v_norms, k_qjl_signs=None, k_qjl_gammas=None, bits_k=3, bits_v=3, enable_qjl_k=true, layer_idx=0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_turboquant_paged_kv_scatter(
    k_new: &PyTensor,
    v_new: &PyTensor,
    slot_mapping: &PyTensor,
    k_packed: &mut PyTensor,
    v_packed: &mut PyTensor,
    k_norms: &mut PyTensor,
    v_norms: &mut PyTensor,
    mut k_qjl_signs: Option<PyRefMut<'_, PyTensor>>,
    mut k_qjl_gammas: Option<PyRefMut<'_, PyTensor>>,
    bits_k: u8,
    bits_v: u8,
    enable_qjl_k: bool,
    layer_idx: usize,
) -> PyResult<()> {
    let ctx = ctx_for_tensor(&k_new.inner)?;
    let cfg = make_tq_cfg(bits_k, bits_v, enable_qjl_k, layer_idx)?;
    turboquant_paged_kv_scatter(
        &ctx, &k_new.inner, &v_new.inner, &slot_mapping.inner,
        &mut k_packed.inner, &mut v_packed.inner, &mut k_norms.inner, &mut v_norms.inner,
        k_qjl_signs.as_deref_mut().map(|t| &mut t.inner),
        k_qjl_gammas.as_deref_mut().map(|t| &mut t.inner),
        &cfg,
    )
    .map_err(|e| c_err("turboquant_paged_kv_scatter", e))
}

#[pyfunction]
#[pyo3(signature = (q, k_packed, v_packed, k_norms, v_norms, block_tables, context_lens, k_qjl_signs=None, k_qjl_gammas=None, bits_k=3, bits_v=3, enable_qjl_k=true, layer_idx=0, num_splits=1, scale=None, sliding_window=None, num_sink_tokens=0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_turboquant_paged_attention_splitk(
    q: &PyTensor,
    k_packed: &PyTensor,
    v_packed: &PyTensor,
    k_norms: &PyTensor,
    v_norms: &PyTensor,
    block_tables: &PyTensor,
    context_lens: &PyTensor,
    k_qjl_signs: Option<&PyTensor>,
    k_qjl_gammas: Option<&PyTensor>,
    bits_k: u8,
    bits_v: u8,
    enable_qjl_k: bool,
    layer_idx: usize,
    num_splits: usize,
    scale: Option<f32>,
    sliding_window: Option<usize>,
    num_sink_tokens: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let cfg = make_tq_cfg(bits_k, bits_v, enable_qjl_k, layer_idx)?;
    let head_dim = q.inner.dims()[2];
    let mut params = PagedAttentionParams::default_for_head_dim(head_dim);
    params.num_splits = num_splits.max(1);
    params.sliding_window = sliding_window;
    params.num_sink_tokens = num_sink_tokens;
    if let Some(s) = scale {
        params.scale = s;
    }
    let (out, lse) = turboquant_paged_attention_splitk(
        &ctx, &q.inner, &k_packed.inner, &v_packed.inner, &k_norms.inner, &v_norms.inner,
        k_qjl_signs.map(|t| &t.inner), k_qjl_gammas.map(|t| &t.inner),
        &block_tables.inner, &context_lens.inner, &params, &cfg,
    )
    .map_err(|e| c_err("turboquant_paged_attention_splitk", e))?;
    Ok((PyTensor { inner: out }, PyTensor { inner: lse }))
}

#[pyfunction]
#[pyo3(signature = (slot_mapping, k_packed, v_packed, k_norms, v_norms, head_dim, bits_k=3, bits_v=3, enable_qjl_k=true, layer_idx=0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_turboquant_dequantize_slots(
    slot_mapping: &PyTensor,
    k_packed: &PyTensor,
    v_packed: &PyTensor,
    k_norms: &PyTensor,
    v_norms: &PyTensor,
    head_dim: usize,
    bits_k: u8,
    bits_v: u8,
    enable_qjl_k: bool,
    layer_idx: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&k_packed.inner)?;
    let cfg = make_tq_cfg(bits_k, bits_v, enable_qjl_k, layer_idx)?;
    let (k_out, v_out) = turboquant_dequantize_slots(
        &ctx, &slot_mapping.inner, &k_packed.inner, &v_packed.inner,
        &k_norms.inner, &v_norms.inner, head_dim, &cfg,
    )
    .map_err(|e| c_err("turboquant_dequantize_slots", e))?;
    Ok((PyTensor { inner: k_out }, PyTensor { inner: v_out }))
}

#[pyfunction]
#[pyo3(signature = (x, weight, eps=1e-6))]
pub(super) fn py_rmsnorm_zero_centered(x: &PyTensor, weight: &PyTensor, eps: f32) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: rmsnorm_zero_centered(&ctx, &x.inner, &weight.inner, eps)
            .map_err(|e| c_err("rmsnorm_zero_centered", e))?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, gate, weight, eps=1e-6))]
pub(super) fn py_rmsnorm_gated(x: &PyTensor, gate: &PyTensor, weight: &PyTensor, eps: f32) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: rmsnorm_gated(&ctx, &x.inner, &gate.inner, &weight.inner, eps)
            .map_err(|e| c_err("rmsnorm_gated", e))?,
    })
}

#[pyfunction]
#[pyo3(signature = (q, k, pos_thw, rotary_dim=64, rope_theta=10_000_000.0, mrope_section=(11, 11, 10)))]
pub(super) fn py_partial_mrope(
    q: &PyTensor,
    k: &PyTensor,
    pos_thw: &PyTensor,
    rotary_dim: usize,
    rope_theta: f32,
    mrope_section: (usize, usize, usize),
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (qo, ko) = partial_mrope(
        &ctx, &q.inner, &k.inner, &pos_thw.inner, rotary_dim, rope_theta,
        [mrope_section.0, mrope_section.1, mrope_section.2],
    )
    .map_err(|e| c_err("partial_mrope", e))?;
    Ok((PyTensor { inner: qo }, PyTensor { inner: ko }))
}

#[pyfunction]
pub(super) fn py_causal_conv1d_silu(x: &PyTensor, weight: &PyTensor, conv_state: &mut PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: causal_conv1d_silu(&ctx, &x.inner, &weight.inner, &mut conv_state.inner)
            .map_err(|e| c_err("causal_conv1d_silu", e))?,
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_gated_deltanet_recurrence(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    a: &PyTensor,
    b: &PyTensor,
    a_log: &PyTensor,
    dt_bias: &PyTensor,
    state: &mut PyTensor,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q.inner)?;
    Ok(PyTensor {
        inner: gated_deltanet_recurrence(
            &ctx, &q.inner, &k.inner, &v.inner, &a.inner, &b.inner, &a_log.inner, &dt_bias.inner, &mut state.inner,
        )
        .map_err(|e| c_err("gated_deltanet_recurrence", e))?,
    })
}

#[pyfunction]
pub(super) fn py_embedding_gather_f32(table: &PyTensor, ids: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&table.inner)?;
    Ok(PyTensor {
        inner: embedding_gather_f32(&ctx, &table.inner, &ids.inner)
            .map_err(|e| c_err("embedding_gather_f32", e))?,
    })
}

#[pyfunction(name = "gated_deltaproduct_recurrence")]
#[pyo3(signature = (q, k, v, a, b, a_log, dt_bias, state, allow_neg_eigval=true))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_gated_deltaproduct_recurrence(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    a: &PyTensor,
    b: &PyTensor,
    a_log: &PyTensor,
    dt_bias: &PyTensor,
    state: &mut PyTensor,
    allow_neg_eigval: bool,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let out = gated_deltaproduct_recurrence(
        &ctx,
        &q.inner,
        &k.inner,
        &v.inner,
        &a.inner,
        &b.inner,
        &a_log.inner,
        &dt_bias.inner,
        allow_neg_eigval,
        &mut state.inner,
    )
    .map_err(|e| hybrid_err("gated_deltaproduct_recurrence", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "adaln_rmsnorm")]
#[pyo3(signature = (x, weight, scale, shift, eps=1e-5))]
pub(super) fn py_adaln_rmsnorm(
    x: &PyTensor,
    weight: &PyTensor,
    scale: &PyTensor,
    shift: &PyTensor,
    eps: f32,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = adaln_rmsnorm(&ctx, &x.inner, &weight.inner, &scale.inner, &shift.inner, eps)
        .map_err(|e| hybrid_err("adaln_rmsnorm", e))?;
    Ok(PyTensor { inner: out })
}

#[pyfunction(name = "adaptive_delta_state_update")]
pub(super) fn py_adaptive_delta_state_update(
    state: &PyTensor,
    proposal: &PyTensor,
    gate_logits: &PyTensor,
    base_alpha_raw: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&state.inner)?;
    let out = adaptive_delta_state_update(
        &ctx,
        &state.inner,
        &proposal.inner,
        &gate_logits.inner,
        &base_alpha_raw.inner,
    )
    .map_err(|e| hybrid_err("adaptive_delta_state_update", e))?;
    Ok(PyTensor { inner: out })
}
