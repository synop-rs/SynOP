use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_compute::{
    BinaryBroadcastOp, BlockDiffMaskTag, CmpOp, Generator, InterpolateMode, LogSemiringMode,
    PadMode, add_gumbel_noise_f64, attn_res_depth_mix_fwd, bce_with_logits_fwd_bwd,
    binary_broadcast, block_diffusion_attn_fwd, cascade_merge_lse, cast_bf16_to_f32,
    cast_f32_to_bf16, cmp_broadcast, cosine_embedding_loss_fwd_bwd, cross_entropy_ex_fwd_bwd,
    deform_conv2d, dlm_token_confidence_fwd, engram_context_gate_fwd,
    engram_multihead_lookup_fwd, gather_dim, grouped_dropout, index_select, interpolate_2d,
    kv_cache_slice, kv_cache_update, l1_loss_fwd_bwd, l2_norm_sq_f32, log_semiring_dp_scan,
    logsumexp_dim, margin_ranking_loss_fwd_bwd, masked_fill, matmul_ex, max_min_dim,
    msa2_softmax_pool_keys_fwd, multinomial_rows, nll_loss_fwd_bwd, pad_2d, partial_rope_fwd,
    rand_uniform_philox, randn_philox, sample_categorical_probs_f64, sample_gumbel_max_logits,
    scatter_add_dim, smooth_l1_loss_fwd_bwd, transpose_12,
};
use synop_dtype::{PhiloxKey, PhiloxRng, RngDomain};

use crate::python::PyTensor;

use super::{compute_err, parse_loss_red};
use super::core_ops::PyGenerator;

#[pyfunction]
#[pyo3(signature = (probs_2d, rows, cols, num_samples, replacement=true, gen=None, seed=42))]
pub(super) fn py_multinomial_rows(
    probs_2d: Vec<f32>,
    rows: usize,
    cols: usize,
    num_samples: usize,
    replacement: bool,
    gen: Option<&mut PyGenerator>,
    seed: u64,
) -> PyResult<Vec<Vec<u32>>> {
    if let Some(g) = gen {
        multinomial_rows(&probs_2d, rows, cols, num_samples, replacement, &mut g.inner)
            .map_err(compute_err)
    } else {
        let mut local = Generator::manual_seed(seed);
        multinomial_rows(&probs_2d, rows, cols, num_samples, replacement, &mut local)
            .map_err(compute_err)
    }
}

#[pyfunction]
#[pyo3(signature = (logits, temperature=1.0, seed=42, nonce=0))]
pub(super) fn py_add_gumbel_noise(logits: Vec<f32>, temperature: f32, seed: u64, nonce: u64) -> Vec<f64> {
    add_gumbel_noise_f64(&logits, temperature, PhiloxKey::from_u64(seed, nonce))
}

#[pyfunction]
pub(super) fn py_binary_broadcast(a: &PyTensor, b: &PyTensor, op: &str) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&a.inner)?;
    let bop = match op.to_ascii_lowercase().as_str() {
        "add" => BinaryBroadcastOp::Add,
        "sub" => BinaryBroadcastOp::Sub,
        "mul" => BinaryBroadcastOp::Mul,
        "div" => BinaryBroadcastOp::Div,
        "max" => BinaryBroadcastOp::Max,
        "min" => BinaryBroadcastOp::Min,
        other => return Err(PyValueError::new_err(format!("unknown binary op '{other}'"))),
    };
    Ok(PyTensor { inner: binary_broadcast(&ctx, &a.inner, &b.inner, bop).map_err(compute_err)? })
}

#[pyfunction]
pub(super) fn py_cmp_broadcast(a: &PyTensor, b: &PyTensor, op: &str) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&a.inner)?;
    let cop = match op.to_ascii_lowercase().as_str() {
        "eq" => CmpOp::Eq,
        "ne" => CmpOp::Ne,
        "lt" => CmpOp::Lt,
        "le" => CmpOp::Le,
        "gt" => CmpOp::Gt,
        "ge" => CmpOp::Ge,
        other => return Err(PyValueError::new_err(format!("unknown cmp op '{other}'"))),
    };
    Ok(PyTensor { inner: cmp_broadcast(&ctx, &a.inner, &b.inner, cop).map_err(compute_err)? })
}

#[pyfunction]
pub(super) fn py_masked_fill(x: &PyTensor, mask: &PyTensor, value: f32) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor { inner: masked_fill(&ctx, &x.inner, &mask.inner, value).map_err(compute_err)? })
}

#[pyfunction]
#[pyo3(signature = (x, dim, keepdim=false))]
pub(super) fn py_logsumexp_dim(x: &PyTensor, dim: usize, keepdim: bool) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor { inner: logsumexp_dim(&ctx, &x.inner, dim, keepdim).map_err(compute_err)? })
}

#[pyfunction]
pub(super) fn py_index_select(x: &PyTensor, dim: usize, indices: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor { inner: index_select(&ctx, &x.inner, dim, &indices.inner).map_err(compute_err)? })
}

#[pyfunction]
#[pyo3(signature = (x, out_hw, mode="bilinear", align_corners=false))]
pub(super) fn py_interpolate_2d(
    x: &PyTensor,
    out_hw: [usize; 2],
    mode: &str,
    align_corners: bool,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    let m = match mode.to_ascii_lowercase().as_str() {
        "nearest" => InterpolateMode::Nearest,
        "bilinear" => InterpolateMode::Bilinear,
        other => return Err(PyValueError::new_err(format!("unknown interpolate mode '{other}'"))),
    };
    Ok(PyTensor { inner: interpolate_2d(&ctx, &x.inner, out_hw, m, align_corners).map_err(compute_err)? })
}

#[pyfunction]
#[pyo3(signature = (x, pad, mode="zero"))]
pub(super) fn py_pad_2d(x: &PyTensor, pad: [usize; 4], mode: &str) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    let pm = match mode.to_ascii_lowercase().as_str() {
        "zero" | "constant" => PadMode::Zero,
        "reflect" | "reflection" => PadMode::Reflection,
        "replicate" | "replication" => PadMode::Replication,
        other => return Err(PyValueError::new_err(format!("unknown pad mode '{other}'"))),
    };
    Ok(PyTensor { inner: pad_2d(&ctx, &x.inner, pad, pm).map_err(compute_err)? })
}

#[pyfunction]
#[pyo3(signature = (x, w, offset, mask, stride=[1, 1], padding=[0, 0]))]
pub(super) fn py_deform_conv2d(
    x: &PyTensor,
    w: &PyTensor,
    offset: &PyTensor,
    mask: &PyTensor,
    stride: [usize; 2],
    padding: [usize; 2],
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: deform_conv2d(&ctx, &x.inner, &w.inner, &offset.inner, &mask.inner, stride, padding)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, mask="causal", param0=0, param1=0, softcap=0.0))]
pub(super) fn py_block_diffusion_attn_fwd(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    mask: &str,
    param0: usize,
    param1: usize,
    softcap: f32,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&q.inner)?;
    let mtag = match mask.to_ascii_lowercase().as_str() {
        "causal" => BlockDiffMaskTag::Causal,
        "bidirectional" => BlockDiffMaskTag::Bidirectional,
        "sliding_window" | "swa" => BlockDiffMaskTag::SlidingWindow,
        "block_diffusion" => BlockDiffMaskTag::BlockDiffusion,
        "hybrid_prefix_bidirectional" | "tidar" => BlockDiffMaskTag::HybridPrefixBidirectional,
        other => return Err(PyValueError::new_err(format!("unknown mask tag '{other}'"))),
    };
    let (o, lse) = block_diffusion_attn_fwd(&ctx, &q.inner, &k.inner, &v.inner, mtag, param0, param1, softcap)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction]
#[pyo3(signature = (logits, temperature=1.0))]
pub(super) fn py_dlm_token_confidence_fwd(
    logits: &PyTensor,
    temperature: f32,
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&logits.inner)?;
    let (pred, top1, margin, ent) =
        dlm_token_confidence_fwd(&ctx, &logits.inner, temperature).map_err(compute_err)?;
    Ok((
        PyTensor { inner: pred },
        PyTensor { inner: top1 },
        PyTensor { inner: margin },
        PyTensor { inner: ent },
    ))
}

#[pyfunction]
pub(super) fn py_engram_multihead_lookup_fwd(table: &PyTensor, indices: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&table.inner)?;
    Ok(PyTensor {
        inner: engram_multihead_lookup_fwd(&ctx, &table.inner, &indices.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_engram_context_gate_fwd(
    hidden_2d: &PyTensor,
    h_norm: &PyTensor,
    k_norm: &PyTensor,
    v_proj: &PyTensor,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&hidden_2d.inner)?;
    let (y, g) = engram_context_gate_fwd(&ctx, &hidden_2d.inner, &h_norm.inner, &k_norm.inner, &v_proj.inner)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: y }, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (cands, query_w, eps=1e-6))]
pub(super) fn py_attn_res_depth_mix_fwd(cands: &PyTensor, query_w: &PyTensor, eps: f32) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&cands.inner)?;
    Ok(PyTensor {
        inner: attn_res_depth_mix_fwd(&ctx, &cands.inner, &query_w.inner, eps).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_cascade_merge_lse(
    o1: &PyTensor,
    lse1: &PyTensor,
    o2: &PyTensor,
    lse2: &PyTensor,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&o1.inner)?;
    let (o, lse) = cascade_merge_lse(&ctx, &o1.inner, &lse1.inner, &o2.inner, &lse2.inner)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction]
pub(super) fn py_l1_loss_fwd_bwd(pred: &PyTensor, target: &PyTensor) -> PyResult<(f32, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&pred.inner)?;
    let (l, g) = l1_loss_fwd_bwd(&ctx, &pred.inner, &target.inner).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
pub(super) fn py_bce_with_logits_fwd_bwd(logits: &PyTensor, targets: &PyTensor) -> PyResult<(f32, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&logits.inner)?;
    let (l, g) = bce_with_logits_fwd_bwd(&ctx, &logits.inner, &targets.inner).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (log_probs, targets, ignore_index=None, reduction="mean"))]
pub(super) fn py_nll_loss_fwd_bwd(
    log_probs: &PyTensor,
    targets: &PyTensor,
    ignore_index: Option<u32>,
    reduction: &str,
) -> PyResult<(f32, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&log_probs.inner)?;
    let (l, g) = nll_loss_fwd_bwd(&ctx, &log_probs.inner, &targets.inner, ignore_index, parse_loss_red(reduction)?)
        .map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (logits, targets, ignore_index=None, label_smoothing=0.0, reduction="mean"))]
pub(super) fn py_cross_entropy_ex_fwd_bwd(
    logits: &PyTensor,
    targets: &PyTensor,
    ignore_index: Option<u32>,
    label_smoothing: f32,
    reduction: &str,
) -> PyResult<(f32, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&logits.inner)?;
    let (l, g) = cross_entropy_ex_fwd_bwd(
        &ctx,
        &logits.inner,
        &targets.inner,
        ignore_index,
        label_smoothing,
        parse_loss_red(reduction)?,
    )
    .map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (pred, target, beta=1.0, reduction="mean"))]
pub(super) fn py_smooth_l1_loss_fwd_bwd(
    pred: &PyTensor,
    target: &PyTensor,
    beta: f32,
    reduction: &str,
) -> PyResult<(f32, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&pred.inner)?;
    let (l, g) = smooth_l1_loss_fwd_bwd(&ctx, &pred.inner, &target.inner, beta, parse_loss_red(reduction)?)
        .map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (x1, x2, y_sign, margin=0.0, eps=1e-8))]
pub(super) fn py_cosine_embedding_loss_fwd_bwd(
    x1: &PyTensor,
    x2: &PyTensor,
    y_sign: &PyTensor,
    margin: f32,
    eps: f32,
) -> PyResult<(f32, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&x1.inner)?;
    let (l, g1, g2) =
        cosine_embedding_loss_fwd_bwd(&ctx, &x1.inner, &x2.inner, &y_sign.inner, margin, eps)
            .map_err(compute_err)?;
    Ok((l, PyTensor { inner: g1 }, PyTensor { inner: g2 }))
}

#[pyfunction]
#[pyo3(signature = (x1, x2, y_sign, margin=0.0))]
pub(super) fn py_margin_ranking_loss_fwd_bwd(
    x1: &PyTensor,
    x2: &PyTensor,
    y_sign: &PyTensor,
    margin: f32,
) -> PyResult<(f32, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&x1.inner)?;
    let (l, g1, g2) = margin_ranking_loss_fwd_bwd(&ctx, &x1.inner, &x2.inner, &y_sign.inner, margin)
        .map_err(compute_err)?;
    Ok((l, PyTensor { inner: g1 }, PyTensor { inner: g2 }))
}

#[pyfunction]
pub(super) fn py_gather_dim(x: &PyTensor, dim: usize, indices: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor { inner: gather_dim(&ctx, &x.inner, dim, &indices.inner).map_err(compute_err)? })
}

#[pyfunction]
pub(super) fn py_scatter_add_dim(
    out_dims: Vec<i64>,
    dim: usize,
    indices: &PyTensor,
    src: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&indices.inner)?;
    Ok(PyTensor {
        inner: scatter_add_dim(&ctx, &out_dims, dim, &indices.inner, &src.inner)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, dim, is_max=true, keepdim=false))]
pub(super) fn py_max_min_dim(
    x: &PyTensor,
    dim: usize,
    is_max: bool,
    keepdim: bool,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    let (v, idx) = max_min_dim(&ctx, &x.inner, dim, is_max, keepdim).map_err(compute_err)?;
    Ok((PyTensor { inner: v }, PyTensor { inner: idx }))
}

#[pyfunction]
pub(super) fn py_transpose_12(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor { inner: transpose_12(&ctx, &x.inner).map_err(compute_err)? })
}

#[pyfunction]
#[pyo3(signature = (x, d_r, theta=10000.0))]
pub(super) fn py_partial_rope_fwd(x: &PyTensor, d_r: usize, theta: f32) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor { inner: partial_rope_fwd(&ctx, &x.inner, d_r, theta).map_err(compute_err)? })
}

#[pyfunction]
pub(super) fn py_kv_cache_update(
    cache: &mut PyTensor,
    new_kv: &PyTensor,
    pos_offset: usize,
) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&new_kv.inner)?;
    kv_cache_update(&ctx, &mut cache.inner, &new_kv.inner, pos_offset).map_err(compute_err)
}

#[pyfunction]
pub(super) fn py_kv_cache_slice(cache: &PyTensor, valid_len: usize) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&cache.inner)?;
    Ok(PyTensor { inner: kv_cache_slice(&ctx, &cache.inner, valid_len).map_err(compute_err)? })
}

#[pyfunction]
pub(super) fn py_cast_f32_to_bf16(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor { inner: cast_f32_to_bf16(&ctx, &x.inner).map_err(compute_err)? })
}

#[pyfunction]
pub(super) fn py_cast_bf16_to_f32(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor { inner: cast_bf16_to_f32(&ctx, &x.inner).map_err(compute_err)? })
}

#[pyfunction]
#[pyo3(signature = (a, b, transpose_a=false, transpose_b=false))]
pub(super) fn py_matmul_ex(
    a: &PyTensor,
    b: &PyTensor,
    transpose_a: bool,
    transpose_b: bool,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&a.inner)?;
    Ok(PyTensor {
        inner: matmul_ex(&ctx, &a.inner, &b.inner, transpose_a, transpose_b)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_l2_norm_sq_f32(x: &PyTensor) -> PyResult<f64> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    l2_norm_sq_f32(&ctx, &x.inner).map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (x, group_size, p=0.1, seed=42))]
pub(super) fn py_grouped_dropout(x: &PyTensor, group_size: usize, p: f32, seed: u64) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: grouped_dropout(&ctx, &x.inner, group_size, p, seed).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (emissions, transitions, init_scores, t_len, num_states, mode="logsumexp"))]
pub(super) fn py_log_semiring_dp_scan(
    emissions: Vec<f32>,
    transitions: Vec<f32>,
    init_scores: Vec<f32>,
    t_len: usize,
    num_states: usize,
    mode: &str,
) -> PyResult<(Vec<f32>, Vec<usize>)> {
    let m = match mode.to_ascii_lowercase().as_str() {
        "logsumexp" | "forward" => LogSemiringMode::LogSumExp,
        "maxplus" | "viterbi" => LogSemiringMode::MaxPlus,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown LogSemiringMode '{other}' (expected logsumexp/maxplus)"
            )))
        }
    };
    log_semiring_dp_scan(&emissions, &transitions, &init_scores, t_len, num_states, m)
        .map_err(compute_err)
}

#[pyfunction]
pub(super) fn py_msa2_softmax_pool_keys_fwd(
    k_idx: &PyTensor,
    probe_q: &PyTensor,
    win_c: usize,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&k_idx.inner)?;
    Ok(PyTensor {
        inner: msa2_softmax_pool_keys_fwd(&ctx, &k_idx.inner, &probe_q.inner, win_c)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (shape, low=0.0, high=1.0, seed=42, device=None))]
pub(super) fn py_rand_uniform_philox(
    shape: Vec<i64>,
    low: f32,
    high: f32,
    seed: u64,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_py_device(device)?;
    let key = PhiloxKey::from_seed_domain(seed, RngDomain::WEIGHT_INIT);
    Ok(PyTensor {
        inner: rand_uniform_philox(&ctx, &shape, key, low, high).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (shape, mean=0.0, std=1.0, seed=42, device=None))]
pub(super) fn py_randn_philox(
    shape: Vec<i64>,
    mean: f32,
    std: f32,
    seed: u64,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_py_device(device)?;
    let key = PhiloxKey::from_seed_domain(seed, RngDomain::WEIGHT_INIT);
    Ok(PyTensor {
        inner: randn_philox(&ctx, &shape, key, mean, std).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (probs, seed=42))]
pub(super) fn py_sample_categorical_probs_f64(probs: Vec<f64>, seed: u64) -> Option<usize> {
    let mut rng = PhiloxRng::from_seed(seed, RngDomain::TOKEN_SAMPLE);
    sample_categorical_probs_f64(&probs, &mut rng)
}

#[pyfunction]
#[pyo3(signature = (logits, temperature=1.0, forbidden_token=None, seed=42))]
pub(super) fn py_sample_gumbel_max_logits(
    logits: Vec<f32>,
    temperature: f32,
    forbidden_token: Option<u32>,
    seed: u64,
) -> PyResult<(u32, f32)> {
    let key = PhiloxKey::from_seed_domain(seed, RngDomain::TOKEN_SAMPLE);
    sample_gumbel_max_logits(&logits, temperature, forbidden_token, key).map_err(compute_err)
}
