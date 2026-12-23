use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_compute::{
    BackendRegistry, BinaryBroadcastOp, FlashAttnBackendRegistry, Generator, GeneratorArg,
    SpikeResetMode, WindowKind, activation_bwd, adamw_step, avg_pool_keys_fwd, bias_bwd,
    binary_broadcast_bwd, concat_last_dim_2d_fwd, gated_residual_mix_fwd, gcn_aggregate,
    geglu_bwd, index_select_bwd, layernorm_bwd, lif_step_ex, lion_fused_step, log_softmax_bwd,
    logsumexp_dim_bwd, make_window, max_min_dim_bwd, mhc_branch_mix_fwd, multi_branch_init_fwd,
    multi_branch_reduce_fwd, pack_msa2_score_block_u32, pack_spikes_bitpacked1, prelu_bwd,
    rand_like, rand_rademacher_philox, randint_vec, randn_like, resolve_dispatch_mode,
    resolve_domain_route, rmsnorm_bwd, rope_bwd, row_sigmoid_scale_fwd,
    sample_lossless_residual_f64, scale_inplace_f32, sgd_fused_step, slice_dim_bwd, softmax_bwd,
    ssm_scan_bwd, sum_mean_dim_bwd, swiglu_bwd, unary_math_bwd, unbroadcast_grad,
    unpack_msa2_block_id, unpack_spikes_bitpacked1, unscale_and_check_finite, var_dim_bwd,
    where_select_bwd, zero_f32,
};
use synop_dtype::{PhiloxKey, PhiloxRng, RngDomain};

use crate::python::{PyTensor, cpu_ctx};

use super::{compute_err, parse_activation, parse_unary_op};

// ============================================================================
// Wave 7 Batch 7B: Granular Fwd/MultiBranch/MSA2/SNN/RNG/Utility/Bwd/Optim Ops
// ============================================================================

#[pyfunction(name = "avg_pool_keys_fwd")]
pub(super) fn py_avg_pool_keys_fwd(keys: &PyTensor, win: usize) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&keys.inner)?;
    Ok(PyTensor { inner: avg_pool_keys_fwd(&ctx, &keys.inner, win).map_err(compute_err)? })
}

#[pyfunction(name = "concat_last_dim_2d_fwd")]
pub(super) fn py_concat_last_dim_2d_fwd(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&a.inner)?;
    Ok(PyTensor { inner: concat_last_dim_2d_fwd(&ctx, &a.inner, &b.inner).map_err(compute_err)? })
}

#[pyfunction(name = "row_sigmoid_scale_fwd")]
pub(super) fn py_row_sigmoid_scale_fwd(x: &PyTensor, g_logits: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor { inner: row_sigmoid_scale_fwd(&ctx, &x.inner, &g_logits.inner).map_err(compute_err)? })
}

#[pyfunction(name = "multi_branch_init_fwd")]
pub(super) fn py_multi_branch_init_fwd(x_2d: &PyTensor, n_branches: usize) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x_2d.inner)?;
    Ok(PyTensor { inner: multi_branch_init_fwd(&ctx, &x_2d.inner, n_branches).map_err(compute_err)? })
}

#[pyfunction(name = "multi_branch_reduce_fwd")]
pub(super) fn py_multi_branch_reduce_fwd(streams: &PyTensor, weights: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&streams.inner)?;
    Ok(PyTensor { inner: multi_branch_reduce_fwd(&ctx, &streams.inner, &weights.inner).map_err(compute_err)? })
}

#[pyfunction(name = "gated_residual_mix_fwd")]
pub(super) fn py_gated_residual_mix_fwd(
    streams: &PyTensor,
    sublayer_2d: &PyTensor,
    gate_logits: &PyTensor,
    base_h: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&streams.inner)?;
    Ok(PyTensor {
        inner: gated_residual_mix_fwd(&ctx, &streams.inner, &sublayer_2d.inner, &gate_logits.inner, &base_h.inner)
            .map_err(compute_err)?,
    })
}

#[pyfunction(name = "mhc_branch_mix_fwd")]
pub(super) fn py_mhc_branch_mix_fwd(
    streams: &PyTensor,
    sub_out: &PyTensor,
    h_mat: &PyTensor,
    beta_post: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&streams.inner)?;
    Ok(PyTensor {
        inner: mhc_branch_mix_fwd(&ctx, &streams.inner, &sub_out.inner, &h_mat.inner, &beta_post.inner)
            .map_err(compute_err)?,
    })
}

#[pyfunction(name = "pack_spikes_bitpacked1")]
pub(super) fn py_pack_spikes_bitpacked1(spikes: Vec<f32>, rows: usize, cols: usize) -> PyResult<Vec<u64>> {
    pack_spikes_bitpacked1(&spikes, rows, cols).map_err(compute_err)
}

#[pyfunction(name = "unpack_spikes_bitpacked1")]
pub(super) fn py_unpack_spikes_bitpacked1(packed: Vec<u64>, rows: usize, cols: usize) -> PyResult<Vec<f32>> {
    unpack_spikes_bitpacked1(&packed, rows, cols).map_err(compute_err)
}

#[pyfunction(name = "lif_step_ex")]
#[pyo3(signature = (x, v_prev, beta_per_neuron, threshold_per_neuron, reset_mode="subtract"))]
pub(super) fn py_lif_step_ex(
    x: &PyTensor,
    v_prev: &PyTensor,
    beta_per_neuron: Vec<f32>,
    threshold_per_neuron: Vec<f32>,
    reset_mode: &str,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    let rm = match reset_mode.to_ascii_lowercase().as_str() {
        "subtract" | "soft" | "subtract_soft" => SpikeResetMode::SubtractSoft,
        "zero" | "hard" | "zero_hard" => SpikeResetMode::ZeroHard,
        other => return Err(PyValueError::new_err(format!("unknown SpikeResetMode '{other}'"))),
    };
    let (s, vn, vu) = lif_step_ex(&ctx, &x.inner, &v_prev.inner, &beta_per_neuron, &threshold_per_neuron, rm)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: s }, PyTensor { inner: vn }, PyTensor { inner: vu }))
}

#[pyfunction(name = "gcn_aggregate")]
pub(super) fn py_gcn_aggregate(
    x: &PyTensor,
    edge_src: &PyTensor,
    edge_dst: &PyTensor,
    edge_weight: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: gcn_aggregate(&ctx, &x.inner, &edge_src.inner, &edge_dst.inner, &edge_weight.inner)
            .map_err(compute_err)?,
    })
}

#[pyfunction(name = "pack_msa2_score_block_u32")]
pub(super) fn py_pack_msa2_score_block_u32(score: f32, block_id: u16) -> u32 {
    pack_msa2_score_block_u32(score, block_id)
}

#[pyfunction(name = "unpack_msa2_block_id")]
pub(super) fn py_unpack_msa2_block_id(packed: u32) -> u16 {
    unpack_msa2_block_id(packed)
}

#[pyfunction(name = "make_window")]
pub(super) fn py_make_window(kind: &str, win_length: usize) -> PyResult<Vec<f64>> {
    let wk = match kind.to_ascii_lowercase().as_str() {
        "hann" => WindowKind::Hann,
        "hamming" => WindowKind::Hamming,
        "blackman" => WindowKind::Blackman,
        "rectangular" | "rect" => WindowKind::Rectangular,
        other => return Err(PyValueError::new_err(format!("unknown WindowKind '{other}'"))),
    };
    Ok(make_window(wk, win_length))
}

#[pyfunction(name = "zero_f32")]
pub(super) fn py_zero_f32(dst: &mut PyTensor) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&dst.inner)?;
    zero_f32(&ctx, &mut dst.inner).map_err(compute_err)
}

#[pyfunction(name = "scale_inplace_f32")]
pub(super) fn py_scale_inplace_f32(dst: &mut PyTensor, scale: f32) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&dst.inner)?;
    scale_inplace_f32(&ctx, &mut dst.inner, scale).map_err(compute_err)
}

#[pyfunction(name = "unscale_and_check_finite")]
pub(super) fn py_unscale_and_check_finite(grad: &mut PyTensor, inv_scale: f32) -> PyResult<bool> {
    let ctx = cpu_ctx()?;
    unscale_and_check_finite(&ctx, &mut grad.inner, inv_scale).map_err(compute_err)
}

#[pyfunction(name = "unbroadcast_grad")]
pub(super) fn py_unbroadcast_grad(grad: &PyTensor, target_dims: Vec<i64>) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&grad.inner)?;
    Ok(PyTensor { inner: unbroadcast_grad(&ctx, &grad.inner, &target_dims).map_err(compute_err)? })
}

#[pyfunction(name = "rand_like")]
#[pyo3(signature = (template, seed=42))]
pub(super) fn py_rand_like(template: &PyTensor, seed: u64) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&template.inner)?;
    let mut g = Generator::manual_seed(seed);
    Ok(PyTensor { inner: rand_like(&ctx, &template.inner, GeneratorArg::Single(&mut g)).map_err(compute_err)? })
}

#[pyfunction(name = "randn_like")]
#[pyo3(signature = (template, seed=42))]
pub(super) fn py_randn_like(template: &PyTensor, seed: u64) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&template.inner)?;
    let mut g = Generator::manual_seed(seed);
    Ok(PyTensor { inner: randn_like(&ctx, &template.inner, GeneratorArg::Single(&mut g)).map_err(compute_err)? })
}

#[pyfunction(name = "rand_rademacher_philox")]
#[pyo3(signature = (shape, seed=42, device=None))]
pub(super) fn py_rand_rademacher_philox(
    shape: Vec<i64>,
    seed: u64,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_py_device(device)?;
    let key = PhiloxKey::from_seed_domain(seed, RngDomain::SKETCH_LINALG);
    Ok(PyTensor { inner: rand_rademacher_philox(&ctx, &shape, key).map_err(compute_err)? })
}

#[pyfunction(name = "randint_vec")]
#[pyo3(signature = (low, high, count, seed=42))]
pub(super) fn py_randint_vec(low: i64, high: i64, count: usize, seed: u64) -> PyResult<Vec<i64>> {
    let mut g = Generator::manual_seed(seed);
    randint_vec(low, high, count, &mut g).map_err(compute_err)
}

#[pyfunction(name = "sample_lossless_residual_f64")]
#[pyo3(signature = (target_probs, rejected_tok, rejected_q, draft_dist=None, seed=42))]
pub(super) fn py_sample_lossless_residual_f64(
    target_probs: Vec<f32>,
    rejected_tok: usize,
    rejected_q: f32,
    draft_dist: Option<Vec<f32>>,
    seed: u64,
) -> u32 {
    let mut rng = PhiloxRng::from_seed(seed, RngDomain::SPEC_VERIFY);
    sample_lossless_residual_f64(
        &target_probs,
        draft_dist.as_deref(),
        rejected_tok,
        rejected_q,
        &mut rng,
    )
}

#[pyfunction(name = "resolve_compute_dispatch")]
pub(super) fn py_resolve_compute_dispatch() -> PyResult<(String, String)> {
    let ctx = cpu_ctx()?;
    let dm = resolve_dispatch_mode(&ctx).map_err(compute_err)?;
    let dr = resolve_domain_route(
        &ctx,
        synop_opschema::OpDomainTag::LINALG,
        synop_dtype::StorageFormat::Dense(synop_dtype::ScalarDType::F32),
    )
    .map_err(compute_err)?;
    let _ = (BackendRegistry::global(), FlashAttnBackendRegistry::global());
    Ok((format!("{dm:?}"), format!("{dr:?}")))
}

// Standalone backward kernels
#[pyfunction(name = "activation_bwd")]
#[pyo3(signature = (dy, x, kind, alpha=0.01))]
pub(super) fn py_activation_bwd(dy: &PyTensor, x: &PyTensor, kind: &str, alpha: f32) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let op = parse_activation(kind, alpha)?;
    Ok(PyTensor { inner: activation_bwd(&ctx, &dy.inner, &x.inner, op).map_err(compute_err)? })
}

#[pyfunction(name = "unary_math_bwd")]
#[pyo3(signature = (dy, x, op, p1=0.0, p2=1.0))]
pub(super) fn py_unary_math_bwd(dy: &PyTensor, x: &PyTensor, op: &str, p1: f32, p2: f32) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let uo = parse_unary_op(op, p1, p2)?;
    Ok(PyTensor { inner: unary_math_bwd(&ctx, &dy.inner, &x.inner, uo).map_err(compute_err)? })
}

#[pyfunction(name = "binary_broadcast_bwd")]
pub(super) fn py_binary_broadcast_bwd(dy: &PyTensor, a: &PyTensor, b: &PyTensor, op: &str) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let bo = match op.to_ascii_lowercase().as_str() {
        "add" => BinaryBroadcastOp::Add,
        "sub" => BinaryBroadcastOp::Sub,
        "mul" => BinaryBroadcastOp::Mul,
        "div" => BinaryBroadcastOp::Div,
        other => return Err(PyValueError::new_err(format!("unknown binary op '{other}'"))),
    };
    let (da, db) = binary_broadcast_bwd(&ctx, &dy.inner, &a.inner, &b.inner, bo).map_err(compute_err)?;
    Ok((PyTensor { inner: da }, PyTensor { inner: db }))
}

#[pyfunction(name = "softmax_bwd")]
pub(super) fn py_softmax_bwd(dy: &PyTensor, y: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor { inner: softmax_bwd(&ctx, &dy.inner, &y.inner).map_err(compute_err)? })
}

#[pyfunction(name = "log_softmax_bwd")]
pub(super) fn py_log_softmax_bwd(dy: &PyTensor, y: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor { inner: log_softmax_bwd(&ctx, &dy.inner, &y.inner).map_err(compute_err)? })
}

#[pyfunction(name = "logsumexp_dim_bwd")]
pub(super) fn py_logsumexp_dim_bwd(dy: &PyTensor, x: &PyTensor, lse: &PyTensor, dim: usize) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor { inner: logsumexp_dim_bwd(&ctx, &dy.inner, &x.inner, &lse.inner, dim).map_err(compute_err)? })
}

#[pyfunction(name = "rmsnorm_bwd")]
pub(super) fn py_rmsnorm_bwd(dy: &PyTensor, x: &PyTensor, weight: &PyTensor, rstd: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dw) = rmsnorm_bwd(&ctx, &dy.inner, &x.inner, &weight.inner, &rstd.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dw }))
}

#[pyfunction(name = "layernorm_bwd")]
pub(super) fn py_layernorm_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    gamma: &PyTensor,
    mean: &PyTensor,
    rstd: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dg, db) = layernorm_bwd(&ctx, &dy.inner, &x.inner, &gamma.inner, &mean.inner, &rstd.inner)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dg }, PyTensor { inner: db }))
}

#[pyfunction(name = "swiglu_bwd")]
pub(super) fn py_swiglu_bwd(dy: &PyTensor, gate: &PyTensor, up: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dg, du) = swiglu_bwd(&ctx, &dy.inner, &gate.inner, &up.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: dg }, PyTensor { inner: du }))
}

#[pyfunction(name = "geglu_bwd")]
pub(super) fn py_geglu_bwd(dy: &PyTensor, gate: &PyTensor, up: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dg, du) = geglu_bwd(&ctx, &dy.inner, &gate.inner, &up.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: dg }, PyTensor { inner: du }))
}

#[pyfunction(name = "prelu_bwd")]
pub(super) fn py_prelu_bwd(dy: &PyTensor, x: &PyTensor, weight: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dw) = prelu_bwd(&ctx, &dy.inner, &x.inner, &weight.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dw }))
}

#[pyfunction(name = "bias_bwd")]
pub(super) fn py_bias_bwd(dy: &PyTensor, axis: usize) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor { inner: bias_bwd(&ctx, &dy.inner, axis).map_err(compute_err)? })
}

#[pyfunction(name = "rope_bwd")]
#[pyo3(signature = (dy, theta=10000.0, pos_offset=0))]
pub(super) fn py_rope_bwd(dy: &PyTensor, theta: f32, pos_offset: usize) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor { inner: rope_bwd(&ctx, &dy.inner, theta, pos_offset).map_err(compute_err)? })
}

#[pyfunction(name = "sum_mean_dim_bwd")]
#[pyo3(signature = (dy, in_dims, dim, is_mean=false))]
pub(super) fn py_sum_mean_dim_bwd(dy: &PyTensor, in_dims: Vec<i64>, dim: usize, is_mean: bool) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor { inner: sum_mean_dim_bwd(&ctx, &dy.inner, &in_dims, dim, is_mean).map_err(compute_err)? })
}

#[pyfunction(name = "var_dim_bwd")]
#[pyo3(signature = (dy, x, dim, unbiased=true))]
pub(super) fn py_var_dim_bwd(dy: &PyTensor, x: &PyTensor, dim: usize, unbiased: bool) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor { inner: var_dim_bwd(&ctx, &dy.inner, &x.inner, dim, unbiased).map_err(compute_err)? })
}

#[pyfunction(name = "max_min_dim_bwd")]
pub(super) fn py_max_min_dim_bwd(dy: &PyTensor, indices: &PyTensor, in_dims: Vec<i64>, dim: usize) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor { inner: max_min_dim_bwd(&ctx, &dy.inner, &indices.inner, &in_dims, dim).map_err(compute_err)? })
}

#[pyfunction(name = "slice_dim_bwd")]
pub(super) fn py_slice_dim_bwd(dy: &PyTensor, in_dims: Vec<i64>, dim: usize, start: usize, end: usize) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor { inner: slice_dim_bwd(&ctx, &dy.inner, &in_dims, dim, start, end).map_err(compute_err)? })
}

#[pyfunction(name = "index_select_bwd")]
pub(super) fn py_index_select_bwd(dy: &PyTensor, indices: &PyTensor, in_dims: Vec<i64>, dim: usize) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor { inner: index_select_bwd(&ctx, &dy.inner, &indices.inner, &in_dims, dim).map_err(compute_err)? })
}

#[pyfunction(name = "where_select_bwd")]
pub(super) fn py_where_select_bwd(dy: &PyTensor, mask: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dy_in) = where_select_bwd(&ctx, &dy.inner, &mask.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dy_in }))
}

#[pyfunction(name = "ssm_scan_bwd")]
pub(super) fn py_ssm_scan_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    a: &PyTensor,
    b_in: &PyTensor,
    c_out: &PyTensor,
    h_states: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, da, db, dc) = ssm_scan_bwd(&ctx, &dy.inner, &x.inner, &a.inner, &b_in.inner, &c_out.inner, &h_states.inner)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: da }, PyTensor { inner: db }, PyTensor { inner: dc }))
}

// Stateless fused optimizer step kernels
#[pyfunction(name = "sgd_fused_step")]
#[pyo3(signature = (param, grad, vel, lr, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=false, step=1))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_sgd_fused_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    vel: &mut PyTensor,
    lr: f32,
    momentum: f32,
    dampening: f32,
    weight_decay: f32,
    nesterov: bool,
    step: u32,
) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&grad.inner)?;
    sgd_fused_step(&ctx, &mut param.inner, &grad.inner, &mut vel.inner, lr, momentum, dampening, weight_decay, nesterov, step)
        .map_err(compute_err)
}

#[pyfunction(name = "adamw_step")]
#[pyo3(signature = (param, grad, m, v, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, step=1))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_adamw_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    m: &mut PyTensor,
    v: &mut PyTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&grad.inner)?;
    adamw_step(&ctx, &mut param.inner, &grad.inner, &mut m.inner, &mut v.inner, lr, beta1, beta2, eps, weight_decay, step)
        .map_err(compute_err)
}

#[pyfunction(name = "lion_fused_step")]
#[pyo3(signature = (param, grad, m, lr, beta1=0.9, beta2=0.99, weight_decay=0.0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_lion_fused_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    m: &mut PyTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&grad.inner)?;
    lion_fused_step(&ctx, &mut param.inner, &grad.inner, &mut m.inner, lr, beta1, beta2, weight_decay)
        .map_err(compute_err)
}

#[pyfunction(name = "matmul_typed")]
#[pyo3(signature = (a, b, trans_b=false))]
pub(super) fn py_matmul_typed(a: &PyTensor, b: &PyTensor, trans_b: bool) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&a.inner)?;
    Ok(PyTensor {
        inner: synop_compute::matmul_typed(&ctx, &a.inner, &b.inner, trans_b).map_err(compute_err)?,
    })
}

#[pyfunction(name = "copy_back_inplace")]
pub(super) fn py_copy_back_inplace(src: &PyTensor, dst: &mut PyTensor) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&src.inner)?;
    synop_compute::copy_back_inplace(&ctx, &src.inner, &ctx, &mut dst.inner).map_err(compute_err)
}

#[pyfunction(name = "i32_tensor_from_slice")]
#[pyo3(signature = (shape, data, device=None))]
pub(super) fn py_i32_tensor_from_slice(
    shape: Vec<i64>,
    data: Vec<i32>,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_py_device(device)?;
    Ok(PyTensor {
        inner: synop_compute::i32_tensor_from_slice(&ctx, &shape, &data).map_err(compute_err)?,
    })
}

#[pyfunction(name = "msa2_exp_free_block_score_topk")]
pub(super) fn py_msa2_exp_free_block_score_topk(
    q_idx: &PyTensor,
    k_comp: &PyTensor,
    block_tokens: usize,
    compress_ratio: usize,
    top_k: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&q_idx.inner)?;
    let (scores, ids) = synop_compute::msa2_exp_free_block_score_topk(
        &ctx,
        &q_idx.inner,
        &k_comp.inner,
        block_tokens,
        compress_ratio,
        top_k,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: scores }, PyTensor { inner: ids }))
}

#[pyfunction(name = "msa2_shared_lse_window_kl_loss")]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_msa2_shared_lse_window_kl_loss(
    q_main: &PyTensor,
    kv_shared: &PyTensor,
    q_idx: &PyTensor,
    k_comp: &PyTensor,
    topk_blocks: &PyTensor,
    block_tokens: usize,
    compress_ratio: usize,
) -> PyResult<(f32, f32)> {
    let ctx = crate::python::ctx_for_tensor(&q_main.inner)?;
    synop_compute::msa2_shared_lse_window_kl_loss(
        &ctx,
        &q_main.inner,
        &kv_shared.inner,
        &q_idx.inner,
        &k_comp.inner,
        &topk_blocks.inner,
        block_tokens,
        compress_ratio,
    )
    .map_err(compute_err)
}
