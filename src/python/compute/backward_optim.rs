use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_compute::{AelifParams, InterpolateMode, PadMode, SpikeResetMode};

use crate::python::PyTensor;

use super::compute_err;

#[pyfunction(name = "sdpa_bwd")]
#[pyo3(signature = (do_t, q, k, v, o, lse, is_causal=false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_sdpa_bwd(
    do_t: &PyTensor,
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    o: &PyTensor,
    lse: &PyTensor,
    is_causal: bool,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&do_t.inner)?;
    let (dq, dk, dv) =
        synop_compute::sdpa_bwd(&ctx, &do_t.inner, &q.inner, &k.inner, &v.inner, &o.inner, &lse.inner, is_causal)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: dq }, PyTensor { inner: dk }, PyTensor { inner: dv }))
}

#[pyfunction(name = "embedding_bwd")]
pub(super) fn py_embedding_bwd(dout: &PyTensor, ids: &PyTensor, vocab: usize) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dout.inner)?;
    Ok(PyTensor {
        inner: synop_compute::embedding_bwd(&ctx, &dout.inner, &ids.inner, vocab).map_err(compute_err)?,
    })
}

#[pyfunction(name = "groupnorm_bwd")]
pub(super) fn py_groupnorm_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    gamma: &PyTensor,
    mean: &PyTensor,
    rstd: &PyTensor,
    num_groups: usize,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dg, db) = synop_compute::groupnorm_bwd(
        &ctx,
        &dy.inner,
        &x.inner,
        &gamma.inner,
        &mean.inner,
        &rstd.inner,
        num_groups,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dg }, PyTensor { inner: db }))
}

#[pyfunction(name = "conv1d_bwd")]
#[pyo3(signature = (dy, x, w, has_bias=false, stride=1, padding=0, dilation=1, groups=1))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_conv1d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w: &PyTensor,
    has_bias: bool,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dw, db) = synop_compute::conv1d_bwd(
        &ctx, &dy.inner, &x.inner, &w.inner, has_bias, stride, padding, dilation, groups,
    )
    .map_err(compute_err)?;
    Ok((
        PyTensor { inner: dx },
        PyTensor { inner: dw },
        db.map(|inner| PyTensor { inner }),
    ))
}

#[pyfunction(name = "conv2d_bwd")]
#[pyo3(signature = (dy, x, w, has_bias=false, stride=[1, 1], padding=[0, 0], dilation=[1, 1], groups=1))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_conv2d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w: &PyTensor,
    has_bias: bool,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dw, db) = synop_compute::conv2d_bwd(
        &ctx, &dy.inner, &x.inner, &w.inner, has_bias, stride, padding, dilation, groups,
    )
    .map_err(compute_err)?;
    Ok((
        PyTensor { inner: dx },
        PyTensor { inner: dw },
        db.map(|inner| PyTensor { inner }),
    ))
}

#[pyfunction(name = "lif_step_bwd")]
#[pyo3(signature = (dspikes, dv_next, v_pre, beta=0.9, threshold=1.0, surrogate_alpha=4.0))]
pub(super) fn py_lif_step_bwd(
    dspikes: &PyTensor,
    dv_next: &PyTensor,
    v_pre: &PyTensor,
    beta: f32,
    threshold: f32,
    surrogate_alpha: f32,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dspikes.inner)?;
    let (dx, dvp) = synop_compute::lif_step_bwd(
        &ctx, &dspikes.inner, &dv_next.inner, &v_pre.inner, beta, threshold, surrogate_alpha,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dvp }))
}

#[pyfunction(name = "eligibility_trace_update")]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_eligibility_trace_update(
    mut e_pre: Vec<f32>,
    mut elig: Vec<f32>,
    mut dw_accum: Vec<f32>,
    x_pre: Vec<f32>,
    pseudo_deriv_post: Vec<f32>,
    learning_signal_post: Vec<f32>,
    decay_pre: f32,
    decay_elig: f32,
) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    synop_compute::eligibility_trace_update(
        &mut e_pre,
        &mut elig,
        &mut dw_accum,
        &x_pre,
        &pseudo_deriv_post,
        &learning_signal_post,
        decay_pre,
        decay_elig,
    )
    .map_err(compute_err)?;
    Ok((e_pre, elig, dw_accum))
}

#[pyfunction(name = "adam_fused_step")]
#[pyo3(signature = (param, grad, m, v, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, decoupled_wd=false, step=1))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_adam_fused_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    m: &mut PyTensor,
    v: &mut PyTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    decoupled_wd: bool,
    step: u32,
) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&grad.inner)?;
    synop_compute::adam_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut m.inner, &mut v.inner, None,
        lr, beta1, beta2, eps, weight_decay, decoupled_wd, step,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "rmsprop_fused_step")]
#[pyo3(signature = (param, grad, v, buf, g_avg, lr, alpha=0.99, eps=1e-8, weight_decay=0.0, momentum=0.0, centered=false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_rmsprop_fused_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    v: &mut PyTensor,
    buf: &mut PyTensor,
    g_avg: &mut PyTensor,
    lr: f32,
    alpha: f32,
    eps: f32,
    weight_decay: f32,
    momentum: f32,
    centered: bool,
) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&grad.inner)?;
    synop_compute::rmsprop_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut v.inner, &mut buf.inner, &mut g_avg.inner,
        lr, alpha, eps, weight_decay, momentum, centered,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "adagrad_fused_step")]
#[pyo3(signature = (param, grad, sum_sq, lr, lr_decay=0.0, weight_decay=0.0, eps=1e-10, step=1))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_adagrad_fused_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    sum_sq: &mut PyTensor,
    lr: f32,
    lr_decay: f32,
    weight_decay: f32,
    eps: f32,
    step: u32,
) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&grad.inner)?;
    synop_compute::adagrad_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut sum_sq.inner, lr, lr_decay, weight_decay, eps, step,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "adadelta_fused_step")]
#[pyo3(signature = (param, grad, sq_avg, acc_delta, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0.0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_adadelta_fused_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    sq_avg: &mut PyTensor,
    acc_delta: &mut PyTensor,
    lr: f32,
    rho: f32,
    eps: f32,
    weight_decay: f32,
) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&grad.inner)?;
    synop_compute::adadelta_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut sq_avg.inner, &mut acc_delta.inner, lr, rho, eps, weight_decay,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "nadam_fused_step")]
#[pyo3(signature = (param, grad, m, v, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, mu_t=0.9, mu_next=0.9, prod_mu_t=0.9, prod_mu_next=0.81, step=1))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_nadam_fused_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    m: &mut PyTensor,
    v: &mut PyTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    mu_t: f32,
    mu_next: f32,
    prod_mu_t: f32,
    prod_mu_next: f32,
    step: u32,
) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&grad.inner)?;
    synop_compute::nadam_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut m.inner, &mut v.inner,
        lr, beta1, beta2, eps, weight_decay, mu_t, mu_next, prod_mu_t, prod_mu_next, step,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "radam_fused_step")]
#[pyo3(signature = (param, grad, m, v, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, step=1))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_radam_fused_step(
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
    synop_compute::radam_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut m.inner, &mut v.inner,
        lr, beta1, beta2, eps, weight_decay, step,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "adafactor_step")]
#[pyo3(signature = (param, grad, v_row, lr, beta2_t=0.8, eps1=1e-30, clip_threshold=1.0, weight_decay=0.0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_adafactor_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    v_row: &mut PyTensor,
    lr: f32,
    beta2_t: f32,
    eps1: f32,
    clip_threshold: f32,
    weight_decay: f32,
) -> PyResult<()> {
    let ctx = crate::python::ctx_for_tensor(&grad.inner)?;
    synop_compute::adafactor_step(
        &ctx, &mut param.inner, &grad.inner, &mut v_row.inner, None,
        lr, beta2_t, eps1, clip_threshold, weight_decay,
    )
    .map_err(compute_err)
}

// ============================================================================
// Wave 8 Batch 8B: Remaining 67 synop-compute ops, paged/varlen/MSA2/CUDA/catalog (100% coverage)
// ============================================================================

#[pyfunction(name = "conv3d_bwd")]
#[pyo3(signature = (dy, x, w, has_bias=false, stride=[1, 1, 1], padding=[0, 0, 0]))]
pub(super) fn py_conv3d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w: &PyTensor,
    has_bias: bool,
    stride: [usize; 3],
    padding: [usize; 3],
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dw, db) = synop_compute::conv3d_bwd(&ctx, &dy.inner, &x.inner, &w.inner, has_bias, stride, padding)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dw }, db.map(|inner| PyTensor { inner })))
}

#[pyfunction(name = "conv_transpose2d_bwd")]
#[pyo3(signature = (dy, x, w, has_bias=false, stride=[1, 1], padding=[0, 0]))]
pub(super) fn py_conv_transpose2d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w: &PyTensor,
    has_bias: bool,
    stride: [usize; 2],
    padding: [usize; 2],
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dw, db) =
        synop_compute::conv_transpose2d_bwd(&ctx, &dy.inner, &x.inner, &w.inner, has_bias, stride, padding)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dw }, db.map(|inner| PyTensor { inner })))
}

#[pyfunction(name = "deform_conv2d_bwd")]
#[pyo3(signature = (dy, x, w, offset, mask, stride=[1, 1], padding=[0, 0]))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_deform_conv2d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w: &PyTensor,
    offset: &PyTensor,
    mask: &PyTensor,
    stride: [usize; 2],
    padding: [usize; 2],
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dw, doff, dmask) = synop_compute::deform_conv2d_bwd(
        &ctx, &dy.inner, &x.inner, &w.inner, &offset.inner, &mask.inner, stride, padding,
    )
    .map_err(compute_err)?;
    Ok((
        PyTensor { inner: dx },
        PyTensor { inner: dw },
        PyTensor { inner: doff },
        PyTensor { inner: dmask },
    ))
}

#[pyfunction(name = "batchnorm2d_bwd")]
pub(super) fn py_batchnorm2d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    gamma: &PyTensor,
    save_mean: &PyTensor,
    save_rstd: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dg, db) = synop_compute::batchnorm2d_bwd(
        &ctx, &dy.inner, &x.inner, &gamma.inner, &save_mean.inner, &save_rstd.inner,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dg }, PyTensor { inner: db }))
}

#[pyfunction(name = "max_pool2d_bwd")]
pub(super) fn py_max_pool2d_bwd(dy: &PyTensor, argmax: &PyTensor, in_dims: Vec<i64>) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor {
        inner: synop_compute::max_pool2d_bwd(&ctx, &dy.inner, &argmax.inner, &in_dims).map_err(compute_err)?,
    })
}

#[pyfunction(name = "avg_pool2d_bwd")]
#[pyo3(signature = (dy, kernel, stride, padding, in_dims))]
pub(super) fn py_avg_pool2d_bwd(
    dy: &PyTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    in_dims: Vec<i64>,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor {
        inner: synop_compute::avg_pool2d_bwd(&ctx, &dy.inner, kernel, stride, padding, &in_dims)
            .map_err(compute_err)?,
    })
}

#[pyfunction(name = "adaptive_avg_pool2d_bwd")]
pub(super) fn py_adaptive_avg_pool2d_bwd(dy: &PyTensor, in_dims: Vec<i64>) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    Ok(PyTensor {
        inner: synop_compute::adaptive_avg_pool2d_bwd(&ctx, &dy.inner, &in_dims).map_err(compute_err)?,
    })
}

#[pyfunction(name = "interpolate_2d_bwd")]
#[pyo3(signature = (dy, in_dims, mode="bilinear", align_corners=false))]
pub(super) fn py_interpolate_2d_bwd(
    dy: &PyTensor,
    in_dims: Vec<i64>,
    mode: &str,
    align_corners: bool,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let im = match mode.to_ascii_lowercase().as_str() {
        "nearest" => InterpolateMode::Nearest,
        "bilinear" => InterpolateMode::Bilinear,
        other => return Err(PyValueError::new_err(format!("unknown InterpolateMode '{other}'"))),
    };
    Ok(PyTensor {
        inner: synop_compute::interpolate_2d_bwd(&ctx, &dy.inner, &in_dims, im, align_corners)
            .map_err(compute_err)?,
    })
}

#[pyfunction(name = "pad_2d_bwd")]
#[pyo3(signature = (dy, in_dims, pad, mode="constant"))]
pub(super) fn py_pad_2d_bwd(
    dy: &PyTensor,
    in_dims: Vec<i64>,
    pad: [usize; 4],
    mode: &str,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let pm = match mode.to_ascii_lowercase().as_str() {
        "constant" | "zero" => PadMode::Zero,
        "reflect" | "reflection" => PadMode::Reflection,
        "replicate" | "replication" => PadMode::Replication,
        other => return Err(PyValueError::new_err(format!("unknown PadMode '{other}'"))),
    };
    Ok(PyTensor {
        inner: synop_compute::pad_2d_bwd(&ctx, &dy.inner, &in_dims, pad, pm).map_err(compute_err)?,
    })
}

#[pyfunction(name = "spectral_conv1d_bwd")]
pub(super) fn py_spectral_conv1d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w_real: &PyTensor,
    w_imag: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dwr, dwi) =
        synop_compute::spectral_conv1d_bwd(&ctx, &dy.inner, &x.inner, &w_real.inner, &w_imag.inner)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dwr }, PyTensor { inner: dwi }))
}

#[pyfunction(name = "spectral_conv2d_bwd")]
pub(super) fn py_spectral_conv2d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w_re: &PyTensor,
    w_im: &PyTensor,
    modes_h: usize,
    modes_w: usize,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dwr, dwi) = synop_compute::spectral_conv2d_bwd(
        &ctx, &dy.inner, &x.inner, &w_re.inner, &w_im.inner, modes_h, modes_w,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dwr }, PyTensor { inner: dwi }))
}

#[pyfunction(name = "e3_cg_tp_bwd")]
pub(super) fn py_e3_cg_tp_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    y_sh: &PyTensor,
    w: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&dy.inner)?;
    let (dx, dysh, dw) =
        synop_compute::e3_cg_tp_bwd(&ctx, &dy.inner, &x.inner, &y_sh.inner, &w.inner)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dysh }, PyTensor { inner: dw }))
}

#[pyfunction(name = "gcn_aggregate_bwd")]
pub(super) fn py_gcn_aggregate_bwd(
    dout: &PyTensor,
    edge_src: &PyTensor,
    edge_dst: &PyTensor,
    edge_weight: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&dout.inner)?;
    Ok(PyTensor {
        inner: synop_compute::gcn_aggregate_bwd(
            &ctx, &dout.inner, &edge_src.inner, &edge_dst.inner, &edge_weight.inner,
        )
        .map_err(compute_err)?,
    })
}

#[pyfunction(name = "lif_step_ex_bwd")]
#[pyo3(signature = (ds, dv_next, v_prev, v_pre, beta_per_neuron, threshold_per_neuron, surrogate="fast_sigmoid", surrogate_alpha=4.0, reset_mode="soft"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_lif_step_ex_bwd(
    ds: &PyTensor,
    dv_next: &PyTensor,
    v_prev: &PyTensor,
    v_pre: &PyTensor,
    beta_per_neuron: Vec<f32>,
    threshold_per_neuron: Vec<f32>,
    surrogate: &str,
    surrogate_alpha: f32,
    reset_mode: &str,
) -> PyResult<(PyTensor, PyTensor, Vec<f32>)> {
    let ctx = crate::python::ctx_for_tensor(&ds.inner)?;
    let sg = match surrogate.to_ascii_lowercase().as_str() {
        "fast_sigmoid" => synop_compute::SurrogateGradKind::FastSigmoid,
        "atan" => synop_compute::SurrogateGradKind::Atan,
        "superspike" | "super_spike" => synop_compute::SurrogateGradKind::SuperSpike,
        "triangular" => synop_compute::SurrogateGradKind::Triangular,
        other => return Err(PyValueError::new_err(format!("unknown SurrogateGradKind '{other}'"))),
    };
    let rm = match reset_mode.to_ascii_lowercase().as_str() {
        "soft" | "subtract" | "subtract_soft" => SpikeResetMode::SubtractSoft,
        "hard" | "zero" | "zero_hard" => SpikeResetMode::ZeroHard,
        other => return Err(PyValueError::new_err(format!("unknown SpikeResetMode '{other}'"))),
    };
    let (dx, dvp, dbeta) = synop_compute::lif_step_ex_bwd(
        &ctx,
        &ds.inner,
        &dv_next.inner,
        &v_prev.inner,
        &v_pre.inner,
        &beta_per_neuron,
        &threshold_per_neuron,
        sg,
        surrogate_alpha,
        rm,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dvp }, dbeta))
}

#[pyfunction(name = "aelif_step_bwd")]
#[pyo3(signature = (d_spikes, d_v_next, d_w_next, v_prev, v_pre, preset="adapting", surrogate="fast_sigmoid", surrogate_alpha=4.0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_aelif_step_bwd(
    d_spikes: &PyTensor,
    d_v_next: &PyTensor,
    d_w_next: &PyTensor,
    v_prev: &PyTensor,
    v_pre: &PyTensor,
    preset: &str,
    surrogate: &str,
    surrogate_alpha: f32,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&d_spikes.inner)?;
    let params = match preset.to_ascii_lowercase().as_str() {
        "adapting" | "rs" => AelifParams::adapting(),
        "bursting" => AelifParams::bursting(),
        "tonic" => AelifParams::tonic(),
        other => return Err(PyValueError::new_err(format!("unknown AELIF preset '{other}'"))),
    };
    let sg = match surrogate.to_ascii_lowercase().as_str() {
        "fast_sigmoid" => synop_compute::SurrogateGradKind::FastSigmoid,
        "atan" => synop_compute::SurrogateGradKind::Atan,
        "superspike" | "super_spike" => synop_compute::SurrogateGradKind::SuperSpike,
        "triangular" => synop_compute::SurrogateGradKind::Triangular,
        other => return Err(PyValueError::new_err(format!("unknown SurrogateGradKind '{other}'"))),
    };
    let (di, dvp, dwp) = synop_compute::aelif_step_bwd(
        &ctx, &d_spikes.inner, &d_v_next.inner, &d_w_next.inner, &v_prev.inner, &v_pre.inner,
        params, sg, surrogate_alpha,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: di }, PyTensor { inner: dvp }, PyTensor { inner: dwp }))
}

#[pyfunction(name = "parallel_associative_scan_bwd")]
pub(super) fn py_parallel_associative_scan_bwd(
    a: &PyTensor,
    h: &PyTensor,
    dh: &PyTensor,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&a.inner)?;
    let (da, db) =
        synop_compute::parallel_associative_scan_bwd(&ctx, &a.inner, &h.inner, &dh.inner)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: da }, PyTensor { inner: db }))
}
