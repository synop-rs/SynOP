use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_compute::{
    AelifParams, aelif_step, bitpacked_spike_matmul, cross_entropy_fwd_bwd, ctc_loss_fwd_bwd,
    cumsum_dim, e3_cg_tp, fft_1d, fft_2d, huber_loss_fwd_bwd, kl_div_fwd_bwd,
    moe_topk_permute_fwd, moe_unpermute_combine_fwd, mse_loss_fwd_bwd, parallel_associative_scan,
    quant_matmul, slice_dim, spectral_conv1d, spectral_conv2d_fwd, spherical_harmonics_l012,
    ssm_scan, stack_dim, topk_dim, tril_triu, triplet_margin_loss_fwd_bwd, ttt_linear_inner_step,
    var_dim, where_select,
};
use synop_compute::special_domain_ops::C64;

use crate::python::{PyTensor, cpu_ctx};

use super::compute_err;
use super::core_ops::resolve_py_dim;

#[pyfunction]
pub(super) fn py_slice_dim(x: &PyTensor, dim: usize, start: usize, end: usize) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: slice_dim(&ctx, &x.inner, dim, start, end).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_stack_dim(tensors: Vec<PyRef<'_, PyTensor>>, dim: isize) -> PyResult<PyTensor> {
    if tensors.is_empty() {
        return Err(PyValueError::new_err("stack_dim requires at least one tensor"));
    }
    let ctx = cpu_ctx()?;
    let d = resolve_py_dim(tensors[0].inner.rank() + 1, dim)?;
    let refs: Vec<&synop_compute::DenseTensor> = tensors.iter().map(|t| &t.inner).collect();
    Ok(PyTensor {
        inner: stack_dim(&ctx, &refs, d).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, k, dim, largest=true))]
pub(super) fn py_topk_dim(x: &PyTensor, k: usize, dim: usize, largest: bool) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    let (vals, idx) = topk_dim(&ctx, &x.inner, k, dim, largest).map_err(compute_err)?;
    Ok((PyTensor { inner: vals }, PyTensor { inner: idx }))
}

#[pyfunction]
#[pyo3(signature = (x, dim, reverse=false))]
pub(super) fn py_cumsum_dim(x: &PyTensor, dim: usize, reverse: bool) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: cumsum_dim(&ctx, &x.inner, dim, reverse).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, dim, unbiased=true, keepdim=false))]
pub(super) fn py_var_dim(x: &PyTensor, dim: usize, unbiased: bool, keepdim: bool) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: var_dim(&ctx, &x.inner, dim, unbiased, keepdim).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_where_select(mask: &PyTensor, x: &PyTensor, y: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&mask.inner)?;
    Ok(PyTensor {
        inner: where_select(&ctx, &mask.inner, &x.inner, &y.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, diagonal=0, upper=false))]
pub(super) fn py_tril_triu(x: &PyTensor, diagonal: i32, upper: bool) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: tril_triu(&ctx, &x.inner, diagonal, upper).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (real, imag, inverse=false))]
pub(super) fn py_fft_1d(real: Vec<f64>, imag: Vec<f64>, inverse: bool) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if real.len() != imag.len() {
        return Err(PyValueError::new_err("real and imag length mismatch"));
    }
    let inp: Vec<C64> = real.into_iter().zip(imag).map(|(r, i)| C64::new(r, i)).collect();
    let out = fft_1d(&inp, inverse);
    Ok((out.iter().map(|c| c.re).collect(), out.iter().map(|c| c.im).collect()))
}

#[pyfunction]
#[pyo3(signature = (real, imag, rows, cols, inverse=false))]
pub(super) fn py_fft_2d(
    real: Vec<f64>,
    imag: Vec<f64>,
    rows: usize,
    cols: usize,
    inverse: bool,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if real.len() != imag.len() || real.len() != rows * cols {
        return Err(PyValueError::new_err("fft_2d shape mismatch"));
    }
    let inp: Vec<C64> = real.into_iter().zip(imag).map(|(r, i)| C64::new(r, i)).collect();
    let out = fft_2d(&inp, rows, cols, inverse).map_err(compute_err)?;
    Ok((out.iter().map(|c| c.re).collect(), out.iter().map(|c| c.im).collect()))
}

#[pyfunction]
pub(super) fn py_ssm_scan(
    x: &PyTensor,
    a: &PyTensor,
    b_in: &PyTensor,
    c_out: &PyTensor,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    let (y, h) = ssm_scan(&ctx, &x.inner, &a.inner, &b_in.inner, &c_out.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: y }, PyTensor { inner: h }))
}

#[pyfunction]
pub(super) fn py_parallel_associative_scan(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&a.inner)?;
    Ok(PyTensor {
        inner: parallel_associative_scan(&ctx, &a.inner, &b.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_spectral_conv1d(x: &PyTensor, w_real: &PyTensor, w_imag: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: spectral_conv1d(&ctx, &x.inner, &w_real.inner, &w_imag.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_spectral_conv2d(
    x: &PyTensor,
    w_re: &PyTensor,
    w_im: &PyTensor,
    modes_h: usize,
    modes_w: usize,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: spectral_conv2d_fwd(&ctx, &x.inner, &w_re.inner, &w_im.inner, modes_h, modes_w)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_spherical_harmonics_l012(coords: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&coords.inner)?;
    Ok(PyTensor {
        inner: spherical_harmonics_l012(&ctx, &coords.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_e3_cg_tp(x: &PyTensor, y_sh: &PyTensor, w: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: e3_cg_tp(&ctx, &x.inner, &y_sh.inner, &w.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (xk, xv, xq, w_fast, b_fast, eta, eps=1e-5))]
pub(super) fn py_ttt_linear_inner_step(
    xk: &PyTensor,
    xv: &PyTensor,
    xq: &PyTensor,
    w_fast: &PyTensor,
    b_fast: &PyTensor,
    eta: Vec<f32>,
    eps: f32,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&xk.inner)?;
    let (out, wn, bn) = ttt_linear_inner_step(
        &ctx,
        &xk.inner,
        &xv.inner,
        &xq.inner,
        &w_fast.inner,
        &b_fast.inner,
        &eta,
        eps,
    )
    .map_err(compute_err)?;
    Ok((
        PyTensor { inner: out },
        PyTensor { inner: wn },
        PyTensor { inner: bn },
    ))
}

#[pyfunction]
#[pyo3(signature = (current, v_prev, w_prev, preset="adapting"))]
pub(super) fn py_aelif_step(
    current: &PyTensor,
    v_prev: &PyTensor,
    w_prev: &PyTensor,
    preset: &str,
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
    let params = match preset.to_ascii_lowercase().as_str() {
        "adapting" | "default" => AelifParams::adapting(),
        "bursting" => AelifParams::bursting(),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown AelifParams preset '{other}' (expected 'adapting' or 'bursting')"
            )))
        }
    };
    let ctx = cpu_ctx()?;
    let (s, vn, wn, vp) =
        aelif_step(&ctx, &current.inner, &v_prev.inner, &w_prev.inner, params)
            .map_err(compute_err)?;
    Ok((
        PyTensor { inner: s },
        PyTensor { inner: vn },
        PyTensor { inner: wn },
        PyTensor { inner: vp },
    ))
}

#[pyfunction]
pub(super) fn py_bitpacked_spike_matmul(
    packed_spikes: Vec<u64>,
    m: usize,
    k: usize,
    weight: &PyTensor,
) -> PyResult<(PyTensor, usize)> {
    let ctx = crate::python::ctx_for_tensor(&weight.inner)?;
    let (out, active) =
        bitpacked_spike_matmul(&ctx, &packed_spikes, m, k, &weight.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: out }, active))
}

#[pyfunction]
pub(super) fn py_moe_topk_permute(x: &PyTensor, src_tokens: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: moe_topk_permute_fwd(&ctx, &x.inner, &src_tokens.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_moe_unpermute_combine(
    expert_out: &PyTensor,
    src_tokens: &PyTensor,
    weights: &PyTensor,
    num_tokens: usize,
) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&expert_out.inner)?;
    Ok(PyTensor {
        inner: moe_unpermute_combine_fwd(
            &ctx,
            &expert_out.inner,
            &src_tokens.inner,
            &weights.inner,
            num_tokens,
        )
        .map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_quant_matmul(x: &PyTensor, w_quant: &PyTensor) -> PyResult<PyTensor> {
    let ctx = crate::python::ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: quant_matmul(&ctx, &x.inner, &w_quant.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_cross_entropy_fwd_bwd(logits: &PyTensor, targets: &PyTensor) -> PyResult<(f32, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&logits.inner)?;
    let (l, g) = cross_entropy_fwd_bwd(&ctx, &logits.inner, &targets.inner).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
pub(super) fn py_mse_loss_fwd_bwd(pred: &PyTensor, target: &PyTensor) -> PyResult<(f32, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&pred.inner)?;
    let (l, g) = mse_loss_fwd_bwd(&ctx, &pred.inner, &target.inner).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (pred, target, delta=1.0))]
pub(super) fn py_huber_loss_fwd_bwd(pred: &PyTensor, target: &PyTensor, delta: f32) -> PyResult<(f32, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&pred.inner)?;
    let (l, g) = huber_loss_fwd_bwd(&ctx, &pred.inner, &target.inner, delta).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
pub(super) fn py_kl_div_fwd_bwd(log_probs: &PyTensor, target_probs: &PyTensor) -> PyResult<(f32, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&log_probs.inner)?;
    let (l, g) =
        kl_div_fwd_bwd(&ctx, &log_probs.inner, &target_probs.inner).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (logits, targets, blank=0))]
pub(super) fn py_ctc_loss_fwd_bwd(
    logits: &PyTensor,
    targets: Vec<Vec<u32>>,
    blank: u32,
) -> PyResult<(f32, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&logits.inner)?;
    let (l, g) = ctc_loss_fwd_bwd(&ctx, &logits.inner, &targets, blank).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (anchor, positive, negative, margin=1.0, eps=1e-6))]
pub(super) fn py_triplet_margin_loss_fwd_bwd(
    anchor: &PyTensor,
    positive: &PyTensor,
    negative: &PyTensor,
    margin: f32,
    eps: f32,
) -> PyResult<(f32, PyTensor, PyTensor, PyTensor)> {
    let ctx = crate::python::ctx_for_tensor(&anchor.inner)?;
    let (l, da, dp, dn) = triplet_margin_loss_fwd_bwd(
        &ctx,
        &anchor.inner,
        &positive.inner,
        &negative.inner,
        margin,
        eps,
    )
    .map_err(compute_err)?;
    Ok((
        l,
        PyTensor { inner: da },
        PyTensor { inner: dp },
        PyTensor { inner: dn },
    ))
}
