//! PyO3 bindings for SynOP Layer 1 Compute Engine (`synop-compute` -> `synop._core.compute`).
//!
//! Exposes:
//! - `Generator` (counter-based Philox tensor RNG: `rand`, `randn`, `bernoulli`, `reseed`)
//! - `promote_dtypes(a, b)`
//! - Validated compute ops on `Tensor`: `add`, `sub`, `mul`, `matmul`, `softmax`, `log_softmax`,
//!   `rmsnorm`, `layernorm`, `swiglu`, `activation`, `unary_math`, `sum_dim`, `mean_dim`,
//!   `argmax_dim`, `cat_dim`, `permute_nd`
//! - `resolve_flash_attention_version(major, minor)`

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_compute::special_domain_ops::C64;
use synop_compute::{
    activation, activation_bwd, adamw_step, adaptive_avg_pool2d, add, add_gumbel_noise_f64,
    aelif_step, argmax_dim, attn_res_depth_mix_fwd, avg_pool2d, avg_pool_keys_fwd, batchnorm2d,
    bce_with_logits_fwd_bwd, bernoulli_tensor, bias_bwd, binary_broadcast, binary_broadcast_bwd,
    bitpacked_spike_matmul, block_diffusion_attn_fwd, cascade_merge_lse, cast_bf16_to_f32,
    cast_f32_to_bf16, cat_dim, cmp_broadcast, concat_last_dim_2d_fwd, conv1d, conv2d, conv3d,
    conv_transpose2d, cosine_embedding_loss_fwd_bwd, cross_entropy_ex_fwd_bwd,
    cross_entropy_fwd_bwd, ctc_loss_fwd_bwd, cumsum_dim, deform_conv2d, dlm_token_confidence_fwd,
    e3_cg_tp, engram_context_gate_fwd, engram_multihead_lookup_fwd, fft_1d, fft_2d,
    gated_residual_mix_fwd, gather_dim, gcn_aggregate, geglu, geglu_bwd, grouped_dropout,
    groupnorm, huber_loss_fwd_bwd, index_select, index_select_bwd, interpolate_2d,
    kl_div_fwd_bwd, kv_cache_slice, kv_cache_update, l1_loss_fwd_bwd, l2_norm_sq_f32, layernorm,
    layernorm_bwd, lif_step_ex, lion_fused_step, log_semiring_dp_scan, log_softmax,
    log_softmax_bwd, logsumexp_dim, logsumexp_dim_bwd, make_window, margin_ranking_loss_fwd_bwd,
    masked_fill, matmul, matmul_ex, max_min_dim, max_min_dim_bwd, max_pool2d, mean_dim,
    mhc_branch_mix_fwd, moe_topk_permute_fwd, moe_unpermute_combine_fwd,
    msa2_softmax_pool_keys_fwd, mse_loss_fwd_bwd, mul, multi_branch_init_fwd,
    multi_branch_reduce_fwd, multinomial_rows, nll_loss_fwd_bwd, pack_msa2_score_block_u32,
    pack_spikes_bitpacked1, pad_2d, parallel_associative_scan, partial_rope_fwd, permute_nd,
    prelu, prelu_bwd, promote_dtypes, quant_matmul, rand_like, rand_rademacher_philox, rand_tensor,
    rand_uniform_philox, randint_vec, randn_like, randn_philox, randn_tensor,
    resolve_dispatch_mode, resolve_domain_route, resolve_flash_attention_version, rmsnorm,
    rmsnorm_bwd, rope, rope_bwd, row_sigmoid_scale_fwd, sample_categorical_probs_f64,
    sample_gumbel_max_logits, sample_lossless_residual_f64, scale_inplace_f32, scatter_add_dim,
    sdpa, sgd_fused_step, slice_dim, slice_dim_bwd, smooth_l1_loss_fwd_bwd, softmax, softmax_bwd,
    spectral_conv1d, spectral_conv2d_fwd, spherical_harmonics_l012, ssm_scan, ssm_scan_bwd,
    stack_dim, sub, sum_dim, sum_mean_dim_bwd, swiglu, swiglu_bwd, topk_dim, transpose_12,
    tril_triu, triplet_margin_loss_fwd_bwd, ttt_linear_inner_step, unary_math, unary_math_bwd,
    unbroadcast_grad, unpack_msa2_block_id, unpack_spikes_bitpacked1, unscale_and_check_finite,
    var_dim, var_dim_bwd, where_select, where_select_bwd, zero_f32, ActivationOp, AelifParams,
    BackendRegistry, BinaryBroadcastOp, BlockDiffMaskTag, CmpOp, FlashAttnBackendRegistry,
    Generator, GeneratorArg, InterpolateMode, LogSemiringMode, LossReduction, PadMode,
    SpikeResetMode, UnaryMathOp, WindowKind,
};
use synop_dtype::{PhiloxKey, PhiloxRng, RngDomain};
use synop_hal::GpuArchProfile;

use crate::python::foundation::PyDType;
use crate::python::{cpu_ctx, PyTensor};

fn compute_err<E: std::fmt::Debug>(e: E) -> PyErr {
    PyRuntimeError::new_err(format!("synop-compute error: {e:?}"))
}

fn parse_activation(name: &str, alpha: f32) -> PyResult<ActivationOp> {
    match name.to_ascii_lowercase().as_str() {
        "relu" => Ok(ActivationOp::Relu),
        "gelu" => Ok(ActivationOp::Gelu),
        "gelu_exact" => Ok(ActivationOp::GeluExact),
        "silu" | "swish" => Ok(ActivationOp::Silu),
        "sigmoid" => Ok(ActivationOp::Sigmoid),
        "tanh" => Ok(ActivationOp::Tanh),
        "leaky_relu" => Ok(ActivationOp::LeakyRelu(alpha)),
        "elu" => Ok(ActivationOp::Elu(alpha)),
        "selu" => Ok(ActivationOp::Selu),
        "celu" => Ok(ActivationOp::Celu(alpha)),
        other => Err(PyValueError::new_err(format!(
            "unknown activation '{other}'"
        ))),
    }
}

fn parse_unary_op(name: &str, p1: f32, p2: f32) -> PyResult<UnaryMathOp> {
    match name.to_ascii_lowercase().as_str() {
        "exp" => Ok(UnaryMathOp::Exp),
        "log" => Ok(UnaryMathOp::Log),
        "sqrt" => Ok(UnaryMathOp::Sqrt),
        "rsqrt" => Ok(UnaryMathOp::Rsqrt),
        "abs" => Ok(UnaryMathOp::Abs),
        "neg" => Ok(UnaryMathOp::Neg),
        "sin" => Ok(UnaryMathOp::Sin),
        "cos" => Ok(UnaryMathOp::Cos),
        "pow" => Ok(UnaryMathOp::PowScalar(p1)),
        "clamp" => Ok(UnaryMathOp::Clamp(p1, p2)),
        other => Err(PyValueError::new_err(format!(
            "unknown unary op '{other}'"
        ))),
    }
}

/// Counter-based Philox tensor RNG (`synop_compute::Generator`).
#[pyclass(name = "Generator")]
#[derive(Debug, Clone)]
pub struct PyGenerator {
    inner: Generator,
}

#[pymethods]
impl PyGenerator {
    #[new]
    #[pyo3(signature = (seed=42, domain=None))]
    fn new(seed: u64, domain: Option<u64>) -> Self {
        let inner = match domain {
            Some(d) => Generator::with_domain(seed, d),
            None => Generator::manual_seed(seed),
        };
        Self { inner }
    }

    fn manual_seed(&mut self, seed: u64) {
        self.inner.reseed(seed);
    }

    fn rand(&mut self, shape: Vec<i64>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let t = rand_tensor(&ctx, &shape, GeneratorArg::Single(&mut self.inner))
            .map_err(compute_err)?;
        Ok(PyTensor { inner: t })
    }

    fn randn(&mut self, shape: Vec<i64>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let t = randn_tensor(&ctx, &shape, GeneratorArg::Single(&mut self.inner))
            .map_err(compute_err)?;
        Ok(PyTensor { inner: t })
    }

    fn bernoulli(&mut self, probs: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let t = bernoulli_tensor(&ctx, &probs.inner, &mut self.inner).map_err(compute_err)?;
        Ok(PyTensor { inner: t })
    }
}

#[pyfunction]
fn py_promote_dtypes(a: &PyDType, b: &PyDType) -> PyResult<PyDType> {
    Ok(PyDType {
        inner: promote_dtypes(a.inner, b.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_add(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: add(&ctx, &a.inner, &b.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_sub(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: sub(&ctx, &a.inner, &b.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_mul(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: mul(&ctx, &a.inner, &b.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (a, b, transpose_b=false))]
fn py_matmul(a: &PyTensor, b: &PyTensor, transpose_b: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: matmul(&ctx, &a.inner, &b.inner, transpose_b).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_softmax(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: softmax(&ctx, &x.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_log_softmax(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: log_softmax(&ctx, &x.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, weight, eps=1e-6))]
fn py_rmsnorm(x: &PyTensor, weight: &PyTensor, eps: f32) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let (y, _rstd) = rmsnorm(&ctx, &x.inner, &weight.inner, eps).map_err(compute_err)?;
    Ok(PyTensor { inner: y })
}

#[pyfunction]
#[pyo3(signature = (x, weight=None, bias=None, eps=1e-5))]
fn py_layernorm(
    x: &PyTensor,
    weight: Option<&PyTensor>,
    bias: Option<&PyTensor>,
    eps: f32,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let last_dim = x.inner.dims()[x.inner.rank().saturating_sub(1)] as usize;
    let w_owned;
    let w_ref = match weight {
        Some(t) => &t.inner,
        None => {
            w_owned = synop_compute::DenseTensor::from_f32_slice(
                &ctx,
                &[last_dim as i64],
                &vec![1.0f32; last_dim],
            )
            .map_err(compute_err)?;
            &w_owned
        }
    };
    let b_owned;
    let b_ref = match bias {
        Some(t) => &t.inner,
        None => {
            b_owned = synop_compute::DenseTensor::zeros(
                &ctx,
                &[last_dim as i64],
                synop_dtype::ScalarDType::F32,
            )
            .map_err(compute_err)?;
            &b_owned
        }
    };
    let (y, _mean, _rstd) = layernorm(&ctx, &x.inner, w_ref, b_ref, eps).map_err(compute_err)?;
    Ok(PyTensor { inner: y })
}

#[pyfunction]
fn py_swiglu(gate: &PyTensor, up: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: swiglu(&ctx, &gate.inner, &up.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, kind="silu", alpha=0.01))]
fn py_activation(x: &PyTensor, kind: &str, alpha: f32) -> PyResult<PyTensor> {
    let op = parse_activation(kind, alpha)?;
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: activation(&ctx, &x.inner, op).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, op, p1=0.0, p2=1.0))]
fn py_unary_math(x: &PyTensor, op: &str, p1: f32, p2: f32) -> PyResult<PyTensor> {
    let u = parse_unary_op(op, p1, p2)?;
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: unary_math(&ctx, &x.inner, u).map_err(compute_err)?,
    })
}

fn resolve_py_dim(rank: usize, dim: isize) -> PyResult<usize> {
    let resolved = if dim < 0 {
        rank as isize + dim
    } else {
        dim
    };
    if resolved < 0 || (resolved as usize) >= rank {
        return Err(PyValueError::new_err(format!(
            "dimension {dim} out of range for rank {rank}"
        )));
    }
    Ok(resolved as usize)
}

#[pyfunction]
#[pyo3(signature = (x, dim, keepdim=false))]
fn py_sum_dim(x: &PyTensor, dim: isize, keepdim: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_py_dim(x.inner.rank(), dim)?;
    Ok(PyTensor {
        inner: sum_dim(&ctx, &x.inner, d, keepdim).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, dim, keepdim=false))]
fn py_mean_dim(x: &PyTensor, dim: isize, keepdim: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_py_dim(x.inner.rank(), dim)?;
    Ok(PyTensor {
        inner: mean_dim(&ctx, &x.inner, d, keepdim).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_argmax_dim(x: &PyTensor, dim: isize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let d = resolve_py_dim(x.inner.rank(), dim)?;
    Ok(PyTensor {
        inner: argmax_dim(&ctx, &x.inner, d).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_cat_dim(tensors: Vec<PyRef<'_, PyTensor>>, dim: isize) -> PyResult<PyTensor> {
    if tensors.is_empty() {
        return Err(PyValueError::new_err("cat_dim requires at least one tensor"));
    }
    let ctx = cpu_ctx()?;
    let d = resolve_py_dim(tensors[0].inner.rank(), dim)?;
    let refs: Vec<&synop_compute::DenseTensor> = tensors.iter().map(|t| &t.inner).collect();
    Ok(PyTensor {
        inner: cat_dim(&ctx, &refs, d).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_permute_nd(x: &PyTensor, perm: Vec<usize>) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: permute_nd(&ctx, &x.inner, &perm).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_resolve_flash_attention_version(major: u16, minor: u16) -> PyResult<&'static str> {
    let profile = GpuArchProfile::from_cuda_sm(major, minor);
    Ok(resolve_flash_attention_version(&profile, None)
        .map_err(compute_err)?
        .as_str())
}

#[pyfunction]
#[pyo3(signature = (q, k, v, is_causal=false))]
fn py_sdpa(q: &PyTensor, k: &PyTensor, v: &PyTensor, is_causal: bool) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (o, lse) = sdpa(&ctx, &q.inner, &k.inner, &v.inner, is_causal).map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction]
#[pyo3(signature = (x, theta=10000.0, pos_offset=0))]
fn py_rope(x: &PyTensor, theta: f32, pos_offset: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: rope(&ctx, &x.inner, theta, pos_offset).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, w, bias=None, stride=1, padding=0, dilation=1, groups=1))]
#[allow(clippy::too_many_arguments)]
fn py_conv1d(
    x: &PyTensor,
    w: &PyTensor,
    bias: Option<&PyTensor>,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = conv1d(
        &ctx,
        &x.inner,
        &w.inner,
        bias.map(|b| &b.inner),
        stride,
        padding,
        dilation,
        groups,
    )
    .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, w, bias=None, stride=[1, 1], padding=[0, 0], dilation=[1, 1], groups=1))]
#[allow(clippy::too_many_arguments)]
fn py_conv2d(
    x: &PyTensor,
    w: &PyTensor,
    bias: Option<&PyTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = conv2d(
        &ctx,
        &x.inner,
        &w.inner,
        bias.map(|b| &b.inner),
        stride,
        padding,
        dilation,
        groups,
    )
    .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, w, bias=None, stride=[1, 1, 1], padding=[0, 0, 0]))]
fn py_conv3d(
    x: &PyTensor,
    w: &PyTensor,
    bias: Option<&PyTensor>,
    stride: [usize; 3],
    padding: [usize; 3],
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = conv3d(&ctx, &x.inner, &w.inner, bias.map(|b| &b.inner), stride, padding)
        .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, w, bias=None, stride=[1, 1], padding=[0, 0]))]
fn py_conv_transpose2d(
    x: &PyTensor,
    w: &PyTensor,
    bias: Option<&PyTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out =
        conv_transpose2d(&ctx, &x.inner, &w.inner, bias.map(|b| &b.inner), stride, padding)
            .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, kernel, stride=None, padding=[0, 0]))]
fn py_max_pool2d(
    x: &PyTensor,
    kernel: [usize; 2],
    stride: Option<[usize; 2]>,
    padding: [usize; 2],
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let st = stride.unwrap_or(kernel);
    let (out, argmax) = max_pool2d(&ctx, &x.inner, kernel, st, padding).map_err(compute_err)?;
    Ok((PyTensor { inner: out }, PyTensor { inner: argmax }))
}

#[pyfunction]
#[pyo3(signature = (x, kernel, stride=None, padding=[0, 0]))]
fn py_avg_pool2d(
    x: &PyTensor,
    kernel: [usize; 2],
    stride: Option<[usize; 2]>,
    padding: [usize; 2],
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let st = stride.unwrap_or(kernel);
    Ok(PyTensor {
        inner: avg_pool2d(&ctx, &x.inner, kernel, st, padding).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_adaptive_avg_pool2d(x: &PyTensor, out_hw: [usize; 2]) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: adaptive_avg_pool2d(&ctx, &x.inner, out_hw).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, gamma, beta, num_groups, eps=1e-5))]
fn py_groupnorm(
    x: &PyTensor,
    gamma: &PyTensor,
    beta: &PyTensor,
    num_groups: usize,
    eps: f32,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let (y, _, _) =
        groupnorm(&ctx, &x.inner, &gamma.inner, &beta.inner, num_groups, eps).map_err(compute_err)?;
    Ok(PyTensor { inner: y })
}

#[pyfunction]
#[pyo3(signature = (x, gamma, beta, running_mean, running_var, is_train=false, momentum=0.1, eps=1e-5))]
#[allow(clippy::too_many_arguments)]
fn py_batchnorm2d(
    x: &PyTensor,
    gamma: &PyTensor,
    beta: &PyTensor,
    running_mean: &PyTensor,
    running_var: &PyTensor,
    is_train: bool,
    momentum: f32,
    eps: f32,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (y, _, _, nrm, nrv) = batchnorm2d(
        &ctx,
        &x.inner,
        &gamma.inner,
        &beta.inner,
        &running_mean.inner,
        &running_var.inner,
        is_train,
        momentum,
        eps,
    )
    .map_err(compute_err)?;
    Ok((
        PyTensor { inner: y },
        PyTensor { inner: nrm },
        PyTensor { inner: nrv },
    ))
}

#[pyfunction]
fn py_geglu(gate: &PyTensor, up: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: geglu(&ctx, &gate.inner, &up.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_prelu(x: &PyTensor, weight: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: prelu(&ctx, &x.inner, &weight.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_slice_dim(x: &PyTensor, dim: usize, start: usize, end: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: slice_dim(&ctx, &x.inner, dim, start, end).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_stack_dim(tensors: Vec<PyRef<'_, PyTensor>>, dim: isize) -> PyResult<PyTensor> {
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
fn py_topk_dim(x: &PyTensor, k: usize, dim: usize, largest: bool) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (vals, idx) = topk_dim(&ctx, &x.inner, k, dim, largest).map_err(compute_err)?;
    Ok((PyTensor { inner: vals }, PyTensor { inner: idx }))
}

#[pyfunction]
#[pyo3(signature = (x, dim, reverse=false))]
fn py_cumsum_dim(x: &PyTensor, dim: usize, reverse: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: cumsum_dim(&ctx, &x.inner, dim, reverse).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, dim, unbiased=true, keepdim=false))]
fn py_var_dim(x: &PyTensor, dim: usize, unbiased: bool, keepdim: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: var_dim(&ctx, &x.inner, dim, unbiased, keepdim).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_where_select(mask: &PyTensor, x: &PyTensor, y: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: where_select(&ctx, &mask.inner, &x.inner, &y.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, diagonal=0, upper=false))]
fn py_tril_triu(x: &PyTensor, diagonal: i32, upper: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: tril_triu(&ctx, &x.inner, diagonal, upper).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (real, imag, inverse=false))]
fn py_fft_1d(real: Vec<f64>, imag: Vec<f64>, inverse: bool) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if real.len() != imag.len() {
        return Err(PyValueError::new_err("real and imag length mismatch"));
    }
    let inp: Vec<C64> = real.into_iter().zip(imag).map(|(r, i)| C64::new(r, i)).collect();
    let out = fft_1d(&inp, inverse);
    Ok((out.iter().map(|c| c.re).collect(), out.iter().map(|c| c.im).collect()))
}

#[pyfunction]
#[pyo3(signature = (real, imag, rows, cols, inverse=false))]
fn py_fft_2d(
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
fn py_ssm_scan(
    x: &PyTensor,
    a: &PyTensor,
    b_in: &PyTensor,
    c_out: &PyTensor,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (y, h) = ssm_scan(&ctx, &x.inner, &a.inner, &b_in.inner, &c_out.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: y }, PyTensor { inner: h }))
}

#[pyfunction]
fn py_parallel_associative_scan(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: parallel_associative_scan(&ctx, &a.inner, &b.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_spectral_conv1d(x: &PyTensor, w_real: &PyTensor, w_imag: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: spectral_conv1d(&ctx, &x.inner, &w_real.inner, &w_imag.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_spectral_conv2d(
    x: &PyTensor,
    w_re: &PyTensor,
    w_im: &PyTensor,
    modes_h: usize,
    modes_w: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: spectral_conv2d_fwd(&ctx, &x.inner, &w_re.inner, &w_im.inner, modes_h, modes_w)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_spherical_harmonics_l012(coords: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: spherical_harmonics_l012(&ctx, &coords.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_e3_cg_tp(x: &PyTensor, y_sh: &PyTensor, w: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: e3_cg_tp(&ctx, &x.inner, &y_sh.inner, &w.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (xk, xv, xq, w_fast, b_fast, eta, eps=1e-5))]
fn py_ttt_linear_inner_step(
    xk: &PyTensor,
    xv: &PyTensor,
    xq: &PyTensor,
    w_fast: &PyTensor,
    b_fast: &PyTensor,
    eta: Vec<f32>,
    eps: f32,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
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
fn py_aelif_step(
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
fn py_bitpacked_spike_matmul(
    packed_spikes: Vec<u64>,
    m: usize,
    k: usize,
    weight: &PyTensor,
) -> PyResult<(PyTensor, usize)> {
    let ctx = cpu_ctx()?;
    let (out, active) =
        bitpacked_spike_matmul(&ctx, &packed_spikes, m, k, &weight.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: out }, active))
}

#[pyfunction]
fn py_moe_topk_permute(x: &PyTensor, src_tokens: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: moe_topk_permute_fwd(&ctx, &x.inner, &src_tokens.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_moe_unpermute_combine(
    expert_out: &PyTensor,
    src_tokens: &PyTensor,
    weights: &PyTensor,
    num_tokens: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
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
fn py_quant_matmul(x: &PyTensor, w_quant: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: quant_matmul(&ctx, &x.inner, &w_quant.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_cross_entropy_fwd_bwd(logits: &PyTensor, targets: &PyTensor) -> PyResult<(f32, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (l, g) = cross_entropy_fwd_bwd(&ctx, &logits.inner, &targets.inner).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
fn py_mse_loss_fwd_bwd(pred: &PyTensor, target: &PyTensor) -> PyResult<(f32, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (l, g) = mse_loss_fwd_bwd(&ctx, &pred.inner, &target.inner).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (pred, target, delta=1.0))]
fn py_huber_loss_fwd_bwd(pred: &PyTensor, target: &PyTensor, delta: f32) -> PyResult<(f32, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (l, g) = huber_loss_fwd_bwd(&ctx, &pred.inner, &target.inner, delta).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
fn py_kl_div_fwd_bwd(log_probs: &PyTensor, target_probs: &PyTensor) -> PyResult<(f32, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (l, g) =
        kl_div_fwd_bwd(&ctx, &log_probs.inner, &target_probs.inner).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (logits, targets, blank=0))]
fn py_ctc_loss_fwd_bwd(
    logits: &PyTensor,
    targets: Vec<Vec<u32>>,
    blank: u32,
) -> PyResult<(f32, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (l, g) = ctc_loss_fwd_bwd(&ctx, &logits.inner, &targets, blank).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (anchor, positive, negative, margin=1.0, eps=1e-6))]
fn py_triplet_margin_loss_fwd_bwd(
    anchor: &PyTensor,
    positive: &PyTensor,
    negative: &PyTensor,
    margin: f32,
    eps: f32,
) -> PyResult<(f32, PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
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

#[pyfunction]
#[pyo3(signature = (probs_2d, rows, cols, num_samples, replacement=true, gen=None, seed=42))]
fn py_multinomial_rows(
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
fn py_add_gumbel_noise(logits: Vec<f32>, temperature: f32, seed: u64, nonce: u64) -> Vec<f64> {
    add_gumbel_noise_f64(&logits, temperature, PhiloxKey::from_u64(seed, nonce))
}

#[pyfunction]
fn py_binary_broadcast(a: &PyTensor, b: &PyTensor, op: &str) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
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
fn py_cmp_broadcast(a: &PyTensor, b: &PyTensor, op: &str) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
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
fn py_masked_fill(x: &PyTensor, mask: &PyTensor, value: f32) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: masked_fill(&ctx, &x.inner, &mask.inner, value).map_err(compute_err)? })
}

#[pyfunction]
#[pyo3(signature = (x, dim, keepdim=false))]
fn py_logsumexp_dim(x: &PyTensor, dim: usize, keepdim: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: logsumexp_dim(&ctx, &x.inner, dim, keepdim).map_err(compute_err)? })
}

#[pyfunction]
fn py_index_select(x: &PyTensor, dim: usize, indices: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: index_select(&ctx, &x.inner, dim, &indices.inner).map_err(compute_err)? })
}

#[pyfunction]
#[pyo3(signature = (x, out_hw, mode="bilinear", align_corners=false))]
fn py_interpolate_2d(
    x: &PyTensor,
    out_hw: [usize; 2],
    mode: &str,
    align_corners: bool,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let m = match mode.to_ascii_lowercase().as_str() {
        "nearest" => InterpolateMode::Nearest,
        "bilinear" => InterpolateMode::Bilinear,
        other => return Err(PyValueError::new_err(format!("unknown interpolate mode '{other}'"))),
    };
    Ok(PyTensor { inner: interpolate_2d(&ctx, &x.inner, out_hw, m, align_corners).map_err(compute_err)? })
}

#[pyfunction]
#[pyo3(signature = (x, pad, mode="zero"))]
fn py_pad_2d(x: &PyTensor, pad: [usize; 4], mode: &str) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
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
fn py_deform_conv2d(
    x: &PyTensor,
    w: &PyTensor,
    offset: &PyTensor,
    mask: &PyTensor,
    stride: [usize; 2],
    padding: [usize; 2],
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: deform_conv2d(&ctx, &x.inner, &w.inner, &offset.inner, &mask.inner, stride, padding)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (q, k, v, mask="causal", param0=0, param1=0, softcap=0.0))]
fn py_block_diffusion_attn_fwd(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    mask: &str,
    param0: usize,
    param1: usize,
    softcap: f32,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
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
fn py_dlm_token_confidence_fwd(
    logits: &PyTensor,
    temperature: f32,
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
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
fn py_engram_multihead_lookup_fwd(table: &PyTensor, indices: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: engram_multihead_lookup_fwd(&ctx, &table.inner, &indices.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_engram_context_gate_fwd(
    hidden_2d: &PyTensor,
    h_norm: &PyTensor,
    k_norm: &PyTensor,
    v_proj: &PyTensor,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (y, g) = engram_context_gate_fwd(&ctx, &hidden_2d.inner, &h_norm.inner, &k_norm.inner, &v_proj.inner)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: y }, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (cands, query_w, eps=1e-6))]
fn py_attn_res_depth_mix_fwd(cands: &PyTensor, query_w: &PyTensor, eps: f32) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: attn_res_depth_mix_fwd(&ctx, &cands.inner, &query_w.inner, eps).map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_cascade_merge_lse(
    o1: &PyTensor,
    lse1: &PyTensor,
    o2: &PyTensor,
    lse2: &PyTensor,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (o, lse) = cascade_merge_lse(&ctx, &o1.inner, &lse1.inner, &o2.inner, &lse2.inner)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction]
fn py_l1_loss_fwd_bwd(pred: &PyTensor, target: &PyTensor) -> PyResult<(f32, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (l, g) = l1_loss_fwd_bwd(&ctx, &pred.inner, &target.inner).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
fn py_bce_with_logits_fwd_bwd(logits: &PyTensor, targets: &PyTensor) -> PyResult<(f32, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (l, g) = bce_with_logits_fwd_bwd(&ctx, &logits.inner, &targets.inner).map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

fn parse_loss_red(name: &str) -> PyResult<LossReduction> {
    match name.to_ascii_lowercase().as_str() {
        "mean" => Ok(LossReduction::Mean),
        "sum" => Ok(LossReduction::Sum),
        "none" => Ok(LossReduction::None),
        other => Err(PyValueError::new_err(format!("unknown reduction '{other}'"))),
    }
}

#[pyfunction]
#[pyo3(signature = (log_probs, targets, ignore_index=None, reduction="mean"))]
fn py_nll_loss_fwd_bwd(
    log_probs: &PyTensor,
    targets: &PyTensor,
    ignore_index: Option<u32>,
    reduction: &str,
) -> PyResult<(f32, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (l, g) = nll_loss_fwd_bwd(&ctx, &log_probs.inner, &targets.inner, ignore_index, parse_loss_red(reduction)?)
        .map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (logits, targets, ignore_index=None, label_smoothing=0.0, reduction="mean"))]
fn py_cross_entropy_ex_fwd_bwd(
    logits: &PyTensor,
    targets: &PyTensor,
    ignore_index: Option<u32>,
    label_smoothing: f32,
    reduction: &str,
) -> PyResult<(f32, PyTensor)> {
    let ctx = cpu_ctx()?;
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
fn py_smooth_l1_loss_fwd_bwd(
    pred: &PyTensor,
    target: &PyTensor,
    beta: f32,
    reduction: &str,
) -> PyResult<(f32, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (l, g) = smooth_l1_loss_fwd_bwd(&ctx, &pred.inner, &target.inner, beta, parse_loss_red(reduction)?)
        .map_err(compute_err)?;
    Ok((l, PyTensor { inner: g }))
}

#[pyfunction]
#[pyo3(signature = (x1, x2, y_sign, margin=0.0, eps=1e-8))]
fn py_cosine_embedding_loss_fwd_bwd(
    x1: &PyTensor,
    x2: &PyTensor,
    y_sign: &PyTensor,
    margin: f32,
    eps: f32,
) -> PyResult<(f32, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (l, g1, g2) =
        cosine_embedding_loss_fwd_bwd(&ctx, &x1.inner, &x2.inner, &y_sign.inner, margin, eps)
            .map_err(compute_err)?;
    Ok((l, PyTensor { inner: g1 }, PyTensor { inner: g2 }))
}

#[pyfunction]
#[pyo3(signature = (x1, x2, y_sign, margin=0.0))]
fn py_margin_ranking_loss_fwd_bwd(
    x1: &PyTensor,
    x2: &PyTensor,
    y_sign: &PyTensor,
    margin: f32,
) -> PyResult<(f32, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (l, g1, g2) = margin_ranking_loss_fwd_bwd(&ctx, &x1.inner, &x2.inner, &y_sign.inner, margin)
        .map_err(compute_err)?;
    Ok((l, PyTensor { inner: g1 }, PyTensor { inner: g2 }))
}

#[pyfunction]
fn py_gather_dim(x: &PyTensor, dim: usize, indices: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: gather_dim(&ctx, &x.inner, dim, &indices.inner).map_err(compute_err)? })
}

#[pyfunction]
fn py_scatter_add_dim(
    out_dims: Vec<i64>,
    dim: usize,
    indices: &PyTensor,
    src: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: scatter_add_dim(&ctx, &out_dims, dim, &indices.inner, &src.inner)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, dim, is_max=true, keepdim=false))]
fn py_max_min_dim(
    x: &PyTensor,
    dim: usize,
    is_max: bool,
    keepdim: bool,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (v, idx) = max_min_dim(&ctx, &x.inner, dim, is_max, keepdim).map_err(compute_err)?;
    Ok((PyTensor { inner: v }, PyTensor { inner: idx }))
}

#[pyfunction]
fn py_transpose_12(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: transpose_12(&ctx, &x.inner).map_err(compute_err)? })
}

#[pyfunction]
#[pyo3(signature = (x, d_r, theta=10000.0))]
fn py_partial_rope_fwd(x: &PyTensor, d_r: usize, theta: f32) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: partial_rope_fwd(&ctx, &x.inner, d_r, theta).map_err(compute_err)? })
}

#[pyfunction]
fn py_kv_cache_update(
    cache: &mut PyTensor,
    new_kv: &PyTensor,
    pos_offset: usize,
) -> PyResult<()> {
    let ctx = cpu_ctx()?;
    kv_cache_update(&ctx, &mut cache.inner, &new_kv.inner, pos_offset).map_err(compute_err)
}

#[pyfunction]
fn py_kv_cache_slice(cache: &PyTensor, valid_len: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: kv_cache_slice(&ctx, &cache.inner, valid_len).map_err(compute_err)? })
}

#[pyfunction]
fn py_cast_f32_to_bf16(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: cast_f32_to_bf16(&ctx, &x.inner).map_err(compute_err)? })
}

#[pyfunction]
fn py_cast_bf16_to_f32(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: cast_bf16_to_f32(&ctx, &x.inner).map_err(compute_err)? })
}

#[pyfunction]
#[pyo3(signature = (a, b, transpose_a=false, transpose_b=false))]
fn py_matmul_ex(
    a: &PyTensor,
    b: &PyTensor,
    transpose_a: bool,
    transpose_b: bool,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: matmul_ex(&ctx, &a.inner, &b.inner, transpose_a, transpose_b)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
fn py_l2_norm_sq_f32(x: &PyTensor) -> PyResult<f64> {
    let ctx = cpu_ctx()?;
    l2_norm_sq_f32(&ctx, &x.inner).map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (x, group_size, p=0.1, seed=42))]
fn py_grouped_dropout(x: &PyTensor, group_size: usize, p: f32, seed: u64) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: grouped_dropout(&ctx, &x.inner, group_size, p, seed).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (emissions, transitions, init_scores, t_len, num_states, mode="logsumexp"))]
fn py_log_semiring_dp_scan(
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
fn py_msa2_softmax_pool_keys_fwd(
    k_idx: &PyTensor,
    probe_q: &PyTensor,
    win_c: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: msa2_softmax_pool_keys_fwd(&ctx, &k_idx.inner, &probe_q.inner, win_c)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (shape, low=0.0, high=1.0, seed=42))]
fn py_rand_uniform_philox(shape: Vec<i64>, low: f32, high: f32, seed: u64) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let key = PhiloxKey::from_seed_domain(seed, RngDomain::WEIGHT_INIT);
    Ok(PyTensor {
        inner: rand_uniform_philox(&ctx, &shape, key, low, high).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (shape, mean=0.0, std=1.0, seed=42))]
fn py_randn_philox(shape: Vec<i64>, mean: f32, std: f32, seed: u64) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let key = PhiloxKey::from_seed_domain(seed, RngDomain::WEIGHT_INIT);
    Ok(PyTensor {
        inner: randn_philox(&ctx, &shape, key, mean, std).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (probs, seed=42))]
fn py_sample_categorical_probs_f64(probs: Vec<f64>, seed: u64) -> Option<usize> {
    let mut rng = PhiloxRng::from_seed(seed, RngDomain::TOKEN_SAMPLE);
    sample_categorical_probs_f64(&probs, &mut rng)
}

#[pyfunction]
#[pyo3(signature = (logits, temperature=1.0, forbidden_token=None, seed=42))]
fn py_sample_gumbel_max_logits(
    logits: Vec<f32>,
    temperature: f32,
    forbidden_token: Option<u32>,
    seed: u64,
) -> PyResult<(u32, f32)> {
    let key = PhiloxKey::from_seed_domain(seed, RngDomain::TOKEN_SAMPLE);
    sample_gumbel_max_logits(&logits, temperature, forbidden_token, key).map_err(compute_err)
}

// ============================================================================
// Wave 7 Batch 7B: Granular Fwd/MultiBranch/MSA2/SNN/RNG/Utility/Bwd/Optim Ops
// ============================================================================

#[pyfunction(name = "avg_pool_keys_fwd")]
fn py_avg_pool_keys_fwd(keys: &PyTensor, win: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: avg_pool_keys_fwd(&ctx, &keys.inner, win).map_err(compute_err)? })
}

#[pyfunction(name = "concat_last_dim_2d_fwd")]
fn py_concat_last_dim_2d_fwd(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: concat_last_dim_2d_fwd(&ctx, &a.inner, &b.inner).map_err(compute_err)? })
}

#[pyfunction(name = "row_sigmoid_scale_fwd")]
fn py_row_sigmoid_scale_fwd(x: &PyTensor, g_logits: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: row_sigmoid_scale_fwd(&ctx, &x.inner, &g_logits.inner).map_err(compute_err)? })
}

#[pyfunction(name = "multi_branch_init_fwd")]
fn py_multi_branch_init_fwd(x_2d: &PyTensor, n_branches: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: multi_branch_init_fwd(&ctx, &x_2d.inner, n_branches).map_err(compute_err)? })
}

#[pyfunction(name = "multi_branch_reduce_fwd")]
fn py_multi_branch_reduce_fwd(streams: &PyTensor, weights: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: multi_branch_reduce_fwd(&ctx, &streams.inner, &weights.inner).map_err(compute_err)? })
}

#[pyfunction(name = "gated_residual_mix_fwd")]
fn py_gated_residual_mix_fwd(
    streams: &PyTensor,
    sublayer_2d: &PyTensor,
    gate_logits: &PyTensor,
    base_h: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: gated_residual_mix_fwd(&ctx, &streams.inner, &sublayer_2d.inner, &gate_logits.inner, &base_h.inner)
            .map_err(compute_err)?,
    })
}

#[pyfunction(name = "mhc_branch_mix_fwd")]
fn py_mhc_branch_mix_fwd(
    streams: &PyTensor,
    sub_out: &PyTensor,
    h_mat: &PyTensor,
    beta_post: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: mhc_branch_mix_fwd(&ctx, &streams.inner, &sub_out.inner, &h_mat.inner, &beta_post.inner)
            .map_err(compute_err)?,
    })
}

#[pyfunction(name = "pack_spikes_bitpacked1")]
fn py_pack_spikes_bitpacked1(spikes: Vec<f32>, rows: usize, cols: usize) -> PyResult<Vec<u64>> {
    pack_spikes_bitpacked1(&spikes, rows, cols).map_err(compute_err)
}

#[pyfunction(name = "unpack_spikes_bitpacked1")]
fn py_unpack_spikes_bitpacked1(packed: Vec<u64>, rows: usize, cols: usize) -> PyResult<Vec<f32>> {
    unpack_spikes_bitpacked1(&packed, rows, cols).map_err(compute_err)
}

#[pyfunction(name = "lif_step_ex")]
#[pyo3(signature = (x, v_prev, beta_per_neuron, threshold_per_neuron, reset_mode="subtract"))]
fn py_lif_step_ex(
    x: &PyTensor,
    v_prev: &PyTensor,
    beta_per_neuron: Vec<f32>,
    threshold_per_neuron: Vec<f32>,
    reset_mode: &str,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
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
fn py_gcn_aggregate(
    x: &PyTensor,
    edge_src: &PyTensor,
    edge_dst: &PyTensor,
    edge_weight: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: gcn_aggregate(&ctx, &x.inner, &edge_src.inner, &edge_dst.inner, &edge_weight.inner)
            .map_err(compute_err)?,
    })
}

#[pyfunction(name = "pack_msa2_score_block_u32")]
fn py_pack_msa2_score_block_u32(score: f32, block_id: u16) -> u32 {
    pack_msa2_score_block_u32(score, block_id)
}

#[pyfunction(name = "unpack_msa2_block_id")]
fn py_unpack_msa2_block_id(packed: u32) -> u16 {
    unpack_msa2_block_id(packed)
}

#[pyfunction(name = "make_window")]
fn py_make_window(kind: &str, win_length: usize) -> PyResult<Vec<f64>> {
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
fn py_zero_f32(dst: &mut PyTensor) -> PyResult<()> {
    let ctx = cpu_ctx()?;
    zero_f32(&ctx, &mut dst.inner).map_err(compute_err)
}

#[pyfunction(name = "scale_inplace_f32")]
fn py_scale_inplace_f32(dst: &mut PyTensor, scale: f32) -> PyResult<()> {
    let ctx = cpu_ctx()?;
    scale_inplace_f32(&ctx, &mut dst.inner, scale).map_err(compute_err)
}

#[pyfunction(name = "unscale_and_check_finite")]
fn py_unscale_and_check_finite(grad: &mut PyTensor, inv_scale: f32) -> PyResult<bool> {
    let ctx = cpu_ctx()?;
    unscale_and_check_finite(&ctx, &mut grad.inner, inv_scale).map_err(compute_err)
}

#[pyfunction(name = "unbroadcast_grad")]
fn py_unbroadcast_grad(grad: &PyTensor, target_dims: Vec<i64>) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: unbroadcast_grad(&ctx, &grad.inner, &target_dims).map_err(compute_err)? })
}

#[pyfunction(name = "rand_like")]
#[pyo3(signature = (template, seed=42))]
fn py_rand_like(template: &PyTensor, seed: u64) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let mut g = Generator::manual_seed(seed);
    Ok(PyTensor { inner: rand_like(&ctx, &template.inner, GeneratorArg::Single(&mut g)).map_err(compute_err)? })
}

#[pyfunction(name = "randn_like")]
#[pyo3(signature = (template, seed=42))]
fn py_randn_like(template: &PyTensor, seed: u64) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let mut g = Generator::manual_seed(seed);
    Ok(PyTensor { inner: randn_like(&ctx, &template.inner, GeneratorArg::Single(&mut g)).map_err(compute_err)? })
}

#[pyfunction(name = "rand_rademacher_philox")]
#[pyo3(signature = (shape, seed=42))]
fn py_rand_rademacher_philox(shape: Vec<i64>, seed: u64) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let key = PhiloxKey::from_seed_domain(seed, RngDomain::SKETCH_LINALG);
    Ok(PyTensor { inner: rand_rademacher_philox(&ctx, &shape, key).map_err(compute_err)? })
}

#[pyfunction(name = "randint_vec")]
#[pyo3(signature = (low, high, count, seed=42))]
fn py_randint_vec(low: i64, high: i64, count: usize, seed: u64) -> PyResult<Vec<i64>> {
    let mut g = Generator::manual_seed(seed);
    randint_vec(low, high, count, &mut g).map_err(compute_err)
}

#[pyfunction(name = "sample_lossless_residual_f64")]
#[pyo3(signature = (target_probs, rejected_tok, rejected_q, draft_dist=None, seed=42))]
fn py_sample_lossless_residual_f64(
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
fn py_resolve_compute_dispatch() -> PyResult<(String, String)> {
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
fn py_activation_bwd(dy: &PyTensor, x: &PyTensor, kind: &str, alpha: f32) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let op = parse_activation(kind, alpha)?;
    Ok(PyTensor { inner: activation_bwd(&ctx, &dy.inner, &x.inner, op).map_err(compute_err)? })
}

#[pyfunction(name = "unary_math_bwd")]
#[pyo3(signature = (dy, x, op, p1=0.0, p2=1.0))]
fn py_unary_math_bwd(dy: &PyTensor, x: &PyTensor, op: &str, p1: f32, p2: f32) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let uo = parse_unary_op(op, p1, p2)?;
    Ok(PyTensor { inner: unary_math_bwd(&ctx, &dy.inner, &x.inner, uo).map_err(compute_err)? })
}

#[pyfunction(name = "binary_broadcast_bwd")]
fn py_binary_broadcast_bwd(dy: &PyTensor, a: &PyTensor, b: &PyTensor, op: &str) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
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
fn py_softmax_bwd(dy: &PyTensor, y: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: softmax_bwd(&ctx, &dy.inner, &y.inner).map_err(compute_err)? })
}

#[pyfunction(name = "log_softmax_bwd")]
fn py_log_softmax_bwd(dy: &PyTensor, y: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: log_softmax_bwd(&ctx, &dy.inner, &y.inner).map_err(compute_err)? })
}

#[pyfunction(name = "logsumexp_dim_bwd")]
fn py_logsumexp_dim_bwd(dy: &PyTensor, x: &PyTensor, lse: &PyTensor, dim: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: logsumexp_dim_bwd(&ctx, &dy.inner, &x.inner, &lse.inner, dim).map_err(compute_err)? })
}

#[pyfunction(name = "rmsnorm_bwd")]
fn py_rmsnorm_bwd(dy: &PyTensor, x: &PyTensor, weight: &PyTensor, rstd: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dx, dw) = rmsnorm_bwd(&ctx, &dy.inner, &x.inner, &weight.inner, &rstd.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dw }))
}

#[pyfunction(name = "layernorm_bwd")]
fn py_layernorm_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    gamma: &PyTensor,
    mean: &PyTensor,
    rstd: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dx, dg, db) = layernorm_bwd(&ctx, &dy.inner, &x.inner, &gamma.inner, &mean.inner, &rstd.inner)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dg }, PyTensor { inner: db }))
}

#[pyfunction(name = "swiglu_bwd")]
fn py_swiglu_bwd(dy: &PyTensor, gate: &PyTensor, up: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dg, du) = swiglu_bwd(&ctx, &dy.inner, &gate.inner, &up.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: dg }, PyTensor { inner: du }))
}

#[pyfunction(name = "geglu_bwd")]
fn py_geglu_bwd(dy: &PyTensor, gate: &PyTensor, up: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dg, du) = geglu_bwd(&ctx, &dy.inner, &gate.inner, &up.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: dg }, PyTensor { inner: du }))
}

#[pyfunction(name = "prelu_bwd")]
fn py_prelu_bwd(dy: &PyTensor, x: &PyTensor, weight: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dx, dw) = prelu_bwd(&ctx, &dy.inner, &x.inner, &weight.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dw }))
}

#[pyfunction(name = "bias_bwd")]
fn py_bias_bwd(dy: &PyTensor, axis: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: bias_bwd(&ctx, &dy.inner, axis).map_err(compute_err)? })
}

#[pyfunction(name = "rope_bwd")]
#[pyo3(signature = (dy, theta=10000.0, pos_offset=0))]
fn py_rope_bwd(dy: &PyTensor, theta: f32, pos_offset: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: rope_bwd(&ctx, &dy.inner, theta, pos_offset).map_err(compute_err)? })
}

#[pyfunction(name = "sum_mean_dim_bwd")]
#[pyo3(signature = (dy, in_dims, dim, is_mean=false))]
fn py_sum_mean_dim_bwd(dy: &PyTensor, in_dims: Vec<i64>, dim: usize, is_mean: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: sum_mean_dim_bwd(&ctx, &dy.inner, &in_dims, dim, is_mean).map_err(compute_err)? })
}

#[pyfunction(name = "var_dim_bwd")]
#[pyo3(signature = (dy, x, dim, unbiased=true))]
fn py_var_dim_bwd(dy: &PyTensor, x: &PyTensor, dim: usize, unbiased: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: var_dim_bwd(&ctx, &dy.inner, &x.inner, dim, unbiased).map_err(compute_err)? })
}

#[pyfunction(name = "max_min_dim_bwd")]
fn py_max_min_dim_bwd(dy: &PyTensor, indices: &PyTensor, in_dims: Vec<i64>, dim: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: max_min_dim_bwd(&ctx, &dy.inner, &indices.inner, &in_dims, dim).map_err(compute_err)? })
}

#[pyfunction(name = "slice_dim_bwd")]
fn py_slice_dim_bwd(dy: &PyTensor, in_dims: Vec<i64>, dim: usize, start: usize, end: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: slice_dim_bwd(&ctx, &dy.inner, &in_dims, dim, start, end).map_err(compute_err)? })
}

#[pyfunction(name = "index_select_bwd")]
fn py_index_select_bwd(dy: &PyTensor, indices: &PyTensor, in_dims: Vec<i64>, dim: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor { inner: index_select_bwd(&ctx, &dy.inner, &indices.inner, &in_dims, dim).map_err(compute_err)? })
}

#[pyfunction(name = "where_select_bwd")]
fn py_where_select_bwd(dy: &PyTensor, mask: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dx, dy_in) = where_select_bwd(&ctx, &dy.inner, &mask.inner).map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dy_in }))
}

#[pyfunction(name = "ssm_scan_bwd")]
fn py_ssm_scan_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    a: &PyTensor,
    b_in: &PyTensor,
    c_out: &PyTensor,
    h_states: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dx, da, db, dc) = ssm_scan_bwd(&ctx, &dy.inner, &x.inner, &a.inner, &b_in.inner, &c_out.inner, &h_states.inner)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: da }, PyTensor { inner: db }, PyTensor { inner: dc }))
}

// Stateless fused optimizer step kernels
#[pyfunction(name = "sgd_fused_step")]
#[pyo3(signature = (param, grad, vel, lr, momentum=0.0, dampening=0.0, weight_decay=0.0, nesterov=false, step=1))]
#[allow(clippy::too_many_arguments)]
fn py_sgd_fused_step(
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
    let ctx = cpu_ctx()?;
    sgd_fused_step(&ctx, &mut param.inner, &grad.inner, &mut vel.inner, lr, momentum, dampening, weight_decay, nesterov, step)
        .map_err(compute_err)
}

#[pyfunction(name = "adamw_step")]
#[pyo3(signature = (param, grad, m, v, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, step=1))]
#[allow(clippy::too_many_arguments)]
fn py_adamw_step(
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
    let ctx = cpu_ctx()?;
    adamw_step(&ctx, &mut param.inner, &grad.inner, &mut m.inner, &mut v.inner, lr, beta1, beta2, eps, weight_decay, step)
        .map_err(compute_err)
}

#[pyfunction(name = "lion_fused_step")]
#[pyo3(signature = (param, grad, m, lr, beta1=0.9, beta2=0.99, weight_decay=0.0))]
#[allow(clippy::too_many_arguments)]
fn py_lion_fused_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    m: &mut PyTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
) -> PyResult<()> {
    let ctx = cpu_ctx()?;
    lion_fused_step(&ctx, &mut param.inner, &grad.inner, &mut m.inner, lr, beta1, beta2, weight_decay)
        .map_err(compute_err)
}

#[pyfunction(name = "matmul_typed")]
#[pyo3(signature = (a, b, trans_b=false))]
fn py_matmul_typed(a: &PyTensor, b: &PyTensor, trans_b: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: synop_compute::matmul_typed(&ctx, &a.inner, &b.inner, trans_b).map_err(compute_err)?,
    })
}

#[pyfunction(name = "copy_back_inplace")]
fn py_copy_back_inplace(src: &PyTensor, dst: &mut PyTensor) -> PyResult<()> {
    let ctx = cpu_ctx()?;
    synop_compute::copy_back_inplace(&ctx, &src.inner, &ctx, &mut dst.inner).map_err(compute_err)
}

#[pyfunction(name = "i32_tensor_from_slice")]
fn py_i32_tensor_from_slice(shape: Vec<i64>, data: Vec<i32>) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: synop_compute::i32_tensor_from_slice(&ctx, &shape, &data).map_err(compute_err)?,
    })
}

#[pyfunction(name = "msa2_exp_free_block_score_topk")]
fn py_msa2_exp_free_block_score_topk(
    q_idx: &PyTensor,
    k_comp: &PyTensor,
    block_tokens: usize,
    compress_ratio: usize,
    top_k: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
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
fn py_msa2_shared_lse_window_kl_loss(
    q_main: &PyTensor,
    kv_shared: &PyTensor,
    q_idx: &PyTensor,
    k_comp: &PyTensor,
    topk_blocks: &PyTensor,
    block_tokens: usize,
    compress_ratio: usize,
) -> PyResult<(f32, f32)> {
    let ctx = cpu_ctx()?;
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

#[pyfunction(name = "sdpa_bwd")]
#[pyo3(signature = (do_t, q, k, v, o, lse, is_causal=false))]
#[allow(clippy::too_many_arguments)]
fn py_sdpa_bwd(
    do_t: &PyTensor,
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    o: &PyTensor,
    lse: &PyTensor,
    is_causal: bool,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dq, dk, dv) =
        synop_compute::sdpa_bwd(&ctx, &do_t.inner, &q.inner, &k.inner, &v.inner, &o.inner, &lse.inner, is_causal)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: dq }, PyTensor { inner: dk }, PyTensor { inner: dv }))
}

#[pyfunction(name = "embedding_bwd")]
fn py_embedding_bwd(dout: &PyTensor, ids: &PyTensor, vocab: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: synop_compute::embedding_bwd(&ctx, &dout.inner, &ids.inner, vocab).map_err(compute_err)?,
    })
}

#[pyfunction(name = "groupnorm_bwd")]
fn py_groupnorm_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    gamma: &PyTensor,
    mean: &PyTensor,
    rstd: &PyTensor,
    num_groups: usize,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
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
fn py_conv1d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w: &PyTensor,
    has_bias: bool,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = cpu_ctx()?;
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
fn py_conv2d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w: &PyTensor,
    has_bias: bool,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = cpu_ctx()?;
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
fn py_lif_step_bwd(
    dspikes: &PyTensor,
    dv_next: &PyTensor,
    v_pre: &PyTensor,
    beta: f32,
    threshold: f32,
    surrogate_alpha: f32,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dx, dvp) = synop_compute::lif_step_bwd(
        &ctx, &dspikes.inner, &dv_next.inner, &v_pre.inner, beta, threshold, surrogate_alpha,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dvp }))
}

#[pyfunction(name = "eligibility_trace_update")]
#[allow(clippy::too_many_arguments)]
fn py_eligibility_trace_update(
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
fn py_adam_fused_step(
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
    let ctx = cpu_ctx()?;
    synop_compute::adam_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut m.inner, &mut v.inner, None,
        lr, beta1, beta2, eps, weight_decay, decoupled_wd, step,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "rmsprop_fused_step")]
#[pyo3(signature = (param, grad, v, buf, g_avg, lr, alpha=0.99, eps=1e-8, weight_decay=0.0, momentum=0.0, centered=false))]
#[allow(clippy::too_many_arguments)]
fn py_rmsprop_fused_step(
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
    let ctx = cpu_ctx()?;
    synop_compute::rmsprop_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut v.inner, &mut buf.inner, &mut g_avg.inner,
        lr, alpha, eps, weight_decay, momentum, centered,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "adagrad_fused_step")]
#[pyo3(signature = (param, grad, sum_sq, lr, lr_decay=0.0, weight_decay=0.0, eps=1e-10, step=1))]
#[allow(clippy::too_many_arguments)]
fn py_adagrad_fused_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    sum_sq: &mut PyTensor,
    lr: f32,
    lr_decay: f32,
    weight_decay: f32,
    eps: f32,
    step: u32,
) -> PyResult<()> {
    let ctx = cpu_ctx()?;
    synop_compute::adagrad_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut sum_sq.inner, lr, lr_decay, weight_decay, eps, step,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "adadelta_fused_step")]
#[pyo3(signature = (param, grad, sq_avg, acc_delta, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0.0))]
#[allow(clippy::too_many_arguments)]
fn py_adadelta_fused_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    sq_avg: &mut PyTensor,
    acc_delta: &mut PyTensor,
    lr: f32,
    rho: f32,
    eps: f32,
    weight_decay: f32,
) -> PyResult<()> {
    let ctx = cpu_ctx()?;
    synop_compute::adadelta_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut sq_avg.inner, &mut acc_delta.inner, lr, rho, eps, weight_decay,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "nadam_fused_step")]
#[pyo3(signature = (param, grad, m, v, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, mu_t=0.9, mu_next=0.9, prod_mu_t=0.9, prod_mu_next=0.81, step=1))]
#[allow(clippy::too_many_arguments)]
fn py_nadam_fused_step(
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
    let ctx = cpu_ctx()?;
    synop_compute::nadam_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut m.inner, &mut v.inner,
        lr, beta1, beta2, eps, weight_decay, mu_t, mu_next, prod_mu_t, prod_mu_next, step,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "radam_fused_step")]
#[pyo3(signature = (param, grad, m, v, lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, step=1))]
#[allow(clippy::too_many_arguments)]
fn py_radam_fused_step(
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
    let ctx = cpu_ctx()?;
    synop_compute::radam_fused_step(
        &ctx, &mut param.inner, &grad.inner, &mut m.inner, &mut v.inner,
        lr, beta1, beta2, eps, weight_decay, step,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "adafactor_step")]
#[pyo3(signature = (param, grad, v_row, lr, beta2_t=0.8, eps1=1e-30, clip_threshold=1.0, weight_decay=0.0))]
#[allow(clippy::too_many_arguments)]
fn py_adafactor_step(
    param: &mut PyTensor,
    grad: &PyTensor,
    v_row: &mut PyTensor,
    lr: f32,
    beta2_t: f32,
    eps1: f32,
    clip_threshold: f32,
    weight_decay: f32,
) -> PyResult<()> {
    let ctx = cpu_ctx()?;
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
fn py_conv3d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w: &PyTensor,
    has_bias: bool,
    stride: [usize; 3],
    padding: [usize; 3],
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = cpu_ctx()?;
    let (dx, dw, db) = synop_compute::conv3d_bwd(&ctx, &dy.inner, &x.inner, &w.inner, has_bias, stride, padding)
        .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dw }, db.map(|inner| PyTensor { inner })))
}

#[pyfunction(name = "conv_transpose2d_bwd")]
#[pyo3(signature = (dy, x, w, has_bias=false, stride=[1, 1], padding=[0, 0]))]
fn py_conv_transpose2d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w: &PyTensor,
    has_bias: bool,
    stride: [usize; 2],
    padding: [usize; 2],
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = cpu_ctx()?;
    let (dx, dw, db) =
        synop_compute::conv_transpose2d_bwd(&ctx, &dy.inner, &x.inner, &w.inner, has_bias, stride, padding)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dw }, db.map(|inner| PyTensor { inner })))
}

#[pyfunction(name = "deform_conv2d_bwd")]
#[pyo3(signature = (dy, x, w, offset, mask, stride=[1, 1], padding=[0, 0]))]
#[allow(clippy::too_many_arguments)]
fn py_deform_conv2d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w: &PyTensor,
    offset: &PyTensor,
    mask: &PyTensor,
    stride: [usize; 2],
    padding: [usize; 2],
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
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
fn py_batchnorm2d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    gamma: &PyTensor,
    save_mean: &PyTensor,
    save_rstd: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dx, dg, db) = synop_compute::batchnorm2d_bwd(
        &ctx, &dy.inner, &x.inner, &gamma.inner, &save_mean.inner, &save_rstd.inner,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dg }, PyTensor { inner: db }))
}

#[pyfunction(name = "max_pool2d_bwd")]
fn py_max_pool2d_bwd(dy: &PyTensor, argmax: &PyTensor, in_dims: Vec<i64>) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: synop_compute::max_pool2d_bwd(&ctx, &dy.inner, &argmax.inner, &in_dims).map_err(compute_err)?,
    })
}

#[pyfunction(name = "avg_pool2d_bwd")]
#[pyo3(signature = (dy, kernel, stride, padding, in_dims))]
fn py_avg_pool2d_bwd(
    dy: &PyTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    in_dims: Vec<i64>,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: synop_compute::avg_pool2d_bwd(&ctx, &dy.inner, kernel, stride, padding, &in_dims)
            .map_err(compute_err)?,
    })
}

#[pyfunction(name = "adaptive_avg_pool2d_bwd")]
fn py_adaptive_avg_pool2d_bwd(dy: &PyTensor, in_dims: Vec<i64>) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: synop_compute::adaptive_avg_pool2d_bwd(&ctx, &dy.inner, &in_dims).map_err(compute_err)?,
    })
}

#[pyfunction(name = "interpolate_2d_bwd")]
#[pyo3(signature = (dy, in_dims, mode="bilinear", align_corners=false))]
fn py_interpolate_2d_bwd(
    dy: &PyTensor,
    in_dims: Vec<i64>,
    mode: &str,
    align_corners: bool,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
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
fn py_pad_2d_bwd(
    dy: &PyTensor,
    in_dims: Vec<i64>,
    pad: [usize; 4],
    mode: &str,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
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
fn py_spectral_conv1d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w_real: &PyTensor,
    w_imag: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dx, dwr, dwi) =
        synop_compute::spectral_conv1d_bwd(&ctx, &dy.inner, &x.inner, &w_real.inner, &w_imag.inner)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dwr }, PyTensor { inner: dwi }))
}

#[pyfunction(name = "spectral_conv2d_bwd")]
fn py_spectral_conv2d_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    w_re: &PyTensor,
    w_im: &PyTensor,
    modes_h: usize,
    modes_w: usize,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dx, dwr, dwi) = synop_compute::spectral_conv2d_bwd(
        &ctx, &dy.inner, &x.inner, &w_re.inner, &w_im.inner, modes_h, modes_w,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dwr }, PyTensor { inner: dwi }))
}

#[pyfunction(name = "e3_cg_tp_bwd")]
fn py_e3_cg_tp_bwd(
    dy: &PyTensor,
    x: &PyTensor,
    y_sh: &PyTensor,
    w: &PyTensor,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dx, dysh, dw) =
        synop_compute::e3_cg_tp_bwd(&ctx, &dy.inner, &x.inner, &y_sh.inner, &w.inner)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: dx }, PyTensor { inner: dysh }, PyTensor { inner: dw }))
}

#[pyfunction(name = "gcn_aggregate_bwd")]
fn py_gcn_aggregate_bwd(
    dout: &PyTensor,
    edge_src: &PyTensor,
    edge_dst: &PyTensor,
    edge_weight: &PyTensor,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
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
fn py_lif_step_ex_bwd(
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
    let ctx = cpu_ctx()?;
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
fn py_aelif_step_bwd(
    d_spikes: &PyTensor,
    d_v_next: &PyTensor,
    d_w_next: &PyTensor,
    v_prev: &PyTensor,
    v_pre: &PyTensor,
    preset: &str,
    surrogate: &str,
    surrogate_alpha: f32,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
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
fn py_parallel_associative_scan_bwd(
    a: &PyTensor,
    h: &PyTensor,
    dh: &PyTensor,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (da, db) =
        synop_compute::parallel_associative_scan_bwd(&ctx, &a.inner, &h.inner, &dh.inner)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: da }, PyTensor { inner: db }))
}

#[pyfunction(name = "sdpa_cached")]
#[pyo3(signature = (q, k_cache, v_cache, valid_kv_len, is_causal=true))]
fn py_sdpa_cached(
    q: &PyTensor,
    k_cache: &PyTensor,
    v_cache: &PyTensor,
    valid_kv_len: usize,
    is_causal: bool,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (o, lse) =
        synop_compute::sdpa_cached(&ctx, &q.inner, &k_cache.inner, &v_cache.inner, valid_kv_len, is_causal)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction(name = "flash_attn_varlen")]
#[pyo3(signature = (q, k, v, cu_seqlens_q, cu_seqlens_k, scale, is_causal=true, sliding_window=None, logit_softcap=None))]
#[allow(clippy::too_many_arguments)]
fn py_flash_attn_varlen(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    cu_seqlens_q: &PyTensor,
    cu_seqlens_k: &PyTensor,
    scale: f32,
    is_causal: bool,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let params = synop_compute::VarlenFlashAttnParams {
        scale,
        is_causal,
        sliding_window,
        logit_softcap,
    };
    let (o, lse) = synop_compute::flash_attn_varlen(
        &ctx, &q.inner, &k.inner, &v.inner, &cu_seqlens_q.inner, &cu_seqlens_k.inner, &params,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction(name = "flash_attn_dispatch")]
#[pyo3(signature = (q, k, v, scale, is_causal=false, sliding_window=None, logit_softcap=None))]
#[allow(clippy::too_many_arguments)]
fn py_flash_attn_dispatch<'py>(
    py: Python<'py>,
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    scale: f32,
    is_causal: bool,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
) -> PyResult<(PyTensor, PyTensor, Bound<'py, PyDict>)> {
    let ctx = cpu_ctx()?;
    let desc = synop_compute::FlashAttnCallDesc {
        q: &q.inner,
        k: &k.inner,
        v: &v.inner,
        is_causal,
        scale,
        sliding_window,
        logit_softcap,
        requested_version: None,
    };
    let (o, lse, rec): (_, _, synop_compute::FlashAttnExecReceipt) =
        synop_compute::flash_attn_dispatch(&ctx, &desc).map_err(compute_err)?;
    let d = PyDict::new(py);
    d.set_item("selected_version", format!("{:?}", rec.version))?;
    d.set_item("provider_name", rec.backend_name)?;
    d.set_item("arch_family", format!("{:?}", rec.arch_family))?;
    d.set_item("sm_arch", rec.sm_arch)?;
    d.set_item("used_external_port", rec.used_external_port)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }, d))
}

#[pyfunction(name = "linear_attention_recurrence")]
#[pyo3(signature = (q, k, v, alpha, beta, mode="additive", k_erase=None, init_state=None))]
#[allow(clippy::too_many_arguments)]
fn py_linear_attention_recurrence(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    alpha: &PyTensor,
    beta: &PyTensor,
    mode: &str,
    k_erase: Option<&PyTensor>,
    init_state: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let m = match mode.to_ascii_lowercase().as_str() {
        "additive" => synop_compute::LinearAttnRecurrenceMode::Additive,
        "gated_delta" | "delta" => synop_compute::LinearAttnRecurrenceMode::GatedDelta,
        other => return Err(PyValueError::new_err(format!("unknown LinearAttnRecurrenceMode '{other}'"))),
    };
    let (o, st) = synop_compute::linear_attention_recurrence(
        &ctx,
        &q.inner,
        &k.inner,
        k_erase.map(|t| &t.inner),
        &v.inner,
        &alpha.inner,
        &beta.inner,
        init_state.map(|t| &t.inner),
        m,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: st }))
}

#[pyfunction(name = "paged_kv_scatter")]
#[pyo3(signature = (k_new, v_new, slot_mapping, k_cache, v_cache, mode="f32"))]
fn py_paged_kv_scatter(
    k_new: &PyTensor,
    v_new: &PyTensor,
    slot_mapping: &PyTensor,
    k_cache: &mut PyTensor,
    v_cache: &mut PyTensor,
    mode: &str,
) -> PyResult<()> {
    let ctx = cpu_ctx()?;
    let km = match mode.to_ascii_lowercase().as_str() {
        "f32" => synop_compute::KvCacheStorageMode::F32,
        "int8" | "int8_per_token" => synop_compute::KvCacheStorageMode::Int8PerToken,
        "fp8" | "fp8_e4m3_per_token" => synop_compute::KvCacheStorageMode::Fp8E4M3PerToken,
        other => return Err(PyValueError::new_err(format!("unknown KvCacheStorageMode '{other}'"))),
    };
    synop_compute::paged_kv_scatter(
        &ctx, &k_new.inner, &v_new.inner, &slot_mapping.inner, &mut k_cache.inner, &mut v_cache.inner,
        None, None, km,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "paged_attention_splitk")]
#[pyo3(signature = (q, k_cache, v_cache, block_tables, context_lens, scale, num_splits=1, mode="f32", sliding_window=None, logit_softcap=None))]
#[allow(clippy::too_many_arguments)]
fn py_paged_attention_splitk(
    q: &PyTensor,
    k_cache: &PyTensor,
    v_cache: &PyTensor,
    block_tables: &PyTensor,
    context_lens: &PyTensor,
    scale: f32,
    num_splits: usize,
    mode: &str,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let kv_mode = match mode.to_ascii_lowercase().as_str() {
        "f32" => synop_compute::KvCacheStorageMode::F32,
        "int8" | "int8_per_token" => synop_compute::KvCacheStorageMode::Int8PerToken,
        "fp8" | "fp8_e4m3_per_token" => synop_compute::KvCacheStorageMode::Fp8E4M3PerToken,
        other => return Err(PyValueError::new_err(format!("unknown KvCacheStorageMode '{other}'"))),
    };
    let params = synop_compute::PagedAttentionParams {
        scale,
        num_splits: num_splits.max(1),
        kv_mode,
        sliding_window,
        logit_softcap,
    };
    let (o, lse) = synop_compute::paged_attention_splitk(
        &ctx, &q.inner, &k_cache.inner, &v_cache.inner, None, None, &block_tables.inner, &context_lens.inner, &params,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction(name = "absorbed_mla_paged_attention")]
fn py_absorbed_mla_paged_attention(
    q_absorbed: &PyTensor,
    c_kv_cache: &PyTensor,
    block_tables: &PyTensor,
    context_lens: &PyTensor,
    scale: f32,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (o, lse) = synop_compute::absorbed_mla_paged_attention(
        &ctx, &q_absorbed.inner, &c_kv_cache.inner, &block_tables.inner, &context_lens.inner, scale,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction(name = "msa2_shared_kv_sparse_attn_fwd")]
fn py_msa2_shared_kv_sparse_attn_fwd(
    q: &PyTensor,
    kv_shared: &PyTensor,
    topk_blocks: &PyTensor,
    d_r: usize,
    block_tokens: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (o, lse) = synop_compute::msa2_shared_kv_sparse_attn_fwd(
        &ctx, &q.inner, &kv_shared.inner, &topk_blocks.inner, d_r, block_tokens,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction(name = "msa2_shared_kv_sparse_attn_bwd")]
#[allow(clippy::too_many_arguments)]
fn py_msa2_shared_kv_sparse_attn_bwd(
    q: &PyTensor,
    kv_shared: &PyTensor,
    out: &PyTensor,
    lse: &PyTensor,
    d_out: &PyTensor,
    topk_blocks: &PyTensor,
    d_r: usize,
    block_tokens: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dq, dkv) = synop_compute::msa2_shared_kv_sparse_attn_bwd(
        &ctx, &q.inner, &kv_shared.inner, &out.inner, &lse.inner, &d_out.inner, &topk_blocks.inner, d_r, block_tokens,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dq }, PyTensor { inner: dkv }))
}

#[pyfunction(name = "magisparse_fragment_attn_fwd")]
fn py_magisparse_fragment_attn_fwd(
    q_local: &PyTensor,
    kv_all: &PyTensor,
    frag_table_i32: Vec<i32>,
    valid_q: usize,
    d_r: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: synop_compute::magisparse_fragment_attn_fwd(
            &ctx, &q_local.inner, &kv_all.inner, &frag_table_i32, valid_q, d_r,
        )
        .map_err(compute_err)?,
    })
}

#[pyfunction(name = "quantized_linear_q4_0")]
fn py_quantized_linear_q4_0(
    x: &PyTensor,
    weight_f32: Vec<f32>,
    out_features: usize,
    in_features: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let qw = synop_compute::QuantizedTensorQ4_0::quantize_from_f32(&ctx, out_features, in_features, &weight_f32)
        .map_err(compute_err)?;
    Ok(PyTensor {
        inner: synop_compute::quantized_linear_q4_0(&ctx, &x.inner, &qw).map_err(compute_err)?,
    })
}

#[pyfunction(name = "sparse_conv3d_rulebook")]
#[pyo3(signature = (coords, feats, weight, kernel_size=[3, 3, 3], bias=None))]
fn py_sparse_conv3d_rulebook(
    coords: Vec<[i32; 4]>,
    feats: &PyTensor,
    weight: &PyTensor,
    kernel_size: [usize; 3],
    bias: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let rb = synop_compute::VoxelRulebook::build(&ctx, &coords, kernel_size).map_err(compute_err)?;
    Ok(PyTensor {
        inner: synop_compute::sparse_conv3d_rulebook(&ctx, &feats.inner, &weight.inner, bias.map(|b| &b.inner), &rb)
            .map_err(compute_err)?,
    })
}

#[pyfunction(name = "sparse_conv3d_rulebook_bwd")]
#[pyo3(signature = (coords, dy, feats, weight, kernel_size=[3, 3, 3], has_bias=false))]
fn py_sparse_conv3d_rulebook_bwd(
    coords: Vec<[i32; 4]>,
    dy: &PyTensor,
    feats: &PyTensor,
    weight: &PyTensor,
    kernel_size: [usize; 3],
    has_bias: bool,
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = cpu_ctx()?;
    let rb = synop_compute::VoxelRulebook::build(&ctx, &coords, kernel_size).map_err(compute_err)?;
    let (df, dw, db) =
        synop_compute::sparse_conv3d_rulebook_bwd(&ctx, &dy.inner, &feats.inner, &weight.inner, has_bias, &rb)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: df }, PyTensor { inner: dw }, db.map(|inner| PyTensor { inner })))
}

#[pyfunction(name = "nerf_volume_render_bwd_tensor")]
#[pyo3(signature = (d_rgb, sigmas, rgbs, deltas, n_rays, n_samples, bg_rgb=[0.0, 0.0, 0.0]))]
#[allow(clippy::too_many_arguments)]
fn py_nerf_volume_render_bwd_tensor(
    d_rgb: &PyTensor,
    sigmas: &PyTensor,
    rgbs: &PyTensor,
    deltas: &PyTensor,
    n_rays: usize,
    n_samples: usize,
    bg_rgb: [f32; 3],
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dsig, drgb) = synop_compute::nerf_volume_render_bwd_tensor(
        &ctx, &d_rgb.inner, &sigmas.inner, &rgbs.inner, &deltas.inner, n_rays, n_samples, bg_rgb,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dsig }, PyTensor { inner: drgb }))
}

#[pyfunction(name = "ball_query_gpu")]
#[allow(clippy::too_many_arguments)]
fn py_ball_query_gpu(
    points: &PyTensor,
    queries: &PyTensor,
    b: usize,
    n: usize,
    m: usize,
    d: usize,
    radius: f32,
    max_samples: usize,
) -> PyResult<Option<PyTensor>> {
    let ctx = cpu_ctx()?;
    let out = synop_compute::ball_query_gpu(&ctx, &points.inner, &queries.inner, b, n, m, d, radius, max_samples)
        .map_err(compute_err)?;
    Ok(out.map(|inner| PyTensor { inner }))
}

#[pyfunction(name = "scatter_sum_gpu")]
fn py_scatter_sum_gpu(src: &PyTensor, index: Vec<i32>, num_nodes: usize) -> PyResult<Option<PyTensor>> {
    let ctx = cpu_ctx()?;
    let out = synop_compute::scatter_sum_gpu(&ctx, &src.inner, &index, num_nodes).map_err(compute_err)?;
    Ok(out.map(|inner| PyTensor { inner }))
}

#[pyfunction(name = "parallel_sum_squares")]
#[pyo3(signature = (values, min_chunk=64))]
fn py_parallel_sum_squares(values: Vec<f32>, min_chunk: usize) -> PyResult<f64> {
    let ctx = synop_compute::shared_cpu_bridge_ctx().map_err(compute_err)?;
    let n = values.len();
    let partials = std::sync::Mutex::new(0.0f64);
    synop_compute::parallel_for_range(n, min_chunk.max(1), |s, e| {
        let loc: f64 = values[s..e].iter().map(|&v| (v as f64) * (v as f64)).sum();
        *partials.lock().unwrap() += loc;
    });
    let partials2 = std::sync::Mutex::new(0.0f64);
    synop_compute::parallel_for_ctx(&ctx, n, min_chunk.max(1), |s, e| {
        let loc: f64 = values[s..e].iter().map(|&v| (v as f64) * (v as f64)).sum();
        *partials2.lock().unwrap() += loc;
    });
    let v1 = *partials.lock().unwrap();
    let v2 = *partials2.lock().unwrap();
    Ok(0.5 * (v1 + v2))
}

#[pyfunction(name = "causal_mask_f32")]
fn py_causal_mask_f32(seq_len: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let m = synop_compute::TypedTensor::<synop_compute::MaskSafe>::causal_mask_f32(&ctx, seq_len)
        .map_err(compute_err)?;
    Ok(PyTensor {
        inner: m.into_dense(),
    })
}

#[pyfunction(name = "softmax_mask_safe")]
fn py_softmax_mask_safe(logits: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let ms = synop_compute::TypedTensor::<synop_compute::Unverified>::from_raw(logits.inner.clone())
        .verify_mask_safe(&ctx, "softmax_mask_safe")
        .map_err(compute_err)?;
    let out = synop_compute::softmax_mask_safe(&ctx, &ms).map_err(compute_err)?;
    Ok(PyTensor {
        inner: out.into_dense(),
    })
}

#[pyfunction(name = "assert_finite")]
#[pyo3(signature = (t, op_name="assert_finite"))]
fn py_assert_finite(t: &PyTensor, op_name: &str) -> PyResult<()> {
    t.inner.assert_finite("assert_finite").map_err(|e| {
        PyRuntimeError::new_err(format!("synop-compute error ({op_name}): {e:?}"))
    })
}

#[pyfunction(name = "compute_kernel_catalog")]
fn py_compute_kernel_catalog<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("flash_attn_tiled_cuda_src_bytes", synop_compute::FLASH_ATTN_TILED_CUDA_SRC.len())?;
    d.set_item("audio_vision_3d_cuda_src_bytes", synop_compute::AUDIO_VISION_3D_CUDA_SRC.len())?;
    // Compile-time anchor remaining compute backend / CUDA / FA3 / FA4 / allocator / RNG symbols
    let _fns = (
        synop_compute::cuda_quant_matmul_f32_native as fn(&_, &_, &_) -> _,
        synop_compute::cuda_fp8_gemm_f32_native as fn(&_, &_, &_, &_, bool) -> _,
        synop_compute::cuda_fp8_tensorcore_gemm_raw as fn(&_, &_, &_, _, _, _, Option<&_>, Option<&_>, bool) -> _,
        synop_compute::cuda_fp8_tensorcore_linear_f32 as fn(&_, &_, &_, &_, bool, f32, bool) -> _,
        synop_compute::cuda_nvfp4_tensorcore_gemm_raw as fn(&_, &_, &_, &_, &_, usize, usize, usize, _, _) -> _,
        synop_compute::flash_attn_fa3_hopper_wgmma_bf16 as fn(&_, &_) -> _,
        synop_compute::flash_attn_fa4_blackwell_tcgen05_bf16 as fn(&_, &_) -> _,
    );
    let _ = _fns;
    let _: Option<(
        synop_compute::BackendCapabilities,
        synop_compute::BroadcastPlan,
        synop_compute::CachingAllocator,
        synop_compute::ComputeResult<()>,
        synop_compute::CpuBackend,
        synop_compute::CudaBackend,
        synop_compute::DeviceNumericStatus,
        synop_compute::DomainDispatchMode,
        synop_compute::DomainRoute,
        synop_compute::DynamicLibFlashAttnPort,
        synop_compute::ExternalFlashAttnCFn,
        synop_compute::Finite,
        synop_compute::FiniteGuardPolicy,
        synop_compute::MaskSafe,
        synop_compute::NumericStatusSnapshot,
        synop_compute::TypedTensor<synop_compute::Finite>,
        synop_compute::TypedTensor<synop_compute::MaskSafe>,
        synop_compute::TypedTensor<synop_compute::Unverified>,
        synop_compute::Unverified,
    )> = None;
    let _typed_ops: (
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::Finite>,
            &synop_compute::TypedTensor<synop_compute::Finite>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::Finite>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::Finite>,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::MaskSafe>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::Finite>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::MaskSafe>>,
        &'static str,
    ) = (
        synop_compute::add_finite,
        synop_compute::apply_additive_mask,
        synop_compute::softmax_mask_safe,
        synop_compute::log_softmax_mask_safe,
        <synop_compute::Finite as synop_compute::NumericState>::NAME,
    );
    let _ = _typed_ops;
    let _: Option<(
        synop_compute::FlashAttnTileConfig,
        synop_compute::GeneratorState,
        synop_compute::PhiloxSampler,
        synop_compute::PooledBuffer,
        synop_compute::ServiceInitMap,
        Box<dyn synop_compute::ComputeBackend>,
        Box<dyn synop_compute::ExternalFlashAttnPort>,
    )> = None;
    Ok(d)
}

pub fn register_compute_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "compute")?;
    m.add_class::<PyGenerator>()?;
    m.add_function(wrap_pyfunction!(py_promote_dtypes, &m)?)?;
    m.add_function(wrap_pyfunction!(py_add, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sub, &m)?)?;
    m.add_function(wrap_pyfunction!(py_mul, &m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul, &m)?)?;
    m.add_function(wrap_pyfunction!(py_softmax, &m)?)?;
    m.add_function(wrap_pyfunction!(py_log_softmax, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rmsnorm, &m)?)?;
    m.add_function(wrap_pyfunction!(py_layernorm, &m)?)?;
    m.add_function(wrap_pyfunction!(py_swiglu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_activation, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unary_math, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sum_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_mean_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_argmax_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cat_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_permute_nd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_resolve_flash_attention_version, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sdpa, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rope, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv1d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv3d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv_transpose2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_max_pool2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_avg_pool2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adaptive_avg_pool2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_groupnorm, &m)?)?;
    m.add_function(wrap_pyfunction!(py_batchnorm2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_geglu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_prelu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_slice_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_stack_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_topk_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cumsum_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_var_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_where_select, &m)?)?;
    m.add_function(wrap_pyfunction!(py_tril_triu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_fft_1d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_fft_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ssm_scan, &m)?)?;
    m.add_function(wrap_pyfunction!(py_parallel_associative_scan, &m)?)?;
    m.add_function(wrap_pyfunction!(py_spectral_conv1d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_spectral_conv2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_spherical_harmonics_l012, &m)?)?;
    m.add_function(wrap_pyfunction!(py_e3_cg_tp, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ttt_linear_inner_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_aelif_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_bitpacked_spike_matmul, &m)?)?;
    m.add_function(wrap_pyfunction!(py_moe_topk_permute, &m)?)?;
    m.add_function(wrap_pyfunction!(py_moe_unpermute_combine, &m)?)?;
    m.add_function(wrap_pyfunction!(py_quant_matmul, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cross_entropy_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_mse_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_huber_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_kl_div_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ctc_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_triplet_margin_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_multinomial_rows, &m)?)?;
    m.add_function(wrap_pyfunction!(py_add_gumbel_noise, &m)?)?;
    m.add_function(wrap_pyfunction!(py_binary_broadcast, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cmp_broadcast, &m)?)?;
    m.add_function(wrap_pyfunction!(py_masked_fill, &m)?)?;
    m.add_function(wrap_pyfunction!(py_logsumexp_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_index_select, &m)?)?;
    m.add_function(wrap_pyfunction!(py_interpolate_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_pad_2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_deform_conv2d, &m)?)?;
    m.add_function(wrap_pyfunction!(py_block_diffusion_attn_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_dlm_token_confidence_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_engram_multihead_lookup_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_engram_context_gate_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_attn_res_depth_mix_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cascade_merge_lse, &m)?)?;
    m.add_function(wrap_pyfunction!(py_l1_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_bce_with_logits_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_nll_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cross_entropy_ex_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_smooth_l1_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cosine_embedding_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_margin_ranking_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_gather_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_scatter_add_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_max_min_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(py_transpose_12, &m)?)?;
    m.add_function(wrap_pyfunction!(py_partial_rope_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_kv_cache_update, &m)?)?;
    m.add_function(wrap_pyfunction!(py_kv_cache_slice, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cast_f32_to_bf16, &m)?)?;
    m.add_function(wrap_pyfunction!(py_cast_bf16_to_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_ex, &m)?)?;
    m.add_function(wrap_pyfunction!(py_l2_norm_sq_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_grouped_dropout, &m)?)?;
    m.add_function(wrap_pyfunction!(py_log_semiring_dp_scan, &m)?)?;
    m.add_function(wrap_pyfunction!(py_msa2_softmax_pool_keys_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rand_uniform_philox, &m)?)?;
    m.add_function(wrap_pyfunction!(py_randn_philox, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_categorical_probs_f64, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_gumbel_max_logits, &m)?)?;
    m.add_function(wrap_pyfunction!(py_avg_pool_keys_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_concat_last_dim_2d_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_row_sigmoid_scale_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_multi_branch_init_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_multi_branch_reduce_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_gated_residual_mix_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_mhc_branch_mix_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_spikes_bitpacked1, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unpack_spikes_bitpacked1, &m)?)?;
    m.add_function(wrap_pyfunction!(py_lif_step_ex, &m)?)?;
    m.add_function(wrap_pyfunction!(py_gcn_aggregate, &m)?)?;
    m.add_function(wrap_pyfunction!(py_pack_msa2_score_block_u32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unpack_msa2_block_id, &m)?)?;
    m.add_function(wrap_pyfunction!(py_make_window, &m)?)?;
    m.add_function(wrap_pyfunction!(py_zero_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_scale_inplace_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unscale_and_check_finite, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unbroadcast_grad, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rand_like, &m)?)?;
    m.add_function(wrap_pyfunction!(py_randn_like, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rand_rademacher_philox, &m)?)?;
    m.add_function(wrap_pyfunction!(py_randint_vec, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_lossless_residual_f64, &m)?)?;
    m.add_function(wrap_pyfunction!(py_resolve_compute_dispatch, &m)?)?;
    m.add_function(wrap_pyfunction!(py_activation_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_unary_math_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_binary_broadcast_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_softmax_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_log_softmax_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_logsumexp_dim_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rmsnorm_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_layernorm_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_swiglu_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_geglu_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_prelu_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_bias_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rope_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sum_mean_dim_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_var_dim_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_max_min_dim_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_slice_dim_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_index_select_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_where_select_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ssm_scan_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sgd_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adamw_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_lion_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_matmul_typed, &m)?)?;
    m.add_function(wrap_pyfunction!(py_copy_back_inplace, &m)?)?;
    m.add_function(wrap_pyfunction!(py_i32_tensor_from_slice, &m)?)?;
    m.add_function(wrap_pyfunction!(py_msa2_exp_free_block_score_topk, &m)?)?;
    m.add_function(wrap_pyfunction!(py_msa2_shared_lse_window_kl_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sdpa_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_embedding_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_groupnorm_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv1d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_lif_step_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_eligibility_trace_update, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adam_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rmsprop_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adagrad_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adadelta_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_nadam_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_radam_fused_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adafactor_step, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv3d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_conv_transpose2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_deform_conv2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_batchnorm2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_max_pool2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_avg_pool2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_adaptive_avg_pool2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_interpolate_2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_pad_2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_spectral_conv1d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_spectral_conv2d_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_e3_cg_tp_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_gcn_aggregate_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_lif_step_ex_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_aelif_step_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_parallel_associative_scan_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sdpa_cached, &m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_varlen, &m)?)?;
    m.add_function(wrap_pyfunction!(py_flash_attn_dispatch, &m)?)?;
    m.add_function(wrap_pyfunction!(py_linear_attention_recurrence, &m)?)?;
    m.add_function(wrap_pyfunction!(py_paged_kv_scatter, &m)?)?;
    m.add_function(wrap_pyfunction!(py_paged_attention_splitk, &m)?)?;
    m.add_function(wrap_pyfunction!(py_absorbed_mla_paged_attention, &m)?)?;
    m.add_function(wrap_pyfunction!(py_msa2_shared_kv_sparse_attn_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_msa2_shared_kv_sparse_attn_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_magisparse_fragment_attn_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_quantized_linear_q4_0, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sparse_conv3d_rulebook, &m)?)?;
    m.add_function(wrap_pyfunction!(py_sparse_conv3d_rulebook_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(py_nerf_volume_render_bwd_tensor, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ball_query_gpu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_scatter_sum_gpu, &m)?)?;
    m.add_function(wrap_pyfunction!(py_parallel_sum_squares, &m)?)?;
    m.add_function(wrap_pyfunction!(py_assert_finite, &m)?)?;
    m.add_function(wrap_pyfunction!(py_causal_mask_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_softmax_mask_safe, &m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_kernel_catalog, &m)?)?;

    for (alias, raw) in [
        ("promote_dtypes", "py_promote_dtypes"),
        ("add", "py_add"),
        ("sub", "py_sub"),
        ("mul", "py_mul"),
        ("matmul", "py_matmul"),
        ("softmax", "py_softmax"),
        ("log_softmax", "py_log_softmax"),
        ("rmsnorm", "py_rmsnorm"),
        ("layernorm", "py_layernorm"),
        ("swiglu", "py_swiglu"),
        ("activation", "py_activation"),
        ("unary_math", "py_unary_math"),
        ("sum_dim", "py_sum_dim"),
        ("mean_dim", "py_mean_dim"),
        ("argmax_dim", "py_argmax_dim"),
        ("cat_dim", "py_cat_dim"),
        ("permute_nd", "py_permute_nd"),
        ("resolve_flash_attention_version", "py_resolve_flash_attention_version"),
        ("sdpa", "py_sdpa"),
        ("rope", "py_rope"),
        ("conv1d", "py_conv1d"),
        ("conv2d", "py_conv2d"),
        ("conv3d", "py_conv3d"),
        ("conv_transpose2d", "py_conv_transpose2d"),
        ("max_pool2d", "py_max_pool2d"),
        ("avg_pool2d", "py_avg_pool2d"),
        ("adaptive_avg_pool2d", "py_adaptive_avg_pool2d"),
        ("groupnorm", "py_groupnorm"),
        ("batchnorm2d", "py_batchnorm2d"),
        ("geglu", "py_geglu"),
        ("prelu", "py_prelu"),
        ("slice_dim", "py_slice_dim"),
        ("stack_dim", "py_stack_dim"),
        ("topk_dim", "py_topk_dim"),
        ("cumsum_dim", "py_cumsum_dim"),
        ("var_dim", "py_var_dim"),
        ("where_select", "py_where_select"),
        ("tril_triu", "py_tril_triu"),
        ("fft_1d", "py_fft_1d"),
        ("fft_2d", "py_fft_2d"),
        ("ssm_scan", "py_ssm_scan"),
        ("parallel_associative_scan", "py_parallel_associative_scan"),
        ("spectral_conv1d", "py_spectral_conv1d"),
        ("spectral_conv2d", "py_spectral_conv2d"),
        ("spherical_harmonics_l012", "py_spherical_harmonics_l012"),
        ("e3_cg_tp", "py_e3_cg_tp"),
        ("ttt_linear_inner_step", "py_ttt_linear_inner_step"),
        ("aelif_step", "py_aelif_step"),
        ("bitpacked_spike_matmul", "py_bitpacked_spike_matmul"),
        ("moe_topk_permute", "py_moe_topk_permute"),
        ("moe_unpermute_combine", "py_moe_unpermute_combine"),
        ("quant_matmul", "py_quant_matmul"),
        ("cross_entropy_fwd_bwd", "py_cross_entropy_fwd_bwd"),
        ("mse_loss_fwd_bwd", "py_mse_loss_fwd_bwd"),
        ("huber_loss_fwd_bwd", "py_huber_loss_fwd_bwd"),
        ("kl_div_fwd_bwd", "py_kl_div_fwd_bwd"),
        ("ctc_loss_fwd_bwd", "py_ctc_loss_fwd_bwd"),
        ("triplet_margin_loss_fwd_bwd", "py_triplet_margin_loss_fwd_bwd"),
        ("multinomial_rows", "py_multinomial_rows"),
        ("add_gumbel_noise", "py_add_gumbel_noise"),
        ("binary_broadcast", "py_binary_broadcast"),
        ("cmp_broadcast", "py_cmp_broadcast"),
        ("masked_fill", "py_masked_fill"),
        ("logsumexp_dim", "py_logsumexp_dim"),
        ("index_select", "py_index_select"),
        ("interpolate_2d", "py_interpolate_2d"),
        ("pad_2d", "py_pad_2d"),
        ("deform_conv2d", "py_deform_conv2d"),
        ("block_diffusion_attn_fwd", "py_block_diffusion_attn_fwd"),
        ("dlm_token_confidence_fwd", "py_dlm_token_confidence_fwd"),
        ("engram_multihead_lookup_fwd", "py_engram_multihead_lookup_fwd"),
        ("engram_context_gate_fwd", "py_engram_context_gate_fwd"),
        ("attn_res_depth_mix_fwd", "py_attn_res_depth_mix_fwd"),
        ("cascade_merge_lse", "py_cascade_merge_lse"),
        ("l1_loss_fwd_bwd", "py_l1_loss_fwd_bwd"),
        ("bce_with_logits_fwd_bwd", "py_bce_with_logits_fwd_bwd"),
        ("nll_loss_fwd_bwd", "py_nll_loss_fwd_bwd"),
        ("cross_entropy_ex_fwd_bwd", "py_cross_entropy_ex_fwd_bwd"),
        ("smooth_l1_loss_fwd_bwd", "py_smooth_l1_loss_fwd_bwd"),
        ("cosine_embedding_loss_fwd_bwd", "py_cosine_embedding_loss_fwd_bwd"),
        ("margin_ranking_loss_fwd_bwd", "py_margin_ranking_loss_fwd_bwd"),
        ("gather_dim", "py_gather_dim"),
        ("scatter_add_dim", "py_scatter_add_dim"),
        ("max_min_dim", "py_max_min_dim"),
        ("transpose_12", "py_transpose_12"),
        ("partial_rope_fwd", "py_partial_rope_fwd"),
        ("kv_cache_update", "py_kv_cache_update"),
        ("kv_cache_slice", "py_kv_cache_slice"),
        ("cast_f32_to_bf16", "py_cast_f32_to_bf16"),
        ("cast_bf16_to_f32", "py_cast_bf16_to_f32"),
        ("matmul_ex", "py_matmul_ex"),
        ("l2_norm_sq_f32", "py_l2_norm_sq_f32"),
        ("grouped_dropout", "py_grouped_dropout"),
        ("log_semiring_dp_scan", "py_log_semiring_dp_scan"),
        ("msa2_softmax_pool_keys_fwd", "py_msa2_softmax_pool_keys_fwd"),
        ("rand_uniform_philox", "py_rand_uniform_philox"),
        ("randn_philox", "py_randn_philox"),
        ("sample_categorical_probs_f64", "py_sample_categorical_probs_f64"),
        ("sample_gumbel_max_logits", "py_sample_gumbel_max_logits"),
    ] {
        m.add(alias, m.getattr(raw)?)?;
    }
    parent.add_submodule(&m)?;
    Ok(())
}
