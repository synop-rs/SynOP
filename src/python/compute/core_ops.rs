use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_compute::{
    Generator, GeneratorArg, MatmulEpilogue, activation, adaptive_avg_pool2d, add, argmax_dim,
    avg_pool2d, batchnorm2d, bernoulli_tensor, cat_dim, conv1d, conv2d, conv3d, conv_transpose2d,
    geglu, groupnorm, layernorm, log_softmax, matmul, matmul_epilogue, max_pool2d, mean_dim, mul,
    permute_nd, prelu, promote_dtypes, rand_tensor, randn_tensor, resolve_flash_attention_version,
    rmsnorm, rope, sdpa, softmax, sub, sum_dim, swiglu, unary_math,
};
use synop_hal::GpuArchProfile;

use crate::python::{PyTensor, ctx_for_py_device, ctx_for_tensor};
use crate::python::foundation::PyDType;

use super::{compute_err, parse_activation, parse_unary_op};

/// Counter-based Philox tensor RNG (`synop_compute::Generator`).
#[pyclass(name = "Generator")]
#[derive(Debug, Clone)]
pub struct PyGenerator {
    pub(super) inner: Generator,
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

    #[pyo3(signature = (shape, device=None))]
    fn rand(
        &mut self,
        shape: Vec<i64>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyTensor> {
        let ctx = ctx_for_py_device(device)?;
        let t = rand_tensor(&ctx, &shape, GeneratorArg::Single(&mut self.inner))
            .map_err(compute_err)?;
        Ok(PyTensor { inner: t })
    }

    #[pyo3(signature = (shape, device=None))]
    fn randn(
        &mut self,
        shape: Vec<i64>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyTensor> {
        let ctx = ctx_for_py_device(device)?;
        let t = randn_tensor(&ctx, &shape, GeneratorArg::Single(&mut self.inner))
            .map_err(compute_err)?;
        Ok(PyTensor { inner: t })
    }

    fn bernoulli(&mut self, probs: &PyTensor) -> PyResult<PyTensor> {
        let ctx = ctx_for_tensor(&probs.inner)?;
        let t = bernoulli_tensor(&ctx, &probs.inner, &mut self.inner).map_err(compute_err)?;
        Ok(PyTensor { inner: t })
    }
}

#[pyfunction]
pub(super) fn py_promote_dtypes(a: &PyDType, b: &PyDType) -> PyResult<PyDType> {
    Ok(PyDType {
        inner: promote_dtypes(a.inner, b.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_add(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&a.inner)?;
    Ok(PyTensor {
        inner: add(&ctx, &a.inner, &b.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_sub(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&a.inner)?;
    Ok(PyTensor {
        inner: sub(&ctx, &a.inner, &b.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_mul(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&a.inner)?;
    Ok(PyTensor {
        inner: mul(&ctx, &a.inner, &b.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (a, b, transpose_b=false))]
pub(super) fn py_matmul(a: &PyTensor, b: &PyTensor, transpose_b: bool) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&a.inner)?;
    Ok(PyTensor {
        inner: matmul(&ctx, &a.inner, &b.inner, transpose_b).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (a, b, transpose_b=false, bias=None, epilogue="none", device=None))]
pub(super) fn py_matmul_epilogue(
    a: &PyTensor,
    b: &PyTensor,
    transpose_b: bool,
    bias: Option<&PyTensor>,
    epilogue: &str,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTensor> {
    let epi = match epilogue.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "default" => MatmulEpilogue::None,
        "relu" => MatmulEpilogue::Relu,
        "gelu" => MatmulEpilogue::Gelu,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown matmul epilogue '{other}' (expected 'none', 'relu', or 'gelu')"
            )));
        }
    };
    let target = match device {
        Some(spec) => ctx_for_py_device(Some(spec))?,
        None => ctx_for_tensor(&a.inner)?,
    };
    let ensure_on_target = |t: &synop_compute::DenseTensor| -> PyResult<synop_compute::DenseTensor> {
        let src_h = t.buffer().device();
        if src_h == target.device_handle() {
            return Ok(t.clone());
        }
        let src_ctx = crate::python::device_ctx(src_h)?;
        t.to_device(&src_ctx, &target).map_err(compute_err)
    };
    let a_dev = ensure_on_target(&a.inner)?;
    let b_dev = ensure_on_target(&b.inner)?;
    let bias_dev = match bias {
        Some(bv) => Some(ensure_on_target(&bv.inner)?),
        None => None,
    };
    let out_dev = matmul_epilogue(
        &target,
        &a_dev,
        &b_dev,
        transpose_b,
        bias_dev.as_ref(),
        epi,
    )
    .map_err(compute_err)?;
    Ok(PyTensor { inner: out_dev })
}

#[pyfunction]
#[pyo3(signature = (a_fp8, b_fp8_t, a_scale=None, b_scale=None, out_dtype="bf16", fast_accum=true))]
pub(super) fn py_matmul_fp8(
    a_fp8: &PyTensor,
    b_fp8_t: &PyTensor,
    a_scale: Option<&PyTensor>,
    b_scale: Option<&PyTensor>,
    out_dtype: &str,
    fast_accum: bool,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&a_fp8.inner)?;
    let out_dt = match out_dtype.trim().to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => synop_dtype::ScalarDType::BF16,
        "f16" | "fp16" | "float16" => synop_dtype::ScalarDType::F16,
        "f32" | "fp32" | "float32" => synop_dtype::ScalarDType::F32,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported matmul_fp8 out_dtype '{other}' (expected 'bf16', 'f16', or 'f32')"
            )));
        }
    };
    let a_dt = match a_fp8.inner.dtype() {
        synop_dtype::ScalarDType::F8E5M2 => synop_dtype::ScalarDType::F8E5M2,
        synop_dtype::ScalarDType::F8E4M3FN | synop_dtype::ScalarDType::U8 => {
            synop_dtype::ScalarDType::F8E4M3FN
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "matmul_fp8 expects 1-byte FP8/U8 input for a_fp8, got {other:?}"
            )));
        }
    };
    let b_dt = match b_fp8_t.inner.dtype() {
        synop_dtype::ScalarDType::F8E5M2 => synop_dtype::ScalarDType::F8E5M2,
        synop_dtype::ScalarDType::F8E4M3FN | synop_dtype::ScalarDType::U8 => {
            synop_dtype::ScalarDType::F8E4M3FN
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "matmul_fp8 expects 1-byte FP8/U8 input for b_fp8_t, got {other:?}"
            )));
        }
    };
    let out_dev = synop_compute::cuda_fp8_tensorcore_gemm_raw(
        &ctx,
        &a_fp8.inner,
        &b_fp8_t.inner,
        a_dt,
        b_dt,
        out_dt,
        a_scale.map(|t| &t.inner),
        b_scale.map(|t| &t.inner),
        fast_accum,
    )
    .map_err(compute_err)?;
    Ok(PyTensor { inner: out_dev })
}

#[pyfunction]
#[pyo3(signature = (a_fp4, b_fp4_t, a_scales, b_scales, m, n, k, out_dtype="bf16", scale_mode="nvfp4"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_matmul_fp4(
    a_fp4: &PyTensor,
    b_fp4_t: &PyTensor,
    a_scales: &PyTensor,
    b_scales: &PyTensor,
    m: usize,
    n: usize,
    k: usize,
    out_dtype: &str,
    scale_mode: &str,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&a_fp4.inner)?;
    let out_dt = match out_dtype.trim().to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => synop_dtype::ScalarDType::BF16,
        "f16" | "fp16" | "float16" => synop_dtype::ScalarDType::F16,
        "f32" | "fp32" | "float32" => synop_dtype::ScalarDType::F32,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported matmul_fp4 out_dtype '{other}' (expected 'bf16', 'f16', or 'f32')"
            )));
        }
    };
    let mode = match scale_mode.trim().to_ascii_lowercase().as_str() {
        "nvfp4" | "vec16_ue4m3" => synop_hal::CublasLtScaleMode::Vec16Ue4m3,
        "mxfp4" | "vec32_ue8m0" => synop_hal::CublasLtScaleMode::Vec32Ue8m0,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported matmul_fp4 scale_mode '{other}' (expected 'nvfp4' or 'mxfp4')"
            )));
        }
    };
    let out_dev = synop_compute::cuda_nvfp4_tensorcore_gemm_raw(
        &ctx,
        &a_fp4.inner,
        &b_fp4_t.inner,
        &a_scales.inner,
        &b_scales.inner,
        m,
        n,
        k,
        out_dt,
        mode,
    )
    .map_err(compute_err)?;
    Ok(PyTensor { inner: out_dev })
}

#[pyfunction]
pub(super) fn py_qkv_split_transpose(
    qkv: &PyTensor,
    b: usize,
    s: usize,
    h: usize,
    d: usize,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&qkv.inner)?;
    let (q, k, v) = synop_compute::ops::qkv_split_transpose(&ctx, &qkv.inner, b, s, h, d)
        .map_err(compute_err)?;
    Ok((
        PyTensor { inner: q },
        PyTensor { inner: k },
        PyTensor { inner: v },
    ))
}

#[pyfunction]
pub(super) fn py_softmax(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: softmax(&ctx, &x.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_log_softmax(x: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: log_softmax(&ctx, &x.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, weight, eps=1e-6))]
pub(super) fn py_rmsnorm(x: &PyTensor, weight: &PyTensor, eps: f32) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let (y, _rstd) = rmsnorm(&ctx, &x.inner, &weight.inner, eps).map_err(compute_err)?;
    Ok(PyTensor { inner: y })
}

#[pyfunction]
#[pyo3(signature = (x, weight=None, bias=None, eps=1e-5))]
pub(super) fn py_layernorm(
    x: &PyTensor,
    weight: Option<&PyTensor>,
    bias: Option<&PyTensor>,
    eps: f32,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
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
pub(super) fn py_swiglu(gate: &PyTensor, up: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&gate.inner)?;
    Ok(PyTensor {
        inner: swiglu(&ctx, &gate.inner, &up.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, kind="silu", alpha=0.01))]
pub(super) fn py_activation(x: &PyTensor, kind: &str, alpha: f32) -> PyResult<PyTensor> {
    let op = parse_activation(kind, alpha)?;
    let ctx = ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: activation(&ctx, &x.inner, op).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, op, p1=0.0, p2=1.0))]
pub(super) fn py_unary_math(x: &PyTensor, op: &str, p1: f32, p2: f32) -> PyResult<PyTensor> {
    let u = parse_unary_op(op, p1, p2)?;
    let ctx = ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: unary_math(&ctx, &x.inner, u).map_err(compute_err)?,
    })
}

pub(super) fn resolve_py_dim(rank: usize, dim: isize) -> PyResult<usize> {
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
pub(super) fn py_sum_dim(x: &PyTensor, dim: isize, keepdim: bool) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let d = resolve_py_dim(x.inner.rank(), dim)?;
    Ok(PyTensor {
        inner: sum_dim(&ctx, &x.inner, d, keepdim).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, dim, keepdim=false))]
pub(super) fn py_mean_dim(x: &PyTensor, dim: isize, keepdim: bool) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let d = resolve_py_dim(x.inner.rank(), dim)?;
    Ok(PyTensor {
        inner: mean_dim(&ctx, &x.inner, d, keepdim).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_argmax_dim(x: &PyTensor, dim: isize) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let d = resolve_py_dim(x.inner.rank(), dim)?;
    Ok(PyTensor {
        inner: argmax_dim(&ctx, &x.inner, d).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_cat_dim(tensors: Vec<PyRef<'_, PyTensor>>, dim: isize) -> PyResult<PyTensor> {
    if tensors.is_empty() {
        return Err(PyValueError::new_err("cat_dim requires at least one tensor"));
    }
    let ctx = ctx_for_tensor(&tensors[0].inner)?;
    let d = resolve_py_dim(tensors[0].inner.rank(), dim)?;
    let refs: Vec<&synop_compute::DenseTensor> = tensors.iter().map(|t| &t.inner).collect();
    Ok(PyTensor {
        inner: cat_dim(&ctx, &refs, d).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_permute_nd(x: &PyTensor, perm: Vec<usize>) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: permute_nd(&ctx, &x.inner, &perm).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_resolve_flash_attention_version(major: u16, minor: u16) -> PyResult<&'static str> {
    let profile = GpuArchProfile::from_cuda_sm(major, minor);
    Ok(resolve_flash_attention_version(&profile, None)
        .map_err(compute_err)?
        .as_str())
}

#[pyfunction]
#[pyo3(signature = (q, k, v, is_causal=false))]
pub(super) fn py_sdpa(q: &PyTensor, k: &PyTensor, v: &PyTensor, is_causal: bool) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&q.inner)?;
    let (o, lse) = sdpa(&ctx, &q.inner, &k.inner, &v.inner, is_causal).map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction]
#[pyo3(signature = (x, theta=10000.0, pos_offset=0))]
pub(super) fn py_rope(x: &PyTensor, theta: f32, pos_offset: usize) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: rope(&ctx, &x.inner, theta, pos_offset).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, w, bias=None, stride=1, padding=0, dilation=1, groups=1))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_conv1d(
    x: &PyTensor,
    w: &PyTensor,
    bias: Option<&PyTensor>,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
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
pub(super) fn py_conv2d(
    x: &PyTensor,
    w: &PyTensor,
    bias: Option<&PyTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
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
pub(super) fn py_conv3d(
    x: &PyTensor,
    w: &PyTensor,
    bias: Option<&PyTensor>,
    stride: [usize; 3],
    padding: [usize; 3],
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out = conv3d(&ctx, &x.inner, &w.inner, bias.map(|b| &b.inner), stride, padding)
        .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, w, bias=None, stride=[1, 1], padding=[0, 0]))]
pub(super) fn py_conv_transpose2d(
    x: &PyTensor,
    w: &PyTensor,
    bias: Option<&PyTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let out =
        conv_transpose2d(&ctx, &x.inner, &w.inner, bias.map(|b| &b.inner), stride, padding)
            .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (x, kernel, stride=None, padding=[0, 0]))]
pub(super) fn py_max_pool2d(
    x: &PyTensor,
    kernel: [usize; 2],
    stride: Option<[usize; 2]>,
    padding: [usize; 2],
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let st = stride.unwrap_or(kernel);
    let (out, argmax) = max_pool2d(&ctx, &x.inner, kernel, st, padding).map_err(compute_err)?;
    Ok((PyTensor { inner: out }, PyTensor { inner: argmax }))
}

#[pyfunction]
#[pyo3(signature = (x, kernel, stride=None, padding=[0, 0]))]
pub(super) fn py_avg_pool2d(
    x: &PyTensor,
    kernel: [usize; 2],
    stride: Option<[usize; 2]>,
    padding: [usize; 2],
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let st = stride.unwrap_or(kernel);
    Ok(PyTensor {
        inner: avg_pool2d(&ctx, &x.inner, kernel, st, padding).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_adaptive_avg_pool2d(x: &PyTensor, out_hw: [usize; 2]) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: adaptive_avg_pool2d(&ctx, &x.inner, out_hw).map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (x, gamma, beta, num_groups, eps=1e-5))]
pub(super) fn py_groupnorm(
    x: &PyTensor,
    gamma: &PyTensor,
    beta: &PyTensor,
    num_groups: usize,
    eps: f32,
) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    let (y, _, _) =
        groupnorm(&ctx, &x.inner, &gamma.inner, &beta.inner, num_groups, eps).map_err(compute_err)?;
    Ok(PyTensor { inner: y })
}

#[pyfunction]
#[pyo3(signature = (x, gamma, beta, running_mean, running_var, is_train=false, momentum=0.1, eps=1e-5))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_batchnorm2d(
    x: &PyTensor,
    gamma: &PyTensor,
    beta: &PyTensor,
    running_mean: &PyTensor,
    running_var: &PyTensor,
    is_train: bool,
    momentum: f32,
    eps: f32,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = ctx_for_tensor(&x.inner)?;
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
pub(super) fn py_geglu(gate: &PyTensor, up: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&gate.inner)?;
    Ok(PyTensor {
        inner: geglu(&ctx, &gate.inner, &up.inner).map_err(compute_err)?,
    })
}

#[pyfunction]
pub(super) fn py_prelu(x: &PyTensor, weight: &PyTensor) -> PyResult<PyTensor> {
    let ctx = ctx_for_tensor(&x.inner)?;
    Ok(PyTensor {
        inner: prelu(&ctx, &x.inner, &weight.inner).map_err(compute_err)?,
    })
}
