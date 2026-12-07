//! Universal Multi-Core CPU Kernels (Forward + Backward) covering standard PyTorch NN domains:
//! - Activations (`ReLU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`), `sub`, `mul`, `add_bias`/`bias_bwd`, stateless Philox `dropout`
//! - Normalizations (`LayerNorm`, `GroupNorm`, pure-functional `BatchNorm2d`)
//! - Vision / Signal (`Conv2d`, `Conv1d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`)
//! - Losses (`MSE`, `L1`, `Huber`, `BCEWithLogits`, `KLDiv`)
//! - Non-LLM Domains (`GcnAggregate` sparse message passing, `LifStep` spiking neuron with FastSigmoid surrogate)

use synop_dtype::{Philox4x32, PhiloxKey};
use synop_hal::CpuDevice;

use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

/// Unified elementwise activation family (18 PyTorch activations) shared across CPU, CUDA & `synop-graph`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActivationOp {
    Relu,
    Gelu,
    Silu,
    Sigmoid,
    Tanh,
    GeluExact,
    LeakyRelu(f32),
    Elu(f32),
    Selu,
    Celu(f32),
    Relu6,
    Hardswish,
    Hardsigmoid,
    Hardtanh(f32, f32),
    Mish,
    Softplus(f32, f32),
    Softsign,
    LogSigmoid,
}

impl ActivationOp {
    /// Returns `(opcode, param1, param2)` for GPU/graph kernel dispatch.
    pub fn tag_and_params(self) -> (u32, f32, f32) {
        match self {
            Self::Relu => (0, 0.0, 0.0),
            Self::Gelu => (1, 0.0, 0.0),
            Self::Silu => (2, 0.0, 0.0),
            Self::Sigmoid => (3, 0.0, 0.0),
            Self::Tanh => (4, 0.0, 0.0),
            Self::GeluExact => (5, 0.0, 0.0),
            Self::LeakyRelu(s) => (6, s, 0.0),
            Self::Elu(a) => (7, a, 0.0),
            Self::Selu => (8, 0.0, 0.0),
            Self::Celu(a) => (9, a, 0.0),
            Self::Relu6 => (10, 0.0, 0.0),
            Self::Hardswish => (11, 0.0, 0.0),
            Self::Hardsigmoid => (12, 0.0, 0.0),
            Self::Hardtanh(lo, hi) => (13, lo, hi),
            Self::Mish => (14, 0.0, 0.0),
            Self::Softplus(beta, thresh) => (15, beta, thresh),
            Self::Softsign => (16, 0.0, 0.0),
            Self::LogSigmoid => (17, 0.0, 0.0),
        }
    }

    pub fn eval_fwd(self, v: f32) -> f32 {
        match self {
            Self::Relu => v.max(0.0),
            Self::Gelu => gelu_fwd(v),
            Self::Silu => v / (1.0 + (-v).exp()),
            Self::Sigmoid => 1.0 / (1.0 + (-v).exp()),
            Self::Tanh => v.tanh(),
            Self::GeluExact => 0.5 * v * (1.0 + erf_f32(v * core::f32::consts::FRAC_1_SQRT_2)),
            Self::LeakyRelu(s) => if v >= 0.0 { v } else { s * v },
            Self::Elu(a) => if v > 0.0 { v } else { a * (v.exp() - 1.0) },
            Self::Selu => {
                const ALPHA: f32 = 1.673_263_2;
                const SCALE: f32 = 1.050_701;
                SCALE * if v > 0.0 { v } else { ALPHA * (v.exp() - 1.0) }
            }
            Self::Celu(a) => if v > 0.0 { v } else { a * ((v / a).exp() - 1.0) },
            Self::Relu6 => v.clamp(0.0, 6.0),
            Self::Hardswish => {
                if v <= -3.0 {
                    0.0
                } else if v >= 3.0 {
                    v
                } else {
                    v * (v + 3.0) / 6.0
                }
            }
            Self::Hardsigmoid => ((v + 3.0) / 6.0).clamp(0.0, 1.0),
            Self::Hardtanh(lo, hi) => v.clamp(lo, hi),
            Self::Mish => {
                let sp = if v > 20.0 { v } else { (1.0 + v.exp()).ln() };
                v * sp.tanh()
            }
            Self::Softplus(beta, thresh) => {
                let bx = beta * v;
                if bx > thresh {
                    v
                } else {
                    (1.0 + bx.exp()).ln() / beta
                }
            }
            Self::Softsign => v / (1.0 + v.abs()),
            Self::LogSigmoid => {
                if v >= 0.0 {
                    -(1.0 + (-v).exp()).ln()
                } else {
                    v - (1.0 + v.exp()).ln()
                }
            }
        }
    }

    pub fn eval_bwd(self, v: f32, g: f32) -> f32 {
        match self {
            Self::Relu => if v > 0.0 { g } else { 0.0 },
            Self::Gelu => g * gelu_bwd(v),
            Self::Silu => {
                let s = 1.0 / (1.0 + (-v).exp());
                g * s * (1.0 + v * (1.0 - s))
            }
            Self::Sigmoid => {
                let s = 1.0 / (1.0 + (-v).exp());
                g * s * (1.0 - s)
            }
            Self::Tanh => {
                let t = v.tanh();
                g * (1.0 - t * t)
            }
            Self::GeluExact => {
                const INV_SQRT_2PI: f32 = 0.398_942_28;
                let cdf = 0.5 * (1.0 + erf_f32(v * core::f32::consts::FRAC_1_SQRT_2));
                let pdf = INV_SQRT_2PI * (-0.5 * v * v).exp();
                g * (cdf + v * pdf)
            }
            Self::LeakyRelu(s) => if v >= 0.0 { g } else { g * s },
            Self::Elu(a) => if v > 0.0 { g } else { g * a * v.exp() },
            Self::Selu => {
                const ALPHA: f32 = 1.673_263_2;
                const SCALE: f32 = 1.050_701;
                g * SCALE * if v > 0.0 { 1.0 } else { ALPHA * v.exp() }
            }
            Self::Celu(a) => if v > 0.0 { g } else { g * (v / a).exp() },
            Self::Relu6 => if v > 0.0 && v < 6.0 { g } else { 0.0 },
            Self::Hardswish => {
                if v <= -3.0 {
                    0.0
                } else if v >= 3.0 {
                    g
                } else {
                    g * (2.0 * v + 3.0) / 6.0
                }
            }
            Self::Hardsigmoid => if v > -3.0 && v < 3.0 { g / 6.0 } else { 0.0 },
            Self::Hardtanh(lo, hi) => if v > lo && v < hi { g } else { 0.0 },
            Self::Mish => {
                let sp = if v > 20.0 { v } else { (1.0 + v.exp()).ln() };
                let tsp = sp.tanh();
                let sig = 1.0 / (1.0 + (-v).exp());
                let d = tsp + v * (1.0 - tsp * tsp) * sig;
                g * d
            }
            Self::Softplus(beta, thresh) => {
                let bx = beta * v;
                if bx > thresh {
                    g
                } else {
                    g / (1.0 + (-bx).exp())
                }
            }
            Self::Softsign => {
                let d = 1.0 + v.abs();
                g / (d * d)
            }
            Self::LogSigmoid => g / (1.0 + v.exp()),
        }
    }
}

#[inline]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let ax = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let y = 1.0 - poly * (-ax * ax).exp();
    (sign * y) as f32
}

#[inline]
fn gelu_fwd(x: f32) -> f32 {
    const K: f32 = 0.797_884_6;
    let x3 = x * x * x;
    let inner = K * (x + 0.044_715 * x3);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
fn gelu_bwd(x: f32) -> f32 {
    const K: f32 = 0.797_884_6;
    let x2 = x * x;
    let x3 = x2 * x;
    let inner = K * (x + 0.044_715 * x3);
    let th = inner.tanh();
    let sech2 = 1.0 - th * th;
    let dinner = K * (1.0 + 3.0 * 0.044_715 * x2);
    0.5 * (1.0 + th) + 0.5 * x * sech2 * dinner
}

pub fn cpu_activation_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    op: ActivationOp,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let xs = x.as_host_f32()?;
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;
    cpu.pool().parallel_for(n, 4096, move |i0, i1| {
        for i in i0..i1 {
            unsafe { *(yp as *mut f32).add(i) = op.eval_fwd(xs[i]) };
        }
    });
    Ok(())
}

pub fn cpu_activation_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    op: ActivationOp,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let dxp = dx.as_host_f32_mut()?.as_mut_ptr() as usize;
    cpu.pool().parallel_for(n, 4096, move |i0, i1| {
        for i in i0..i1 {
            unsafe { *(dxp as *mut f32).add(i) = op.eval_bwd(xs[i], dys[i]) };
        }
    });
    Ok(())
}

pub fn cpu_sub_f32(
    cpu: &CpuDevice,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = a.numel();
    let as_ = a.as_host_f32()?;
    let bs = b.as_host_f32()?;
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;
    cpu.pool().parallel_for(n, 4096, move |i0, i1| {
        for i in i0..i1 {
            unsafe { *(yp as *mut f32).add(i) = as_[i] - bs[i] };
        }
    });
    Ok(())
}

pub fn cpu_mul_f32(
    cpu: &CpuDevice,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = a.numel();
    let as_ = a.as_host_f32()?;
    let bs = b.as_host_f32()?;
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;
    cpu.pool().parallel_for(n, 4096, move |i0, i1| {
        for i in i0..i1 {
            unsafe { *(yp as *mut f32).add(i) = as_[i] * bs[i] };
        }
    });
    Ok(())
}

/// Channel/last-dim bias add:
/// - `channel_axis == 1` (NCHW/NCL `[N, C, S]`): `out[n, c, s] = x[n, c, s] + bias[c]`
/// - `channel_axis == last` (`[M, C]` or `[B, S, C]`): `out[m, c] = x[m, c] + bias[c]`
pub fn cpu_add_bias_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    bias: &DenseTensor,
    channel_dim: usize,
    spatial_stride: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let xs = x.as_host_f32()?;
    let bs = bias.as_host_f32()?;
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;
    cpu.pool().parallel_for(n, 4096, move |i0, i1| {
        for i in i0..i1 {
            let c = (i / spatial_stride) % channel_dim;
            unsafe { *(yp as *mut f32).add(i) = xs[i] + bs[c] };
        }
    });
    Ok(())
}

pub fn cpu_bias_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    channel_dim: usize,
    spatial_stride: usize,
    dbias: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = dy.numel();
    let outer = n / (channel_dim * spatial_stride);
    let dys = dy.as_host_f32()?;
    let dbp = dbias.as_host_f32_mut()?.as_mut_ptr() as usize;
    cpu.pool().parallel_for(channel_dim, 8, move |c0, c1| {
        for c in c0..c1 {
            let mut acc = 0.0f64;
            for o in 0..outer {
                let base = (o * channel_dim + c) * spatial_stride;
                for s in 0..spatial_stride {
                    acc += dys[base + s] as f64;
                }
            }
            unsafe { *(dbp as *mut f32).add(c) = acc as f32 };
        }
    });
    Ok(())
}

/// Stateless Philox4x32 Dropout (inverted scaling `1/(1-p)`).
pub fn cpu_dropout_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    p: f32,
    seed: u64,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let xs = x.as_host_f32()?;
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;
    let scale = if p < 1.0 { 1.0 / (1.0 - p) } else { 0.0 };
    let key = PhiloxKey::from_u64(seed, 0xD00D_F00D);
    cpu.pool().parallel_for(n, 4096, move |i0, i1| {
        for i in i0..i1 {
            let u = Philox4x32::sample_unit_f32(key, i as u64);
            let v = if u >= p { xs[i] * scale } else { 0.0 };
            unsafe { *(yp as *mut f32).add(i) = v };
        }
    });
    Ok(())
}

/// LayerNorm forward over the last dimension: `x[rows, D], gamma[D], beta[D] -> (y, mean, rstd)`.
pub fn cpu_layernorm_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    eps: f32,
    y: &mut DenseTensor,
    mean_out: &mut DenseTensor,
    rstd_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = x.dims()[x.rank() - 1];
    let rows = x.numel() / d;
    let xs = x.as_host_f32()?;
    let gs = gamma.as_host_f32()?;
    let bs = beta.as_host_f32()?;
    let yp = y.as_host_f32_mut()?.as_mut_ptr() as usize;
    let mp = mean_out.as_host_f32_mut()?.as_mut_ptr() as usize;
    let rp = rstd_out.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(rows, 16, move |r0, r1| {
        for r in r0..r1 {
            let base = r * d;
            let mut sum = 0.0f64;
            for j in 0..d {
                sum += xs[base + j] as f64;
            }
            let mean = (sum / d as f64) as f32;
            let mut var_sum = 0.0f64;
            for j in 0..d {
                let diff = (xs[base + j] - mean) as f64;
                var_sum += diff * diff;
            }
            let rstd = 1.0f32 / ((var_sum / d as f64) as f32 + eps).sqrt();
            unsafe {
                *(mp as *mut f32).add(r) = mean;
                *(rp as *mut f32).add(r) = rstd;
                for j in 0..d {
                    let norm = (xs[base + j] - mean) * rstd;
                    *(yp as *mut f32).add(base + j) = norm * gs[j] + bs[j];
                }
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_layernorm_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    mean: &DenseTensor,
    rstd: &DenseTensor,
    dx: &mut DenseTensor,
    dgamma: &mut DenseTensor,
    dbeta: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = x.dims()[x.rank() - 1];
    let rows = x.numel() / d;
    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let gs = gamma.as_host_f32()?;
    let ms = mean.as_host_f32()?;
    let rs = rstd.as_host_f32()?;
    let dxp = dx.as_host_f32_mut()?.as_mut_ptr() as usize;
    let dgp = dgamma.as_host_f32_mut()?.as_mut_ptr() as usize;
    let dbp = dbeta.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(rows, 16, move |r0, r1| {
        for r in r0..r1 {
            let base = r * d;
            let m = ms[r];
            let inv = rs[r];
            let mut sum_dy_g = 0.0f64;
            let mut sum_dy_g_xhat = 0.0f64;
            for j in 0..d {
                let xhat = (xs[base + j] - m) * inv;
                let dy_g = dys[base + j] * gs[j];
                sum_dy_g += dy_g as f64;
                sum_dy_g_xhat += (dy_g * xhat) as f64;
            }
            let c1 = (sum_dy_g / d as f64) as f32;
            let c2 = (sum_dy_g_xhat / d as f64) as f32;
            unsafe {
                for j in 0..d {
                    let xhat = (xs[base + j] - m) * inv;
                    let dy_g = dys[base + j] * gs[j];
                    *(dxp as *mut f32).add(base + j) = inv * (dy_g - c1 - xhat * c2);
                }
            }
        }
    });

    cpu.pool().parallel_for(d, 16, move |j0, j1| {
        for j in j0..j1 {
            let mut dg = 0.0f64;
            let mut db = 0.0f64;
            for r in 0..rows {
                let idx = r * d + j;
                let xhat = (xs[idx] - ms[r]) * rs[r];
                dg += (dys[idx] * xhat) as f64;
                db += dys[idx] as f64;
            }
            unsafe {
                *(dgp as *mut f32).add(j) = dg as f32;
                *(dbp as *mut f32).add(j) = db as f32;
            }
        }
    });
    Ok(())
}

/// GroupNorm forward on `[N, C, spatial...]` (3D or 4D).
#[allow(clippy::too_many_arguments)]
pub fn cpu_groupnorm_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    num_groups: usize,
    eps: f32,
    y: &mut DenseTensor,
    mean_out: &mut DenseTensor,
    rstd_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c) = (xd[0], xd[1]);
    let spatial = x.numel() / (n * c);
    let c_per_g = c / num_groups;
    let group_elems = c_per_g * spatial;

    let xs = x.as_host_f32()?;
    let gs = gamma.as_host_f32()?;
    let bs = beta.as_host_f32()?;
    let yp = y.as_host_f32_mut()?.as_mut_ptr() as usize;
    let mp = mean_out.as_host_f32_mut()?.as_mut_ptr() as usize;
    let rp = rstd_out.as_host_f32_mut()?.as_mut_ptr() as usize;

    let total_groups = n * num_groups;
    cpu.pool().parallel_for(total_groups, 4, move |ng0, ng1| {
        for ng in ng0..ng1 {
            let ni = ng / num_groups;
            let gi = ng % num_groups;
            let c_start = gi * c_per_g;
            let mut sum = 0.0f64;
            for ci in 0..c_per_g {
                let base = (ni * c + c_start + ci) * spatial;
                for s in 0..spatial {
                    sum += xs[base + s] as f64;
                }
            }
            let mean = (sum / group_elems as f64) as f32;
            let mut var = 0.0f64;
            for ci in 0..c_per_g {
                let base = (ni * c + c_start + ci) * spatial;
                for s in 0..spatial {
                    let diff = (xs[base + s] - mean) as f64;
                    var += diff * diff;
                }
            }
            let rstd = 1.0f32 / ((var / group_elems as f64) as f32 + eps).sqrt();
            unsafe {
                *(mp as *mut f32).add(ng) = mean;
                *(rp as *mut f32).add(ng) = rstd;
                for ci in 0..c_per_g {
                    let ch = c_start + ci;
                    let g = gs[ch];
                    let b = bs[ch];
                    let base = (ni * c + ch) * spatial;
                    for s in 0..spatial {
                        let norm = (xs[base + s] - mean) * rstd;
                        *(yp as *mut f32).add(base + s) = norm * g + b;
                    }
                }
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_groupnorm_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    mean: &DenseTensor,
    rstd: &DenseTensor,
    num_groups: usize,
    dx: &mut DenseTensor,
    dgamma: &mut DenseTensor,
    dbeta: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c) = (xd[0], xd[1]);
    let spatial = x.numel() / (n * c);
    let c_per_g = c / num_groups;
    let group_elems = c_per_g * spatial;

    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let gs = gamma.as_host_f32()?;
    let ms = mean.as_host_f32()?;
    let rs = rstd.as_host_f32()?;
    let dxp = dx.as_host_f32_mut()?.as_mut_ptr() as usize;
    let dgp = dgamma.as_host_f32_mut()?.as_mut_ptr() as usize;
    let dbp = dbeta.as_host_f32_mut()?.as_mut_ptr() as usize;

    let total_groups = n * num_groups;
    cpu.pool().parallel_for(total_groups, 4, move |ng0, ng1| {
        for ng in ng0..ng1 {
            let ni = ng / num_groups;
            let gi = ng % num_groups;
            let c_start = gi * c_per_g;
            let m = ms[ng];
            let inv = rs[ng];
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            for ci in 0..c_per_g {
                let ch = c_start + ci;
                let g = gs[ch];
                let base = (ni * c + ch) * spatial;
                for s in 0..spatial {
                    let dy_g = dys[base + s] * g;
                    let xhat = (xs[base + s] - m) * inv;
                    s1 += dy_g as f64;
                    s2 += (dy_g * xhat) as f64;
                }
            }
            let c1 = (s1 / group_elems as f64) as f32;
            let c2 = (s2 / group_elems as f64) as f32;
            unsafe {
                for ci in 0..c_per_g {
                    let ch = c_start + ci;
                    let g = gs[ch];
                    let base = (ni * c + ch) * spatial;
                    for s in 0..spatial {
                        let dy_g = dys[base + s] * g;
                        let xhat = (xs[base + s] - m) * inv;
                        *(dxp as *mut f32).add(base + s) = inv * (dy_g - c1 - xhat * c2);
                    }
                }
            }
        }
    });

    cpu.pool().parallel_for(c, 8, move |c0, c1| {
        for ch in c0..c1 {
            let gi = ch / c_per_g;
            let mut dg = 0.0f64;
            let mut db = 0.0f64;
            for ni in 0..n {
                let ng = ni * num_groups + gi;
                let m = ms[ng];
                let inv = rs[ng];
                let base = (ni * c + ch) * spatial;
                for s in 0..spatial {
                    let xhat = (xs[base + s] - m) * inv;
                    dg += (dys[base + s] * xhat) as f64;
                    db += dys[base + s] as f64;
                }
            }
            unsafe {
                *(dgp as *mut f32).add(ch) = dg as f32;
                *(dbp as *mut f32).add(ch) = db as f32;
            }
        }
    });
    Ok(())
}

/// Pure-functional BatchNorm2d forward on `[N, C, H, W]`:
/// updates `new_running_mean` & `new_running_var` functionally when `is_train == true`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_batchnorm2d_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    running_mean: &DenseTensor,
    running_var: &DenseTensor,
    is_train: bool,
    momentum: f32,
    eps: f32,
    y: &mut DenseTensor,
    save_mean: &mut DenseTensor,
    save_rstd: &mut DenseTensor,
    new_running_mean: &mut DenseTensor,
    new_running_var: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c, h, w) = (xd[0], xd[1], xd[2], xd[3]);
    let hw = h * w;
    let m_elems = n * hw;

    let xs = x.as_host_f32()?;
    let gs = gamma.as_host_f32()?;
    let bs = beta.as_host_f32()?;
    let rms = running_mean.as_host_f32()?;
    let rvs = running_var.as_host_f32()?;
    let yp = y.as_host_f32_mut()?.as_mut_ptr() as usize;
    let smp = save_mean.as_host_f32_mut()?.as_mut_ptr() as usize;
    let srp = save_rstd.as_host_f32_mut()?.as_mut_ptr() as usize;
    let nrmp = new_running_mean.as_host_f32_mut()?.as_mut_ptr() as usize;
    let nrvp = new_running_var.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(c, 4, move |c0, c1| {
        for ch in c0..c1 {
            let (mean, rstd, next_rm, next_rv) = if is_train {
                let mut sum = 0.0f64;
                for ni in 0..n {
                    let base = (ni * c + ch) * hw;
                    for s in 0..hw {
                        sum += xs[base + s] as f64;
                    }
                }
                let mean = (sum / m_elems as f64) as f32;
                let mut var_sum = 0.0f64;
                for ni in 0..n {
                    let base = (ni * c + ch) * hw;
                    for s in 0..hw {
                        let d = (xs[base + s] - mean) as f64;
                        var_sum += d * d;
                    }
                }
                let var = (var_sum / m_elems as f64) as f32;
                let unbiased = if m_elems > 1 {
                    (var_sum / (m_elems - 1) as f64) as f32
                } else {
                    var
                };
                let rstd = 1.0f32 / (var + eps).sqrt();
                let nrm = (1.0 - momentum) * rms[ch] + momentum * mean;
                let nrv = (1.0 - momentum) * rvs[ch] + momentum * unbiased;
                (mean, rstd, nrm, nrv)
            } else {
                let mean = rms[ch];
                let rstd = 1.0f32 / (rvs[ch] + eps).sqrt();
                (mean, rstd, rms[ch], rvs[ch])
            };

            let g = gs[ch];
            let b = bs[ch];
            unsafe {
                *(smp as *mut f32).add(ch) = mean;
                *(srp as *mut f32).add(ch) = rstd;
                *(nrmp as *mut f32).add(ch) = next_rm;
                *(nrvp as *mut f32).add(ch) = next_rv;
                for ni in 0..n {
                    let base = (ni * c + ch) * hw;
                    for s in 0..hw {
                        let norm = (xs[base + s] - mean) * rstd;
                        *(yp as *mut f32).add(base + s) = norm * g + b;
                    }
                }
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_batchnorm2d_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    save_mean: &DenseTensor,
    save_rstd: &DenseTensor,
    dx: &mut DenseTensor,
    dgamma: &mut DenseTensor,
    dbeta: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c, h, w) = (xd[0], xd[1], xd[2], xd[3]);
    let hw = h * w;
    let m_elems = n * hw;

    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let gs = gamma.as_host_f32()?;
    let ms = save_mean.as_host_f32()?;
    let rs = save_rstd.as_host_f32()?;
    let dxp = dx.as_host_f32_mut()?.as_mut_ptr() as usize;
    let dgp = dgamma.as_host_f32_mut()?.as_mut_ptr() as usize;
    let dbp = dbeta.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(c, 4, move |c0, c1| {
        for ch in c0..c1 {
            let m = ms[ch];
            let inv = rs[ch];
            let g = gs[ch];
            let mut sum_dy = 0.0f64;
            let mut sum_dy_xhat = 0.0f64;
            for ni in 0..n {
                let base = (ni * c + ch) * hw;
                for s in 0..hw {
                    let d = dys[base + s];
                    let xhat = (xs[base + s] - m) * inv;
                    sum_dy += d as f64;
                    sum_dy_xhat += (d * xhat) as f64;
                }
            }
            let c1_v = (sum_dy / m_elems as f64) as f32;
            let c2_v = (sum_dy_xhat / m_elems as f64) as f32;
            unsafe {
                *(dgp as *mut f32).add(ch) = sum_dy_xhat as f32;
                *(dbp as *mut f32).add(ch) = sum_dy as f32;
                for ni in 0..n {
                    let base = (ni * c + ch) * hw;
                    for s in 0..hw {
                        let xhat = (xs[base + s] - m) * inv;
                        *(dxp as *mut f32).add(base + s) = g * inv * (dys[base + s] - c1_v - xhat * c2_v);
                    }
                }
            }
        }
    });
    Ok(())
}

/// General Conv2d forward (`[N, C_in, H, W] * [C_out, C_in/groups, kH, kW] + optional bias`).
#[allow(clippy::too_many_arguments)]
pub fn cpu_conv2d_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (n, c_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (c_out, c_in_g, kh, kw) = (wd[0], wd[1], wd[2], wd[3]);
    let (h_out, w_out) = (od[2], od[3]);
    let c_out_g = c_out / groups;

    let xs = x.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let bs = match bias {
        Some(b) => Some(b.as_host_f32()?),
        None => None,
    };
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;

    let total_nc = n * c_out;
    cpu.pool().parallel_for(total_nc, 4, move |idx0, idx1| {
        for idx in idx0..idx1 {
            let ni = idx / c_out;
            let oc = idx % c_out;
            let grp = oc / c_out_g;
            let ic_base = grp * c_in_g;
            let b_val = bs.map(|b| b[oc]).unwrap_or(0.0);
            let w_oc_base = oc * c_in_g * kh * kw;
            let y_base = (ni * c_out + oc) * h_out * w_out;

            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut acc = b_val as f64;
                    for ic in 0..c_in_g {
                        let x_ic_base = (ni * c_in + ic_base + ic) * h_in * w_in;
                        let w_ic_base = w_oc_base + ic * kh * kw;
                        for r in 0..kh {
                            let ih = (oh * stride[0] + r * dilation[0]) as isize - padding[0] as isize;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let ih_u = ih as usize;
                            for s in 0..kw {
                                let iw = (ow * stride[1] + s * dilation[1]) as isize - padding[1] as isize;
                                if iw < 0 || iw >= w_in as isize {
                                    continue;
                                }
                                let iw_u = iw as usize;
                                acc += (xs[x_ic_base + ih_u * w_in + iw_u] as f64)
                                    * (ws[w_ic_base + r * kw + s] as f64);
                            }
                        }
                    }
                    unsafe { *(yp as *mut f32).add(y_base + oh * w_out + ow) = acc as f32 };
                }
            }
        }
    });
    Ok(())
}

/// Exact Conv2d backward: `(dy, x, w) -> (dx, dw, optional dbias)`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_conv2d_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let (n, c_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (c_out, c_in_g, kh, kw) = (wd[0], wd[1], wd[2], wd[3]);
    let (h_out, w_out) = (od[2], od[3]);
    let c_out_g = c_out / groups;

    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let ws = w.as_host_f32()?;
    let dxp = dx.as_host_f32_mut()?.as_mut_ptr() as usize;
    let dwp = dw.as_host_f32_mut()?.as_mut_ptr() as usize;

    // 1. dX (parallel over (n, c_in))
    let total_nin = n * c_in;
    cpu.pool().parallel_for(total_nin, 4, move |i0, i1| {
        for idx in i0..i1 {
            let ni = idx / c_in;
            let ic_abs = idx % c_in;
            let grp = ic_abs / c_in_g;
            let ic = ic_abs % c_in_g;
            let oc_base = grp * c_out_g;
            let dx_base = (ni * c_in + ic_abs) * h_in * w_in;

            for ih in 0..h_in {
                for iw in 0..w_in {
                    let mut acc = 0.0f64;
                    for oc_off in 0..c_out_g {
                        let oc = oc_base + oc_off;
                        let dy_base = (ni * c_out + oc) * h_out * w_out;
                        let w_ic_base = (oc * c_in_g + ic) * kh * kw;
                        for r in 0..kh {
                            let num_h = ih as isize + padding[0] as isize - (r * dilation[0]) as isize;
                            if num_h < 0 || num_h % stride[0] as isize != 0 {
                                continue;
                            }
                            let oh = (num_h / stride[0] as isize) as usize;
                            if oh >= h_out {
                                continue;
                            }
                            for s in 0..kw {
                                let num_w = iw as isize + padding[1] as isize - (s * dilation[1]) as isize;
                                if num_w < 0 || num_w % stride[1] as isize != 0 {
                                    continue;
                                }
                                let ow = (num_w / stride[1] as isize) as usize;
                                if ow >= w_out {
                                    continue;
                                }
                                acc += (dys[dy_base + oh * w_out + ow] as f64)
                                    * (ws[w_ic_base + r * kw + s] as f64);
                            }
                        }
                    }
                    unsafe { *(dxp as *mut f32).add(dx_base + ih * w_in + iw) = acc as f32 };
                }
            }
        }
    });

    // 2. dW (parallel over c_out)
    cpu.pool().parallel_for(c_out, 2, move |oc0, oc1| {
        for oc in oc0..oc1 {
            let grp = oc / c_out_g;
            let ic_base = grp * c_in_g;
            let dw_oc_base = oc * c_in_g * kh * kw;
            for ic in 0..c_in_g {
                for r in 0..kh {
                    for s in 0..kw {
                        let mut acc = 0.0f64;
                        for ni in 0..n {
                            let dy_base = (ni * c_out + oc) * h_out * w_out;
                            let x_base = (ni * c_in + ic_base + ic) * h_in * w_in;
                            for oh in 0..h_out {
                                let ih = (oh * stride[0] + r * dilation[0]) as isize - padding[0] as isize;
                                if ih < 0 || ih >= h_in as isize {
                                    continue;
                                }
                                let ih_u = ih as usize;
                                for ow in 0..w_out {
                                    let iw = (ow * stride[1] + s * dilation[1]) as isize - padding[1] as isize;
                                    if iw < 0 || iw >= w_in as isize {
                                        continue;
                                    }
                                    acc += (dys[dy_base + oh * w_out + ow] as f64)
                                        * (xs[x_base + ih_u * w_in + iw as usize] as f64);
                                }
                            }
                        }
                        unsafe {
                            *(dwp as *mut f32).add(dw_oc_base + (ic * kh + r) * kw + s) = acc as f32;
                        }
                    }
                }
            }
        }
    });

    if let Some(db) = dbias {
        cpu_bias_bwd_f32(cpu, dy, c_out, h_out * w_out, db)?;
    }
    Ok(())
}

/// MaxPool2d forward: returns `(out, argmax_flat_hw)` where `argmax` is `ih * w_in + iw` (U32).
#[allow(clippy::too_many_arguments)]
pub fn cpu_max_pool2d_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    out: &mut DenseTensor,
    argmax: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let od = out.dims();
    let (n, c, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (h_out, w_out) = (od[2], od[3]);
    let xs = x.as_host_f32()?;
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;
    let ap = argmax.as_host_u32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n * c, 4, move |i0, i1| {
        for nc in i0..i1 {
            let x_base = nc * h_in * w_in;
            let y_base = nc * h_out * w_out;
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut best = f32::NEG_INFINITY;
                    let mut best_idx = 0u32;
                    for r in 0..kernel[0] {
                        let ih = (oh * stride[0] + r) as isize - padding[0] as isize;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        for s in 0..kernel[1] {
                            let iw = (ow * stride[1] + s) as isize - padding[1] as isize;
                            if iw < 0 || iw >= w_in as isize {
                                continue;
                            }
                            let hw_idx = (ih as usize) * w_in + (iw as usize);
                            let v = xs[x_base + hw_idx];
                            if v > best {
                                best = v;
                                best_idx = hw_idx as u32;
                            }
                        }
                    }
                    unsafe {
                        *(yp as *mut f32).add(y_base + oh * w_out + ow) = best;
                        *(ap as *mut u32).add(y_base + oh * w_out + ow) = best_idx;
                    }
                }
            }
        }
    });
    Ok(())
}

pub fn cpu_max_pool2d_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    argmax: &DenseTensor,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let od = dy.dims();
    let xd = dx.dims();
    let (n, c, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (h_out, w_out) = (od[2], od[3]);
    let dys = dy.as_host_f32()?;
    let ams = argmax.as_host_u32()?;
    let dxp = dx.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n * c, 4, move |i0, i1| {
        for nc in i0..i1 {
            let x_base = nc * h_in * w_in;
            let y_base = nc * h_out * w_out;
            unsafe {
                let dst = core::slice::from_raw_parts_mut((dxp as *mut f32).add(x_base), h_in * w_in);
                dst.fill(0.0);
                for k in 0..(h_out * w_out) {
                    let hw_idx = ams[y_base + k] as usize;
                    dst[hw_idx] += dys[y_base + k];
                }
            }
        }
    });
    Ok(())
}

/// AvgPool2d / AdaptiveAvgPool2d forward (when `adaptive == true`, uses exact PyTorch adaptive window bounds).
#[allow(clippy::too_many_arguments)]
pub fn cpu_avg_pool2d_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    adaptive: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let od = out.dims();
    let (n, c, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (h_out, w_out) = (od[2], od[3]);
    let xs = x.as_host_f32()?;
    let yp = out.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n * c, 4, move |i0, i1| {
        for nc in i0..i1 {
            let x_base = nc * h_in * w_in;
            let y_base = nc * h_out * w_out;
            for oh in 0..h_out {
                let (h0, h1) = if adaptive {
                    ((oh * h_in) / h_out, ((oh + 1) * h_in).div_ceil(h_out))
                } else {
                    let s = (oh * stride[0]) as isize - padding[0] as isize;
                    let e = s + kernel[0] as isize;
                    (s.max(0) as usize, (e.min(h_in as isize).max(0)) as usize)
                };
                for ow in 0..w_out {
                    let (w0, w1) = if adaptive {
                        ((ow * w_in) / w_out, ((ow + 1) * w_in).div_ceil(w_out))
                    } else {
                        let s = (ow * stride[1]) as isize - padding[1] as isize;
                        let e = s + kernel[1] as isize;
                        (s.max(0) as usize, (e.min(w_in as isize).max(0)) as usize)
                    };
                    let mut acc = 0.0f64;
                    let mut cnt = 0usize;
                    for ih in h0..h1 {
                        for iw in w0..w1 {
                            acc += xs[x_base + ih * w_in + iw] as f64;
                            cnt += 1;
                        }
                    }
                    let val = if cnt > 0 { (acc / cnt as f64) as f32 } else { 0.0 };
                    unsafe { *(yp as *mut f32).add(y_base + oh * w_out + ow) = val };
                }
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_avg_pool2d_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    adaptive: bool,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = dx.dims();
    let od = dy.dims();
    let (n, c, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (h_out, w_out) = (od[2], od[3]);
    let dys = dy.as_host_f32()?;
    let dxp = dx.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n * c, 4, move |i0, i1| {
        for nc in i0..i1 {
            let x_base = nc * h_in * w_in;
            let y_base = nc * h_out * w_out;
            unsafe {
                let dst = core::slice::from_raw_parts_mut((dxp as *mut f32).add(x_base), h_in * w_in);
                dst.fill(0.0);
                for oh in 0..h_out {
                    let (h0, h1) = if adaptive {
                        ((oh * h_in) / h_out, ((oh + 1) * h_in).div_ceil(h_out))
                    } else {
                        let s = (oh * stride[0]) as isize - padding[0] as isize;
                        let e = s + kernel[0] as isize;
                        (s.max(0) as usize, (e.min(h_in as isize).max(0)) as usize)
                    };
                    for ow in 0..w_out {
                        let (w0, w1) = if adaptive {
                            ((ow * w_in) / w_out, ((ow + 1) * w_in).div_ceil(w_out))
                        } else {
                            let s = (ow * stride[1]) as isize - padding[1] as isize;
                            let e = s + kernel[1] as isize;
                            (s.max(0) as usize, (e.min(w_in as isize).max(0)) as usize)
                        };
                        let cnt = (h1.saturating_sub(h0)) * (w1.saturating_sub(w0));
                        if cnt == 0 {
                            continue;
                        }
                        let g = dys[y_base + oh * w_out + ow] / (cnt as f32);
                        for ih in h0..h1 {
                            for iw in w0..w1 {
                                dst[ih * w_in + iw] += g;
                            }
                        }
                    }
                }
            }
        }
    });
    Ok(())
}

/// Fused Losses (MSE, L1, Huber, BCEWithLogits, KLDiv) -> `(mean_loss, dpred)`.
pub fn cpu_mse_loss_fwd_bwd_f32(
    pred: &DenseTensor,
    target: &DenseTensor,
    dpred: &mut DenseTensor,
) -> ComputeResult<f32> {
    let n = pred.numel();
    let ps = pred.as_host_f32()?;
    let ts = target.as_host_f32()?;
    let dp = dpred.as_host_f32_mut()?;
    let inv = 1.0f32 / (n as f32);
    let mut sum = 0.0f64;
    for i in 0..n {
        let diff = ps[i] - ts[i];
        sum += (diff as f64) * (diff as f64);
        dp[i] = 2.0 * diff * inv;
    }
    Ok((sum / n as f64) as f32)
}

pub fn cpu_l1_loss_fwd_bwd_f32(
    pred: &DenseTensor,
    target: &DenseTensor,
    dpred: &mut DenseTensor,
) -> ComputeResult<f32> {
    let n = pred.numel();
    let ps = pred.as_host_f32()?;
    let ts = target.as_host_f32()?;
    let dp = dpred.as_host_f32_mut()?;
    let inv = 1.0f32 / (n as f32);
    let mut sum = 0.0f64;
    for i in 0..n {
        let diff = ps[i] - ts[i];
        sum += diff.abs() as f64;
        dp[i] = if diff > 0.0 {
            inv
        } else if diff < 0.0 {
            -inv
        } else {
            0.0
        };
    }
    Ok((sum / n as f64) as f32)
}

pub fn cpu_huber_loss_fwd_bwd_f32(
    pred: &DenseTensor,
    target: &DenseTensor,
    delta: f32,
    dpred: &mut DenseTensor,
) -> ComputeResult<f32> {
    let n = pred.numel();
    let ps = pred.as_host_f32()?;
    let ts = target.as_host_f32()?;
    let dp = dpred.as_host_f32_mut()?;
    let inv = 1.0f32 / (n as f32);
    let mut sum = 0.0f64;
    for i in 0..n {
        let diff = ps[i] - ts[i];
        let ad = diff.abs();
        if ad <= delta {
            sum += 0.5 * (diff as f64) * (diff as f64);
            dp[i] = diff * inv;
        } else {
            sum += (delta as f64) * ((ad - 0.5 * delta) as f64);
            dp[i] = delta * diff.signum() * inv;
        }
    }
    Ok((sum / n as f64) as f32)
}

pub fn cpu_bce_with_logits_fwd_bwd_f32(
    logits: &DenseTensor,
    targets: &DenseTensor,
    dlogits: &mut DenseTensor,
) -> ComputeResult<f32> {
    let n = logits.numel();
    let xs = logits.as_host_f32()?;
    let ys = targets.as_host_f32()?;
    let dx = dlogits.as_host_f32_mut()?;
    let inv = 1.0f32 / (n as f32);
    let mut sum = 0.0f64;
    for i in 0..n {
        let x = xs[i];
        let y = ys[i];
        let loss_i = x.max(0.0) - x * y + ((-x.abs()).exp()).ln_1p();
        sum += loss_i as f64;
        let sig = 1.0 / (1.0 + (-x).exp());
        dx[i] = (sig - y) * inv;
    }
    Ok((sum / n as f64) as f32)
}

/// KL Divergence (`batchmean`): `sum(p * (log(p) - log_q)) / batch_rows`, `d(log_q) = -p / batch_rows`.
pub fn cpu_kl_div_fwd_bwd_f32(
    log_probs: &DenseTensor,
    target_probs: &DenseTensor,
    dlog_probs: &mut DenseTensor,
) -> ComputeResult<f32> {
    let rows = log_probs.dims()[0];
    let n = log_probs.numel();
    let lqs = log_probs.as_host_f32()?;
    let ps = target_probs.as_host_f32()?;
    let dlq = dlog_probs.as_host_f32_mut()?;
    let inv_r = 1.0f32 / (rows as f32);
    let mut sum = 0.0f64;
    for i in 0..n {
        let p = ps[i];
        if p > 0.0 {
            sum += (p as f64) * ((p.ln() - lqs[i]) as f64);
        }
        dlq[i] = -p * inv_r;
    }
    Ok((sum / rows as f64) as f32)
}

/// Graph Neural Network sparse COO message aggregation (`out[dst[e]] += w[e] * x[src[e]]`).
pub fn cpu_gcn_aggregate_fwd_f32(
    x: &DenseTensor,
    edge_src: &DenseTensor,
    edge_dst: &DenseTensor,
    edge_weight: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let (n_nodes, d) = (x.dims()[0], x.dims()[1]);
    let e_cnt = edge_src.numel();
    let xs = x.as_host_f32()?;
    let srcs = edge_src.as_host_u32()?;
    let dsts = edge_dst.as_host_u32()?;
    let ews = edge_weight.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;
    ys.fill(0.0);
    for e in 0..e_cnt {
        let s = srcs[e] as usize;
        let t = dsts[e] as usize;
        if s >= n_nodes || t >= n_nodes {
            return Err(ComputeError::InvalidArgument("GCN edge index out of bounds"));
        }
        let w = ews[e];
        let s_base = s * d;
        let t_base = t * d;
        for j in 0..d {
            ys[t_base + j] += w * xs[s_base + j];
        }
    }
    Ok(())
}

/// Exact transpose adjoint of `cpu_gcn_aggregate_fwd_f32`: `dx[src[e]] += w[e] * dout[dst[e]]`.
pub fn cpu_gcn_aggregate_bwd_f32(
    dout: &DenseTensor,
    edge_src: &DenseTensor,
    edge_dst: &DenseTensor,
    edge_weight: &DenseTensor,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let (n_nodes, d) = (dx.dims()[0], dx.dims()[1]);
    let e_cnt = edge_src.numel();
    let dys = dout.as_host_f32()?;
    let srcs = edge_src.as_host_u32()?;
    let dsts = edge_dst.as_host_u32()?;
    let ews = edge_weight.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    dxs.fill(0.0);
    for e in 0..e_cnt {
        let s = srcs[e] as usize;
        let t = dsts[e] as usize;
        if s >= n_nodes || t >= n_nodes {
            return Err(ComputeError::InvalidArgument("GCN edge index out of bounds"));
        }
        let w = ews[e];
        let s_base = s * d;
        let t_base = t * d;
        for j in 0..d {
            dxs[s_base + j] += w * dys[t_base + j];
        }
    }
    Ok(())
}

/// Pure-functional Leaky Integrate-and-Fire (LIF) Spiking Neuron step (soft-reset by subtraction):
/// `v_pre = beta * v_prev + x`, `spike = Heaviside(v_pre - threshold)`, `v_next = v_pre - spike * threshold`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_lif_step_fwd_f32(
    x: &DenseTensor,
    v_prev: &DenseTensor,
    beta: f32,
    threshold: f32,
    spikes: &mut DenseTensor,
    v_next: &mut DenseTensor,
    v_pre: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let xs = x.as_host_f32()?;
    let vps = v_prev.as_host_f32()?;
    let sp = spikes.as_host_f32_mut()?;
    let vn = v_next.as_host_f32_mut()?;
    let vp = v_pre.as_host_f32_mut()?;
    for i in 0..n {
        let u = beta * vps[i] + xs[i];
        let s = if u >= threshold { 1.0f32 } else { 0.0f32 };
        vp[i] = u;
        sp[i] = s;
        vn[i] = u - s * threshold;
    }
    Ok(())
}

/// LIF backward with FastSigmoid surrogate gradient `dS/du = 1 / (1 + alpha * |u - th|)^2`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_lif_step_bwd_f32(
    dspikes: &DenseTensor,
    dv_next: &DenseTensor,
    v_pre: &DenseTensor,
    beta: f32,
    threshold: f32,
    surrogate_alpha: f32,
    dx: &mut DenseTensor,
    dv_prev: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = v_pre.numel();
    let ds = dspikes.as_host_f32()?;
    let dvn = dv_next.as_host_f32()?;
    let vp = v_pre.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let dvp = dv_prev.as_host_f32_mut()?;
    for i in 0..n {
        let denom = 1.0 + surrogate_alpha * (vp[i] - threshold).abs();
        let surr = 1.0 / (denom * denom);
        let du = dvn[i] + (ds[i] - dvn[i] * threshold) * surr;
        dxs[i] = du;
        dvp[i] = du * beta;
    }
    Ok(())
}
