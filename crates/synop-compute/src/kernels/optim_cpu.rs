//! Priority 2 Multi-Core CPU Kernels:
//! - ALL 10 Fused Optimizers (`SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, `Adadelta`, `NAdam`, `RAdam`, `Lion`, `Adafactor`)
//! - `unscale_and_check_finite` (FP16 `GradScaler` overflow guard)
//! - `PReLU`, `LogSoftmax`, `GeGLU` (Forward + Backward)
//! - Enhanced Losses (`LossReduction`, `NLLLoss`, `CrossEntropyEx(ignore_index, label_smoothing)`,
//!   `SmoothL1Loss`, `CosineEmbeddingLoss`, `MarginRankingLoss`)

use synop_hal::CpuDevice;

use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossReduction {
    Mean,
    Sum,
    None,
}

// ============================================================================
// 1. Fused Optimizer CPU Kernels (Zero Temp Allocations)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn cpu_sgd_fused_step(
    cpu: &CpuDevice,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    vel: &mut DenseTensor,
    lr: f32,
    momentum: f32,
    dampening: f32,
    weight_decay: f32,
    nesterov: bool,
    step: u32,
) -> ComputeResult<()> {
    let ps = param.as_host_f32_mut()?;
    let gs = grad.as_host_f32()?;
    let vs = vel.as_host_f32_mut()?;
    let n = ps.len();
    cpu.pool()
        .parallel_for_2_chunks_mut(&mut ps[..n], 1, &mut vs[..n], 1, 2048, |i, p_slot, v_slot| {
            let mut g = gs[i];
            if weight_decay != 0.0 {
                g += weight_decay * p_slot[0];
            }
            let d = if momentum != 0.0 {
                let v = if step <= 1 {
                    g
                } else {
                    momentum * v_slot[0] + (1.0 - dampening) * g
                };
                v_slot[0] = v;
                if nesterov { g + momentum * v } else { v }
            } else {
                g
            };
            p_slot[0] -= lr * d;
        });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_adam_fused_step(
    cpu: &CpuDevice,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    v: &mut DenseTensor,
    v_max: Option<&mut DenseTensor>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    decoupled_wd: bool,
    step: u32,
) -> ComputeResult<()> {
    let ps = param.as_host_f32_mut()?;
    let gs = grad.as_host_f32()?;
    let ms = m.as_host_f32_mut()?;
    let vs = v.as_host_f32_mut()?;
    let mut vms = match v_max {
        Some(t) => Some(t.as_host_f32_mut()?),
        None => None,
    };
    let bc1 = 1.0f32 - beta1.powi(step as i32);
    let bc2 = 1.0f32 - beta2.powi(step as i32);
    let n = ps.len();
    if let Some(ref mut vm) = vms {
        for i in 0..n {
            let mut p = ps[i];
            let mut g = gs[i];
            if decoupled_wd {
                p *= 1.0 - lr * weight_decay;
            } else if weight_decay != 0.0 {
                g += weight_decay * p;
            }
            let mi = beta1 * ms[i] + (1.0 - beta1) * g;
            let vi = beta2 * vs[i] + (1.0 - beta2) * g * g;
            ms[i] = mi;
            vs[i] = vi;
            let nv = vm[i].max(vi);
            vm[i] = nv;
            p -= lr * (mi / bc1) / ((nv / bc2).sqrt() + eps);
            ps[i] = p;
        }
    } else {
        cpu.pool().parallel_for_3_chunks_mut(
            &mut ps[..n],
            1,
            &mut ms[..n],
            1,
            &mut vs[..n],
            1,
            2048,
            |i, p_slot, m_slot, v_slot| {
                let mut p = p_slot[0];
                let mut g = gs[i];
                if decoupled_wd {
                    p *= 1.0 - lr * weight_decay;
                } else if weight_decay != 0.0 {
                    g += weight_decay * p;
                }
                let mi = beta1 * m_slot[0] + (1.0 - beta1) * g;
                let vi = beta2 * v_slot[0] + (1.0 - beta2) * g * g;
                m_slot[0] = mi;
                v_slot[0] = vi;
                p -= lr * (mi / bc1) / ((vi / bc2).sqrt() + eps);
                p_slot[0] = p;
            },
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_rmsprop_fused_step(
    param: &mut DenseTensor,
    grad: &DenseTensor,
    v: &mut DenseTensor,
    buf: &mut DenseTensor,
    g_avg: &mut DenseTensor,
    lr: f32,
    alpha: f32,
    eps: f32,
    weight_decay: f32,
    momentum: f32,
    centered: bool,
) -> ComputeResult<()> {
    let ps = param.as_host_f32_mut()?;
    let gs = grad.as_host_f32()?;
    let vs = v.as_host_f32_mut()?;
    let bs = buf.as_host_f32_mut()?;
    let gas = g_avg.as_host_f32_mut()?;
    for i in 0..ps.len() {
        let mut g = gs[i];
        if weight_decay != 0.0 {
            g += weight_decay * ps[i];
        }
        let vi = alpha * vs[i] + (1.0 - alpha) * g * g;
        vs[i] = vi;
        let denom = if centered {
            let ga = alpha * gas[i] + (1.0 - alpha) * g;
            gas[i] = ga;
            (vi - ga * ga).max(0.0).sqrt() + eps
        } else {
            vi.sqrt() + eps
        };
        if momentum > 0.0 {
            let bi = momentum * bs[i] + g / denom;
            bs[i] = bi;
            ps[i] -= lr * bi;
        } else {
            ps[i] -= lr * (g / denom);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_adagrad_fused_step(
    param: &mut DenseTensor,
    grad: &DenseTensor,
    sum_sq: &mut DenseTensor,
    lr: f32,
    lr_decay: f32,
    weight_decay: f32,
    eps: f32,
    step: u32,
) -> ComputeResult<()> {
    let ps = param.as_host_f32_mut()?;
    let gs = grad.as_host_f32()?;
    let ss = sum_sq.as_host_f32_mut()?;
    let clr = lr / (1.0 + (step.saturating_sub(1) as f32) * lr_decay);
    for i in 0..ps.len() {
        let mut g = gs[i];
        if weight_decay != 0.0 {
            g += weight_decay * ps[i];
        }
        ss[i] += g * g;
        ps[i] -= clr * g / (ss[i].sqrt() + eps);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_adadelta_fused_step(
    param: &mut DenseTensor,
    grad: &DenseTensor,
    sq_avg: &mut DenseTensor,
    acc_delta: &mut DenseTensor,
    lr: f32,
    rho: f32,
    eps: f32,
    weight_decay: f32,
) -> ComputeResult<()> {
    let ps = param.as_host_f32_mut()?;
    let gs = grad.as_host_f32()?;
    let sas = sq_avg.as_host_f32_mut()?;
    let ads = acc_delta.as_host_f32_mut()?;
    for i in 0..ps.len() {
        let mut g = gs[i];
        if weight_decay != 0.0 {
            g += weight_decay * ps[i];
        }
        let sa = rho * sas[i] + (1.0 - rho) * g * g;
        sas[i] = sa;
        let delta = g * (ads[i] + eps).sqrt() / (sa + eps).sqrt();
        ads[i] = rho * ads[i] + (1.0 - rho) * delta * delta;
        ps[i] -= lr * delta;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_nadam_fused_step(
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    v: &mut DenseTensor,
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
) -> ComputeResult<()> {
    let ps = param.as_host_f32_mut()?;
    let gs = grad.as_host_f32()?;
    let ms = m.as_host_f32_mut()?;
    let vs = v.as_host_f32_mut()?;
    let bc2 = 1.0f32 - beta2.powi(step as i32);
    for i in 0..ps.len() {
        let mut g = gs[i];
        if weight_decay != 0.0 {
            g += weight_decay * ps[i];
        }
        let mi = beta1 * ms[i] + (1.0 - beta1) * g;
        let vi = beta2 * vs[i] + (1.0 - beta2) * g * g;
        ms[i] = mi;
        vs[i] = vi;
        let m_hat = (mu_next * mi) / (1.0 - prod_mu_next) + ((1.0 - mu_t) * g) / (1.0 - prod_mu_t);
        ps[i] -= lr * m_hat / ((vi / bc2).sqrt() + eps);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_radam_fused_step(
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    v: &mut DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> ComputeResult<()> {
    let ps = param.as_host_f32_mut()?;
    let gs = grad.as_host_f32()?;
    let ms = m.as_host_f32_mut()?;
    let vs = v.as_host_f32_mut()?;
    let t = step as f32;
    let bc1 = 1.0 - beta1.powi(step as i32);
    let b2_t = beta2.powi(step as i32);
    let bc2 = 1.0 - b2_t;
    let rho_inf = 2.0 / (1.0 - beta2) - 1.0;
    let rho_t = rho_inf - 2.0 * t * b2_t / bc2;
    let rectified = rho_t > 5.0;
    let r_t = if rectified {
        (((rho_t - 4.0) * (rho_t - 2.0) * rho_inf)
            / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t))
            .sqrt()
    } else {
        1.0
    };
    for i in 0..ps.len() {
        let mut g = gs[i];
        if weight_decay != 0.0 {
            g += weight_decay * ps[i];
        }
        let mi = beta1 * ms[i] + (1.0 - beta1) * g;
        let vi = beta2 * vs[i] + (1.0 - beta2) * g * g;
        ms[i] = mi;
        vs[i] = vi;
        let m_hat = mi / bc1;
        if rectified {
            ps[i] -= lr * r_t * m_hat / ((vi / bc2).sqrt() + eps);
        } else {
            ps[i] -= lr * m_hat;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_lion_fused_step(
    cpu: &CpuDevice,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
) -> ComputeResult<()> {
    let ps = param.as_host_f32_mut()?;
    let gs = grad.as_host_f32()?;
    let ms = m.as_host_f32_mut()?;
    let n = ps.len();
    cpu.pool()
        .parallel_for_2_chunks_mut(&mut ps[..n], 1, &mut ms[..n], 1, 2048, |i, p_slot, m_slot| {
            let mut p = p_slot[0] * (1.0 - lr * weight_decay);
            let g = gs[i];
            let c = beta1 * m_slot[0] + (1.0 - beta1) * g;
            let sgn = if c > 0.0 { 1.0 } else if c < 0.0 { -1.0 } else { 0.0 };
            p -= lr * sgn;
            p_slot[0] = p;
            m_slot[0] = beta2 * m_slot[0] + (1.0 - beta2) * g;
        });
    Ok(())
}

/// Memory-efficient Adafactor step for 2D weights `[M, N]` (`v_row[M]`, `v_col[N]`) or 1D weights (`v_row[N]`).
#[allow(clippy::too_many_arguments)]
pub fn cpu_adafactor_step(
    param: &mut DenseTensor,
    grad: &DenseTensor,
    v_row: &mut DenseTensor,
    v_col: Option<&mut DenseTensor>,
    lr: f32,
    beta2_t: f32,
    eps1: f32,
    clip_threshold: f32,
    weight_decay: f32,
) -> ComputeResult<()> {
    let ps = param.as_host_f32_mut()?;
    let gs = grad.as_host_f32()?;
    let n = ps.len();
    let mut u = vec![0.0f32; n];

    if let Some(vc_t) = v_col {
        let rows = v_row.numel();
        let cols = vc_t.numel();
        let vr = v_row.as_host_f32_mut()?;
        let vc = vc_t.as_host_f32_mut()?;
        for r in 0..rows {
            let mut mean_sq = 0.0f64;
            for c in 0..cols {
                let g = gs[r * cols + c] as f64;
                mean_sq += g * g + eps1 as f64;
            }
            mean_sq /= cols as f64;
            vr[r] = (beta2_t as f64 * vr[r] as f64 + (1.0 - beta2_t as f64) * mean_sq) as f32;
        }
        for c in 0..cols {
            let mut mean_sq = 0.0f64;
            for r in 0..rows {
                let g = gs[r * cols + c] as f64;
                mean_sq += g * g + eps1 as f64;
            }
            mean_sq /= rows as f64;
            vc[c] = (beta2_t as f64 * vc[c] as f64 + (1.0 - beta2_t as f64) * mean_sq) as f32;
        }
        let vr_mean = (vr.iter().map(|&x| x as f64).sum::<f64>() / rows as f64).max(1e-30);
        for r in 0..rows {
            let r_scale = (vr[r] as f64) / vr_mean;
            for c in 0..cols {
                let v_hat = (r_scale * vc[c] as f64).max(1e-30);
                u[r * cols + c] = (gs[r * cols + c] as f64 / v_hat.sqrt()) as f32;
            }
        }
    } else {
        let vr = v_row.as_host_f32_mut()?;
        for i in 0..n {
            let g = gs[i];
            vr[i] = beta2_t * vr[i] + (1.0 - beta2_t) * (g * g + eps1);
            u[i] = g / vr[i].max(1e-30).sqrt();
        }
    }

    let rms = (u.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / n as f64).sqrt() as f32;
    let denom = (rms / clip_threshold).max(1.0);
    for i in 0..n {
        ps[i] = ps[i] * (1.0 - lr * weight_decay) - lr * (u[i] / denom);
    }
    Ok(())
}

/// Scales `grad` by `inv_scale` in-place and returns `true` iff ALL elements are finite (no Inf/NaN).
pub fn cpu_unscale_and_check_finite(grad: &mut DenseTensor, inv_scale: f32) -> ComputeResult<bool> {
    let gs = grad.as_host_f32_mut()?;
    let mut all_finite = true;
    for v in gs.iter_mut() {
        *v *= inv_scale;
        if !v.is_finite() {
            all_finite = false;
        }
    }
    Ok(all_finite)
}

// ============================================================================
// 2. PReLU, LogSoftmax & GeGLU (CPU Forward + Backward)
// ============================================================================

pub fn cpu_prelu_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    weight: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xs = x.as_host_f32()?;
    let ws = weight.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let nw = ws.len();
    let (dim_c, inner) = if nw == 1 {
        (1, 1)
    } else {
        let c = x.dims()[1];
        let inn: usize = (2..x.rank()).map(|i| x.dims()[i]).product::<usize>().max(1);
        (c, inn)
    };
    let n = xs.len();
    cpu.pool()
        .parallel_for_slice_mut(&mut os[..n], 4096, |i0, out_chunk| {
            for (k, dst) in out_chunk.iter_mut().enumerate() {
                let i = i0 + k;
                let w = if nw == 1 { ws[0] } else { ws[(i / inner) % dim_c] };
                let v = xs[i];
                *dst = if v >= 0.0 { v } else { w * v };
            }
        });
    Ok(())
}

pub fn cpu_prelu_bwd_f32(
    dy: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
) -> ComputeResult<()> {
    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let ws = weight.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let dws = dw.as_host_f32_mut()?;
    dws.fill(0.0);
    let nw = ws.len();
    let (dim_c, inner) = if nw == 1 {
        (1, 1)
    } else {
        let c = x.dims()[1];
        let inn: usize = (2..x.rank()).map(|i| x.dims()[i]).product::<usize>().max(1);
        (c, inn)
    };
    for i in 0..xs.len() {
        let ci = if nw == 1 { 0 } else { (i / inner) % dim_c };
        let v = xs[i];
        let g = dys[i];
        if v >= 0.0 {
            dxs[i] = g;
        } else {
            dxs[i] = g * ws[ci];
            dws[ci] += g * v;
        }
    }
    Ok(())
}

#[inline]
fn opt_softplus_f64(u: f64) -> f64 {
    if !u.is_finite() {
        return if u > 0.0 { u } else { 0.0 };
    }
    if u <= 0.0 {
        u.exp().ln_1p()
    } else {
        u + (-u).exp().ln_1p()
    }
}

#[inline]
fn collapse_free_log_softmax_row_f64(row: &[f32], out: &mut [f64]) -> bool {
    let cols = row.len();
    if cols == 0 {
        return false;
    }
    let mut mx = f64::NEG_INFINITY;
    let mut i_max = 0usize;
    for (c, &v) in row.iter().enumerate() {
        let vf = v as f64;
        if vf > mx {
            mx = vf;
            i_max = c;
        }
    }
    if !mx.is_finite() {
        out.fill(0.0);
        return false;
    }
    let mut m_other = f64::NEG_INFINITY;
    for (c, &v) in row.iter().enumerate() {
        if c != i_max {
            let d = v as f64 - mx;
            if d > m_other {
                m_other = d;
            }
        }
    }
    let sp = if m_other.is_finite() {
        let mut sum_other = 0.0f64;
        for (c, &v) in row.iter().enumerate() {
            if c != i_max {
                sum_other += ((v as f64 - mx) - m_other).exp();
            }
        }
        if sum_other > 0.0 && sum_other.is_finite() {
            opt_softplus_f64(m_other + sum_other.ln())
        } else {
            0.0
        }
    } else {
        0.0
    };
    for (c, &v) in row.iter().enumerate() {
        let shifted = if c == i_max { 0.0 } else { v as f64 - mx };
        out[c] = shifted - sp;
    }
    true
}

/// Collapse-free Log-Softmax Forward (Barron et al., arXiv:2610.31642).
pub fn cpu_log_softmax_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = x.dims()[x.rank() - 1];
    let rows = x.numel() / cols;
    let xs = x.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..rows * cols], cols, 8, |r, out_row| {
            let base = r * cols;
            let mut buf = vec![0.0f64; cols];
            collapse_free_log_softmax_row_f64(&xs[base..base + cols], &mut buf);
            for c in 0..cols {
                out_row[c] = buf[c] as f32;
            }
        });
    Ok(())
}

/// Collapse-free Log-Softmax Backward (Barron et al., arXiv:2610.31642).
///
/// At `a = argmax_c y_c`, computes `dx_a = -sum_{c != a} dy_c - exp_m1(y_a) * sum_c dy_c`
/// so high-confidence targets never collapse to zero when `exp(y_a)` rounds to `1.0`.
pub fn cpu_log_softmax_bwd_f32(
    dy: &DenseTensor,
    y: &DenseTensor,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = y.dims()[y.rank() - 1];
    let rows = y.numel() / cols;
    let dys = dy.as_host_f32()?;
    let ys = y.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    for r in 0..rows {
        let base = r * cols;
        if cols == 0 {
            continue;
        }
        let mut a = 0usize;
        let mut y_max = f64::NEG_INFINITY;
        for c in 0..cols {
            let yc = ys[base + c] as f64;
            if yc > y_max {
                y_max = yc;
                a = c;
            }
        }
        let mut sum_dy_other = 0.0f64;
        for c in 0..cols {
            if c != a {
                sum_dy_other += dys[base + c] as f64;
            }
        }
        let sum_dy = sum_dy_other + dys[base + a] as f64;
        for c in 0..cols {
            let g = if c == a {
                -sum_dy_other - (ys[base + a] as f64).exp_m1() * sum_dy
            } else {
                dys[base + c] as f64 - (ys[base + c] as f64).exp() * sum_dy
            };
            dxs[base + c] = g as f32;
        }
    }
    Ok(())
}

pub fn cpu_geglu_fwd_f32(
    cpu: &CpuDevice,
    gate: &DenseTensor,
    up: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let gs = gate.as_host_f32()?;
    let us = up.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let n = gs.len();
    cpu.pool().parallel_for_slice_mut(&mut os[..n], 4096, |i0, out_chunk| {
        for (k, dst) in out_chunk.iter_mut().enumerate() {
            let i = i0 + k;
            let g = crate::kernels::universal_cpu::ActivationOp::Gelu.eval_fwd(gs[i]);
            *dst = g * us[i];
        }
    });
    Ok(())
}

pub fn cpu_geglu_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    gate: &DenseTensor,
    up: &DenseTensor,
    dgate: &mut DenseTensor,
    dup: &mut DenseTensor,
) -> ComputeResult<()> {
    let dys = dy.as_host_f32()?;
    let gs = gate.as_host_f32()?;
    let us = up.as_host_f32()?;
    let dgs = dgate.as_host_f32_mut()?;
    let dus = dup.as_host_f32_mut()?;
    let n = gs.len();
    cpu.pool().parallel_for_2_chunks_mut(
        &mut dgs[..n],
        1,
        &mut dus[..n],
        1,
        4096,
        |i, dg_slot, du_slot| {
            let act = crate::kernels::universal_cpu::ActivationOp::Gelu;
            let gv = act.eval_fwd(gs[i]);
            dg_slot[0] = act.eval_bwd(gs[i], dys[i] * us[i]);
            du_slot[0] = dys[i] * gv;
        },
    );
    Ok(())
}

// ============================================================================
// 3. Enhanced PyTorch Losses (NLLLoss, CrossEntropyEx, SmoothL1, CosineEmb, MarginRanking)
// ============================================================================

pub fn compute_nll_loss_host(
    log_probs: &[f32],
    targets: &[u32],
    rows: usize,
    vocab: usize,
    ignore_index: Option<u32>,
    reduction: LossReduction,
) -> ComputeResult<(f32, Vec<f32>)> {
    if targets.len() != rows {
        return Err(ComputeError::InvalidArgument("nll_loss target length mismatch"));
    }
    let mut valid_count = 0usize;
    for &t in targets {
        if ignore_index != Some(t) {
            valid_count += 1;
        }
    }
    let denom = match reduction {
        LossReduction::Mean => valid_count.max(1) as f64,
        LossReduction::Sum | LossReduction::None => 1.0,
    };
    let mut total = 0.0f64;
    let mut dlogp = vec![0.0f32; rows * vocab];
    for (r, &t) in targets[..rows].iter().enumerate() {
        if ignore_index == Some(t) {
            continue;
        }
        let tu = t as usize;
        total += -(log_probs[r * vocab + tu] as f64);
        dlogp[r * vocab + tu] = (-1.0 / denom) as f32;
    }
    Ok(((total / denom) as f32, dlogp))
}

pub fn compute_cross_entropy_ex_host(
    logits: &[f32],
    targets: &[u32],
    rows: usize,
    vocab: usize,
    ignore_index: Option<u32>,
    label_smoothing: f32,
    reduction: LossReduction,
) -> ComputeResult<(f32, Vec<f32>)> {
    if targets.len() != rows {
        return Err(ComputeError::InvalidArgument("cross_entropy_ex target length mismatch"));
    }
    let mut valid_count = 0usize;
    for &t in targets {
        if ignore_index != Some(t) {
            valid_count += 1;
        }
    }
    let denom = match reduction {
        LossReduction::Mean => valid_count.max(1) as f64,
        LossReduction::Sum | LossReduction::None => 1.0,
    };
    let eps = label_smoothing.clamp(0.0, 1.0) as f64;
    let smooth_per_cls = eps / vocab as f64;
    let mut total = 0.0f64;
    let mut dlogits = vec![0.0f32; rows * vocab];
    let mut log_p_buf = vec![0.0f64; vocab];
    for (r, &t) in targets[..rows].iter().enumerate() {
        if ignore_index == Some(t) {
            continue;
        }
        let tu = t as usize;
        if tu >= vocab {
            continue;
        }
        let base = r * vocab;
        let row = &logits[base..base + vocab];
        if eps == 0.0 {
            // Exact Barron arXiv:2610.31642 target-excluded cross-entropy:
            // loss = softplus(logsumexp_{c != tu}(z_c - z_tu)), g_tu = -sum_{c != tu} p_c.
            let z_t = row[tu] as f64;
            if !z_t.is_finite() {
                continue;
            }
            let mut m_other = f64::NEG_INFINITY;
            for (c, &v) in row.iter().enumerate() {
                if c != tu {
                    let d = v as f64 - z_t;
                    if d > m_other {
                        m_other = d;
                    }
                }
            }
            let loss_r = if m_other.is_finite() {
                let mut sum_other = 0.0f64;
                for (c, &v) in row.iter().enumerate() {
                    if c != tu {
                        sum_other += ((v as f64 - z_t) - m_other).exp();
                    }
                }
                if sum_other > 0.0 && sum_other.is_finite() {
                    opt_softplus_f64(m_other + sum_other.ln())
                } else {
                    0.0
                }
            } else {
                0.0
            };
            total += loss_r;
            let mut sum_p_other = 0.0f64;
            for (c, &v) in row.iter().enumerate() {
                if c != tu {
                    let p_c = ((v as f64 - z_t) - loss_r).exp();
                    sum_p_other += p_c;
                    dlogits[base + c] = (p_c / denom) as f32;
                }
            }
            dlogits[base + tu] = (-sum_p_other / denom) as f32;
        } else {
            if !collapse_free_log_softmax_row_f64(row, &mut log_p_buf) {
                continue;
            }
            let mut a = 0usize;
            let mut lp_max = f64::NEG_INFINITY;
            for (c, &lp) in log_p_buf.iter().enumerate() {
                if lp > lp_max {
                    lp_max = lp;
                    a = c;
                }
            }
            let mut sum_g_other = 0.0f64;
            for (c, &lp) in log_p_buf.iter().enumerate() {
                let q = if c == tu {
                    1.0 - eps + smooth_per_cls
                } else {
                    smooth_per_cls
                };
                total += -q * lp;
                if c != a {
                    let g = lp.exp() - q;
                    sum_g_other += g;
                    dlogits[base + c] = (g / denom) as f32;
                }
            }
            dlogits[base + a] = (-sum_g_other / denom) as f32;
        }
    }
    Ok(((total / denom) as f32, dlogits))
}

/// Cancellation-free & collapse-free Soft-Target Cross-Entropy (Barron et al., arXiv:2610.31642 Sec. 3).
///
/// Computes `loss = mean_r(-sum_c softmax(z_T)_c * log_softmax(z_S)_c)` and `dL/dz_S`
/// via centered logit differences `d`, `s = d - log1p(sum(p * expm1(d)))`, `u = p * expm1(s)`,
/// and `g = (u - q * sum(u)) / rows`, eliminating catastrophic cancellation when `z_S ~= z_T`
/// (exact `0.0` gradient whenever `z_S == z_T + const`).
pub fn compute_soft_target_cross_entropy_host(
    student_logits: &[f32],
    teacher_logits: &[f32],
    rows: usize,
    cols: usize,
) -> ComputeResult<(f32, Vec<f32>)> {
    if student_logits.len() != rows * cols || teacher_logits.len() != rows * cols {
        return Err(ComputeError::InvalidArgument(
            "soft_target_cross_entropy student/teacher shape mismatch",
        ));
    }
    if rows == 0 || cols == 0 {
        return Ok((0.0, vec![0.0f32; rows * cols]));
    }
    let denom = rows as f64;
    let mut total_loss = 0.0f64;
    let mut d_student = vec![0.0f32; rows * cols];
    let mut log_q = vec![0.0f64; cols];
    let mut log_p = vec![0.0f64; cols];
    let mut p = vec![0.0f64; cols];
    let mut q = vec![0.0f64; cols];
    let mut d_buf = vec![0.0f64; cols];
    let mut u_buf = vec![0.0f64; cols];

    for r in 0..rows {
        let base = r * cols;
        let zs = &student_logits[base..base + cols];
        let zt = &teacher_logits[base..base + cols];
        if !collapse_free_log_softmax_row_f64(zs, &mut log_q)
            || !collapse_free_log_softmax_row_f64(zt, &mut log_p)
        {
            continue;
        }
        let mut mean_delta = 0.0f64;
        for c in 0..cols {
            p[c] = log_p[c].exp();
            q[c] = log_q[c].exp();
            let delta = zs[c] as f64 - zt[c] as f64;
            mean_delta += p[c] * delta;
            total_loss += -p[c] * log_q[c];
        }
        let mut max_d = f64::NEG_INFINITY;
        for c in 0..cols {
            let d = (zs[c] as f64 - zt[c] as f64) - mean_delta;
            d_buf[c] = d;
            if d > max_d {
                max_d = d;
            }
        }
        let use_expm1_path = max_d <= 40.0;
        let log_z_ratio = if use_expm1_path {
            let mut sum_p_expm1_d = 0.0f64;
            for c in 0..cols {
                sum_p_expm1_d += p[c] * d_buf[c].exp_m1();
            }
            sum_p_expm1_d.ln_1p()
        } else {
            0.0
        };
        let mut sum_u = 0.0f64;
        for c in 0..cols {
            let s = if use_expm1_path {
                d_buf[c] - log_z_ratio
            } else {
                log_q[c] - log_p[c]
            };
            let u = if s <= 40.0 {
                p[c] * s.exp_m1()
            } else {
                q[c] - p[c]
            };
            u_buf[c] = u;
            sum_u += u;
        }
        for c in 0..cols {
            d_student[base + c] = ((u_buf[c] - q[c] * sum_u) / denom) as f32;
        }
    }
    Ok(((total_loss / denom) as f32, d_student))
}

pub fn compute_smooth_l1_loss_host(
    pred: &[f32],
    target: &[f32],
    beta: f32,
    reduction: LossReduction,
) -> (f32, Vec<f32>) {
    let n = pred.len();
    let denom = match reduction {
        LossReduction::Mean => n.max(1) as f64,
        LossReduction::Sum | LossReduction::None => 1.0,
    };
    let b = beta.max(1e-8) as f64;
    let mut total = 0.0f64;
    let mut dpred = vec![0.0f32; n];
    for i in 0..n {
        let diff = pred[i] as f64 - target[i] as f64;
        let ad = diff.abs();
        if ad < b {
            total += 0.5 * diff * diff / b;
            dpred[i] = ((diff / b) / denom) as f32;
        } else {
            total += ad - 0.5 * b;
            dpred[i] = (diff.signum() / denom) as f32;
        }
    }
    ((total / denom) as f32, dpred)
}

pub fn compute_cosine_embedding_loss_host(
    x1: &[f32],
    x2: &[f32],
    y_sign: &[f32],
    batch: usize,
    dim: usize,
    margin: f32,
    eps: f32,
) -> (f32, Vec<f32>, Vec<f32>) {
    let mut dx1 = vec![0.0f32; batch * dim];
    let mut dx2 = vec![0.0f32; batch * dim];
    let mut total = 0.0f64;
    let inv_b = 1.0 / batch.max(1) as f64;
    for (b, &ys) in y_sign[..batch].iter().enumerate() {
        let base = b * dim;
        let (mut dot, mut n1, mut n2) = (0.0f64, eps as f64, eps as f64);
        for j in 0..dim {
            let a = x1[base + j] as f64;
            let c = x2[base + j] as f64;
            dot += a * c;
            n1 += a * a;
            n2 += c * c;
        }
        let rn1 = n1.sqrt();
        let rn2 = n2.sqrt();
        let cos = dot / (rn1 * rn2);
        let (loss_b, dcos) = if ys >= 0.0 {
            (1.0 - cos, -inv_b)
        } else {
            let raw = cos - margin as f64;
            if raw > 0.0 {
                (raw, inv_b)
            } else {
                (0.0, 0.0)
            }
        };
        total += loss_b;
        if dcos != 0.0 {
            let inv_denom = 1.0 / (rn1 * rn2);
            for j in 0..dim {
                let a = x1[base + j] as f64;
                let c = x2[base + j] as f64;
                dx1[base + j] = (dcos * (c * inv_denom - cos * a / n1)) as f32;
                dx2[base + j] = (dcos * (a * inv_denom - cos * c / n2)) as f32;
            }
        }
    }
    ((total * inv_b) as f32, dx1, dx2)
}

pub fn compute_margin_ranking_loss_host(
    x1: &[f32],
    x2: &[f32],
    y_sign: &[f32],
    margin: f32,
) -> (f32, Vec<f32>, Vec<f32>) {
    let n = x1.len();
    let inv_n = 1.0 / n.max(1) as f64;
    let mut total = 0.0f64;
    let mut dx1 = vec![0.0f32; n];
    let mut dx2 = vec![0.0f32; n];
    for i in 0..n {
        let y = y_sign[i] as f64;
        let raw = -y * (x1[i] as f64 - x2[i] as f64) + margin as f64;
        if raw > 0.0 {
            total += raw;
            dx1[i] = (-y * inv_n) as f32;
            dx2[i] = (y * inv_n) as f32;
        }
    }
    ((total * inv_n) as f32, dx1, dx2)
}
