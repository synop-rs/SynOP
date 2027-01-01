#![forbid(unsafe_code)]

//! Unified CPU/CUDA Dispatch for Priority 2 Fused Optimizers, `GradScaler` finite check,
//! `PReLU`, `LogSoftmax`, `GeGLU`, and Enhanced Losses (`NLLLoss`, `CrossEntropyEx`, `SmoothL1`,
//! `CosineEmbedding`, `MarginRanking`).

use synop_hal::CopyEndpoint;
use crate::backend::{copy_back_inplace, resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode};

use crate::kernels::optim_cpu::{self as ocpu, LossReduction};
use crate::kernels::optim_cuda as ocuda;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor, FiniteGuardPolicy};

fn dims_i64(t: &DenseTensor) -> Vec<i64> {
    (0..t.rank()).map(|i| t.dims()[i] as i64).collect()
}

#[allow(clippy::too_many_arguments)]
pub fn sgd_fused_step(
    ctx: &ComputeContext,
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
    ensure_contiguous!(ctx, grad);
    ensure_contiguous_mut!(param, vel);
    grad.assert_finite_if_strict(ctx, "sgd_fused_step")?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_sgd_fused_step(ctx.require_cpu_device()?, param, grad, vel, lr, momentum, dampening, weight_decay, nesterov, step),
        DomainDispatchMode::NativeCuda => ocuda::cuda_sgd_fused_step(ctx, param, grad, vel, lr, momentum, dampening, weight_decay, nesterov, step),
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let mut ph = param.to_device(ctx, &cpu)?;
            let gh = grad.to_device(ctx, &cpu)?;
            let mut vh = vel.to_device(ctx, &cpu)?;
            ocpu::cpu_sgd_fused_step(cpu.require_cpu_device()?, &mut ph, &gh, &mut vh, lr, momentum, dampening, weight_decay, nesterov, step)?;
            copy_back_inplace(&cpu, &ph, ctx, param)?;
            copy_back_inplace(&cpu, &vh, ctx, vel)?;
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adam_fused_step(
    ctx: &ComputeContext,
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
    ensure_contiguous!(ctx, grad);
    ensure_contiguous_mut!(param, m, v);
    ensure_contiguous_opt_mut!(v_max);
    grad.assert_finite_if_strict(ctx, "adam_fused_step")?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_adam_fused_step(ctx.require_cpu_device()?, param, grad, m, v, v_max, lr, beta1, beta2, eps, weight_decay, decoupled_wd, step),
        DomainDispatchMode::NativeCuda => ocuda::cuda_adam_fused_step(ctx, param, grad, m, v, v_max, lr, beta1, beta2, eps, weight_decay, decoupled_wd, step),
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let mut ph = param.to_device(ctx, &cpu)?;
            let gh = grad.to_device(ctx, &cpu)?;
            let mut mh = m.to_device(ctx, &cpu)?;
            let mut vh = v.to_device(ctx, &cpu)?;
            let mut vmh = match v_max.as_deref() {
                Some(vm) => Some(vm.to_device(ctx, &cpu)?),
                None => None,
            };
            ocpu::cpu_adam_fused_step(cpu.require_cpu_device()?, &mut ph, &gh, &mut mh, &mut vh, vmh.as_mut(), lr, beta1, beta2, eps, weight_decay, decoupled_wd, step)?;
            copy_back_inplace(&cpu, &ph, ctx, param)?;
            copy_back_inplace(&cpu, &mh, ctx, m)?;
            copy_back_inplace(&cpu, &vh, ctx, v)?;
            if let (Some(vmh_t), Some(vm_dev)) = (vmh, v_max) {
                copy_back_inplace(&cpu, &vmh_t, ctx, vm_dev)?;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rmsprop_fused_step(
    ctx: &ComputeContext,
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
    ensure_contiguous!(ctx, grad);
    ensure_contiguous_mut!(param, v, buf, g_avg);
    grad.assert_finite_if_strict(ctx, "rmsprop_fused_step")?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_rmsprop_fused_step(param, grad, v, buf, g_avg, lr, alpha, eps, weight_decay, momentum, centered),
        DomainDispatchMode::NativeCuda => ocuda::cuda_rmsprop_fused_step(ctx, param, grad, v, buf, g_avg, lr, alpha, eps, weight_decay, momentum, centered),
        DomainDispatchMode::HostBridged => Err(ComputeError::InvalidArgument("unsupported device for rmsprop_fused_step")),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adagrad_fused_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    sum_sq: &mut DenseTensor,
    lr: f32,
    lr_decay: f32,
    weight_decay: f32,
    eps: f32,
    step: u32,
) -> ComputeResult<()> {
    ensure_contiguous!(ctx, grad);
    ensure_contiguous_mut!(param, sum_sq);
    grad.assert_finite_if_strict(ctx, "adagrad_fused_step")?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_adagrad_fused_step(param, grad, sum_sq, lr, lr_decay, weight_decay, eps, step),
        DomainDispatchMode::NativeCuda => ocuda::cuda_adagrad_fused_step(ctx, param, grad, sum_sq, lr, lr_decay, weight_decay, eps, step),
        DomainDispatchMode::HostBridged => Err(ComputeError::InvalidArgument("unsupported device for adagrad_fused_step")),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adadelta_fused_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    sq_avg: &mut DenseTensor,
    acc_delta: &mut DenseTensor,
    lr: f32,
    rho: f32,
    eps: f32,
    weight_decay: f32,
) -> ComputeResult<()> {
    ensure_contiguous!(ctx, grad);
    ensure_contiguous_mut!(param, sq_avg, acc_delta);
    grad.assert_finite_if_strict(ctx, "adadelta_fused_step")?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_adadelta_fused_step(param, grad, sq_avg, acc_delta, lr, rho, eps, weight_decay),
        DomainDispatchMode::NativeCuda => ocuda::cuda_adadelta_fused_step(ctx, param, grad, sq_avg, acc_delta, lr, rho, eps, weight_decay),
        DomainDispatchMode::HostBridged => Err(ComputeError::InvalidArgument("unsupported device for adadelta_fused_step")),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn nadam_fused_step(
    ctx: &ComputeContext,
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
    ensure_contiguous!(ctx, grad);
    ensure_contiguous_mut!(param, m, v);
    grad.assert_finite_if_strict(ctx, "nadam_fused_step")?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_nadam_fused_step(param, grad, m, v, lr, beta1, beta2, eps, weight_decay, mu_t, mu_next, prod_mu_t, prod_mu_next, step),
        DomainDispatchMode::NativeCuda => ocuda::cuda_nadam_fused_step(ctx, param, grad, m, v, lr, beta1, beta2, eps, weight_decay, mu_t, mu_next, prod_mu_t, prod_mu_next, step),
        DomainDispatchMode::HostBridged => Err(ComputeError::InvalidArgument("unsupported device for nadam_fused_step")),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn radam_fused_step(
    ctx: &ComputeContext,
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
    ensure_contiguous!(ctx, grad);
    ensure_contiguous_mut!(param, m, v);
    grad.assert_finite_if_strict(ctx, "radam_fused_step")?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_radam_fused_step(param, grad, m, v, lr, beta1, beta2, eps, weight_decay, step),
        DomainDispatchMode::NativeCuda => ocuda::cuda_radam_fused_step(ctx, param, grad, m, v, lr, beta1, beta2, eps, weight_decay, step),
        DomainDispatchMode::HostBridged => Err(ComputeError::InvalidArgument("unsupported device for radam_fused_step")),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn lion_fused_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
) -> ComputeResult<()> {
    ensure_contiguous!(ctx, grad);
    ensure_contiguous_mut!(param, m);
    grad.assert_finite_if_strict(ctx, "lion_fused_step")?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_lion_fused_step(ctx.require_cpu_device()?, param, grad, m, lr, beta1, beta2, weight_decay),
        DomainDispatchMode::NativeCuda => ocuda::cuda_lion_fused_step(ctx, param, grad, m, lr, beta1, beta2, weight_decay),
        DomainDispatchMode::HostBridged => Err(ComputeError::InvalidArgument("unsupported device for lion_fused_step")),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adafactor_step(
    ctx: &ComputeContext,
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
    ensure_contiguous!(ctx, grad);
    ensure_contiguous_mut!(param, v_row);
    ensure_contiguous_opt_mut!(v_col);
    grad.assert_finite_if_strict(ctx, "adafactor_step")?;
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCpu {
        return ocpu::cpu_adafactor_step(param, grad, v_row, v_col, lr, beta2_t, eps1, clip_threshold, weight_decay);
    }
    // Exact FP64-accumulated Adafactor factored row/col moment update on CUDA (writes updated tensors back in-place).
    let mut p_h = param.to_f32_vec(ctx)?;
    let g_h = grad.to_f32_vec(ctx)?;
    if ctx.finite_guard_policy() == FiniteGuardPolicy::StrictFinite {
        synop_dtype::validate_slice_f32(&g_h).map_err(|(index, kind)| ComputeError::NonFinite {
            op: "adafactor_step",
            index,
            kind,
        })?;
    }
    let mut vr_h = v_row.to_f32_vec(ctx)?;
    let n = p_h.len();
    let mut u = vec![0.0f32; n];
    if let Some(vc_t) = v_col {
        let mut vc_h = vc_t.to_f32_vec(ctx)?;
        let rows = vr_h.len();
        let cols = vc_h.len();
        for r in 0..rows {
            let mut ms = 0.0f64;
            for c in 0..cols {
                let g = g_h[r * cols + c] as f64;
                ms += g * g + eps1 as f64;
            }
            vr_h[r] = (beta2_t as f64 * vr_h[r] as f64 + (1.0 - beta2_t as f64) * (ms / cols as f64)) as f32;
        }
        for c in 0..cols {
            let mut ms = 0.0f64;
            for r in 0..rows {
                let g = g_h[r * cols + c] as f64;
                ms += g * g + eps1 as f64;
            }
            vc_h[c] = (beta2_t as f64 * vc_h[c] as f64 + (1.0 - beta2_t as f64) * (ms / rows as f64)) as f32;
        }
        let vr_mean = (vr_h.iter().map(|&x| x as f64).sum::<f64>() / rows as f64).max(1e-30);
        for r in 0..rows {
            let rs = (vr_h[r] as f64) / vr_mean;
            for c in 0..cols {
                u[r * cols + c] = (g_h[r * cols + c] as f64 / (rs * vc_h[c] as f64).max(1e-30).sqrt()) as f32;
            }
        }
        copy_f32_into_device(ctx, &vc_h, vc_t)?;
    } else {
        for i in 0..n {
            vr_h[i] = beta2_t * vr_h[i] + (1.0 - beta2_t) * (g_h[i] * g_h[i] + eps1);
            u[i] = g_h[i] / vr_h[i].max(1e-30).sqrt();
        }
    }
    let rms = (u.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / n as f64).sqrt() as f32;
    let denom = (rms / clip_threshold).max(1.0);
    for i in 0..n {
        p_h[i] = p_h[i] * (1.0 - lr * weight_decay) - lr * (u[i] / denom);
    }
    copy_f32_into_device(ctx, &vr_h, v_row)?;
    copy_f32_into_device(ctx, &p_h, param)?;
    Ok(())
}

fn copy_f32_into_device(ctx: &ComputeContext, data: &[f32], dst: &mut DenseTensor) -> ComputeResult<()> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    ctx.device().copy_async(
        ctx.stream().as_ref(),
        CopyEndpoint::host_slice(&bytes, false),
        CopyEndpoint::device_buf(dst.buffer(), 0),
        bytes.len(),
    )?;
    ctx.synchronize()?;
    Ok(())
}

pub fn unscale_and_check_finite(
    ctx: &ComputeContext,
    grad: &mut DenseTensor,
    inv_scale: f32,
) -> ComputeResult<bool> {
    ensure_contiguous_mut!(grad);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_unscale_and_check_finite(grad, inv_scale),
        DomainDispatchMode::NativeCuda => ocuda::cuda_unscale_and_check_finite(ctx, grad, inv_scale),
        DomainDispatchMode::HostBridged => Err(ComputeError::InvalidArgument("unsupported device for unscale_and_check_finite")),
    }
}

pub fn prelu(ctx: &ComputeContext, x: &DenseTensor, weight: &DenseTensor) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let weight = weight.as_contiguous(ctx)?;
    let (x, weight) = (x.as_ref(), weight.as_ref());
    let mut out = DenseTensor::allocate(ctx, &dims_i64(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_prelu_fwd_f32(ctx.require_cpu_device()?, x, weight, &mut out)?,
        DomainDispatchMode::NativeCuda => ocuda::cuda_prelu_fwd_f32(ctx, x, weight, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for prelu")),
    }
    Ok(out)
}

pub fn prelu_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let dy = dy.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let weight = weight.as_contiguous(ctx)?;
    let (dy, x, weight) = (dy.as_ref(), x.as_ref(), weight.as_ref());
    let mut dx = DenseTensor::allocate(ctx, &dims_i64(x), x.dtype())?;
    let mut dw = DenseTensor::allocate(ctx, &dims_i64(weight), weight.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_prelu_bwd_f32(dy, x, weight, &mut dx, &mut dw)?,
        DomainDispatchMode::NativeCuda => ocuda::cuda_prelu_bwd_f32(ctx, dy, x, weight, &mut dx, &mut dw)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for prelu_bwd")),
    }
    Ok((dx, dw))
}

pub fn log_softmax(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let mut out = DenseTensor::allocate(ctx, &dims_i64(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_log_softmax_fwd_f32(ctx.require_cpu_device()?, x, &mut out)?,
        DomainDispatchMode::NativeCuda => ocuda::cuda_log_softmax_fwd_f32(ctx, x, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for log_softmax")),
    }
    Ok(out)
}

pub fn log_softmax_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    y: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let y = y.as_contiguous(ctx)?;
    let (dy, y) = (dy.as_ref(), y.as_ref());
    let mut dx = DenseTensor::allocate(ctx, &dims_i64(y), y.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_log_softmax_bwd_f32(dy, y, &mut dx)?,
        DomainDispatchMode::NativeCuda => ocuda::cuda_log_softmax_bwd_f32(ctx, dy, y, &mut dx)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for log_softmax_bwd")),
    }
    Ok(dx)
}

pub fn geglu(ctx: &ComputeContext, gate: &DenseTensor, up: &DenseTensor) -> ComputeResult<DenseTensor> {
    let gate = gate.as_contiguous(ctx)?;
    let up = up.as_contiguous(ctx)?;
    let (gate, up) = (gate.as_ref(), up.as_ref());
    let mut out = DenseTensor::allocate(ctx, &dims_i64(gate), gate.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_geglu_fwd_f32(ctx.require_cpu_device()?, gate, up, &mut out)?,
        DomainDispatchMode::NativeCuda => ocuda::cuda_geglu_fwd_f32(ctx, gate, up, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for geglu")),
    }
    Ok(out)
}

pub fn geglu_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    gate: &DenseTensor,
    up: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let dy = dy.as_contiguous(ctx)?;
    let gate = gate.as_contiguous(ctx)?;
    let up = up.as_contiguous(ctx)?;
    let (dy, gate, up) = (dy.as_ref(), gate.as_ref(), up.as_ref());
    let mut dgate = DenseTensor::allocate(ctx, &dims_i64(gate), gate.dtype())?;
    let mut dup = DenseTensor::allocate(ctx, &dims_i64(up), up.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => ocpu::cpu_geglu_bwd_f32(ctx.require_cpu_device()?, dy, gate, up, &mut dgate, &mut dup)?,
        DomainDispatchMode::NativeCuda => ocuda::cuda_geglu_bwd_f32(ctx, dy, gate, up, &mut dgate, &mut dup)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for geglu_bwd")),
    }
    Ok((dgate, dup))
}

pub fn nll_loss_fwd_bwd(
    ctx: &ComputeContext,
    log_probs: &DenseTensor,
    targets: &DenseTensor,
    ignore_index: Option<u32>,
    reduction: LossReduction,
) -> ComputeResult<(f32, DenseTensor)> {
    ensure_contiguous!(ctx, log_probs, targets);
    let cols = log_probs.dims()[log_probs.rank() - 1];
    let rows = log_probs.numel() / cols;
    let lp_h = log_probs.to_f32_vec(ctx)?;
    let tgt_h = targets.to_u32_vec(ctx)?;
    let (loss, dlp_h) = ocpu::compute_nll_loss_host(&lp_h, &tgt_h, rows, cols, ignore_index, reduction)?;
    ctx.assert_finite_f32_if_strict(loss, "nll_loss_fwd_bwd")?;
    let dlp = DenseTensor::from_f32_slice(ctx, &dims_i64(log_probs), &dlp_h)?;
    dlp.assert_finite_if_strict(ctx, "nll_loss_fwd_bwd")?;
    Ok((loss, dlp))
}

pub fn cross_entropy_ex_fwd_bwd(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &DenseTensor,
    ignore_index: Option<u32>,
    label_smoothing: f32,
    reduction: LossReduction,
) -> ComputeResult<(f32, DenseTensor)> {
    ensure_contiguous!(ctx, logits, targets);
    let cols = logits.dims()[logits.rank() - 1];
    let rows = logits.numel() / cols;
    let l_h = logits.to_f32_vec(ctx)?;
    let tgt_h = targets.to_u32_vec(ctx)?;
    let (loss, dl_h) = ocpu::compute_cross_entropy_ex_host(
        &l_h,
        &tgt_h,
        rows,
        cols,
        ignore_index,
        label_smoothing,
        reduction,
    )?;
    ctx.assert_finite_f32_if_strict(loss, "cross_entropy_ex_fwd_bwd")?;
    let dl = DenseTensor::from_f32_slice(ctx, &dims_i64(logits), &dl_h)?;
    dl.assert_finite_if_strict(ctx, "cross_entropy_ex_fwd_bwd")?;
    Ok((loss, dl))
}

/// Cancellation-free & collapse-free Soft-Target Cross-Entropy (Barron et al., arXiv:2610.31642).
///
/// Computes `mean_r(-sum_c softmax(teacher_logits)_c * log_softmax(student_logits)_c)` and its
/// exact gradient w.r.t. `student_logits`, eliminating catastrophic cancellation when
/// `student_logits ~= teacher_logits` (guaranteed exact `0.0` gradient when equal up to a constant).
pub fn soft_target_cross_entropy_fwd_bwd(
    ctx: &ComputeContext,
    student_logits: &DenseTensor,
    teacher_logits: &DenseTensor,
) -> ComputeResult<(f32, DenseTensor)> {
    ensure_contiguous!(ctx, student_logits, teacher_logits);
    if student_logits.dims() != teacher_logits.dims() || student_logits.rank() == 0 {
        return Err(ComputeError::InvalidArgument(
            "soft_target_cross_entropy_fwd_bwd requires matching non-scalar shapes",
        ));
    }
    let cols = student_logits.dims()[student_logits.rank() - 1];
    let rows = student_logits.numel() / cols;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let mut d_student = DenseTensor::allocate(ctx, &dims_i64(student_logits), student_logits.dtype())?;
            let loss = ocuda::cuda_soft_target_cross_entropy_fwd_bwd_f32(
                ctx,
                student_logits,
                teacher_logits,
                &mut d_student,
            )?;
            ctx.assert_finite_f32_if_strict(loss, "soft_target_cross_entropy_fwd_bwd")?;
            d_student.assert_finite_if_strict(ctx, "soft_target_cross_entropy_fwd_bwd")?;
            Ok((loss, d_student))
        }
        DomainDispatchMode::NativeCpu | DomainDispatchMode::HostBridged => {
            let zs_h = student_logits.to_f32_vec(ctx)?;
            let zt_h = teacher_logits.to_f32_vec(ctx)?;
            let (loss, d_h) = ocpu::compute_soft_target_cross_entropy_host(&zs_h, &zt_h, rows, cols)?;
            ctx.assert_finite_f32_if_strict(loss, "soft_target_cross_entropy_fwd_bwd")?;
            let d_student = DenseTensor::from_f32_slice(ctx, &dims_i64(student_logits), &d_h)?;
            d_student.assert_finite_if_strict(ctx, "soft_target_cross_entropy_fwd_bwd")?;
            Ok((loss, d_student))
        }
    }
}

pub fn smooth_l1_loss_fwd_bwd(
    ctx: &ComputeContext,
    pred: &DenseTensor,
    target: &DenseTensor,
    beta: f32,
    reduction: LossReduction,
) -> ComputeResult<(f32, DenseTensor)> {
    ensure_contiguous!(ctx, pred, target);
    let p_h = pred.to_f32_vec(ctx)?;
    let t_h = target.to_f32_vec(ctx)?;
    let (loss, dp_h) = ocpu::compute_smooth_l1_loss_host(&p_h, &t_h, beta, reduction);
    ctx.assert_finite_f32_if_strict(loss, "smooth_l1_loss_fwd_bwd")?;
    let dp = DenseTensor::from_f32_slice(ctx, &dims_i64(pred), &dp_h)?;
    dp.assert_finite_if_strict(ctx, "smooth_l1_loss_fwd_bwd")?;
    Ok((loss, dp))
}

pub fn cosine_embedding_loss_fwd_bwd(
    ctx: &ComputeContext,
    x1: &DenseTensor,
    x2: &DenseTensor,
    y_sign: &DenseTensor,
    margin: f32,
    eps: f32,
) -> ComputeResult<(f32, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, x1, x2, y_sign);
    let (batch, dim) = (x1.dims()[0], x1.dims()[1]);
    let x1_h = x1.to_f32_vec(ctx)?;
    let x2_h = x2.to_f32_vec(ctx)?;
    let ys_h = y_sign.to_f32_vec(ctx)?;
    let (loss, dx1_h, dx2_h) =
        ocpu::compute_cosine_embedding_loss_host(&x1_h, &x2_h, &ys_h, batch, dim, margin, eps);
    ctx.assert_finite_f32_if_strict(loss, "cosine_embedding_loss_fwd_bwd")?;
    let dx1 = DenseTensor::from_f32_slice(ctx, &dims_i64(x1), &dx1_h)?;
    let dx2 = DenseTensor::from_f32_slice(ctx, &dims_i64(x2), &dx2_h)?;
    dx1.assert_finite_if_strict(ctx, "cosine_embedding_loss_fwd_bwd")?;
    dx2.assert_finite_if_strict(ctx, "cosine_embedding_loss_fwd_bwd")?;
    Ok((loss, dx1, dx2))
}

pub fn margin_ranking_loss_fwd_bwd(
    ctx: &ComputeContext,
    x1: &DenseTensor,
    x2: &DenseTensor,
    y_sign: &DenseTensor,
    margin: f32,
) -> ComputeResult<(f32, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, x1, x2, y_sign);
    let x1_h = x1.to_f32_vec(ctx)?;
    let x2_h = x2.to_f32_vec(ctx)?;
    let ys_h = y_sign.to_f32_vec(ctx)?;
    let (loss, dx1_h, dx2_h) = ocpu::compute_margin_ranking_loss_host(&x1_h, &x2_h, &ys_h, margin);
    ctx.assert_finite_f32_if_strict(loss, "margin_ranking_loss_fwd_bwd")?;
    let dx1 = DenseTensor::from_f32_slice(ctx, &dims_i64(x1), &dx1_h)?;
    let dx2 = DenseTensor::from_f32_slice(ctx, &dims_i64(x2), &dx2_h)?;
    dx1.assert_finite_if_strict(ctx, "margin_ranking_loss_fwd_bwd")?;
    dx2.assert_finite_if_strict(ctx, "margin_ranking_loss_fwd_bwd")?;
    Ok((loss, dx1, dx2))
}
