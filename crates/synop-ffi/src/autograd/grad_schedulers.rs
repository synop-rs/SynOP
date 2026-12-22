use core::ptr::NonNull;
use synop_autograd::{
    CosineAnnealingWarmRestarts, CosineWarmupScheduler, ExponentialLR, GradAccumulator,
    GradScaler, LinearLR, LrScheduler, MultiStepLR, OneCycleLR, PolynomialLR, ReduceLROnPlateau,
    StepLR, VerifiedGrads, clip_grad_norm_ as rust_clip_grad_norm,
};
use synop_compute::DenseTensor;
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::types::{
    SynopGradAccumulatorHandle, SynopGradScalerHandle, SynopOptimizerHandle,
    SynopReduceLrOnPlateauHandle, collect_const_tensors, collect_mut_tensor_ptrs,
    write_back_mut_tensors,
};

// ============================================================================
// 4. clip_grad_norm_, VerifiedGrads, GradScaler & GradAccumulator
// ============================================================================

/// Clips global L2 gradient norm in-place over `grads[0..count]` (`clip_grad_norm_`).
#[no_mangle]
pub extern "C" fn synop_autograd_clip_grad_norm(
    grads: *const *mut SynopTensorHandle,
    count: usize,
    max_norm: f32,
    out_total_norm: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let (g_nns, mut g_owned) = collect_mut_tensor_ptrs(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        let total = rust_clip_grad_norm(&ctx, &mut g_owned, max_norm).map_err(map_compute_err)?;
        write_back_mut_tensors(&g_nns, g_owned);
        if let Some(on) = NonNull::new(out_total_norm) {
            // SAFETY: `on` is non-null and writable per C API contract.
            unsafe {
                *on.as_ptr() = total;
            }
        }
        Ok(())
    })
}

/// Fused single-pass finite verification + global L2 norm computation (`VerifiedGrads::verify`).
#[no_mangle]
pub extern "C" fn synop_autograd_verify_grads(
    grads: *const *const SynopTensorHandle,
    count: usize,
    out_total_norm: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let g_owned = collect_const_tensors(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        let verified = VerifiedGrads::verify(&ctx, &g_owned).map_err(map_compute_err)?;
        if let Some(on) = NonNull::new(out_total_norm) {
            // SAFETY: `on` is non-null and writable per C API contract.
            unsafe {
                *on.as_ptr() = verified.total_norm().get();
            }
        }
        Ok(())
    })
}

/// Creates a `SynopGradScalerHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_new(
    init_scale: f32,
    growth_factor: f32,
    backoff_factor: f32,
    growth_interval: usize,
    out_handle: *mut *mut SynopGradScalerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopGradScalerHandle::into_raw(GradScaler::new(
            init_scale,
            growth_factor,
            backoff_factor,
            growth_interval,
        ));
        Ok(())
    })
}

/// Frees a `SynopGradScalerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_free(handle: *mut SynopGradScalerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopGradScalerHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_scale(
    handle: *const SynopGradScalerHandle,
    out_scale: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_scale, "out_scale")?;
        *out = h.inner.scale;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_skipped_steps(
    handle: *const SynopGradScalerHandle,
    out_skipped: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_skipped, "out_skipped")?;
        *out = h.inner.skipped_steps;
        Ok(())
    })
}

/// Scales `grads[0..count]` in-place by the current loss scale factor.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_scale_grads_inplace(
    handle: *const SynopGradScalerHandle,
    grads: *const *mut SynopTensorHandle,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let (g_nns, mut g_owned) = collect_mut_tensor_ptrs(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        h.inner
            .scale_grads_inplace(&ctx, &mut g_owned)
            .map_err(map_compute_err)?;
        write_back_mut_tensors(&g_nns, g_owned);
        Ok(())
    })
}

/// Unscales `grads`, checks finiteness, applies `opt.step()` iff all finite, and updates scale.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_scaler_step_and_update(
    handle: *mut SynopGradScalerHandle,
    opt: *mut SynopOptimizerHandle,
    params: *const *mut SynopTensorHandle,
    grads: *const *mut SynopTensorHandle,
    count: usize,
    out_applied: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let o = require_non_null_mut(opt, "opt")?;
        let applied_ref = require_non_null_mut(out_applied, "out_applied")?;
        let (p_nns, mut p_owned) = collect_mut_tensor_ptrs(params, count, "params")?;
        let (g_nns, mut g_owned) = collect_mut_tensor_ptrs(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        let applied = {
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            h.inner
                .step_and_update(&ctx, &mut o.inner, &mut prefs, &mut g_owned)
                .map_err(map_compute_err)?
        };
        write_back_mut_tensors(&p_nns, p_owned);
        write_back_mut_tensors(&g_nns, g_owned);
        *applied_ref = applied;
        Ok(())
    })
}

/// Creates a `SynopGradAccumulatorHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_new(
    out_handle: *mut *mut SynopGradAccumulatorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopGradAccumulatorHandle::into_raw(GradAccumulator::new());
        Ok(())
    })
}

/// Frees a `SynopGradAccumulatorHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_free(handle: *mut SynopGradAccumulatorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopGradAccumulatorHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_micro_steps(
    handle: *const SynopGradAccumulatorHandle,
    out_steps: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_steps, "out_steps")?;
        *out = h.inner.micro_steps();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_tensor_count(
    handle: *const SynopGradAccumulatorHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.tensor_count;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_add_micro_grads(
    handle: *mut SynopGradAccumulatorHandle,
    grads: *const *const SynopTensorHandle,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let owned = collect_const_tensors(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        h.inner
            .add_micro_grads(&ctx, owned)
            .map_err(map_compute_err)?;
        h.tensor_count = count;
        Ok(())
    })
}

/// Finalizes and drains accumulated gradients into `out_grads[0..cap]` (mean over micro-steps).
#[no_mangle]
pub extern "C" fn synop_autograd_grad_accumulator_finish_mean(
    handle: *mut SynopGradAccumulatorHandle,
    out_grads: *mut *mut SynopTensorHandle,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let expected = h.tensor_count;
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = expected;
            }
        }
        if expected == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_grads, cap, "out_grads")?;
        if cap < expected {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_grads cap {cap} < accumulated tensor count {expected}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let mean_grads = h.inner.finish_mean(&ctx).map_err(map_compute_err)?;
        h.tensor_count = 0;
        for (slot, tensor) in dst.iter_mut().zip(mean_grads.into_iter()) {
            *slot = SynopTensorHandle::into_raw(tensor);
        }
        Ok(())
    })
}

// ============================================================================
// 5. Complete 9-Scheduler Suite
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_autograd_cosine_warmup_lr(
    base_lr: f32,
    min_lr: f32,
    warmup_steps: usize,
    total_steps: usize,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = CosineWarmupScheduler {
            base_lr,
            min_lr,
            warmup_steps,
            total_steps,
        };
        *out = LrScheduler::lr_at(&sched, step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_step_lr(
    base_lr: f32,
    step_size: usize,
    gamma: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = StepLR {
            base_lr,
            step_size,
            gamma,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_multi_step_lr(
    base_lr: f32,
    milestones: *const usize,
    milestone_count: usize,
    gamma: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let ms = require_slice(milestones, milestone_count, "milestones")?;
        let sched = MultiStepLR {
            base_lr,
            milestones: ms.to_vec(),
            gamma,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_exponential_lr(
    base_lr: f32,
    gamma: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = ExponentialLR { base_lr, gamma };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_linear_lr(
    base_lr: f32,
    start_factor: f32,
    end_factor: f32,
    total_iters: usize,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = LinearLR {
            base_lr,
            start_factor,
            end_factor,
            total_iters,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_polynomial_lr(
    base_lr: f32,
    end_lr: f32,
    total_iters: usize,
    power: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = PolynomialLR {
            base_lr,
            end_lr,
            total_iters,
            power,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_one_cycle_lr(
    max_lr: f32,
    total_steps: usize,
    pct_start: f32,
    div_factor: f32,
    final_div_factor: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = OneCycleLR {
            max_lr,
            total_steps,
            pct_start,
            div_factor,
            final_div_factor,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_cosine_warm_restarts_lr(
    base_lr: f32,
    t_0: usize,
    t_mult: usize,
    eta_min: f32,
    step: usize,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_lr, "out_lr")?;
        let sched = CosineAnnealingWarmRestarts {
            base_lr,
            eta_min,
            t_0,
            t_mult,
        };
        *out = sched.lr_at(step);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_reduce_lr_on_plateau_new(
    initial_lr: f32,
    factor: f32,
    patience: usize,
    min_lr: f32,
    out_handle: *mut *mut SynopReduceLrOnPlateauHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopReduceLrOnPlateauHandle::into_raw(ReduceLROnPlateau::new(
            initial_lr, factor, patience, min_lr,
        ));
        Ok(())
    })
}

/// Frees a `SynopReduceLrOnPlateauHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_reduce_lr_on_plateau_free(
    handle: *mut SynopReduceLrOnPlateauHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopReduceLrOnPlateauHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_reduce_lr_on_plateau_lr(
    handle: *const SynopReduceLrOnPlateauHandle,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_lr, "out_lr")?;
        *out = h.inner.lr;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_reduce_lr_on_plateau_step_metric(
    handle: *mut SynopReduceLrOnPlateauHandle,
    metric: f32,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_lr, "out_lr")?;
        *out = h.inner.step_metric(metric);
        Ok(())
    })
}

