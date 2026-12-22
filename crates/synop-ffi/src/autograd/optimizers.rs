use core::ffi::c_void;
use core::ptr::NonNull;
use synop_autograd::{
    Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig, Adam,
    AdamConfig, AdamW, AdamWConfig, Lbfgs, LbfgsConfig, Lion, LionConfig, Muon, MuonConfig,
    NAdam, NAdamConfig, Optimizer, RAdam, RAdamConfig, Rmsprop, RmspropConfig, Sgd, SgdConfig,
    VerifiedGrads, muon_newton_schulz_5 as rust_muon_newton_schulz_5,
};
use synop_compute::DenseTensor;
use synop_dtype::PositiveF32;
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_OK, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::types::{
    OptimizerInner, SynopAdadeltaConfig, SynopAdafactorConfig, SynopAdagradConfig,
    SynopAdamConfig, SynopAdamWConfig, SynopLbfgsConfig, SynopLbfgsEvalFn, SynopLbfgsHandle,
    SynopLbfgsStepResult, SynopLionConfig, SynopMuonConfig, SynopMuonHandle, SynopNAdamConfig,
    SynopOptimizerHandle, SynopOptimizerStateDictHandle, SynopParamGroupHandle,
    SynopRAdamConfig, SynopRmspropConfig, SynopSgdConfig, collect_const_tensors,
    collect_mut_tensor_ptrs, map_domain_err, write_back_mut_tensors,
};

// ============================================================================
// 3. Complete 12-Optimizer Suite (10 Unified + Muon + L-BFGS)
// ============================================================================

/// Creates a fused `AdamW` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_adamw_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopAdamWConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = AdamWConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
        };
        let opt = AdamW::new_ex(ctx, &refs, rcfg, c.amsgrad != 0, Vec::new())
            .map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::AdamW(opt));
        Ok(())
    })
}

/// Creates a fused `AdamW` optimizer with explicit `ParamGroup` overrides.
#[no_mangle]
pub extern "C" fn synop_autograd_adamw_with_param_groups(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    groups: *const *const SynopParamGroupHandle,
    group_count: usize,
    cfg: *const SynopAdamWConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let g_ptrs = require_slice(groups, group_count, "groups")?;
        let mut param_groups = Vec::with_capacity(group_count);
        for (i, &gp) in g_ptrs.iter().enumerate() {
            let g = require_non_null(gp, &format!("groups[{i}]"))?;
            param_groups.push(g.inner.clone());
        }
        let ctx = cpu_ctx()?;
        let rcfg = AdamWConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
        };
        let opt = AdamW::new_ex(ctx, &refs, rcfg, c.amsgrad != 0, param_groups)
            .map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::AdamW(opt));
        Ok(())
    })
}

/// Creates a fused `Adam` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_adam_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopAdamConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = AdamConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
            amsgrad: c.amsgrad != 0,
        };
        let opt = Adam::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Adam(opt));
        Ok(())
    })
}

/// Creates a fused `Sgd` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_sgd_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopSgdConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = SgdConfig {
            lr: c.lr,
            momentum: c.momentum,
            weight_decay: c.weight_decay,
            nesterov: c.nesterov != 0,
        };
        let opt = Sgd::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Sgd(opt));
        Ok(())
    })
}

/// Creates a fused `Rmsprop` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_rmsprop_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopRmspropConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = RmspropConfig {
            lr: c.lr,
            alpha: c.alpha,
            eps: c.eps,
            weight_decay: c.weight_decay,
            momentum: c.momentum,
            centered: c.centered != 0,
        };
        let opt = Rmsprop::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Rmsprop(opt));
        Ok(())
    })
}

/// Creates a fused `Adagrad` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_adagrad_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopAdagradConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = AdagradConfig {
            lr: c.lr,
            lr_decay: c.lr_decay,
            weight_decay: c.weight_decay,
            eps: c.eps,
        };
        let opt = Adagrad::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Adagrad(opt));
        Ok(())
    })
}

/// Creates a fused `Adadelta` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_adadelta_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopAdadeltaConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = AdadeltaConfig {
            lr: c.lr,
            rho: c.rho,
            eps: c.eps,
            weight_decay: c.weight_decay,
        };
        let opt = Adadelta::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Adadelta(opt));
        Ok(())
    })
}

/// Creates a fused `NAdam` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_nadam_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopNAdamConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = NAdamConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
            momentum_decay: c.momentum_decay,
        };
        let opt = NAdam::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::NAdam(opt));
        Ok(())
    })
}

/// Creates a fused `RAdam` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_radam_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopRAdamConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = RAdamConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
        };
        let opt = RAdam::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::RAdam(opt));
        Ok(())
    })
}

/// Creates a fused `Lion` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_lion_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopLionConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = LionConfig {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            weight_decay: c.weight_decay,
        };
        let opt = Lion::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Lion(opt));
        Ok(())
    })
}

/// Creates a sublinear-memory `Adafactor` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_adafactor_new(
    params: *const *const SynopTensorHandle,
    param_count: usize,
    cfg: *const SynopAdafactorConfig,
    out_handle: *mut *mut SynopOptimizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let owned = collect_const_tensors(params, param_count, "params")?;
        let refs: Vec<&DenseTensor> = owned.iter().collect();
        let ctx = cpu_ctx()?;
        let rcfg = AdafactorConfig {
            lr: c.lr,
            decay_rate: c.decay_rate,
            eps1: c.eps1,
            clip_threshold: c.clip_threshold,
            weight_decay: c.weight_decay,
        };
        let opt = Adafactor::new(ctx, &refs, rcfg).map_err(map_compute_err)?;
        *out_slot = SynopOptimizerHandle::into_raw(OptimizerInner::Adafactor(opt));
        Ok(())
    })
}

/// Frees a `SynopOptimizerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_free(handle: *mut SynopOptimizerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopOptimizerHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_lr(
    handle: *const SynopOptimizerHandle,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_lr, "out_lr")?;
        *out = h.inner.lr();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_set_lr(
    handle: *mut SynopOptimizerHandle,
    lr: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.set_lr(lr);
        Ok(())
    })
}

/// Sets per-group learning rate on an `AdamW` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_set_group_lr(
    handle: *mut SynopOptimizerHandle,
    group_idx: usize,
    lr: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        match &mut h.inner {
            OptimizerInner::AdamW(o) => {
                o.set_group_lr(group_idx, lr);
                Ok(())
            }
            _ => Err((
                SYNOP_ERR_INVALID_ARG,
                "set_group_lr is only supported on AdamW optimizers".to_string(),
            )),
        }
    })
}

/// Queries the completed step count of an optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_step_count(
    handle: *const SynopOptimizerHandle,
    out_step_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_step_count, "out_step_count")?;
        *out = match &h.inner {
            OptimizerInner::AdamW(o) => o.step_count(),
            other => other.state_dict().map_err(map_compute_err)?.step_count,
        };
        Ok(())
    })
}

/// Queries the factored state element count on an `Adafactor` optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_state_numel(
    handle: *const SynopOptimizerHandle,
    out_numel: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_numel, "out_numel")?;
        match &h.inner {
            OptimizerInner::Adafactor(o) => {
                *out = o.state_numel();
                Ok(())
            }
            _ => Err((
                SYNOP_ERR_INVALID_ARG,
                "state_numel is only supported on Adafactor optimizers".to_string(),
            )),
        }
    })
}

/// Executes an in-place optimizer step over `params[0..count]` using `grads[0..count]`.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_step(
    handle: *mut SynopOptimizerHandle,
    params: *const *mut SynopTensorHandle,
    grads: *const *const SynopTensorHandle,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let (p_nns, mut p_owned) = collect_mut_tensor_ptrs(params, count, "params")?;
        let g_owned = collect_const_tensors(grads, count, "grads")?;
        let grefs: Vec<&DenseTensor> = g_owned.iter().collect();
        {
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            h.inner.step(&mut prefs, &grefs).map_err(map_compute_err)?;
        }
        write_back_mut_tensors(&p_nns, p_owned);
        Ok(())
    })
}

/// Executes a verified in-place optimizer step: fused `VerifiedGrads::clip_and_verify` (if
/// `clip_max_norm > 0.0`) or `VerifiedGrads::verify` followed by `Optimizer::step_verified`.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_step_verified(
    handle: *mut SynopOptimizerHandle,
    params: *const *mut SynopTensorHandle,
    grads: *const *mut SynopTensorHandle,
    count: usize,
    clip_max_norm: f32,
    out_total_norm: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let (p_nns, mut p_owned) = collect_mut_tensor_ptrs(params, count, "params")?;
        let (g_nns, mut g_owned) = collect_mut_tensor_ptrs(grads, count, "grads")?;
        let ctx = cpu_ctx()?;
        let norm = if clip_max_norm > 0.0 {
            let max_pos = PositiveF32::try_new(clip_max_norm).map_err(map_domain_err)?;
            let verified =
                VerifiedGrads::clip_and_verify(&ctx, &mut g_owned, max_pos)
                    .map_err(map_compute_err)?;
            let n = verified.total_norm().get();
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            h.inner
                .step_verified(&mut prefs, verified)
                .map_err(map_compute_err)?;
            n
        } else {
            let verified = VerifiedGrads::verify(&ctx, &g_owned).map_err(map_compute_err)?;
            let n = verified.total_norm().get();
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            h.inner
                .step_verified(&mut prefs, verified)
                .map_err(map_compute_err)?;
            n
        };
        write_back_mut_tensors(&p_nns, p_owned);
        write_back_mut_tensors(&g_nns, g_owned);
        if let Some(on) = NonNull::new(out_total_norm) {
            // SAFETY: `on` is non-null and writable per C API contract.
            unsafe {
                *on.as_ptr() = norm;
            }
        }
        Ok(())
    })
}

/// Captures an exact `OptimizerStateDict` snapshot from an optimizer.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_state_dict(
    handle: *const SynopOptimizerHandle,
    out_state: *mut *mut SynopOptimizerStateDictHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_state, "out_state")?;
        let sd = h.inner.state_dict().map_err(map_compute_err)?;
        *out_slot = SynopOptimizerStateDictHandle::into_raw(sd);
        Ok(())
    })
}

/// Restores optimizer state from a previously captured `OptimizerStateDict`.
#[no_mangle]
pub extern "C" fn synop_autograd_optimizer_load_state_dict(
    handle: *mut SynopOptimizerHandle,
    state: *const SynopOptimizerStateDictHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let s = require_non_null(state, "state")?;
        h.inner.load_state_dict(&s.inner).map_err(map_compute_err)
    })
}

/// 5th-order Newton-Schulz matrix orthogonalization used by `Muon`.
#[no_mangle]
pub extern "C" fn synop_autograd_muon_newton_schulz_5(
    g: *const f32,
    rows: usize,
    cols: usize,
    steps: usize,
    eps: f32,
    out_ortho: *mut f32,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "rows * cols overflow".to_string()))?;
        let g_s = require_slice(g, expected, "g")?;
        let dst = require_slice_mut(out_ortho, out_cap, "out_ortho")?;
        if out_cap < expected {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_ortho cap {out_cap} < rows*cols {expected}"),
            ));
        }
        let res = rust_muon_newton_schulz_5(g_s, rows, cols, steps, eps);
        dst[..res.len()].copy_from_slice(&res);
        Ok(())
    })
}

/// Creates a `SynopMuonHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_muon_new(
    cfg: *const SynopMuonConfig,
    out_handle: *mut *mut SynopMuonHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(cfg, "cfg")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let opt = Muon::new(MuonConfig {
            lr: c.lr,
            momentum: c.momentum,
            nesterov: c.nesterov != 0,
            ns_steps: c.ns_steps as usize,
            weight_decay: c.weight_decay,
            eps: c.eps,
            match_rms_scale: c.match_rms_scale != 0,
        });
        *out_slot = SynopMuonHandle::into_raw(opt);
        Ok(())
    })
}

/// Frees a `SynopMuonHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_muon_free(handle: *mut SynopMuonHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopMuonHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_muon_step_count(
    handle: *const SynopMuonHandle,
    out_step_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_step_count, "out_step_count")?;
        *out = h.inner.step_count();
        Ok(())
    })
}

/// Applies an in-place `Muon` step over `params[0..count]` with `grads[0..count]`.
#[no_mangle]
pub extern "C" fn synop_autograd_muon_step(
    handle: *mut SynopMuonHandle,
    params: *const *mut SynopTensorHandle,
    grads: *const *const SynopTensorHandle,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let (p_nns, mut p_owned) = collect_mut_tensor_ptrs(params, count, "params")?;
        let g_owned = collect_const_tensors(grads, count, "grads")?;
        let grefs: Vec<&DenseTensor> = g_owned.iter().collect();
        let ctx = cpu_ctx()?;
        {
            let mut prefs: Vec<&mut DenseTensor> = p_owned.iter_mut().collect();
            h.inner
                .step_params(&ctx, &mut prefs, &grefs)
                .map_err(map_compute_err)?;
        }
        write_back_mut_tensors(&p_nns, p_owned);
        Ok(())
    })
}

/// Creates a `SynopLbfgsHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_lbfgs_new(
    cfg: *const SynopLbfgsConfig,
    out_handle: *mut *mut SynopLbfgsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(cfg, "cfg")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let opt = Lbfgs::new(LbfgsConfig {
            lr: c.lr,
            history_size: c.history_size as usize,
            max_line_search: c.max_line_search as usize,
            c1_armijo: c.c1_armijo,
            tol_grad: c.tol_grad,
        });
        *out_slot = SynopLbfgsHandle::into_raw(opt);
        Ok(())
    })
}

/// Frees a `SynopLbfgsHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_lbfgs_free(handle: *mut SynopLbfgsHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopLbfgsHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Resets L-BFGS curvature history buffers.
#[no_mangle]
pub extern "C" fn synop_autograd_lbfgs_reset(handle: *mut SynopLbfgsHandle) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.reset();
        Ok(())
    })
}

/// Runs one Armijo backtracking L-BFGS step in-place on `x[0..len]` using a C99 `SynopLbfgsEvalFn`.
#[no_mangle]
pub extern "C" fn synop_autograd_lbfgs_step_closure(
    handle: *mut SynopLbfgsHandle,
    x: *mut f64,
    len: usize,
    eval_fn: SynopLbfgsEvalFn,
    user_data: *mut c_void,
    out_result: *mut SynopLbfgsStepResult,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let x_slice = require_slice_mut(x, len, "x")?;
        let out_ref = require_non_null_mut(out_result, "out_result")?;
        let mut cb_err: Option<(SynopStatus, String)> = None;
        let res = h.inner.try_step_closure(x_slice, |cur| {
            if cb_err.is_some() {
                return (f64::INFINITY, vec![0.0; cur.len()]);
            }
            let mut loss = f64::NAN;
            let mut grad = vec![0.0f64; cur.len()];
            let st = eval_fn(
                cur.as_ptr(),
                cur.len(),
                user_data,
                &mut loss,
                grad.as_mut_ptr(),
            );
            if st != SYNOP_OK {
                cb_err = Some((st, format!("lbfgs eval_fn failed with status {st}")));
                return (f64::INFINITY, vec![0.0; cur.len()]);
            }
            (loss, grad)
        });
        if let Some(e) = cb_err {
            return Err(e);
        }
        let (loss, grad_norm) = res.map_err(map_compute_err)?;
        *out_ref = SynopLbfgsStepResult { loss, grad_norm };
        Ok(())
    })
}

