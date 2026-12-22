//! `TrainConfig`, `GradAccumController`, L2 clipping, and `MetricMap` C99 ABI.

use core::ffi::c_char;
use core::ptr::NonNull;
use synop_framework::{
    clip_grad_norm_l2 as rust_clip_grad_norm_l2, GradAccumController, MetricMap, TrainConfig,
};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice_mut, SynopStatus,
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE,
};

use super::types::{
    SynopGradAccumHandle, SynopMetricEntry, SynopMetricMapHandle, SynopTrainConfigHandle,
    SynopTrainConfigInfo, copy_str_buf, map_fw_err, require_cstr,
};

// ============================================================================
// 1. TrainConfig
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_framework_train_config_default_info(
    out_info: *mut SynopTrainConfigInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_info, "out_info")?;
        let cfg = TrainConfig::default();
        *out = train_config_to_info(&cfg);
        Ok(())
    })
}

fn train_config_to_info(cfg: &TrainConfig) -> SynopTrainConfigInfo {
    SynopTrainConfigInfo {
        max_steps: cfg.max_steps as u64,
        grad_accum_steps: cfg.grad_accum_steps as u64,
        learning_rate: cfg.learning_rate,
        max_grad_norm: cfg.max_grad_norm.unwrap_or(0.0),
        seed: cfg.seed,
        log_every: cfg.log_every as u64,
        eval_every: cfg.eval_every.unwrap_or(0) as u64,
        checkpoint_every: cfg.checkpoint_every.unwrap_or(0) as u64,
        weight_sync_every: cfg.weight_sync_every.unwrap_or(0) as u64,
        has_max_grad_norm: u8::from(cfg.max_grad_norm.is_some()),
        has_eval_every: u8::from(cfg.eval_every.is_some()),
        has_checkpoint_every: u8::from(cfg.checkpoint_every.is_some()),
        has_weight_sync_every: u8::from(cfg.weight_sync_every.is_some()),
        _pad0: [0; 4],
    }
}

#[no_mangle]
pub extern "C" fn synop_framework_train_config_new(
    info: *const SynopTrainConfigInfo,
    out_handle: *mut *mut SynopTrainConfigHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = if info.is_null() {
            TrainConfig::default()
        } else {
            let p = require_non_null(info, "info")?;
            TrainConfig {
                max_steps: p.max_steps as usize,
                grad_accum_steps: p.grad_accum_steps as usize,
                learning_rate: p.learning_rate,
                max_grad_norm: if p.has_max_grad_norm != 0 {
                    Some(p.max_grad_norm)
                } else {
                    None
                },
                seed: p.seed,
                log_every: p.log_every as usize,
                eval_every: if p.has_eval_every != 0 {
                    Some(p.eval_every as usize)
                } else {
                    None
                },
                checkpoint_every: if p.has_checkpoint_every != 0 {
                    Some(p.checkpoint_every as usize)
                } else {
                    None
                },
                weight_sync_every: if p.has_weight_sync_every != 0 {
                    Some(p.weight_sync_every as usize)
                } else {
                    None
                },
            }
        };
        inner.validate().map_err(map_fw_err)?;
        *out_slot = Box::into_raw(Box::new(SynopTrainConfigHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_train_config_free(handle: *mut SynopTrainConfigHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_train_config_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_framework_train_config_info(
    handle: *const SynopTrainConfigHandle,
    out_info: *mut SynopTrainConfigInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        *out = train_config_to_info(&h.inner);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_train_config_validate(
    handle: *const SynopTrainConfigHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.validate().map_err(map_fw_err)
    })
}

// ============================================================================
// 2. GradAccumController & L2 Gradient Clipping
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_framework_grad_accum_new(
    accum_steps: usize,
    out_handle: *mut *mut SynopGradAccumHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopGradAccumHandle {
            inner: GradAccumController::new(accum_steps),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_grad_accum_free(handle: *mut SynopGradAccumHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_grad_accum_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_framework_grad_accum_record_micro_step(
    handle: *mut SynopGradAccumHandle,
    out_should_step: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_should_step, "out_should_step")?;
        *out = h.inner.record_micro_step();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_grad_accum_optimizer_step(
    handle: *const SynopGradAccumHandle,
    out_step: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_step, "out_step")?;
        *out = h.inner.optimizer_step();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_grad_accum_scale(
    handle: *const SynopGradAccumHandle,
    out_scale: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_scale, "out_scale")?;
        *out = h.inner.accum_scale();
        Ok(())
    })
}

/// In-place global L2 gradient norm clipping (`synop_framework::clip_grad_norm_l2`).
#[no_mangle]
pub extern "C" fn synop_framework_clip_grad_norm_l2(
    grads: *mut f32,
    len: usize,
    max_norm: f64,
    out_norm: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let g = require_slice_mut(grads, len, "grads")?;
        if !max_norm.is_finite() || max_norm < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("max_norm must be finite and >= 0, got {max_norm}"),
            ));
        }
        if let Err((idx, kind)) = synop_dtype::validate_slice_f32(g) {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite gradient at index {idx}: {kind}"),
            ));
        }
        let norm = rust_clip_grad_norm_l2(g, max_norm);
        if let Some(on) = NonNull::new(out_norm) {
            // SAFETY: `on` is non-null and writable per C API contract.
            unsafe {
                *on.as_ptr() = norm;
            }
        }
        Ok(())
    })
}

// ============================================================================
// 3. MetricMap
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_framework_metric_map_new(
    out_handle: *mut *mut SynopMetricMapHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopMetricMapHandle {
            inner: MetricMap::new(),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_metric_map_free(handle: *mut SynopMetricMapHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_metric_map_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_framework_metric_map_insert(
    handle: *mut SynopMetricMapHandle,
    key_cstr: *const c_char,
    value: f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let key = require_cstr(key_cstr, "key_cstr")?;
        if !value.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite metric value for '{key}': {value}"),
            ));
        }
        h.inner.insert(key.to_owned(), value);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_metric_map_get(
    handle: *const SynopMetricMapHandle,
    key_cstr: *const c_char,
    out_value: *mut f64,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let key = require_cstr(key_cstr, "key_cstr")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.get(key) {
            Some(v) => {
                *found_ref = true;
                if let Some(ov) = NonNull::new(out_value) {
                    // SAFETY: `ov` is non-null and writable.
                    unsafe {
                        *ov.as_ptr() = v;
                    }
                }
            }
            None => {
                *found_ref = false;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_metric_map_len(
    handle: *const SynopMetricMapHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_metric_map_entry_at(
    handle: *const SynopMetricMapHandle,
    index: usize,
    out_entry: *mut SynopMetricEntry,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_entry, "out_entry")?;
        let (k, &v) = h.inner.scalars.iter().nth(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("metric index {index} out of range (len={})", h.inner.len()),
            )
        })?;
        *out = SynopMetricEntry {
            value: v,
            key: copy_str_buf::<64>(k),
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_metric_map_extend_with_prefix(
    handle: *mut SynopMetricMapHandle,
    prefix_cstr: *const c_char,
    other: *const SynopMetricMapHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let prefix = require_cstr(prefix_cstr, "prefix_cstr")?;
        let o = require_non_null(other, "other")?;
        h.inner.extend_with_prefix(prefix, &o.inner);
        Ok(())
    })
}
