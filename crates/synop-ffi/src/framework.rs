//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 6 Core Training Framework
//! (`synop-framework::core`, 17/17 `pub use` parity).
//!
//! Exposes `TrainConfig`, `GradAccumController`, `clip_grad_norm_l2`, `MetricMap`,
//! `InMemoryCheckpointStore`, `CheckpointSnapshot`, `HistoryCallback`, `CallbackChain`,
//! `StepSummary`, `TrainRunSummary`, and `framework_runtime_catalog` behind
//! `crate::firewall::ffi_guard`, `NonNull` / `CStr` / slice validation, fixed-layout
//! `#[repr(C)]` POD structs, and 8-byte opaque RAII handles.

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::collections::BTreeMap;
use std::sync::Arc;

use synop_framework::{
    clip_grad_norm_l2 as rust_clip_grad_norm_l2, Callback, CallbackAction, CallbackChain,
    CheckpointMeta, CheckpointPort, CheckpointSnapshot, FrameworkError, FrameworkResult,
    GradAccumController, HistoryCallback, InMemoryCheckpointStore, MetricMap, StepSummary,
    TrainConfig, TrainEvent, TrainRunSummary,
};

use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut, FfiResult,
    SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER, SYNOP_ERR_RL,
};

// ============================================================================
// Constants & Internal Helpers
// ============================================================================

pub const SYNOP_CALLBACK_ACTION_CONTINUE: u32 = 0;
pub const SYNOP_CALLBACK_ACTION_STOP: u32 = 1;

#[inline]
fn map_fw_err(e: FrameworkError) -> (SynopStatus, String) {
    let code = match &e {
        FrameworkError::InvalidConfig(_)
        | FrameworkError::ShapeMismatch { .. }
        | FrameworkError::EmptyBatch(_) => SYNOP_ERR_INVALID_ARG,
        FrameworkError::NumericalError(_) => SYNOP_ERR_NON_FINITE,
        _ => SYNOP_ERR_RL,
    };
    (code, format!("{e}"))
}

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
    let mut buf = [0u8; N];
    if N == 0 {
        return buf;
    }
    let mut copy_len = s.len().min(N - 1);
    while copy_len > 0 && !s.is_char_boundary(copy_len) {
        copy_len -= 1;
    }
    buf[..copy_len].copy_from_slice(&s.as_bytes()[..copy_len]);
    buf[copy_len] = 0;
    buf
}

#[inline]
fn write_cstr_buf(
    s: &str,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    let bytes = s.as_bytes();
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = bytes.len();
        }
    }
    if out_buf.is_null() && buf_cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf as *mut u8, buf_cap, "out_buf")?;
    if buf_cap < bytes.len() + 1 {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf too small: need {}, got {buf_cap}", bytes.len() + 1),
        ));
    }
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Ok(())
}

fn build_metric_map(
    keys: *const *const c_char,
    vals: *const f64,
    count: usize,
) -> FfiResult<MetricMap> {
    let mut mm = MetricMap::new();
    if count == 0 {
        return Ok(mm);
    }
    let ks = require_slice(keys, count, "metric_keys")?;
    let vs = require_slice(vals, count, "metric_vals")?;
    for (i, (&kp, &v)) in ks.iter().zip(vs.iter()).enumerate() {
        let k = require_cstr(kp, &format!("metric_keys[{i}]"))?;
        if !v.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite metric '{k}' at index {i}: {v}"),
            ));
        }
        mm.insert(k.to_owned(), v);
    }
    Ok(mm)
}

fn action_to_u32(a: CallbackAction) -> u32 {
    match a {
        CallbackAction::Continue => SYNOP_CALLBACK_ACTION_CONTINUE,
        CallbackAction::StopTraining => SYNOP_CALLBACK_ACTION_STOP,
    }
}

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD snapshot of `TrainConfig` (`80` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopTrainConfigInfo {
    pub max_steps: u64,
    pub grad_accum_steps: u64,
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub seed: u64,
    pub log_every: u64,
    pub eval_every: u64,
    pub checkpoint_every: u64,
    pub weight_sync_every: u64,
    pub has_max_grad_norm: u8,
    pub has_eval_every: u8,
    pub has_checkpoint_every: u8,
    pub has_weight_sync_every: u8,
    pub _pad0: [u8; 4],
}

/// C99 POD scalar metric entry (`72` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopMetricEntry {
    pub value: f64,
    pub key: [u8; 64],
}

/// C99 POD metadata for a loaded `CheckpointSnapshot` (`160` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopCheckpointMetaInfo {
    pub step: u64,
    pub weight_generation: u64,
    pub param_count: u32,
    pub metric_count: u32,
    pub extra_count: u32,
    pub _pad0: u32,
    pub tag: [u8; 128],
}

/// C99 POD summary for `StepSummary` (`40` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopStepSummaryInfo {
    pub step: u64,
    pub loss: f64,
    pub grad_norm: f64,
    pub weight_generation: u64,
    pub metric_count: u32,
    pub _pad0: u32,
}

/// C99 POD summary for `TrainRunSummary` (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopTrainRunSummaryInfo {
    pub total_steps: u64,
    pub final_loss: f64,
    pub final_weight_generation: u64,
    pub metric_count: u32,
    pub stopped_early: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD runtime catalog anchoring all 17 `synop-framework` root `pub use` symbols
/// (`32` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopFrameworkCatalog {
    pub pub_use_symbol_count: u32,
    pub callback_action_count: u32,
    pub train_event_kind_count: u32,
    pub train_config_bytes: u32,
    pub grad_accum_bytes: u32,
    pub step_summary_bytes: u32,
    pub train_run_summary_bytes: u32,
    pub checkpoint_meta_bytes: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopTrainConfigInfo>() == 80);
    assert!(core::mem::size_of::<SynopMetricEntry>() == 72);
    assert!(core::mem::size_of::<SynopCheckpointMetaInfo>() == 160);
    assert!(core::mem::size_of::<SynopStepSummaryInfo>() == 40);
    assert!(core::mem::size_of::<SynopTrainRunSummaryInfo>() == 32);
    assert!(core::mem::size_of::<SynopFrameworkCatalog>() == 32);
};

// ============================================================================
// Opaque 8-Byte RAII Handles
// ============================================================================

pub struct SynopTrainConfigHandle {
    inner: TrainConfig,
}

pub struct SynopGradAccumHandle {
    inner: GradAccumController,
}

pub struct SynopMetricMapHandle {
    inner: MetricMap,
}

pub struct SynopCheckpointStoreHandle {
    inner: Arc<InMemoryCheckpointStore>,
}

pub struct SynopCheckpointSnapshotHandle {
    inner: CheckpointSnapshot,
}

pub struct SynopHistoryCallbackHandle {
    inner: Arc<HistoryCallback>,
}

pub struct SynopCallbackChainHandle {
    inner: CallbackChain,
}

pub struct SynopStepSummaryHandle {
    inner: StepSummary,
}

pub struct SynopTrainRunSummaryHandle {
    inner: TrainRunSummary,
}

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

// ============================================================================
// 4. InMemoryCheckpointStore & CheckpointSnapshot
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_store_new(
    out_handle: *mut *mut SynopCheckpointStoreHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopCheckpointStoreHandle {
            inner: InMemoryCheckpointStore::new(),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_store_free(
    handle: *mut SynopCheckpointStoreHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_checkpoint_store_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_framework_checkpoint_store_save(
    handle: *const SynopCheckpointStoreHandle,
    tag_cstr: *const c_char,
    step: usize,
    weight_generation: u64,
    param_names: *const *const c_char,
    param_ptrs: *const *const f32,
    param_lens: *const usize,
    param_count: usize,
    metric_keys: *const *const c_char,
    metric_vals: *const f64,
    metric_count: usize,
    out_tag_buf: *mut c_char,
    out_tag_cap: usize,
    out_tag_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tag = require_cstr(tag_cstr, "tag_cstr")?;
        let mut params = BTreeMap::new();
        if param_count > 0 {
            let names = require_slice(param_names, param_count, "param_names")?;
            let ptrs = require_slice(param_ptrs, param_count, "param_ptrs")?;
            let lens = require_slice(param_lens, param_count, "param_lens")?;
            for i in 0..param_count {
                let name = require_cstr(names[i], &format!("param_names[{i}]"))?;
                let vals = require_slice(ptrs[i], lens[i], &format!("param_ptrs[{i}]"))?;
                params.insert(name.to_owned(), vals.to_vec());
            }
        }
        let metrics = build_metric_map(metric_keys, metric_vals, metric_count)?;
        let snap = CheckpointSnapshot {
            meta: CheckpointMeta {
                step,
                tag: tag.to_owned(),
                weight_generation,
                metrics,
            },
            params,
            extras: BTreeMap::new(),
        };
        let saved = h.inner.save(&snap).map_err(map_fw_err)?;
        if !out_tag_buf.is_null() || !out_tag_len.is_null() {
            write_cstr_buf(&saved, out_tag_buf, out_tag_cap, out_tag_len)?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_store_load(
    handle: *const SynopCheckpointStoreHandle,
    tag_cstr: *const c_char,
    out_snapshot: *mut *mut SynopCheckpointSnapshotHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tag = require_cstr(tag_cstr, "tag_cstr")?;
        let out_slot = require_non_null_mut(out_snapshot, "out_snapshot")?;
        let snap = h.inner.load(tag).map_err(map_fw_err)?;
        *out_slot = Box::into_raw(Box::new(SynopCheckpointSnapshotHandle { inner: snap }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_store_list_tags_count(
    handle: *const SynopCheckpointStoreHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let tags = h.inner.list_tags().map_err(map_fw_err)?;
        *out = tags.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_store_list_tag_at(
    handle: *const SynopCheckpointStoreHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tags = h.inner.list_tags().map_err(map_fw_err)?;
        let tag = tags.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("tag index {index} out of range (len={})", tags.len()),
            )
        })?;
        write_cstr_buf(tag, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_snapshot_free(
    handle: *mut SynopCheckpointSnapshotHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_checkpoint_store_load`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_snapshot_meta(
    handle: *const SynopCheckpointSnapshotHandle,
    out_meta: *mut SynopCheckpointMetaInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_meta, "out_meta")?;
        *out = SynopCheckpointMetaInfo {
            step: h.inner.meta.step as u64,
            weight_generation: h.inner.meta.weight_generation,
            param_count: h.inner.params.len() as u32,
            metric_count: h.inner.meta.metrics.len() as u32,
            extra_count: h.inner.extras.len() as u32,
            _pad0: 0,
            tag: copy_str_buf::<128>(&h.inner.meta.tag),
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_snapshot_param_name_at(
    handle: *const SynopCheckpointSnapshotHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let (name, _) = h.inner.params.iter().nth(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("param index {index} out of range (len={})", h.inner.params.len()),
            )
        })?;
        write_cstr_buf(name, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_snapshot_param_copy_at(
    handle: *const SynopCheckpointSnapshotHandle,
    index: usize,
    out_data: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let (_, vals) = h.inner.params.iter().nth(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("param index {index} out of range (len={})", h.inner.params.len()),
            )
        })?;
        if let Some(olen) = NonNull::new(out_len) {
            // SAFETY: `olen` is non-null and writable per C API contract.
            unsafe {
                *olen.as_ptr() = vals.len();
            }
        }
        if out_data.is_null() && cap == 0 {
            if out_len.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_data and out_len are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_data, cap, "out_data")?;
        if cap < vals.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_data capacity {cap} < param len {}", vals.len()),
            ));
        }
        dst[..vals.len()].copy_from_slice(vals);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_snapshot_metric_at(
    handle: *const SynopCheckpointSnapshotHandle,
    index: usize,
    out_entry: *mut SynopMetricEntry,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_entry, "out_entry")?;
        let (k, &v) = h.inner.meta.metrics.scalars.iter().nth(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "metric index {index} out of range (len={})",
                    h.inner.meta.metrics.len()
                ),
            )
        })?;
        *out = SynopMetricEntry {
            value: v,
            key: copy_str_buf::<64>(k),
        };
        Ok(())
    })
}

// ============================================================================
// 5. HistoryCallback & CallbackChain
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_framework_history_callback_new(
    out_handle: *mut *mut SynopHistoryCallbackHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopHistoryCallbackHandle {
            inner: HistoryCallback::new(),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_history_callback_free(handle: *mut SynopHistoryCallbackHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_history_callback_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_framework_history_callback_record_step(
    handle: *const SynopHistoryCallbackHandle,
    step: usize,
    loss: f64,
    metric_keys: *const *const c_char,
    metric_vals: *const f64,
    metric_count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if !loss.is_finite() {
            return Err((SYNOP_ERR_NON_FINITE, format!("non-finite loss: {loss}")));
        }
        let mut mm = build_metric_map(metric_keys, metric_vals, metric_count)?;
        mm.insert("loss", loss);
        let _ = h
            .inner
            .on_event(TrainEvent::StepEnd { step, metrics: &mm })
            .map_err(map_fw_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_history_callback_step_count(
    handle: *const SynopHistoryCallbackHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.step_history().len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_history_callback_step_info_at(
    handle: *const SynopHistoryCallbackHandle,
    index: usize,
    out_step: *mut usize,
    out_metric_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hist = h.inner.step_history();
        let (step, mm) = hist.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("step history index {index} out of range (len={})", hist.len()),
            )
        })?;
        if let Some(os) = NonNull::new(out_step) {
            // SAFETY: `os` is non-null and writable.
            unsafe {
                *os.as_ptr() = *step;
            }
        }
        if let Some(om) = NonNull::new(out_metric_count) {
            // SAFETY: `om` is non-null and writable.
            unsafe {
                *om.as_ptr() = mm.len();
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_history_callback_step_metric_at(
    handle: *const SynopHistoryCallbackHandle,
    step_index: usize,
    metric_index: usize,
    out_entry: *mut SynopMetricEntry,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_entry, "out_entry")?;
        let hist = h.inner.step_history();
        let (_, mm) = hist.get(step_index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "step history index {step_index} out of range (len={})",
                    hist.len()
                ),
            )
        })?;
        let (k, &v) = mm.scalars.iter().nth(metric_index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("metric index {metric_index} out of range (len={})", mm.len()),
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
pub extern "C" fn synop_framework_history_callback_sync_count(
    handle: *const SynopHistoryCallbackHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.sync_history().len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_history_callback_checkpoint_count(
    handle: *const SynopHistoryCallbackHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.checkpoint_history().len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_callback_chain_new(
    out_handle: *mut *mut SynopCallbackChainHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopCallbackChainHandle {
            inner: CallbackChain::new(),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_callback_chain_free(handle: *mut SynopCallbackChainHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_callback_chain_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_framework_callback_chain_push_history(
    chain: *mut SynopCallbackChainHandle,
    history: *const SynopHistoryCallbackHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null_mut(chain, "chain")?;
        let h = require_non_null(history, "history")?;
        c.inner.push(Arc::clone(&h.inner) as Arc<dyn Callback>);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_callback_chain_is_empty(
    chain: *const SynopCallbackChainHandle,
    out_empty: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(chain, "chain")?;
        let out = require_non_null_mut(out_empty, "out_empty")?;
        *out = c.inner.is_empty();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_callback_chain_emit_step_end(
    chain: *const SynopCallbackChainHandle,
    step: usize,
    loss: f64,
    metric_keys: *const *const c_char,
    metric_vals: *const f64,
    metric_count: usize,
    out_action: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(chain, "chain")?;
        if !loss.is_finite() {
            return Err((SYNOP_ERR_NON_FINITE, format!("non-finite loss: {loss}")));
        }
        let mut mm = build_metric_map(metric_keys, metric_vals, metric_count)?;
        mm.insert("loss", loss);
        let act = c
            .inner
            .emit(TrainEvent::StepEnd { step, metrics: &mm })
            .map_err(map_fw_err)?;
        if let Some(oa) = NonNull::new(out_action) {
            // SAFETY: `oa` is non-null and writable.
            unsafe {
                *oa.as_ptr() = action_to_u32(act);
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_callback_chain_emit_weight_sync(
    chain: *const SynopCallbackChainHandle,
    step: usize,
    generation: u64,
    out_action: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(chain, "chain")?;
        let act = c
            .inner
            .emit(TrainEvent::WeightSync { step, generation })
            .map_err(map_fw_err)?;
        if let Some(oa) = NonNull::new(out_action) {
            // SAFETY: `oa` is non-null and writable.
            unsafe {
                *oa.as_ptr() = action_to_u32(act);
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_callback_chain_emit_checkpoint_saved(
    chain: *const SynopCallbackChainHandle,
    step: usize,
    tag_cstr: *const c_char,
    out_action: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let c = require_non_null(chain, "chain")?;
        let tag = require_cstr(tag_cstr, "tag_cstr")?;
        let act = c
            .inner
            .emit(TrainEvent::CheckpointSaved { step, tag })
            .map_err(map_fw_err)?;
        if let Some(oa) = NonNull::new(out_action) {
            // SAFETY: `oa` is non-null and writable.
            unsafe {
                *oa.as_ptr() = action_to_u32(act);
            }
        }
        Ok(())
    })
}

// ============================================================================
// 6. StepSummary & TrainRunSummary
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_framework_step_summary_new(
    step: usize,
    loss: f64,
    grad_norm: f64,
    weight_generation: u64,
    metric_keys: *const *const c_char,
    metric_vals: *const f64,
    metric_count: usize,
    out_handle: *mut *mut SynopStepSummaryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !loss.is_finite() || !grad_norm.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite step summary: loss={loss}, grad_norm={grad_norm}"),
            ));
        }
        let metrics = build_metric_map(metric_keys, metric_vals, metric_count)?;
        *out_slot = Box::into_raw(Box::new(SynopStepSummaryHandle {
            inner: StepSummary {
                step,
                loss,
                grad_norm,
                weight_generation,
                metrics,
            },
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_step_summary_free(handle: *mut SynopStepSummaryHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_step_summary_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_framework_step_summary_info(
    handle: *const SynopStepSummaryHandle,
    out_info: *mut SynopStepSummaryInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        *out = SynopStepSummaryInfo {
            step: h.inner.step as u64,
            loss: h.inner.loss,
            grad_norm: h.inner.grad_norm,
            weight_generation: h.inner.weight_generation,
            metric_count: h.inner.metrics.len() as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_step_summary_metric_at(
    handle: *const SynopStepSummaryHandle,
    index: usize,
    out_entry: *mut SynopMetricEntry,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_entry, "out_entry")?;
        let (k, &v) = h.inner.metrics.scalars.iter().nth(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("metric index {index} out of range (len={})", h.inner.metrics.len()),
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
pub extern "C" fn synop_framework_train_run_summary_new(
    total_steps: usize,
    stopped_early: bool,
    final_loss: f64,
    final_weight_generation: u64,
    metric_keys: *const *const c_char,
    metric_vals: *const f64,
    metric_count: usize,
    out_handle: *mut *mut SynopTrainRunSummaryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !final_loss.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite final_loss: {final_loss}"),
            ));
        }
        let last_metrics = build_metric_map(metric_keys, metric_vals, metric_count)?;
        *out_slot = Box::into_raw(Box::new(SynopTrainRunSummaryHandle {
            inner: TrainRunSummary {
                total_steps,
                stopped_early,
                final_loss,
                final_weight_generation,
                last_metrics,
            },
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_train_run_summary_free(
    handle: *mut SynopTrainRunSummaryHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_train_run_summary_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_framework_train_run_summary_info(
    handle: *const SynopTrainRunSummaryHandle,
    out_info: *mut SynopTrainRunSummaryInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        *out = SynopTrainRunSummaryInfo {
            total_steps: h.inner.total_steps as u64,
            final_loss: h.inner.final_loss,
            final_weight_generation: h.inner.final_weight_generation,
            metric_count: h.inner.last_metrics.len() as u32,
            stopped_early: u8::from(h.inner.stopped_early),
            _pad0: [0; 3],
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_train_run_summary_metric_at(
    handle: *const SynopTrainRunSummaryHandle,
    index: usize,
    out_entry: *mut SynopMetricEntry,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_entry, "out_entry")?;
        let (k, &v) = h
            .inner
            .last_metrics
            .scalars
            .iter()
            .nth(index)
            .ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "metric index {index} out of range (len={})",
                        h.inner.last_metrics.len()
                    ),
                )
            })?;
        *out = SynopMetricEntry {
            value: v,
            key: copy_str_buf::<64>(k),
        };
        Ok(())
    })
}

// ============================================================================
// 7. Full 17-Symbol `synop-framework` Root Runtime Catalog
// ============================================================================

/// Returns `SynopFrameworkCatalog` and compile-time anchors all 17 `pub use` symbols
/// exported by `synop-framework` root.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_framework_runtime_catalog(
    out_catalog: *mut SynopFrameworkCatalog,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_catalog, "out_catalog")?;
        // Compile-time witness anchoring all 17 root `pub use` items in `synop_framework`:
        let _clip_fn: fn(&mut [f32], f64) -> f64 = rust_clip_grad_norm_l2;
        let _: Option<(
            Box<dyn Callback>,
            CallbackAction,
            CallbackChain,
            CheckpointMeta,
            Box<dyn CheckpointPort>,
            CheckpointSnapshot,
            FrameworkError,
            FrameworkResult<StepSummary>,
            GradAccumController,
            HistoryCallback,
            InMemoryCheckpointStore,
            MetricMap,
            StepSummary,
            TrainConfig,
            TrainEvent<'static>,
            TrainRunSummary,
        )> = None;
        *out = SynopFrameworkCatalog {
            pub_use_symbol_count: 17,
            callback_action_count: 2,
            train_event_kind_count: 7,
            train_config_bytes: core::mem::size_of::<TrainConfig>() as u32,
            grad_accum_bytes: core::mem::size_of::<GradAccumController>() as u32,
            step_summary_bytes: core::mem::size_of::<StepSummary>() as u32,
            train_run_summary_bytes: core::mem::size_of::<TrainRunSummary>() as u32,
            checkpoint_meta_bytes: core::mem::size_of::<CheckpointMeta>() as u32,
        };
        Ok(())
    })
}
