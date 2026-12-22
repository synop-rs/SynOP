//! `HistoryCallback`, `CallbackChain`, summaries, and `synop-framework` catalog.

use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;
use synop_framework::{
    clip_grad_norm_l2 as rust_clip_grad_norm_l2, Callback, CallbackAction, CallbackChain,
    CheckpointMeta, CheckpointPort, CheckpointSnapshot, FrameworkError, FrameworkResult,
    GradAccumController, HistoryCallback, InMemoryCheckpointStore, MetricMap, StepSummary,
    TrainConfig, TrainEvent, TrainRunSummary,
};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, SynopStatus, SYNOP_ERR_INVALID_ARG,
    SYNOP_ERR_NON_FINITE,
};

use super::types::{
    SynopCallbackChainHandle, SynopFrameworkCatalog, SynopHistoryCallbackHandle, SynopMetricEntry,
    SynopStepSummaryHandle, SynopStepSummaryInfo, SynopTrainRunSummaryHandle,
    SynopTrainRunSummaryInfo, action_to_u32, build_metric_map, copy_str_buf, map_fw_err,
    require_cstr,
};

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
