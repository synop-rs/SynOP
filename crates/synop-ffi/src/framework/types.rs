//! Shared constants, helpers, C99 POD structs, and opaque handles for `framework`.

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::sync::Arc;
use synop_framework::{
    CallbackAction, CallbackChain, CheckpointSnapshot, FrameworkError, GradAccumController,
    HistoryCallback, InMemoryCheckpointStore, MetricMap, StepSummary, TrainConfig, TrainRunSummary,
};
use crate::firewall::{
    require_slice, require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_INVALID_ARG,
    SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER, SYNOP_ERR_RL,
};

// ============================================================================
// Constants & Internal Helpers
// ============================================================================

pub const SYNOP_CALLBACK_ACTION_CONTINUE: u32 = 0;
pub const SYNOP_CALLBACK_ACTION_STOP: u32 = 1;

#[inline]
pub(super) fn map_fw_err(e: FrameworkError) -> (SynopStatus, String) {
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
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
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
pub(super) fn write_cstr_buf(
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

pub(super) fn build_metric_map(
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

pub(super) fn action_to_u32(a: CallbackAction) -> u32 {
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
    pub(super) inner: TrainConfig,
}

pub struct SynopGradAccumHandle {
    pub(super) inner: GradAccumController,
}

pub struct SynopMetricMapHandle {
    pub(super) inner: MetricMap,
}

pub struct SynopCheckpointStoreHandle {
    pub(super) inner: Arc<InMemoryCheckpointStore>,
}

pub struct SynopCheckpointSnapshotHandle {
    pub(super) inner: CheckpointSnapshot,
}

pub struct SynopHistoryCallbackHandle {
    pub(super) inner: Arc<HistoryCallback>,
}

pub struct SynopCallbackChainHandle {
    pub(super) inner: CallbackChain,
}

pub struct SynopStepSummaryHandle {
    pub(super) inner: StepSummary,
}

pub struct SynopTrainRunSummaryHandle {
    pub(super) inner: TrainRunSummary,
}
