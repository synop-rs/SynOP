//! Pure C99 ABI bindings for `synop_framework::DiagnosticsCallback`.

use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;

use synop_framework::{
    Callback, DiagnosticsCallback, DiagnosticsCallbackConfig, TrainEvent,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice_mut,
};

use super::types::{action_to_u32, build_metric_map, map_fw_err, require_cstr};

fn write_utf8_buf(
    s: &str,
    out_buf: *mut c_char,
    out_buf_cap: usize,
    out_len: *mut usize,
) -> Result<(), (SynopStatus, String)> {
    let bytes = s.as_bytes();
    if let Some(len_slot) = NonNull::new(out_len) {
        // SAFETY: validated non-null pointer by `NonNull::new`.
        unsafe { *len_slot.as_ptr() = bytes.len() };
    }
    if out_buf.is_null() || out_buf_cap == 0 {
        return Ok(());
    }
    if out_buf_cap <= bytes.len() {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("buffer too small: need {} bytes, got {out_buf_cap}", bytes.len() + 1),
        ));
    }
    let dst = require_slice_mut(out_buf as *mut u8, out_buf_cap, "out_buf")?;
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Ok(())
}

pub struct SynopDiagnosticsCallbackHandle {
    pub(super) inner: Arc<DiagnosticsCallback>,
}

#[no_mangle]
pub extern "C" fn synop_framework_diagnostics_callback_new(
    model_name: *const c_char,
    every_n_steps: usize,
    max_history: usize,
    spike_z_threshold: f64,
    stop_on_critical: u8,
    out_handle: *mut *mut SynopDiagnosticsCallbackHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let name = if model_name.is_null() {
            "synop_model".to_owned()
        } else {
            require_cstr(model_name, "model_name")?.to_owned()
        };
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let cfg = DiagnosticsCallbackConfig {
            model_name: name,
            every_n_steps: every_n_steps.max(1),
            max_history: max_history.max(1),
            spike_z_threshold,
            stop_on_critical: stop_on_critical != 0,
        };
        *out_slot = Box::into_raw(Box::new(SynopDiagnosticsCallbackHandle {
            inner: DiagnosticsCallback::new(cfg),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_diagnostics_callback_free(
    handle: *mut SynopDiagnosticsCallbackHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_diagnostics_callback_new`.
        unsafe { drop(Box::from_raw(nn.as_ptr())) };
    }
}

#[no_mangle]
pub extern "C" fn synop_framework_diagnostics_callback_on_step(
    handle: *const SynopDiagnosticsCallbackHandle,
    step: usize,
    metric_keys: *const *const c_char,
    metric_vals: *const f64,
    metric_count: usize,
    out_action: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_action, "out_action")?;
        let mm = build_metric_map(metric_keys, metric_vals, metric_count)?;
        let action = h
            .inner
            .on_event(TrainEvent::StepEnd { step, metrics: &mm })
            .map_err(map_fw_err)?;
        *out = action_to_u32(action);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_diagnostics_callback_export_latest_json(
    handle: *const SynopDiagnosticsCallbackHandle,
    out_buf: *mut c_char,
    out_buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let json = h.inner.export_latest_json().unwrap_or_default();
        write_utf8_buf(&json, out_buf, out_buf_cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_diagnostics_callback_export_latest_html(
    handle: *const SynopDiagnosticsCallbackHandle,
    out_buf: *mut c_char,
    out_buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let html = h.inner.export_latest_html().unwrap_or_default();
        write_utf8_buf(&html, out_buf, out_buf_cap, out_len)
    })
}
