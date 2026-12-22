use core::ffi::c_char;
use core::ptr::NonNull;

use synop_inspect::{
    HwTelemetrySample, InspectReport, OnlineWelfordState, TelemetryCollector,
};

use crate::cpu_ctx;
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::types::{
    SynopHwTelemetrySampleInfo, SynopInspectReportHandle, SynopOnlineWelfordHandle,
    SynopTelemetryCollectorHandle, parse_severity_tag, require_cstr,
};

// ============================================================================
// 7. Online Welford, TelemetryCollector & InspectReport
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_inspect_welford_new(
    out_handle: *mut *mut SynopOnlineWelfordHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopOnlineWelfordHandle::into_raw(OnlineWelfordState::new());
        Ok(())
    })
}

/// Frees a `SynopOnlineWelfordHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_welford_free(handle: *mut SynopOnlineWelfordHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopOnlineWelfordHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_update_f32(
    handle: *mut SynopOnlineWelfordHandle,
    values: *const f32,
    len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let vals = require_slice(values, len, "values")?;
        h.inner.update_slice(vals);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_count(
    handle: *const SynopOnlineWelfordHandle,
    out_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.count;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_mean(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.mean;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_variance(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.variance();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_std(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.std();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_l2_norm(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.l2_norm();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_skewness(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.skewness();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_welford_excess_kurtosis(
    handle: *const SynopOnlineWelfordHandle,
    out_val: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        *out = h.inner.excess_kurtosis();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_telemetry_new(
    max_samples: usize,
    out_handle: *mut *mut SynopTelemetryCollectorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopTelemetryCollectorHandle::into_raw(TelemetryCollector::new(max_samples));
        Ok(())
    })
}

/// Frees a `SynopTelemetryCollectorHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_telemetry_free(handle: *mut SynopTelemetryCollectorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopTelemetryCollectorHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_telemetry_record(
    handle: *const SynopTelemetryCollectorHandle,
    allocated_bytes: u64,
    peak_bytes: u64,
    kernel_launches: u64,
    elapsed_us: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        let _ = h.inner.record(
            ctx.device().handle(),
            allocated_bytes,
            peak_bytes,
            kernel_launches,
            elapsed_us,
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_telemetry_max_peak_bytes(
    handle: *const SynopTelemetryCollectorHandle,
    out_peak: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_peak, "out_peak")?;
        *out = h.inner.max_peak_bytes();
        Ok(())
    })
}

/// Copies telemetry ring snapshot into `out_samples[0..cap]`.
/// Passing `out_samples == NULL && cap == 0` queries `*out_count`.
#[no_mangle]
pub extern "C" fn synop_inspect_telemetry_snapshot(
    handle: *const SynopTelemetryCollectorHandle,
    out_samples: *mut SynopHwTelemetrySampleInfo,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let snap: Vec<HwTelemetrySample> = h.inner.snapshot();
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = snap.len();
            }
        }
        if out_samples.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_samples, cap, "out_samples")?;
        if cap < snap.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_samples cap {cap} < sample count {}", snap.len()),
            ));
        }
        for (slot, s) in dst.iter_mut().zip(snap.into_iter()) {
            *slot = SynopHwTelemetrySampleInfo {
                timestamp_ns: s.timestamp_ns,
                allocated_bytes: s.allocated_bytes,
                peak_bytes: s.peak_bytes,
                kernel_launches: s.kernel_launches,
                elapsed_us: s.elapsed_us,
            };
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_report_new(
    step_index: u64,
    out_handle: *mut *mut SynopInspectReportHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopInspectReportHandle::into_raw(InspectReport::new(step_index));
        Ok(())
    })
}

/// Frees a `SynopInspectReportHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_report_free(handle: *mut SynopInspectReportHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopInspectReportHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_report_push_finding(
    handle: *mut SynopInspectReportHandle,
    severity_tag: u8,
    path_id: u32,
    message_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let sev = parse_severity_tag(severity_tag)?;
        let msg = require_cstr(message_cstr, "message_cstr")?;
        h.inner
            .push_finding(sev, "ffi_diagnostic", path_id, msg.to_string());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_report_has_critical(
    handle: *const SynopInspectReportHandle,
    out_has_critical: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_has_critical, "out_has_critical")?;
        *out = h.inner.has_critical();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_report_count_by_severity(
    handle: *const SynopInspectReportHandle,
    severity_tag: u8,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let sev = parse_severity_tag(severity_tag)?;
        *out = h.inner.count_by_severity(sev);
        Ok(())
    })
}

/// Formats warnings at or above `min_severity_tag` into `out_buf` (UTF-8, NUL-terminated when space allows).
/// When `out_buf == NULL` or `buf_cap == 0`, writes the required byte length (excluding NUL) to `*out_len`.
#[no_mangle]
pub extern "C" fn synop_inspect_report_format_warnings(
    handle: *const SynopInspectReportHandle,
    min_severity_tag: u8,
    out_buf: *mut u8,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let len_slot = require_non_null_mut(out_len, "out_len")?;
        let sev = parse_severity_tag(min_severity_tag)?;
        let text = h.inner.format_warnings(sev);
        let bytes = text.as_bytes();
        *len_slot = bytes.len();
        if !out_buf.is_null() && buf_cap > 0 {
            let dst = require_slice_mut(out_buf, buf_cap, "out_buf")?;
            let copy_len = bytes.len().min(buf_cap.saturating_sub(1));
            dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
            dst[copy_len] = 0;
        }
        Ok(())
    })
}

/// Emits formatted warnings at or above `min_severity_tag` to `stderr`, returning the emitted count.
#[no_mangle]
pub extern "C" fn synop_inspect_report_emit_warnings_stderr(
    handle: *const SynopInspectReportHandle,
    min_severity_tag: u8,
    out_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let sev = parse_severity_tag(min_severity_tag)?;
        *out = h.inner.emit_warnings_stderr(sev) as u64;
        Ok(())
    })
}
