use core::ptr::NonNull;
use std::sync::Arc;

use synop_inspect::{
    ActivationStatsRecord, ActiveProbeSignature, ActiveSessionRegistry, AnalyzerPlugin,
    AnalyzerPluginId, AttentionForensics, ChannelEqualizationPlan, CustomQuantMetrics,
    DiagnosticFinding, GradConflictMetrics, GradSnrMetrics, GradTap, HessianSpectrumReport,
    HwTelemetrySample, InspectResult, LayerQuantMetrics, MoeRoutingForensics, ParamDeltaMetrics,
    ParamDistributionMetrics, ParamGeometryConfig, ParamSpectralMetrics, PluginRegistry,
    ProbeSession, ProbeSessionId, ProbeStreamRecord, ProbeTapSink, ProbeWeaveDirective,
    ProbeWeavePlan, QuantPathRecommendation, QuantRecommendationReport, SpikeForensics,
    StepBoundaryMarker,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::types::{
    SynopActiveSessionRegistryHandle, SynopInspectRuntimeCatalog, SynopPluginRegistryHandle,
    SynopPluginSummaryInfo, SynopProbeSessionHandle, SynopProbeSessionStreamHandle,
    SynopProbeStreamRecordInfo, SynopProbeWeaveDirectiveInfo, SynopStepBoundaryMarkerInfo,
    copy_str_buf, map_inspect_err, parse_probe_point_kind_tag, probe_point_kind_to_tag,
};

// ============================================================================
// 8. ActiveSessionRegistry, ProbeSession, ProbeSessionStream & PluginRegistry
// ============================================================================

/// Frees a `SynopProbeSessionStreamHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_stream_free(handle: *mut SynopProbeSessionStreamHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopProbeSessionStreamHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_session_id(
    handle: *const SynopProbeSessionStreamHandle,
    out_id: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_id, "out_id")?;
        let sid: ProbeSessionId = h.inner.session_id();
        *out = sid.raw();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_is_closed(
    handle: *const SynopProbeSessionStreamHandle,
    out_closed: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_closed, "out_closed")?;
        *out = h.inner.is_closed();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_active_signature_bits(
    handle: *const SynopProbeSessionStreamHandle,
    out_bits: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_bits, "out_bits")?;
        *out = h.inner.active_signature().0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_published_count(
    handle: *const SynopProbeSessionStreamHandle,
    out_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.published_count();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_dropped_count(
    handle: *const SynopProbeSessionStreamHandle,
    out_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.dropped_count();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_stream_publish_record(
    handle: *const SynopProbeSessionStreamHandle,
    rec: *const SynopProbeStreamRecordInfo,
    out_accepted: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null(rec, "rec")?;
        let acc = require_non_null_mut(out_accepted, "out_accepted")?;
        let pk = parse_probe_point_kind_tag(r.point_kind)?;
        let record = ProbeStreamRecord {
            seq: r.seq,
            step_index: r.step_index,
            path_id: r.path_id,
            sink_tag: r.sink_tag,
            point_kind: pk,
            mean: r.mean,
            std: r.std_dev,
            l2_norm: r.l2_norm,
            min_val: r.min_val,
            max_val: r.max_val,
            non_finite_count: r.non_finite_count,
            payload_bytes: r.payload_bytes as usize,
        };
        *acc = h.inner.publish_record(record);
        Ok(())
    })
}

/// Drains records from the stream into the handle's staging buffer and writes count to `*out_count`.
#[no_mangle]
pub extern "C" fn synop_inspect_stream_drain_records(
    handle: *const SynopProbeSessionStreamHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let drained = h.inner.drain_records();
        *out = drained.len();
        let mut guard = h.last_drained.lock().unwrap_or_else(|e| e.into_inner());
        *guard = drained;
        Ok(())
    })
}

/// Copies staged drained records into `out_records[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_inspect_stream_copy_drained_records(
    handle: *const SynopProbeSessionStreamHandle,
    out_records: *mut SynopProbeStreamRecordInfo,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let guard = h.last_drained.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = guard.len();
            }
        }
        if out_records.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_records, cap, "out_records")?;
        if cap < guard.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_records cap {cap} < drained count {}", guard.len()),
            ));
        }
        for (slot, r) in dst.iter_mut().zip(guard.iter()) {
            *slot = SynopProbeStreamRecordInfo {
                seq: r.seq,
                step_index: r.step_index,
                sink_tag: r.sink_tag,
                non_finite_count: r.non_finite_count,
                mean: r.mean,
                std_dev: r.std,
                l2_norm: r.l2_norm,
                min_val: r.min_val,
                max_val: r.max_val,
                path_id: r.path_id,
                payload_bytes: r.payload_bytes as u32,
                point_kind: probe_point_kind_to_tag(r.point_kind),
                _pad0: [0u8; 7],
            };
        }
        Ok(())
    })
}

/// Frees a `SynopProbeSessionHandle`, automatically detaching if still live (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_session_free(handle: *mut SynopProbeSessionHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopProbeSessionHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_session_id(
    handle: *const SynopProbeSessionHandle,
    out_id: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_id, "out_id")?;
        let s = h.inner.as_ref().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ProbeSession already detached".to_string(),
            )
        })?;
        *out = s.id().raw();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_session_active_signature_bits(
    handle: *const SynopProbeSessionHandle,
    out_bits: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_bits, "out_bits")?;
        let s = h.inner.as_ref().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ProbeSession already detached".to_string(),
            )
        })?;
        *out = s.active_signature().0;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_session_stream(
    handle: *const SynopProbeSessionHandle,
    out_stream: *mut *mut SynopProbeSessionStreamHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_stream, "out_stream")?;
        let s = h.inner.as_ref().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ProbeSession already detached".to_string(),
            )
        })?;
        *out_slot = SynopProbeSessionStreamHandle::into_raw(Arc::clone(s.stream()));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_session_detach(
    handle: *mut SynopProbeSessionHandle,
    out_published_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let s = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ProbeSession already detached".to_string(),
            )
        })?;
        let stream = s.detach();
        if let Some(op) = NonNull::new(out_published_count) {
            // SAFETY: `op` is non-null and writable per C API contract.
            unsafe {
                *op.as_ptr() = stream.published_count();
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_new(
    out_handle: *mut *mut SynopActiveSessionRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopActiveSessionRegistryHandle::into_raw(ActiveSessionRegistry::new());
        Ok(())
    })
}

/// Frees a `SynopActiveSessionRegistryHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_registry_free(handle: *mut SynopActiveSessionRegistryHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopActiveSessionRegistryHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_is_detached(
    handle: *const SynopActiveSessionRegistryHandle,
    out_detached: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_detached, "out_detached")?;
        *out = h.inner.is_detached();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_active_session_count(
    handle: *const SynopActiveSessionRegistryHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.active_session_count();
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_inspect_registry_attach_global(
    handle: *const SynopActiveSessionRegistryHandle,
    signature_bits: u64,
    directives: *const SynopProbeWeaveDirectiveInfo,
    directive_count: usize,
    max_records: usize,
    max_bytes: usize,
    out_session: *mut *mut SynopProbeSessionHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_session, "out_session")?;
        let dir_slice = require_slice(directives, directive_count, "directives")?;
        let mut dirs = Vec::with_capacity(directive_count);
        for d in dir_slice {
            dirs.push(ProbeWeaveDirective {
                field_mask: d.field_mask,
                sink_tag: d.sink_tag,
                target_path_id: d.target_path_id,
                directive_id: d.directive_id,
                sample_every_n: d.sample_every_n,
                point_kind: parse_probe_point_kind_tag(d.point_kind)?,
                flags: d.flags,
                _pad: [0u8; 4],
            });
        }
        let plan = ProbeWeavePlan::new(ActiveProbeSignature(signature_bits), dirs);
        let sess: InspectResult<ProbeSession> = h.inner.attach_global(plan, max_records, max_bytes);
        *out_slot = SynopProbeSessionHandle::into_raw(sess.map_err(map_inspect_err)?);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_emit_tap(
    handle: *const SynopActiveSessionRegistryHandle,
    required_sig_bits: u64,
    rec: *const SynopProbeStreamRecordInfo,
    out_delivered: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null(rec, "rec")?;
        let out = require_non_null_mut(out_delivered, "out_delivered")?;
        let pk = parse_probe_point_kind_tag(r.point_kind)?;
        let record = ProbeStreamRecord {
            seq: r.seq,
            step_index: r.step_index,
            path_id: r.path_id,
            sink_tag: r.sink_tag,
            point_kind: pk,
            mean: r.mean,
            std: r.std_dev,
            l2_norm: r.l2_norm,
            min_val: r.min_val,
            max_val: r.max_val,
            non_finite_count: r.non_finite_count,
            payload_bytes: r.payload_bytes as usize,
        };
        *out = h
            .inner
            .emit_tap(ActiveProbeSignature(required_sig_bits), record);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_push_step_boundary(
    handle: *const SynopActiveSessionRegistryHandle,
    marker: *const SynopStepBoundaryMarkerInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let m = require_non_null(marker, "marker")?;
        h.inner.push_step_boundary(StepBoundaryMarker {
            step_index: m.step_index,
            micro_batch_idx: m.micro_batch_idx,
            epoch: m.epoch,
            flags: m.flags,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_registry_latest_step_boundary(
    handle: *const SynopActiveSessionRegistryHandle,
    out_marker: *mut SynopStepBoundaryMarkerInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_marker, "out_marker")?;
        let m = h.inner.latest_step_boundary();
        *out = SynopStepBoundaryMarkerInfo {
            step_index: m.step_index,
            micro_batch_idx: m.micro_batch_idx,
            epoch: m.epoch,
            flags: m.flags,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_plugin_registry_new(
    out_handle: *mut *mut SynopPluginRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopPluginRegistryHandle::into_raw(PluginRegistry::new());
        Ok(())
    })
}

/// Frees a `SynopPluginRegistryHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_plugin_registry_free(handle: *mut SynopPluginRegistryHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopPluginRegistryHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Copies registered plugin summaries into `out_summaries[0..cap]`.
/// Passing `out_summaries == NULL && cap == 0` queries `*out_count`.
#[no_mangle]
pub extern "C" fn synop_inspect_plugin_registry_summaries(
    handle: *const SynopPluginRegistryHandle,
    out_summaries: *mut SynopPluginSummaryInfo,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sums = h.inner.summaries();
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = sums.len();
            }
        }
        if out_summaries.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_summaries, cap, "out_summaries")?;
        if cap < sums.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_summaries cap {cap} < plugin count {}", sums.len()),
            ));
        }
        for (slot, (name, desc)) in dst.iter_mut().zip(sums.into_iter()) {
            *slot = SynopPluginSummaryInfo {
                name: copy_str_buf(name),
                description: copy_str_buf(desc.as_str()),
            };
        }
        Ok(())
    })
}

// ============================================================================
// 9. Live 53-Symbol Runtime Capability Catalog
// ============================================================================

/// Populates `SynopInspectRuntimeCatalog` with compile-time witness over all 53 `synop-inspect`
/// `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_inspect_runtime_catalog(
    out: *mut SynopInspectRuntimeCatalog,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let _type_witness: Option<(
            (
                ActivationStatsRecord,
                AttentionForensics,
                ChannelEqualizationPlan,
                CustomQuantMetrics,
                DiagnosticFinding,
                GradConflictMetrics,
                GradSnrMetrics,
                HessianSpectrumReport,
                HwTelemetrySample,
                InspectResult<()>,
            ),
            (
                LayerQuantMetrics,
                MoeRoutingForensics,
                ParamDeltaMetrics,
                ParamDistributionMetrics,
                ParamSpectralMetrics,
                QuantPathRecommendation,
                QuantRecommendationReport,
                SpikeForensics,
                AnalyzerPluginId,
                Box<dyn AnalyzerPlugin>,
                Box<dyn ProbeTapSink>,
            ),
        )> = None;
        *out_ref = SynopInspectRuntimeCatalog {
            exported_symbol_count: 53,
            grad_tap_bytes: core::mem::size_of::<GradTap>() as u32,
            probe_weave_directive_bytes: core::mem::size_of::<ProbeWeaveDirective>() as u32,
            step_boundary_marker_bytes: core::mem::size_of::<StepBoundaryMarker>() as u32,
            hw_telemetry_sample_bytes: core::mem::size_of::<HwTelemetrySample>() as u32,
            param_geometry_config_bytes: core::mem::size_of::<ParamGeometryConfig>() as u32,
        };
        Ok(())
    })
}
