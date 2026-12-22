use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;
use synop_dtype::PhiloxKey;
use synop_nn::{MtpModuleChain, StaticVerificationScheduler};
use synop_serve::{
    BoundedTelemetryRing, CoalescedPageRun, DisaggConfig, DisaggError,
    DisaggregatedKvTransferPort, FrontierSpeculativeBridge, InMemoryFrameTransport,
    InProcessKvTransferBackend, KvLayerTelemetryRec, KvTransferBackend, KvTransportKind,
    LiveTelemetrySidecar, LockFreeHdrHistogram, OnlineSubgraphRecSysHook, PagedBlockId,
    ServeResult, ServingSloSnapshot, ServingTransportPort, TelemetryConfig, TokenStreamFrame,
    monotonic_now_ns as rust_monotonic_now_ns,
};
use crate::cpu_ctx;
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard, map_compute_err,
    require_non_null, require_non_null_mut, require_slice, require_slice_mut,
};

use super::handles::{
    SynopServeDisaggPortHandle, SynopServeFrameTransportHandle, SynopServeFrontierBridgeHandle,
    SynopServeHdrHistogramHandle, SynopServeInProcessTransferBackendHandle,
    SynopServeKvCacheManagerHandle, SynopServePagedKvPoolHandle, SynopServeRecSysHookHandle,
    SynopServeSchedulerHandle, SynopServeTelemetryRingHandle, SynopServeTelemetrySidecarHandle,
};
use super::types::{
    SynopServeCoalescedPageRun, SynopServeDisaggConfig, SynopServeKvLayerTelemetryRec,
    SynopServeMinMaxUs, SynopServeSloSnapshot, SynopServeTokenStreamFrame, map_disagg_err,
    map_serve_err, parse_disagg_role, require_req_id, slo_to_pod, write_cstr_buf,
};

// ============================================================================
// 4. Lock-Free Telemetry (HDR Histogram, LiveTelemetrySidecar, BoundedTelemetryRing)
// ============================================================================

/// Creates a lock-free 256-bucket `LockFreeHdrHistogram`.
#[no_mangle]
pub extern "C" fn synop_serve_hdr_histogram_new(
    out_handle: *mut *mut SynopServeHdrHistogramHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopServeHdrHistogramHandle {
            inner: LockFreeHdrHistogram::new(),
        }));
        Ok(())
    })
}

/// Records a latency sample in microseconds into the lock-free HDR histogram.
#[no_mangle]
pub extern "C" fn synop_serve_hdr_histogram_record_us(
    handle: *const SynopServeHdrHistogramHandle,
    latency_us: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.record_us(latency_us);
        Ok(())
    })
}

/// Queries count, mean, and min/max microseconds from the HDR histogram.
#[no_mangle]
pub extern "C" fn synop_serve_hdr_histogram_summary(
    handle: *const SynopServeHdrHistogramHandle,
    out_count: *mut u64,
    out_mean_us: *mut f64,
    out_min_max: *mut SynopServeMinMaxUs,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(p) = NonNull::new(out_count) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.count();
            }
        }
        if let Some(p) = NonNull::new(out_mean_us) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.mean_us();
            }
        }
        if let Some(p) = NonNull::new(out_min_max) {
            let (min_us, max_us) = h.inner.min_max_us();
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = SynopServeMinMaxUs { min_us, max_us };
            }
        }
        Ok(())
    })
}

/// Computes the latency percentile at `quantile` (`0.0..=1.0`) in microseconds.
#[no_mangle]
pub extern "C" fn synop_serve_hdr_histogram_percentile_us(
    handle: *const SynopServeHdrHistogramHandle,
    quantile: f64,
    out_us: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_us, "out_us")?;
        *out = h.inner.percentile_us(quantile);
        Ok(())
    })
}

/// Creates a `LiveTelemetrySidecar` with Philox seed and sampling rate (ppm).
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_sidecar_new(
    seed: u64,
    sampling_rate_ppm: u32,
    out_handle: *mut *mut SynopServeTelemetrySidecarHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut cfg = TelemetryConfig::default_with_key(PhiloxKey::from_seed_domain(seed, 0));
        cfg.sampling_rate_ppm = sampling_rate_ppm;
        let inner = LiveTelemetrySidecar::new(cfg).map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeTelemetrySidecarHandle { inner }));
        Ok(())
    })
}

/// Records TTFT, TPOT, and queue-wait microsecond samples into the sidecar.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_sidecar_record_latencies(
    handle: *const SynopServeTelemetrySidecarHandle,
    ttft_us: u64,
    tpot_us: u64,
    queue_wait_us: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.record_ttft_us(ttft_us);
        h.inner.record_tpot_us(tpot_us);
        h.inner.record_queue_wait_us(queue_wait_us);
        Ok(())
    })
}

/// Records KV occupancy, prefix lookup, and speculative acceptance counters into the sidecar.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_sidecar_record_counters(
    handle: *const SynopServeTelemetrySidecarHandle,
    kv_used: u32,
    kv_total: u32,
    prefix_hit: u64,
    prefix_total: u64,
    spec_accepted: u64,
    spec_proposed: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.record_kv_pages(kv_used, kv_total);
        h.inner.record_prefix_lookup(prefix_hit, prefix_total);
        h.inner.record_spec_verify(spec_accepted, spec_proposed);
        Ok(())
    })
}

/// Captures a `SynopServeSloSnapshot` from the live telemetry sidecar.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_sidecar_snapshot(
    handle: *const SynopServeTelemetrySidecarHandle,
    out_snapshot: *mut SynopServeSloSnapshot,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_snapshot, "out_snapshot")?;
        let s: ServingSloSnapshot = h.inner.snapshot();
        *out = slo_to_pod(&s);
        Ok(())
    })
}

/// Creates a power-of-two capacity Vyukov MPSC `BoundedTelemetryRing`.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_ring_new(
    capacity_pow2: u32,
    out_handle: *mut *mut SynopServeTelemetryRingHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner: ServeResult<Arc<BoundedTelemetryRing>> =
            BoundedTelemetryRing::new(capacity_pow2 as usize);
        *out_slot = Box::into_raw(Box::new(SynopServeTelemetryRingHandle {
            inner: inner.map_err(map_serve_err)?,
        }));
        Ok(())
    })
}

/// Attempts a lock-free push of a `SynopServeKvLayerTelemetryRec` into the ring.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_ring_try_push(
    handle: *const SynopServeTelemetryRingHandle,
    rec: *const SynopServeKvLayerTelemetryRec,
    current_iter: u64,
    out_pushed: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null(rec, "rec")?;
        let native = KvLayerTelemetryRec {
            req_id_raw: r.req_id_raw,
            timestamp_ns: if r.timestamp_ns == 0 {
                rust_monotonic_now_ns()
            } else {
                r.timestamp_ns
            },
            kv_bw_gbps: r.kv_bw_gbps,
            coalesce_ratio: r.coalesce_ratio,
            cq_latency_us: r.cq_latency_us,
            layer_idx: r.layer_idx,
            record_kind: r.record_kind,
            flags: r.flags,
        };
        let pushed = h.inner.try_push(native, current_iter);
        if let Some(out) = NonNull::new(out_pushed) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = pushed;
            }
        }
        Ok(())
    })
}

/// Drains up to `max_batch` telemetry records from the ring into `out_recs[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_ring_drain_batch(
    handle: *const SynopServeTelemetryRingHandle,
    max_batch: u32,
    out_recs: *mut SynopServeKvLayerTelemetryRec,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let dst = require_slice_mut(out_recs, cap, "out_recs")?;
        let oc = require_non_null_mut(out_count, "out_count")?;
        let limit = (max_batch as usize).min(cap);
        let mut buf = Vec::with_capacity(limit);
        let _ = h.inner.drain_batch(&mut buf, limit);
        for (slot, r) in dst.iter_mut().zip(buf.iter()) {
            *slot = SynopServeKvLayerTelemetryRec {
                req_id_raw: r.req_id_raw,
                timestamp_ns: r.timestamp_ns,
                kv_bw_gbps: r.kv_bw_gbps,
                coalesce_ratio: r.coalesce_ratio,
                cq_latency_us: r.cq_latency_us,
                layer_idx: r.layer_idx,
                record_kind: r.record_kind,
                flags: r.flags,
            };
        }
        *oc = buf.len();
        Ok(())
    })
}

/// Queries enqueued, dropped, and last-drop-iteration counters on the telemetry ring.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_ring_stats(
    handle: *const SynopServeTelemetryRingHandle,
    out_enqueued: *mut u64,
    out_dropped: *mut u64,
    out_last_drop_iter: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(p) = NonNull::new(out_enqueued) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.enqueued_total();
            }
        }
        if let Some(p) = NonNull::new(out_dropped) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.dropped_total();
            }
        }
        if let Some(p) = NonNull::new(out_last_drop_iter) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.last_drop_iter();
            }
        }
        Ok(())
    })
}

// ============================================================================
// 5. Disaggregated P/D KV Transfer, Frame Transport, RecSys Hook & Frontier Bridge
// ============================================================================

/// Initializes a default `SynopServeDisaggConfig` for `role_tag` and `local_peer_id`.
#[no_mangle]
pub extern "C" fn synop_serve_disagg_config_default(
    role_tag: u32,
    local_peer_id: u32,
    enable_layerwise_pipeline: bool,
    out: *mut SynopServeDisaggConfig,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let role = parse_disagg_role(role_tag)?;
        *out_ref = SynopServeDisaggConfig {
            role: role as u32,
            local_peer_id,
            transfer_timeout_ms: DisaggConfig::DEFAULT_TRANSFER_TIMEOUT_MS,
            cq_wait_timeout_ms: DisaggConfig::DEFAULT_CQ_WAIT_TIMEOUT_MS,
            max_spans_per_wr: DisaggConfig::MAX_BATCH_SPANS,
            enable_layerwise_pipeline: u8::from(enable_layerwise_pipeline),
            enable_nvlink_fast_path: 1,
            _pad0: [0; 5],
        };
        Ok(())
    })
}

/// Creates an `InProcessKvTransferBackend` wrapping `src_pool`.
#[no_mangle]
pub extern "C" fn synop_serve_inprocess_transfer_backend_new(
    src_pool: *const SynopServePagedKvPoolHandle,
    out_handle: *mut *mut SynopServeInProcessTransferBackendHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(src_pool, "src_pool")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = InProcessKvTransferBackend::new(
            Arc::clone(&hp.inner),
            KvTransportKind::NvlinkIpcP2p,
        );
        *out_slot = Box::into_raw(Box::new(SynopServeInProcessTransferBackendHandle { inner }));
        Ok(())
    })
}

/// Registers a peer's `PagedKvPool` on an `InProcessKvTransferBackend`.
#[no_mangle]
pub extern "C" fn synop_serve_inprocess_transfer_backend_register_peer(
    handle: *const SynopServeInProcessTransferBackendHandle,
    peer_id: u32,
    peer_pool: *const SynopServePagedKvPoolHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let pp = require_non_null(peer_pool, "peer_pool")?;
        h.inner.register_peer_pool(peer_id, Arc::clone(&pp.inner));
        Ok(())
    })
}

/// Creates a `DisaggregatedKvTransferPort` (`IDisaggregatedKvTransfer`).
#[no_mangle]
pub extern "C" fn synop_serve_disagg_port_new(
    config: *const SynopServeDisaggConfig,
    kv_manager: *const SynopServeKvCacheManagerHandle,
    scheduler: *const SynopServeSchedulerHandle,
    backend: *const SynopServeInProcessTransferBackendHandle,
    telemetry: *const SynopServeTelemetrySidecarHandle,
    out_handle: *mut *mut SynopServeDisaggPortHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg_pod = require_non_null(config, "config")?;
        let km = require_non_null(kv_manager, "kv_manager")?;
        let sc = require_non_null(scheduler, "scheduler")?;
        let bk = require_non_null(backend, "backend")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let role = parse_disagg_role(cfg_pod.role)?;
        let cfg = DisaggConfig {
            role,
            local_peer_id: cfg_pod.local_peer_id,
            transfer_timeout_ms: cfg_pod.transfer_timeout_ms,
            cq_wait_timeout_ms: cfg_pod.cq_wait_timeout_ms,
            max_spans_per_wr: cfg_pod.max_spans_per_wr,
            enable_layerwise_pipeline: cfg_pod.enable_layerwise_pipeline != 0,
            enable_nvlink_fast_path: cfg_pod.enable_nvlink_fast_path != 0,
            hmac_key: [0u8; 32],
        };
        let tele = if telemetry.is_null() {
            None
        } else {
            Some(Arc::clone(&require_non_null(telemetry, "telemetry")?.inner))
        };
        let b: Arc<dyn KvTransferBackend> =
            Arc::clone(&bk.inner) as Arc<dyn KvTransferBackend>;
        let res: std::result::Result<Arc<DisaggregatedKvTransferPort>, DisaggError> =
            DisaggregatedKvTransferPort::new(
                cfg,
                Arc::clone(&km.inner),
                Arc::clone(&sc.inner),
                b,
                tele,
            );
        let inner = res.map_err(map_disagg_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeDisaggPortHandle { inner }));
        Ok(())
    })
}

/// Queries the `SYNOP_SERVE_DISAGG_*` role tag of a `DisaggregatedKvTransferPort`.
#[no_mangle]
pub extern "C" fn synop_serve_disagg_port_role(
    handle: *const SynopServeDisaggPortHandle,
    out_role: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_role, "out_role")?;
        *out = h.inner.role() as u32;
        Ok(())
    })
}

/// Coalesces contiguous `(src_pages, dst_pages)` spans into `SynopServeCoalescedPageRun` descriptors.
#[no_mangle]
pub extern "C" fn synop_serve_disagg_coalesce_page_runs(
    src_pages: *const u32,
    dst_pages: *const u32,
    count: usize,
    page_bytes: u64,
    out_runs: *mut SynopServeCoalescedPageRun,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let sp_s = require_slice(src_pages, count, "src_pages")?;
        let dp_s = require_slice(dst_pages, count, "dst_pages")?;
        let sp: Vec<PagedBlockId> = sp_s.iter().copied().map(PagedBlockId).collect();
        let dp: Vec<PagedBlockId> = dp_s.iter().copied().map(PagedBlockId).collect();
        let runs: Vec<CoalescedPageRun> =
            DisaggregatedKvTransferPort::coalesce_page_runs(&sp, &dp, page_bytes)
                .map_err(map_disagg_err)?;
        if let Some(ol) = NonNull::new(out_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = runs.len();
            }
        }
        if out_runs.is_null() && cap == 0 {
            if out_len.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_runs and out_len are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_runs, cap, "out_runs")?;
        if cap < runs.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_runs capacity {cap} < required {}", runs.len()),
            ));
        }
        for (slot, r) in dst.iter_mut().zip(runs.iter()) {
            *slot = SynopServeCoalescedPageRun {
                local_byte_offset: r.local_byte_offset,
                remote_byte_offset: r.remote_byte_offset,
                byte_len: r.byte_len,
                page_count: r.page_count,
                start_src_page: r.start_src_page,
                start_dst_page: r.start_dst_page,
            };
        }
        Ok(())
    })
}

/// Creates a zero-copy `InMemoryFrameTransport`.
#[no_mangle]
pub extern "C" fn synop_serve_frame_transport_new(
    out_handle: *mut *mut SynopServeFrameTransportHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopServeFrameTransportHandle {
            inner: InMemoryFrameTransport::new(),
        }));
        Ok(())
    })
}

/// Injects an inbound `TokenStreamFrame` into an `InMemoryFrameTransport`.
#[no_mangle]
pub extern "C" fn synop_serve_frame_transport_inject_token(
    handle: *const SynopServeFrameTransportHandle,
    req_id: u64,
    token_id: u32,
    seq_pos: u32,
    has_logprob: bool,
    logprob: f32,
    is_final: bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rid = require_req_id(req_id, "req_id")?;
        let flags = if is_final {
            TokenStreamFrame::FLAG_FINAL
        } else {
            0
        };
        let lp = if has_logprob { Some(logprob) } else { None };
        let frame = TokenStreamFrame::token(
            rid,
            token_id,
            seq_pos,
            lp,
            flags,
            rust_monotonic_now_ns(),
            0,
        );
        h.inner.inject_inbound(frame);
        Ok(())
    })
}

/// Pushes an outbound `TokenStreamFrame` via `ServingTransportPort::push_outbound_frame`.
#[no_mangle]
pub extern "C" fn synop_serve_frame_transport_push_outbound(
    handle: *const SynopServeFrameTransportHandle,
    req_id: u64,
    token_id: u32,
    seq_pos: u32,
    has_logprob: bool,
    logprob: f32,
    is_final: bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rid = require_req_id(req_id, "req_id")?;
        let flags = if is_final {
            TokenStreamFrame::FLAG_FINAL
        } else {
            0
        };
        let lp = if has_logprob { Some(logprob) } else { None };
        let frame = TokenStreamFrame::token(
            rid,
            token_id,
            seq_pos,
            lp,
            flags,
            rust_monotonic_now_ns(),
            0,
        );
        h.inner.push_outbound_frame(&frame).map_err(map_serve_err)
    })
}

/// Drains outbound frames from an `InMemoryFrameTransport` into `out_frames[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_serve_frame_transport_drain_outbound(
    handle: *const SynopServeFrameTransportHandle,
    out_frames: *mut SynopServeTokenStreamFrame,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let frames = h.inner.drain_outbound();
        let oc = require_non_null_mut(out_count, "out_count")?;
        *oc = frames.len();
        if cap == 0 && out_frames.is_null() {
            return Ok(());
        }
        let dst = require_slice_mut(out_frames, cap, "out_frames")?;
        let copy_n = frames.len().min(cap);
        for (slot, f) in dst.iter_mut().take(copy_n).zip(frames.iter()) {
            let lp = f.logprob();
            *slot = SynopServeTokenStreamFrame {
                req_id_raw: f.req_id_raw,
                timestamp_ns: f.timestamp_ns,
                logprob: lp.unwrap_or(0.0),
                token_id: f.token_id,
                seq_pos: f.seq_pos,
                has_logprob: u8::from(lp.is_some()),
                frame_kind: f.frame_kind,
                flags: f.flags,
                _pad0: 0,
            };
        }
        Ok(())
    })
}

/// Creates an `OnlineSubgraphRecSysHook` bound to the shared CPU device.
#[no_mangle]
pub extern "C" fn synop_serve_recsys_hook_new(
    out_handle: *mut *mut SynopServeRecSysHookHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dev = cpu_ctx()?.device().handle();
        *out_slot = Box::into_raw(Box::new(SynopServeRecSysHookHandle {
            inner: OnlineSubgraphRecSysHook::new(dev),
        }));
        Ok(())
    })
}

/// Checks whether the `OnlineSubgraphRecSysHook` is bound to a CPU device.
#[no_mangle]
pub extern "C" fn synop_serve_recsys_hook_is_cpu(
    handle: *const SynopServeRecSysHookHandle,
    out_is_cpu: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_is_cpu, "out_is_cpu")?;
        *out = h.inner.device().kind == synop_opschema::DeviceKind::CPU;
        Ok(())
    })
}

/// Creates an MTP-backed `FrontierSpeculativeBridge`.
#[no_mangle]
pub extern "C" fn synop_serve_frontier_bridge_new_mtp(
    d_model: u32,
    vocab_size: u32,
    num_depths: u32,
    verify_len: u32,
    seed: u64,
    out_handle: *mut *mut SynopServeFrontierBridgeHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let drafter = MtpModuleChain::new(
            &ctx,
            vocab_size as usize,
            d_model as usize,
            num_depths as usize,
            0.3,
            seed,
        )
        .map_err(map_compute_err)?;
        let sched = StaticVerificationScheduler {
            draft_len: verify_len as usize,
        };
        *out_slot = Box::into_raw(Box::new(SynopServeFrontierBridgeHandle {
            inner: FrontierSpeculativeBridge::new(Arc::new(drafter), Arc::new(sched)),
        }));
        Ok(())
    })
}

/// Writes the debug descriptor of `FrontierSpeculativeBridge::strategy_descriptor`.
#[no_mangle]
pub extern "C" fn synop_serve_frontier_bridge_strategy(
    handle: *const SynopServeFrontierBridgeHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let desc = format!("{:?}", h.inner.strategy_descriptor());
        write_cstr_buf(&desc, out_buf, cap, out_len)
    })
}

