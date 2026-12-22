use core::ffi::c_char;
use core::ptr::NonNull;

use synop_inspect::{
    AttentionForensics, GradConflictAnalyzer, GradScaleAndSnrAnalyzer, GradSnrMetrics,
    GradSyncStage, GradTap, LogitEntropyConfig, LogitEntropyForensics, MoeRoutingForensics,
    QuantPathRecommendation, QuantRecommendationReport, QuantSensitivityForensics, SpikeForensics,
    analyze_attention_weights as rust_analyze_attention_weights,
    analyze_logit_entropy as rust_analyze_logit_entropy,
    analyze_moe_routing as rust_analyze_moe_routing,
    analyze_spike_rates as rust_analyze_spike_rates,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice, require_slice_mut,
};
use crate::foundation::{
    parse_dtype, parse_quant_scheme,
};

use super::types::{
    SynopAttentionForensicsInfo, SynopGradConflictAnalyzerHandle, SynopGradConflictInfo,
    SynopGradSnrAnalyzerHandle, SynopGradSnrInfo, SynopGradTapInfo, SynopLayerQuantMetricsInfo,
    SynopLogitEntropyForensicsInfo, SynopMoeRoutingForensicsInfo, SynopQuantForensicsHandle,
    SynopQuantPathRecInfo, SynopQuantRecommendationHeader, SynopSpikeForensicsInfo, copy_str_buf,
    map_inspect_err, parse_grad_stage_tag, require_cstr, to_l2,
};

// ============================================================================
// 4. Gradient Conflict Barrier, Streaming SNR & GradTap Validator
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_inspect_grad_conflict_new(
    stage_tag: u8,
    eps: f64,
    out_handle: *mut *mut SynopGradConflictAnalyzerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let st = parse_grad_stage_tag(stage_tag)?;
        *out_slot = SynopGradConflictAnalyzerHandle::into_raw(GradConflictAnalyzer::new(st, eps));
        Ok(())
    })
}

/// Frees a `SynopGradConflictAnalyzerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_grad_conflict_free(handle: *mut SynopGradConflictAnalyzerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopGradConflictAnalyzerHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_grad_conflict_submit(
    handle: *const SynopGradConflictAnalyzerHandle,
    task_id: u64,
    path_id: u32,
    stage_tag: u8,
    grad: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hg = require_non_null(grad, "grad")?;
        let st = parse_grad_stage_tag(stage_tag)?;
        let ctx = cpu_ctx()?;
        h.inner
            .submit_grad(&ctx, task_id, path_id, st, &to_l2(hg))
            .map_err(map_inspect_err)
    })
}

/// Finalizes all gradients for `task_id`, caches pairwise results, and writes count to `*out_count`.
#[no_mangle]
pub extern "C" fn synop_inspect_grad_conflict_finalize_task(
    handle: *const SynopGradConflictAnalyzerHandle,
    task_id: u64,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let res = h.inner.finalize_task(task_id);
        *out = res.len();
        let mut guard = h.last_results.lock().unwrap_or_else(|e| e.into_inner());
        *guard = res;
        Ok(())
    })
}

/// Copies the last finalized conflict results into `out_items[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_inspect_grad_conflict_copy_results(
    handle: *const SynopGradConflictAnalyzerHandle,
    out_items: *mut SynopGradConflictInfo,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let guard = h.last_results.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = guard.len();
            }
        }
        if out_items.is_null() && cap == 0 {
            return Ok(());
        }
        let dst = require_slice_mut(out_items, cap, "out_items")?;
        if cap < guard.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_items cap {cap} < result count {}", guard.len()),
            ));
        }
        for (slot, m) in dst.iter_mut().zip(guard.iter()) {
            *slot = SynopGradConflictInfo {
                cosine_similarity: m.cosine_similarity,
                lhs_path_id: m.lhs_path_id,
                rhs_path_id: m.rhs_path_id,
                is_conflicting: u8::from(m.is_conflicting),
                _pad0: [0u8; 7],
            };
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_grad_snr_new(
    eps: f64,
    out_handle: *mut *mut SynopGradSnrAnalyzerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopGradSnrAnalyzerHandle::into_raw(GradScaleAndSnrAnalyzer::new(eps));
        Ok(())
    })
}

/// Frees a `SynopGradSnrAnalyzerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_grad_snr_free(handle: *mut SynopGradSnrAnalyzerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopGradSnrAnalyzerHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_grad_snr_observe(
    handle: *const SynopGradSnrAnalyzerHandle,
    path_id: u32,
    grad: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hg = require_non_null(grad, "grad")?;
        let ctx = cpu_ctx()?;
        h.inner
            .observe_microbatch_grad(&ctx, path_id, &to_l2(hg))
            .map_err(map_inspect_err)
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_grad_snr_finalize_path(
    handle: *const SynopGradSnrAnalyzerHandle,
    path_id: u32,
    param_l2_norm: f64,
    lr_hint: f64,
    out: *mut SynopGradSnrInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let m: GradSnrMetrics = h
            .inner
            .finalize_path(path_id, param_l2_norm, lr_hint)
            .map_err(map_inspect_err)?;
        *out_ref = SynopGradSnrInfo {
            mean_grad_l2: m.mean_grad_l2,
            noise_std_l2: m.noise_std_l2,
            snr: m.snr,
            update_to_weight_ratio: m.update_to_weight_ratio,
            path_id: m.path_id,
            sample_count: m.sample_count as u32,
        };
        Ok(())
    })
}

/// Validates and round-trips a 32-byte `GradTap` POD descriptor through Rust's `GradTap`.
#[no_mangle]
pub extern "C" fn synop_inspect_grad_tap_validate(
    input: *const SynopGradTapInfo,
    out: *mut SynopGradTapInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let inp = require_non_null(input, "input")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let st = parse_grad_stage_tag(inp.stage)?;
        let tap = GradTap {
            field_mask: inp.field_mask,
            sink_tag: inp.sink_tag,
            grad_path_id: inp.grad_path_id,
            ir_anchor_node: inp.ir_anchor_node,
            directive_id: inp.directive_id,
            stage: st,
            capture_tier: inp.capture_tier,
            tap_flags: inp.tap_flags,
        };
        *out_ref = SynopGradTapInfo {
            field_mask: tap.field_mask,
            sink_tag: tap.sink_tag,
            grad_path_id: tap.grad_path_id,
            ir_anchor_node: tap.ir_anchor_node,
            directive_id: tap.directive_id,
            stage: match tap.stage {
                GradSyncStage::PreSync => 0,
                GradSyncStage::PostSync => 1,
            },
            capture_tier: tap.capture_tier,
            tap_flags: tap.tap_flags,
        };
        Ok(())
    })
}

// ============================================================================
// 5. N-Shadow Quantization Sensitivity Forensics
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_inspect_quant_forensics_new(
    candidate_schemes: *const *const c_char,
    scheme_count: usize,
    fallback_dtype_cstr: *const c_char,
    min_safe_sqnr_db: f32,
    out_handle: *mut *mut SynopQuantForensicsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ptrs = require_slice(candidate_schemes, scheme_count, "candidate_schemes")?;
        let mut schemes = Vec::with_capacity(scheme_count);
        for (i, &sp) in ptrs.iter().enumerate() {
            let s = require_cstr(sp, &format!("candidate_schemes[{i}]"))?;
            schemes.push(parse_quant_scheme(s)?);
        }
        let fb_str = require_cstr(fallback_dtype_cstr, "fallback_dtype_cstr")?;
        let fb = parse_dtype(fb_str)?;
        let inner = QuantSensitivityForensics::new(schemes, fb, min_safe_sqnr_db)
            .map_err(map_inspect_err)?;
        *out_slot = SynopQuantForensicsHandle::into_raw(inner);
        Ok(())
    })
}

/// Frees a `SynopQuantForensicsHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_inspect_quant_forensics_free(handle: *mut SynopQuantForensicsHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopQuantForensicsHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_inspect_quant_forensics_observe(
    handle: *const SynopQuantForensicsHandle,
    path_id: u32,
    clean_tensor: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ht = require_non_null(clean_tensor, "clean_tensor")?;
        let ctx = cpu_ctx()?;
        h.inner
            .observe_n_shadow_dense_tap(&ctx, path_id, ht.as_dense())
            .map_err(map_inspect_err)
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_quant_forensics_metrics_for(
    handle: *const SynopQuantForensicsHandle,
    path_id: u32,
    scheme_cstr: *const c_char,
    out_metrics: *mut SynopLayerQuantMetricsInfo,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let scheme = require_cstr(scheme_cstr, "scheme_cstr")?;
        let out_ref = require_non_null_mut(out_metrics, "out_metrics")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        let qs = parse_quant_scheme(scheme)?;
        match h.inner.metrics_for(path_id, qs) {
            Some(m) => {
                *out_ref = SynopLayerQuantMetricsInfo {
                    sqnr_db: m.sqnr_db,
                    max_abs_err: m.max_abs_err,
                    signal_energy: m.signal_energy,
                    noise_energy: m.noise_energy,
                    sample_count: m.sample_count,
                    path_id: m.path_id,
                    _pad0: 0,
                };
                *found_ref = true;
            }
            None => {
                *out_ref = SynopLayerQuantMetricsInfo::default();
                *found_ref = false;
            }
        }
        Ok(())
    })
}

/// Generates a precision map recommendation report.
/// Passing `out_recs == NULL && recs_cap == 0` queries `out_header->recommendation_count`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_inspect_quant_forensics_recommend(
    handle: *const SynopQuantForensicsHandle,
    has_min_sqnr_override: bool,
    min_safe_sqnr_db: f32,
    report_epoch: u64,
    out_header: *mut SynopQuantRecommendationHeader,
    out_recs: *mut SynopQuantPathRecInfo,
    recs_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hdr_ref = require_non_null_mut(out_header, "out_header")?;
        let override_sqnr = if has_min_sqnr_override {
            Some(min_safe_sqnr_db)
        } else {
            None
        };
        let rep: QuantRecommendationReport =
            h.inner.recommend_precision_map(override_sqnr, report_epoch);
        *hdr_ref = SynopQuantRecommendationHeader {
            report_epoch: rep.report_epoch,
            fingerprint: rep.fingerprint,
            min_safe_sqnr_db: rep.min_safe_sqnr_db as f64,
            recommendation_count: rep.recommendations.len() as u32,
            _pad0: 0,
        };
        if !(out_recs.is_null() && recs_cap == 0) {
            let dst = require_slice_mut(out_recs, recs_cap, "out_recs")?;
            if recs_cap < rep.recommendations.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "out_recs cap {recs_cap} < recommendation count {}",
                        rep.recommendations.len()
                    ),
                ));
            }
            for (slot, r) in dst.iter_mut().zip(rep.recommendations.into_iter()) {
                let rec: QuantPathRecommendation = r;
                let fmt_text = format!("{:?}", rec.recommended_format);
                *slot = SynopQuantPathRecInfo {
                    measured_sqnr_db: rec.measured_sqnr_db,
                    path_id: rec.path_id,
                    _pad0: 0,
                    recommended_format: copy_str_buf(&fmt_text),
                };
            }
        }
        Ok(())
    })
}

// ============================================================================
// 6. Domain Forensics (Attention / MoE / SNN)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_inspect_analyze_attention_weights(
    attn_probs: *const SynopTensorHandle,
    out: *mut SynopAttentionForensicsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(attn_probs, "attn_probs")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let f: AttentionForensics =
            rust_analyze_attention_weights(&ctx, &to_l2(h)).map_err(map_inspect_err)?;
        *out_ref = SynopAttentionForensicsInfo {
            mean_entropy_nats: f.mean_entropy_nats,
            sink_token_mass_pos0: f.sink_token_mass_pos0,
            collapsed_head_count: f.collapsed_head_count,
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_analyze_moe_routing(
    expert_token_counts: *const u64,
    count: usize,
    out: *mut SynopMoeRoutingForensicsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let counts = require_slice(expert_token_counts, count, "expert_token_counts")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let f: MoeRoutingForensics = rust_analyze_moe_routing(counts).map_err(map_inspect_err)?;
        *out_ref = SynopMoeRoutingForensicsInfo {
            load_cv: f.load_cv,
            gini_coefficient: f.gini_coefficient,
            num_experts: f.num_experts as u32,
            dead_expert_count: f.dead_expert_count as u32,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_inspect_analyze_spike_rates(
    spikes: *const SynopTensorHandle,
    out: *mut SynopSpikeForensicsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(spikes, "spikes")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let f: SpikeForensics =
            rust_analyze_spike_rates(&ctx, &to_l2(h)).map_err(map_inspect_err)?;
        *out_ref = SynopSpikeForensicsInfo {
            mean_firing_rate: f.mean_firing_rate,
            silent_neuron_ratio: f.silent_neuron_ratio,
            saturated_neuron_ratio: f.saturated_neuron_ratio,
        };
        Ok(())
    })
}

/// Analyzes LLM output logits `[..., vocab_size]` for exact Shannon entropy, normalized entropy,
/// distribution perplexity, top-1 probability/margin, z-loss mean, and `NaN`/`±Inf`/overflow alerts.
#[no_mangle]
pub extern "C" fn synop_inspect_analyze_logit_entropy(
    logits: *const SynopTensorHandle,
    overflow_logit_threshold: f64,
    low_entropy_ratio_threshold: f64,
    high_entropy_ratio_threshold: f64,
    out: *mut SynopLogitEntropyForensicsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(logits, "logits")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let cfg = LogitEntropyConfig {
            overflow_logit_threshold,
            low_entropy_ratio_threshold,
            high_entropy_ratio_threshold,
        };
        let f: LogitEntropyForensics =
            rust_analyze_logit_entropy(&ctx, &to_l2(h), cfg).map_err(map_inspect_err)?;
        *out_ref = SynopLogitEntropyForensicsInfo {
            mean_entropy_nats: f.mean_entropy_nats,
            min_entropy_nats: f.min_entropy_nats,
            max_entropy_nats: f.max_entropy_nats,
            normalized_entropy: f.normalized_entropy,
            perplexity: f.perplexity,
            mean_top1_prob: f.mean_top1_prob,
            mean_top1_top2_margin: f.mean_top1_top2_margin,
            max_abs_logit: f.max_abs_logit,
            z_loss_mean: f.z_loss_mean,
            non_finite_count: f.non_finite_count,
            overflow_risk_positions: f.overflow_risk_positions,
            low_entropy_positions: f.low_entropy_positions,
            high_entropy_positions: f.high_entropy_positions,
            num_positions: f.num_positions,
            vocab_size: f.vocab_size,
        };
        Ok(())
    })
}
