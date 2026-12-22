use core::ptr::NonNull;
use std::sync::Arc;
use synop_model::{ModalityHash, SsmRecurrentState, StateSlotId};
use synop_serve::{
    AdmissionGovernanceController, AdmissionRequest, AsyncWakeHandle, ContinuousBatchScheduler,
    DecodeBucketStats, DecodeGraphBucketRunner, EngineCoreQueue, HybridSequenceState,
    OffloadPrefetchStats, OffloadedSparseKvPrefetcher, OnlineSequenceStateTable, PagedStatePool,
    PreemptionActionItem, PreemptionCandidate, PreemptionCoordinator, RecurrentStateKind,
    StateSnapshotToken, StepSchedulePlan, TenantSlaPolicy, TokenBudgetPlanner,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard, require_non_null,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::handles::{
    SynopServeDecodeBucketRunnerHandle, SynopServeGovernanceHandle,
    SynopServeOffloadPrefetcherHandle, SynopServeOnlineStateTableHandle,
    SynopServePagedStatePoolHandle, SynopServePreemptionCoordHandle, SynopServeSchedulerHandle,
};
use super::types::{
    SynopServeDecodeBucketStats, SynopServeOffloadPrefetchStats, SynopServePreemptionAction,
    SynopServePreemptionCandidate, SynopServeStateSlotHandle, SynopServeStepPlanInfo,
    SynopServeSubmittedIds, SynopServeTokenBudgetPlanner, map_model_err, map_serve_err,
    parse_preemption_policy, require_req_id, require_seq_id,
};

// ============================================================================
// 3. Continuous Batching, Decode Buckets, Governance, Offload, State Pool, Preemption
// ============================================================================

/// Populates `out` with `TokenBudgetPlanner::default()`.
#[no_mangle]
pub extern "C" fn synop_serve_token_budget_planner_default(
    out: *mut SynopServeTokenBudgetPlanner,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = SynopServeTokenBudgetPlanner::from_rust(TokenBudgetPlanner::default());
        Ok(())
    })
}

/// Creates a `ContinuousBatchScheduler` (using `planner` if non-null, else default).
#[no_mangle]
pub extern "C" fn synop_serve_scheduler_new(
    planner: *const SynopServeTokenBudgetPlanner,
    max_queue_depth: u32,
    default_tenant_quota: u32,
    out_handle: *mut *mut SynopServeSchedulerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let pl = if planner.is_null() {
            TokenBudgetPlanner::default()
        } else {
            require_non_null(planner, "planner")?.to_rust()
        };
        let wake = Arc::new(AsyncWakeHandle::new());
        let queue = EngineCoreQueue::new(max_queue_depth as usize, default_tenant_quota, wake)
            .map_err(map_serve_err)?;
        let inner = ContinuousBatchScheduler::new(pl, Arc::clone(&queue)).map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeSchedulerHandle { queue, inner }));
        Ok(())
    })
}

/// Submits a prompt request to the `ContinuousBatchScheduler` queue.
#[no_mangle]
pub extern "C" fn synop_serve_scheduler_submit_request(
    handle: *const SynopServeSchedulerHandle,
    prompt_tokens: *const u32,
    prompt_len: usize,
    max_new_tokens: u32,
    tenant_id: u32,
    priority: u8,
    out_ids: *mut SynopServeSubmittedIds,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tokens = require_slice(prompt_tokens, prompt_len, "prompt_tokens")?;
        let out = require_non_null_mut(out_ids, "out_ids")?;
        let (req_id, seq_id) = h.queue.alloc_request_and_seq_id();
        let req = AdmissionRequest {
            req_id,
            seq_id,
            tenant_id,
            priority,
            prompt_tokens: Arc::from(tokens),
            max_new_tokens,
            adapter_slot_id: None,
            mm_hash: ModalityHash::NONE,
            disagg_peer_id: None,
            total_kv_layers: 0,
            arrival_ns: ContinuousBatchScheduler::now_ns(),
            requires_hybrid_state: false,
            has_guided_grammar: false,
        };
        h.queue.submit(req).map_err(map_serve_err)?;
        *out = SynopServeSubmittedIds {
            req_id: req_id.raw(),
            seq_id: seq_id.raw(),
        };
        Ok(())
    })
}

/// Plans the next continuous-batch step under current KV/host/state budgets.
#[no_mangle]
pub extern "C" fn synop_serve_scheduler_plan_next_step(
    handle: *const SynopServeSchedulerHandle,
    available_kv_pages: u32,
    available_host_swap_pages: u32,
    available_state_slots: u32,
    out_plan: *mut SynopServeStepPlanInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_plan, "out_plan")?;
        let plan: StepSchedulePlan = h
            .inner
            .plan_next_step(
                available_kv_pages,
                available_host_swap_pages,
                available_state_slots,
            )
            .map_err(map_serve_err)?;
        *out = SynopServeStepPlanInfo {
            active_seq_count: plan.active_seq_count() as u32,
            prefill_chunks: plan.prefill_chunks.len() as u32,
            decode_seqs: plan.decode_seqs.len() as u32,
            is_empty: u8::from(plan.is_empty()),
            _pad0: [0; 3],
        };
        Ok(())
    })
}

/// Commits prefill/decode step progress for `seq_id`.
#[no_mangle]
pub extern "C" fn synop_serve_scheduler_commit_step_progress(
    handle: *const SynopServeSchedulerHandle,
    seq_id: u64,
    prompt_tokens_advanced: u32,
    decode_tokens_added: u32,
    allocated_kv_pages: u32,
    finished: bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        h.inner
            .commit_step_progress(
                sid,
                prompt_tokens_advanced,
                decode_tokens_added,
                allocated_kv_pages,
                finished,
            )
            .map_err(map_serve_err)
    })
}

/// Queries the number of active sequences tracked by the scheduler.
#[no_mangle]
pub extern "C" fn synop_serve_scheduler_active_sequence_count(
    handle: *const SynopServeSchedulerHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.active_sequence_count() as u32;
        Ok(())
    })
}

/// Creates a `DecodeGraphBucketRunner` (uses default power-of-two buckets if `buckets == NULL && len == 0`).
#[no_mangle]
pub extern "C" fn synop_serve_decode_bucket_runner_new(
    buckets: *const u32,
    buckets_len: usize,
    out_handle: *mut *mut SynopServeDecodeBucketRunnerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = if buckets.is_null() && buckets_len == 0 {
            DecodeGraphBucketRunner::default()
        } else {
            let b = require_slice(buckets, buckets_len, "buckets")?;
            DecodeGraphBucketRunner::new(b.iter().map(|&x| x as usize).collect())
                .map_err(map_serve_err)?
        };
        *out_slot = Box::into_raw(Box::new(SynopServeDecodeBucketRunnerHandle { inner }));
        Ok(())
    })
}

/// Selects the smallest decode graph bucket >= `actual_batch`.
#[no_mangle]
pub extern "C" fn synop_serve_decode_bucket_select(
    handle: *const SynopServeDecodeBucketRunnerHandle,
    actual_batch: u32,
    out_bucket: *mut u32,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ob = require_non_null_mut(out_bucket, "out_bucket")?;
        let of = require_non_null_mut(out_found, "out_found")?;
        match h.inner.select_bucket(actual_batch as usize) {
            Some(v) => {
                *ob = v as u32;
                *of = true;
            }
            None => {
                *ob = 0;
                *of = false;
            }
        }
        Ok(())
    })
}

/// Marks a decode bucket size as captured.
#[no_mangle]
pub extern "C" fn synop_serve_decode_bucket_mark_captured(
    handle: *const SynopServeDecodeBucketRunnerHandle,
    bucket: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.mark_captured(bucket as usize).map_err(map_serve_err)
    })
}

/// Snapshots per-bucket stats into `out_stats[0..cap]` (query length with `out_stats == NULL && cap == 0`).
#[no_mangle]
pub extern "C" fn synop_serve_decode_bucket_snapshot_stats(
    handle: *const SynopServeDecodeBucketRunnerHandle,
    out_stats: *mut SynopServeDecodeBucketStats,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let stats: Vec<DecodeBucketStats> = h.inner.snapshot_stats();
        if let Some(ol) = NonNull::new(out_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = stats.len();
            }
        }
        if out_stats.is_null() && cap == 0 {
            if out_len.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_stats and out_len are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_stats, cap, "out_stats")?;
        if cap < stats.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_stats capacity {cap} < required {}", stats.len()),
            ));
        }
        for (slot, s) in dst.iter_mut().zip(stats.iter()) {
            *slot = SynopServeDecodeBucketStats {
                replay_count: s.replay_count,
                eager_fallback_count: s.eager_fallback_count,
                bucket_size: s.bucket_size as u32,
                captured: u8::from(s.captured),
                _pad0: [0; 3],
            };
        }
        Ok(())
    })
}

/// Creates a WFQ `AdmissionGovernanceController`.
#[no_mangle]
pub extern "C" fn synop_serve_governance_new(
    max_concurrent: u32,
    max_queued: u32,
    max_kv_util_reject: f32,
    out_handle: *mut *mut SynopServeGovernanceHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = AdmissionGovernanceController::new(
            TenantSlaPolicy::default_policy(0),
            max_concurrent,
            max_queued,
            max_kv_util_reject,
        )
        .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeGovernanceHandle { inner }));
        Ok(())
    })
}

/// Configures a per-tenant `TenantSlaPolicy`.
#[no_mangle]
pub extern "C" fn synop_serve_governance_set_tenant_policy(
    handle: *const SynopServeGovernanceHandle,
    tenant_id: u64,
    max_in_flight_reqs: u32,
    fair_share_weight: u16,
    priority_tier: u8,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mut pol = TenantSlaPolicy::default_policy(tenant_id);
        pol.max_in_flight_reqs = max_in_flight_reqs;
        pol.fair_share_weight = fair_share_weight;
        pol.priority_tier = priority_tier;
        h.inner.set_tenant_policy(pol).map_err(map_serve_err)
    })
}

/// Checks admission limits and reserves a slot for `tenant_id`.
#[no_mangle]
pub extern "C" fn synop_serve_governance_check_and_reserve(
    handle: *const SynopServeGovernanceHandle,
    tenant_id: u64,
    est_kv_pages: u32,
    cur_kv_util: f32,
    cur_queued: u32,
    out_max_in_flight: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let pol = h
            .inner
            .check_and_reserve_admission(tenant_id, est_kv_pages, cur_kv_util, cur_queued)
            .map_err(map_serve_err)?;
        if let Some(out) = NonNull::new(out_max_in_flight) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = pol.max_in_flight_reqs;
            }
        }
        Ok(())
    })
}

/// Releases a previously reserved admission slot for `tenant_id`.
#[no_mangle]
pub extern "C" fn synop_serve_governance_release(
    handle: *const SynopServeGovernanceHandle,
    tenant_id: u64,
    rel_kv_pages: u32,
    gen_tokens: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner
            .release_admission(tenant_id, rel_kv_pages, gen_tokens);
        Ok(())
    })
}

/// Computes the WFQ fairness priority score for `tenant_id` given `wait_us`.
#[no_mangle]
pub extern "C" fn synop_serve_governance_fairness_score(
    handle: *const SynopServeGovernanceHandle,
    tenant_id: u64,
    wait_us: u64,
    out_score: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_score, "out_score")?;
        *out = h.inner.fairness_priority_score(tenant_id, wait_us);
        Ok(())
    })
}

/// Creates a host-RAM FP8 `OffloadedSparseKvPrefetcher`.
#[no_mangle]
pub extern "C" fn synop_serve_offload_prefetcher_new(
    block_tokens: u32,
    head_dim: u32,
    hbm_cache_capacity_pages: u32,
    out_handle: *mut *mut SynopServeOffloadPrefetcherHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = OffloadedSparseKvPrefetcher::new(
            block_tokens as usize,
            head_dim as usize,
            hbm_cache_capacity_pages as usize,
        );
        *out_slot = Box::into_raw(Box::new(SynopServeOffloadPrefetcherHandle { inner }));
        Ok(())
    })
}

/// Quantizes and offloads an F32 KV block to host RAM.
#[no_mangle]
pub extern "C" fn synop_serve_offload_prefetcher_offload_block(
    handle: *mut SynopServeOffloadPrefetcherHandle,
    layer_idx: u16,
    block_id: u32,
    values: *const f32,
    values_len: usize,
    out_bytes: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let vals = require_slice(values, values_len, "values")?;
        let n = h
            .inner
            .offload_block_from_f32(layer_idx, block_id, vals)
            .map_err(map_serve_err)? as u32;
        if let Some(out) = NonNull::new(out_bytes) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = n;
            }
        }
        Ok(())
    })
}

/// Schedules 2-layer lookahead H2D prefetch for `block_ids[0..block_ids_len]`.
#[no_mangle]
pub extern "C" fn synop_serve_offload_prefetcher_schedule_lookahead(
    handle: *mut SynopServeOffloadPrefetcherHandle,
    target_layer: u16,
    block_ids: *const u32,
    block_ids_len: usize,
    out_prefetched: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let ids = require_slice(block_ids, block_ids_len, "block_ids")?;
        let ctx = cpu_ctx()?;
        let n = h
            .inner
            .schedule_lookahead_prefetch(&ctx, target_layer, ids)
            .map_err(map_serve_err)? as u32;
        if let Some(out) = NonNull::new(out_prefetched) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = n;
            }
        }
        Ok(())
    })
}

/// Queries `OffloadPrefetchStats` of an `OffloadedSparseKvPrefetcher`.
#[no_mangle]
pub extern "C" fn synop_serve_offload_prefetcher_stats(
    handle: *const SynopServeOffloadPrefetcherHandle,
    out_stats: *mut SynopServeOffloadPrefetchStats,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_stats, "out_stats")?;
        let s: OffloadPrefetchStats = h.inner.stats();
        *out = SynopServeOffloadPrefetchStats {
            total_host_bytes: s.total_host_bytes as u64,
            prefetch_requests: s.prefetch_requests,
            hbm_cache_hits: s.hbm_cache_hits,
            hbm_cache_misses: s.hbm_cache_misses,
            pcie_h2d_bytes: s.pcie_h2d_bytes,
            stored_host_pages: s.stored_host_pages as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Creates a `PagedStatePool` for hybrid SSM / recurrent sequence states.
#[no_mangle]
pub extern "C" fn synop_serve_paged_state_pool_new(
    max_slots: u32,
    out_handle: *mut *mut SynopServePagedStatePoolHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dev = cpu_ctx()?.device().handle();
        let inner = PagedStatePool::new(dev, max_slots).map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServePagedStatePoolHandle { inner }));
        Ok(())
    })
}

/// Queries the number of available slots in a `PagedStatePool`.
#[no_mangle]
pub extern "C" fn synop_serve_paged_state_pool_available(
    handle: *const SynopServePagedStatePoolHandle,
    out_available: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_available, "out_available")?;
        *out = h.inner.available_slots();
        Ok(())
    })
}

/// Allocates an SSM recurrent state slot backed by `state_tensor`.
#[no_mangle]
pub extern "C" fn synop_serve_paged_state_pool_alloc_ssm(
    handle: *const SynopServePagedStatePoolHandle,
    seq_id: u64,
    state_tensor: *const SynopTensorHandle,
    seq_pos: u64,
    out_slot_handle: *mut SynopServeStateSlotHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let ht = require_non_null(state_tensor, "state_tensor")?;
        let out = require_non_null_mut(out_slot_handle, "out_slot_handle")?;
        let mut ssm = SsmRecurrentState::new(ht.as_dense().clone(), None).map_err(map_model_err)?;
        ssm.step_index = seq_pos;
        let slot_id = StateSlotId::new(1)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "invalid StateSlotId".to_string()))?;
        let hs = HybridSequenceState::Ssm {
            kind: RecurrentStateKind::SsmMambaSsd,
            layer_idx: 0,
            slot_id,
            state: Arc::new(ssm),
        };
        let slot = h.inner.allocate_slot(sid, hs).map_err(map_serve_err)?;
        *out = SynopServeStateSlotHandle::from_rust(slot);
        Ok(())
    })
}

/// Creates an O(1) CoW `StateSnapshotToken` for a state slot and returns its snapshot ID.
#[no_mangle]
pub extern "C" fn synop_serve_paged_state_pool_cow_snapshot(
    handle: *const SynopServePagedStatePoolHandle,
    slot_handle: *const SynopServeStateSlotHandle,
    reason_flags: u8,
    out_snapshot_id: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sh = require_non_null(slot_handle, "slot_handle")?.to_rust();
        let out = require_non_null_mut(out_snapshot_id, "out_snapshot_id")?;
        let tok: StateSnapshotToken = h
            .inner
            .create_cow_snapshot(sh, reason_flags)
            .map_err(map_serve_err)?;
        *out = tok.snapshot_id;
        Ok(())
    })
}

/// Frees a state slot in a `PagedStatePool`.
#[no_mangle]
pub extern "C" fn synop_serve_paged_state_pool_free_slot(
    handle: *const SynopServePagedStatePoolHandle,
    slot_handle: *const SynopServeStateSlotHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sh = require_non_null(slot_handle, "slot_handle")?.to_rust();
        h.inner.free_slot(sh).map_err(map_serve_err)
    })
}

/// Creates an `OnlineSequenceStateTable` attached to `pool`.
#[no_mangle]
pub extern "C" fn synop_serve_online_state_table_new(
    pool: *const SynopServePagedStatePoolHandle,
    out_handle: *mut *mut SynopServeOnlineStateTableHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pool, "pool")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = OnlineSequenceStateTable::new(Arc::clone(&hp.inner));
        *out_slot = Box::into_raw(Box::new(SynopServeOnlineStateTableHandle { inner }));
        Ok(())
    })
}

/// Registers an online sequence with an initial SSM state tensor.
#[no_mangle]
pub extern "C" fn synop_serve_online_state_table_register(
    handle: *const SynopServeOnlineStateTableHandle,
    req_id: u64,
    seq_id: u64,
    state_tensor: *const SynopTensorHandle,
    seq_pos: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rid = require_req_id(req_id, "req_id")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let ht = require_non_null(state_tensor, "state_tensor")?;
        let mut ssm = SsmRecurrentState::new(ht.as_dense().clone(), None).map_err(map_model_err)?;
        ssm.step_index = seq_pos;
        let slot_id = StateSlotId::new(1)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "invalid StateSlotId".to_string()))?;
        let hs = HybridSequenceState::Ssm {
            kind: RecurrentStateKind::SsmMambaSsd,
            layer_idx: 0,
            slot_id,
            state: Arc::new(ssm),
        };
        let slot = h
            .inner
            .state_pool()
            .allocate_slot(sid, hs)
            .map_err(map_serve_err)?;
        h.inner
            .register_sequence(rid, sid, Some(slot), None, None)
            .map_err(map_serve_err)
    })
}

/// Removes a sequence from the `OnlineSequenceStateTable`.
#[no_mangle]
pub extern "C" fn synop_serve_online_state_table_remove(
    handle: *const SynopServeOnlineStateTableHandle,
    seq_id: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        h.inner.remove_sequence(sid).map_err(map_serve_err)
    })
}

/// Creates a `PreemptionCoordinator` with a `SYNOP_SERVE_PREEMPT_*` policy tag.
#[no_mangle]
pub extern "C" fn synop_serve_preemption_coord_new(
    policy_tag: u32,
    swap_recompute_token_threshold: u32,
    watermark_pages: u32,
    out_handle: *mut *mut SynopServePreemptionCoordHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let pol = parse_preemption_policy(policy_tag)?;
        let inner =
            PreemptionCoordinator::new(pol, swap_recompute_token_threshold, watermark_pages);
        *out_slot = Box::into_raw(Box::new(SynopServePreemptionCoordHandle { inner }));
        Ok(())
    })
}

/// Plans preemption victims under KV page deficit and writes actions into `out_actions[0..cap]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_preemption_plan(
    handle: *const SynopServePreemptionCoordHandle,
    candidates: *const SynopServePreemptionCandidate,
    candidates_len: usize,
    deficit_pages: u32,
    host_swap_pages_avail: u32,
    out_actions: *mut SynopServePreemptionAction,
    cap: usize,
    out_action_count: *mut usize,
    out_reclaimed_pages: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let cand_s = require_slice(candidates, candidates_len, "candidates")?;
        let mut cands = Vec::with_capacity(cand_s.len());
        for (i, c) in cand_s.iter().enumerate() {
            let sid = require_seq_id(c.seq_id, &format!("candidates[{i}].seq_id"))?;
            cands.push(PreemptionCandidate {
                seq_id: sid,
                priority: c.priority as u8,
                arrival_ns: c.arrival_ns,
                computed_tokens: c.computed_tokens,
                kv_pages: c.kv_pages,
                is_dma_pinned: c.is_dma_pinned != 0,
            });
        }
        let (actions, reclaimed): (Vec<PreemptionActionItem>, u32) =
            h.inner
                .plan_preemptions(&cands, deficit_pages, host_swap_pages_avail);
        if let Some(or) = NonNull::new(out_reclaimed_pages) {
            // SAFETY: `or` is non-null and writable per C API contract.
            unsafe {
                *or.as_ptr() = reclaimed;
            }
        }
        if let Some(oc) = NonNull::new(out_action_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = actions.len();
            }
        }
        if out_actions.is_null() && cap == 0 {
            if out_action_count.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_actions and out_action_count are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_actions, cap, "out_actions")?;
        if cap < actions.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_actions capacity {cap} < required {}", actions.len()),
            ));
        }
        for (slot, a) in dst.iter_mut().zip(actions.iter()) {
            *slot = SynopServePreemptionAction {
                seq_id: a.seq_id.raw(),
                policy_tag: a.policy.as_u8() as u32,
                _pad0: 0,
            };
        }
        Ok(())
    })
}

