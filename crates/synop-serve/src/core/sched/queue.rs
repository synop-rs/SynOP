use core::num::NonZeroU64;
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, RwLock};
use synop_hal::ForkEpochStamp;
use synop_model::ModalityHash;
use super::{
    AsyncWakeHandle, PreemptionPolicy, RequestId, SeqExecPhase, SeqId, ServeError, ServeResult,
};

// ============================================================================
// 48B Pure C99 POD `TokenBudgetPlanner`
// ============================================================================

/// Exact **48-byte** `#[repr(C)]` Pure C99 POD token-budget & chunked-prefill planner.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenBudgetPlanner {
    pub default_request_timeout_ns: u64,
    pub step_token_budget: u32,
    pub max_prefill_chunk_tokens: u32,
    pub max_running_seqs: u32,
    pub max_waiting_queue_depth: u32,
    pub kv_page_size: u32,
    pub max_num_batched_prefills: u32,
    pub swap_recompute_token_threshold: u32,
    pub preemption_watermark_pages: u32,
    pub max_tenant_inflight_reqs: u32,
    pub preemption_policy_tag: u8,
    pub peer_abort_retry_limit: u8,
    pub flags: u8,
    pub _pad: u8,
}

const _: () = {
    assert!(core::mem::size_of::<RequestId>() == 8);
    assert!(core::mem::size_of::<Option<RequestId>>() == 8);
    assert!(core::mem::size_of::<SeqId>() == 8);
    assert!(core::mem::size_of::<Option<SeqId>>() == 8);
    assert!(core::mem::size_of::<PreemptionPolicy>() == 1);
    assert!(core::mem::size_of::<SeqExecPhase>() == 1);
    assert!(core::mem::size_of::<TokenBudgetPlanner>() == 48);
    assert!(core::mem::align_of::<TokenBudgetPlanner>() == 8);
};

impl Default for TokenBudgetPlanner {
    fn default() -> Self {
        Self {
            default_request_timeout_ns: 30_000_000_000,
            step_token_budget: 2048,
            max_prefill_chunk_tokens: 1536,
            max_running_seqs: 64,
            max_waiting_queue_depth: 1024,
            kv_page_size: 16,
            max_num_batched_prefills: 16,
            swap_recompute_token_threshold: 128,
            preemption_watermark_pages: 4,
            max_tenant_inflight_reqs: 64,
            preemption_policy_tag: PreemptionPolicy::AdaptiveRecomputeOrSwap.as_u8(),
            peer_abort_retry_limit: 2,
            flags: Self::FLAG_ENABLE_CHUNKED_PREFILL | Self::FLAG_ENABLE_DISAGG_LAYER_PIPELINE,
            _pad: 0,
        }
    }
}

impl TokenBudgetPlanner {
    pub const FLAG_ENABLE_CHUNKED_PREFILL: u8 = 1 << 0;
    pub const FLAG_ENABLE_DISAGG_LAYER_PIPELINE: u8 = 1 << 1;
    pub const FLAG_ENABLE_PRIORITY_AGING: u8 = 1 << 2;

    pub fn validate(&self) -> ServeResult<()> {
        if self.step_token_budget == 0
            || self.max_prefill_chunk_tokens == 0
            || self.max_running_seqs == 0
            || self.max_waiting_queue_depth == 0
        {
            return Err(ServeError::InvalidConfig {
                reason: "TokenBudgetPlanner budgets/capacities must be > 0",
            });
        }
        if !self.kv_page_size.is_power_of_two() {
            return Err(ServeError::InvalidConfig {
                reason: "TokenBudgetPlanner kv_page_size must be a power of two",
            });
        }
        if PreemptionPolicy::from_u8(self.preemption_policy_tag).is_none() {
            return Err(ServeError::InvalidConfig {
                reason: "invalid preemption_policy_tag",
            });
        }
        Ok(())
    }

    pub const fn preemption_policy(&self) -> PreemptionPolicy {
        match PreemptionPolicy::from_u8(self.preemption_policy_tag) {
            Some(p) => p,
            None => PreemptionPolicy::AdaptiveRecomputeOrSwap,
        }
    }

    pub const fn pages_for_tokens(&self, total_tokens: u32) -> u32 {
        if total_tokens == 0 {
            0
        } else {
            total_tokens.div_ceil(self.kv_page_size)
        }
    }

    pub const fn additional_pages_needed(&self, cur_tokens: u32, new_tokens: u32) -> u32 {
        let cur_p = self.pages_for_tokens(cur_tokens);
        let nxt_p = self.pages_for_tokens(cur_tokens.saturating_add(new_tokens));
        nxt_p.saturating_sub(cur_p)
    }

    pub const fn compute_prefill_chunk(
        &self,
        rem_prompt: u32,
        cur_comp: u32,
        rem_budget: u32,
        avail_pages: u32,
    ) -> u32 {
        if rem_prompt == 0 || rem_budget == 0 {
            return 0;
        }
        let max_c = if (self.flags & Self::FLAG_ENABLE_CHUNKED_PREFILL) != 0 {
            self.max_prefill_chunk_tokens
        } else {
            rem_prompt
        };
        let mut cand = rem_prompt;
        if cand > max_c {
            cand = max_c;
        }
        if cand > rem_budget {
            cand = rem_budget;
        }
        let need = self.additional_pages_needed(cur_comp, cand);
        if need <= avail_pages {
            return cand;
        }
        // Trim chunk to fit within available pages.
        let cur_pages = self.pages_for_tokens(cur_comp);
        let max_total_tokens = cur_pages.saturating_add(avail_pages).saturating_mul(self.kv_page_size);
        let fit = max_total_tokens.saturating_sub(cur_comp);
        if fit < cand {
            fit
        } else {
            cand
        }
    }
}

// ============================================================================
// Admission Payload, Preemption Coordinator, Queue & ContinuousBatchScheduler
// ============================================================================

/// Immutable admission payload embedding L4 `160::ModalityHash` (32B BLAKE2b-256)
/// and L4 `159::AdapterId::as_overlay_tag()` (`Option<u64>`).
#[derive(Debug, Clone)]
pub struct AdmissionRequest {
    pub req_id: RequestId,
    pub seq_id: SeqId,
    pub tenant_id: u32,
    pub priority: u8,
    pub prompt_tokens: Arc<[u32]>,
    pub max_new_tokens: u32,
    pub adapter_slot_id: Option<u64>,
    pub mm_hash: ModalityHash,
    pub disagg_peer_id: Option<u32>,
    pub total_kv_layers: u16,
    pub arrival_ns: u64,
    pub requires_hybrid_state: bool,
    pub has_guided_grammar: bool,
}

impl AdmissionRequest {
    pub fn prompt_len(&self) -> u32 {
        self.prompt_tokens.len() as u32
    }

    pub fn validate(&self) -> ServeResult<()> {
        if self.prompt_tokens.is_empty() {
            return Err(ServeError::InvalidConfig {
                reason: "AdmissionRequest prompt_tokens must be non-empty",
            });
        }
        if self.max_new_tokens == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "AdmissionRequest max_new_tokens must be > 0",
            });
        }
        if self.disagg_peer_id.is_some() && (self.total_kv_layers == 0 || self.total_kv_layers > 256)
        {
            return Err(ServeError::InvalidConfig {
                reason: "disaggregated request total_kv_layers must be in 1..=256",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreemptionCandidate {
    pub seq_id: SeqId,
    pub priority: u8,
    pub arrival_ns: u64,
    pub computed_tokens: u32,
    pub kv_pages: u32,
    pub is_dma_pinned: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreemptionActionItem {
    pub seq_id: SeqId,
    pub policy: PreemptionPolicy,
    pub kv_pages: u32,
}

/// DMA-pin-safe victim selector: unconditionally skips `is_dma_pinned == true`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreemptionCoordinator {
    policy: PreemptionPolicy,
    swap_recompute_token_threshold: u32,
    watermark_pages: u32,
}

impl PreemptionCoordinator {
    pub const fn new(
        policy: PreemptionPolicy,
        swap_recompute_token_threshold: u32,
        watermark_pages: u32,
    ) -> Self {
        Self {
            policy,
            swap_recompute_token_threshold,
            watermark_pages,
        }
    }

    pub const fn from_planner(planner: &TokenBudgetPlanner) -> Self {
        Self::new(
            planner.preemption_policy(),
            planner.swap_recompute_token_threshold,
            planner.preemption_watermark_pages,
        )
    }

    pub const fn policy(&self) -> PreemptionPolicy {
        self.policy
    }

    pub const fn watermark_pages(&self) -> u32 {
        self.watermark_pages
    }

    /// Selects unpinned victims (lowest priority first, LIFO newest arrival tie-break)
    /// until `deficit_pages` is satisfied.
    pub fn plan_preemptions(
        &self,
        candidates: &[PreemptionCandidate],
        deficit_pages: u32,
        mut host_swap_pages_avail: u32,
    ) -> (Vec<PreemptionActionItem>, u32) {
        if deficit_pages == 0 {
            return (Vec::new(), 0);
        }
        let mut eligible: Vec<PreemptionCandidate> = candidates
            .iter()
            .copied()
            .filter(|c| !c.is_dma_pinned && c.kv_pages > 0)
            .collect();
        // Lowest priority first; newest arrival (LIFO) first to preserve older progress.
        eligible.sort_by(|a, b| {
            a.priority
                .cmp(&b.priority)
                .then_with(|| b.arrival_ns.cmp(&a.arrival_ns))
        });

        let mut actions = Vec::new();
        let mut freed = 0u32;
        for c in eligible {
            if freed >= deficit_pages {
                break;
            }
            let chosen = self.policy.resolve_concrete(
                c.computed_tokens,
                self.swap_recompute_token_threshold,
                host_swap_pages_avail,
                c.kv_pages,
            );
            if chosen == PreemptionPolicy::SwapToHostPinned {
                host_swap_pages_avail = host_swap_pages_avail.saturating_sub(c.kv_pages);
            }
            freed = freed.saturating_add(c.kv_pages);
            actions.push(PreemptionActionItem {
                seq_id: c.seq_id,
                policy: chosen,
                kv_pages: c.kv_pages,
            });
        }
        (actions, freed)
    }
}

/// Async admission queue with backpressure, per-tenant quotas, fork guard, and 0.0ms wakeup.
pub struct EngineCoreQueue {
    max_queue_depth: usize,
    default_tenant_quota: u32,
    pending: Mutex<VecDeque<AdmissionRequest>>,
    tenant_quotas: RwLock<HashMap<u32, u32>>,
    tenant_inflight: Mutex<HashMap<u32, u32>>,
    cancelled_reqs: Mutex<HashSet<RequestId>>,
    next_req_id: AtomicU64,
    next_seq_id: AtomicU64,
    wakeup_handle: Arc<AsyncWakeHandle>,
    fork_epoch: ForkEpochStamp,
}

impl EngineCoreQueue {
    pub fn new(
        max_queue_depth: usize,
        default_tenant_quota: u32,
        wakeup_handle: Arc<AsyncWakeHandle>,
    ) -> ServeResult<Arc<Self>> {
        if max_queue_depth == 0 || default_tenant_quota == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "EngineCoreQueue capacity and tenant quota must be > 0",
            });
        }
        Ok(Arc::new(Self {
            max_queue_depth,
            default_tenant_quota,
            pending: Mutex::new(VecDeque::with_capacity(max_queue_depth.min(256))),
            tenant_quotas: RwLock::new(HashMap::new()),
            tenant_inflight: Mutex::new(HashMap::new()),
            cancelled_reqs: Mutex::new(HashSet::new()),
            next_req_id: AtomicU64::new(1),
            next_seq_id: AtomicU64::new(1),
            wakeup_handle,
            fork_epoch: ForkEpochStamp::current(),
        }))
    }

    fn verify_fork(&self) -> ServeResult<()> {
        self.fork_epoch
            .verify_current()
            .map_err(|(expected_epoch, actual_epoch)| ServeError::ForkedChildInvalid {
                expected_epoch,
                actual_epoch,
            })
    }

    pub fn alloc_request_and_seq_id(&self) -> (RequestId, SeqId) {
        let r = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let s = self.next_seq_id.fetch_add(1, Ordering::Relaxed);
        (
            RequestId::from_nonzero(NonZeroU64::new(r).unwrap_or(NonZeroU64::MIN)),
            SeqId::from_nonzero(NonZeroU64::new(s).unwrap_or(NonZeroU64::MIN)),
        )
    }

    pub fn set_tenant_quota(&self, tenant_id: u32, limit: u32) {
        self.tenant_quotas.write().unwrap_or_else(|e| e.into_inner()).insert(tenant_id, limit);
    }

    pub fn submit(&self, req: AdmissionRequest) -> ServeResult<RequestId> {
        self.verify_fork()?;
        req.validate()?;
        let limit = self
            .tenant_quotas
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&req.tenant_id)
            .copied()
            .unwrap_or(self.default_tenant_quota);

        {
            let mut inflight = self.tenant_inflight.lock().unwrap_or_else(|e| e.into_inner());
            let cur = inflight.get(&req.tenant_id).copied().unwrap_or(0);
            if cur >= limit {
                return Err(ServeError::TenantQuotaExceeded {
                    tenant_id: req.tenant_id,
                    limit,
                });
            }
            let mut q = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if q.len() >= self.max_queue_depth {
                return Err(ServeError::QueueFull {
                    capacity: self.max_queue_depth,
                });
            }
            *inflight.entry(req.tenant_id).or_insert(0) = cur + 1;
            let id = req.req_id;
            q.push_back(req);
            drop(q);
            drop(inflight);
            self.wakeup_handle.notify_one();
            Ok(id)
        }
    }

    pub fn cancel(&self, req_id: RequestId) -> bool {
        let inserted = self.cancelled_reqs.lock().unwrap_or_else(|e| e.into_inner()).insert(req_id);
        let mut q = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let before = q.len();
        q.retain(|r| r.req_id != req_id);
        let removed_from_pending = q.len() < before;
        self.wakeup_handle.notify_one();
        inserted || removed_from_pending
    }

    pub fn release_tenant_slot(&self, tenant_id: u32) {
        let mut inflight = self.tenant_inflight.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = inflight.get_mut(&tenant_id) {
            *c = c.saturating_sub(1);
        }
    }

    pub fn drain_pending(&self, max_count: usize, out: &mut Vec<AdmissionRequest>) -> usize {
        let mut q = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let cancelled = self.cancelled_reqs.lock().unwrap_or_else(|e| e.into_inner());
        let mut taken = 0usize;
        while taken < max_count {
            let Some(req) = q.pop_front() else {
                break;
            };
            if cancelled.contains(&req.req_id) {
                continue;
            }
            out.push(req);
            taken += 1;
        }
        taken
    }

    pub fn requeue_peer_aborted(
        &self,
        _peer_id: u32,
        affected: Vec<AdmissionRequest>,
    ) -> ServeResult<usize> {
        let mut q = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let mut n = 0usize;
        for mut req in affected {
            if q.len() >= self.max_queue_depth {
                break;
            }
            req.disagg_peer_id = None; // Fall back to local prefill on reschedule.
            q.push_front(req);
            n += 1;
        }
        drop(q);
        if n > 0 {
            self.wakeup_handle.notify_all();
        }
        Ok(n)
    }

    pub fn is_cancelled(&self, req_id: RequestId) -> bool {
        self.cancelled_reqs.lock().unwrap_or_else(|e| e.into_inner()).contains(&req_id)
    }

    pub fn pending_len(&self) -> usize {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn wakeup_handle(&self) -> &Arc<AsyncWakeHandle> {
        &self.wakeup_handle
    }
}
