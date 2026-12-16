//! Class 161 — `crates/synop-serve/src/core/sched.rs`:
//! Pure intra-crate leaf of Layer 5 (`synop-serve`):
//! `EngineCoreQueue`, `ContinuousBatchScheduler`, 48B `TokenBudgetPlanner`,
//! DMA-pin-safe `PreemptionCoordinator`, `AdmissionRequest` (P9-R3/R4), and unified `ServeError`.
//!
//! ZERO imports from `162..169`, ZERO L6 (`synop-framework`) imports (INV-5), ZERO external crates.

use core::fmt;
use core::num::NonZeroU64;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use synop_compute::ComputeError;
use synop_hal::{ForkEpochStamp, HalEventToken};
use synop_model::{ModalityHash, ModelError};
use synop_tensor::TensorError;

// ============================================================================
// Compact Fixed-Layout IDs & Enums (161)
// ============================================================================

/// 8-byte non-zero request identifier (`Option<RequestId> == 8B`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(NonZeroU64);

pub type ReqId = RequestId;

impl RequestId {
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    pub const fn from_nonzero(nz: NonZeroU64) -> Self {
        Self(nz)
    }

    pub const fn raw(self) -> u64 {
        self.0.get()
    }
}

/// 8-byte non-zero sequence identifier (`Option<SeqId> == 8B`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SeqId(NonZeroU64);

impl SeqId {
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    pub const fn from_nonzero(nz: NonZeroU64) -> Self {
        Self(nz)
    }

    pub const fn raw(self) -> u64 {
        self.0.get()
    }
}

/// 1-byte preemption policy tag.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PreemptionPolicy {
    Recompute = 0,
    SwapToHostPinned = 1,
    #[default]
    AdaptiveRecomputeOrSwap = 2,
}

impl PreemptionPolicy {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Recompute),
            1 => Some(Self::SwapToHostPinned),
            2 => Some(Self::AdaptiveRecomputeOrSwap),
            _ => None,
        }
    }

    pub const fn resolve_concrete(
        self,
        computed_tokens: u32,
        swap_threshold_tokens: u32,
        host_swap_pages_avail: u32,
        seq_kv_pages: u32,
    ) -> Self {
        match self {
            Self::Recompute => Self::Recompute,
            Self::SwapToHostPinned => {
                if host_swap_pages_avail >= seq_kv_pages {
                    Self::SwapToHostPinned
                } else {
                    Self::Recompute
                }
            }
            Self::AdaptiveRecomputeOrSwap => {
                if computed_tokens >= swap_threshold_tokens && host_swap_pages_avail >= seq_kv_pages
                {
                    Self::SwapToHostPinned
                } else {
                    Self::Recompute
                }
            }
        }
    }
}

/// 1-byte sequence execution phase.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SeqExecPhase {
    WaitingAdmission = 0,
    WaitingRemoteKv = 1,
    PrefillChunked = 2,
    Decoding = 3,
    SwappedOut = 4,
    Completed = 5,
    Cancelled = 6,
    PeerAbortedReschedule = 7,
}

impl SeqExecPhase {
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled)
    }

    pub const fn is_active_on_device(self) -> bool {
        matches!(self, Self::PrefillChunked | Self::Decoding)
    }
}

// ============================================================================
// Unified Acyclic Layer 5 Error Enum (`ServeError`, `ServeResult<T>`)
// ============================================================================

#[derive(Debug)]
pub enum ServeError {
    Compute(ComputeError),
    Tensor(TensorError),
    Model(ModelError),
    InvalidConfig { reason: &'static str },
    QueueFull { capacity: usize },
    TenantQuotaExceeded { tenant_id: u32, limit: u32 },
    OverloadRejected { reason: &'static str },
    UnknownRequest(RequestId),
    UnknownSequence(SeqId),
    InvalidPhaseTransition {
        seq_id: SeqId,
        from: SeqExecPhase,
        to: SeqExecPhase,
    },
    RequestCancelled(RequestId),
    RequestTimedOut { req_id: RequestId, elapsed_ns: u64 },
    ForkedChildInvalid { expected_epoch: u64, actual_epoch: u64 },
    KvPoolExhausted { requested: u32, free: u32 },
    PagePinnedByDma { seq_id: SeqId, active_pins: u32 },
    LayerIndexOutOfBounds { layer_idx: u16, total_layers: u16 },
    DuplicateLayerReady { seq_id: SeqId, layer_idx: u16 },
    InvalidKvQuantSpec(&'static str),
    InvalidPageRange(&'static str),
    PrefixIsolationMismatch(&'static str),
    RadixNodeSealedByLease { node_id: u64 },
    StateSlotExhausted { capacity: u32 },
    StateKindMismatch(&'static str),
    SnapshotNotFound { snapshot_id: u64 },
    OnlineGraphOrRecSysFailed(String),
    InvalidSamplingParams(&'static str),
    EmptyVocabAfterMask { seq_id: SeqId },
    GrammarFsmInvalid(&'static str),
    DetokenizerFailed(String),
    PeerTransportAborted {
        peer_id: u32,
        affected_seqs: usize,
        detail: Box<str>,
    },
    DisaggTransferFailed(String),
    SpeculativeFailed(String),
    AdapterDispatchFailed(String),
    TelemetryFailed(&'static str),
    TransportFailed(String),
    WeightSwapFailed(String),
}

pub type ServeResult<T> = Result<T, ServeError>;

impl fmt::Display for ServeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ServeError {}

impl From<ComputeError> for ServeError {
    fn from(e: ComputeError) -> Self {
        Self::Compute(e)
    }
}

impl From<TensorError> for ServeError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(e)
    }
}

impl From<ModelError> for ServeError {
    fn from(e: ModelError) -> Self {
        Self::Model(e)
    }
}

// ============================================================================
// Event-Driven Zero-Sleep Wakeup Handle (0.0ms Condvar Wakeup)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitOutcome {
    Signaled,
    TimedOut,
}

/// Zero-sleep event-driven wakeup primitive used by `EngineCoreQueue`,
/// `ContinuousBatchScheduler`, `DisaggregatedKvTransferPort`, and `AdmissionGovernanceController`.
pub struct AsyncWakeHandle {
    signaled: AtomicBool,
    lock: Mutex<()>,
    cvar: Condvar,
}

impl Default for AsyncWakeHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncWakeHandle {
    pub fn new() -> Self {
        Self {
            signaled: AtomicBool::new(false),
            lock: Mutex::new(()),
            cvar: Condvar::new(),
        }
    }

    pub fn notify_one(&self) {
        self.signaled.store(true, Ordering::Release);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cvar.notify_one();
    }

    pub fn notify_all(&self) {
        self.signaled.store(true, Ordering::Release);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cvar.notify_all();
    }

    pub fn wait(&self, timeout: Option<Duration>) -> WaitOutcome {
        if self.signaled.swap(false, Ordering::AcqRel) {
            return WaitOutcome::Signaled;
        }
        let guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.signaled.swap(false, Ordering::AcqRel) {
            return WaitOutcome::Signaled;
        }
        match timeout {
            None => {
                let mut g = guard;
                while !self.signaled.swap(false, Ordering::AcqRel) {
                    g = self.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                WaitOutcome::Signaled
            }
            Some(dur) => {
                let (_g, res) = self
                    .cvar
                    .wait_timeout(guard, dur)
                    .unwrap_or_else(|e| e.into_inner());
                if self.signaled.swap(false, Ordering::AcqRel) {
                    WaitOutcome::Signaled
                } else if res.timed_out() {
                    WaitOutcome::TimedOut
                } else {
                    WaitOutcome::Signaled
                }
            }
        }
    }
}

/// Process-monotonic nanosecond clock helper.
pub fn monotonic_now_ns() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(Instant::now);
    start.elapsed().as_nanos() as u64
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillChunkItem {
    pub seq_id: SeqId,
    pub start_pos: u32,
    pub chunk_len: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeStepItem {
    pub seq_id: SeqId,
    pub num_new_tokens: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteKvAdmitItem {
    pub seq_id: SeqId,
    pub dma_fence: HalEventToken,
}

/// Immutable iteration output of `ContinuousBatchScheduler::plan_next_step`.
#[derive(Debug, Clone)]
pub struct StepSchedulePlan {
    pub iteration_id: u64,
    pub prefill_chunks: Vec<PrefillChunkItem>,
    pub decode_seqs: Vec<DecodeStepItem>,
    pub admitted_from_remote_kv: Vec<RemoteKvAdmitItem>,
    pub preemptions: Vec<PreemptionActionItem>,
    pub total_scheduled_tokens: u32,
    pub estimated_new_kv_pages: u32,
    pub estimated_new_state_slots: u32,
    pub budget_utilization_ppm: u32,
}

impl StepSchedulePlan {
    pub fn is_empty(&self) -> bool {
        self.prefill_chunks.is_empty()
            && self.decode_seqs.is_empty()
            && self.admitted_from_remote_kv.is_empty()
    }

    pub fn active_seq_count(&self) -> usize {
        self.prefill_chunks.len() + self.decode_seqs.len()
    }

    pub fn symbolic_step_dims(&self) -> (i64, i64, i64) {
        (
            self.active_seq_count() as i64,
            self.total_scheduled_tokens as i64,
            self.estimated_new_kv_pages as i64,
        )
    }
}

#[derive(Debug, Clone)]
struct SeqSchedState {
    req: AdmissionRequest,
    phase: SeqExecPhase,
    prompt_computed: u32,
    generated_tokens: u32,
    allocated_kv_pages: u32,
    dma_pin_count: u32,
    ready_layers_mask: [u64; 4], // supports up to 256 layers
    ready_layer_count: u16,
    last_remote_fence: Option<HalEventToken>,
    admitted_remote_pending: bool,
}

impl SeqSchedState {
    fn total_computed_tokens(&self) -> u32 {
        self.prompt_computed.saturating_add(self.generated_tokens)
    }
}

/// Iteration-level continuous batch scheduler combining chunked prefill, decode interleaving,
/// disaggregated `SeqLayerReady` 0.0ms admission, and DMA-pin-safe preemption.
pub struct ContinuousBatchScheduler {
    planner: TokenBudgetPlanner,
    preemption: PreemptionCoordinator,
    queue: Arc<EngineCoreQueue>,
    wakeup_handle: Arc<AsyncWakeHandle>,
    iteration_counter: AtomicU64,
    seqs: Mutex<HashMap<SeqId, SeqSchedState>>,
    fork_epoch: ForkEpochStamp,
}

impl ContinuousBatchScheduler {
    pub fn new(
        planner: TokenBudgetPlanner,
        queue: Arc<EngineCoreQueue>,
    ) -> ServeResult<Arc<Self>> {
        planner.validate()?;
        let wakeup_handle = Arc::clone(queue.wakeup_handle());
        Ok(Arc::new(Self {
            preemption: PreemptionCoordinator::from_planner(&planner),
            planner,
            queue,
            wakeup_handle,
            iteration_counter: AtomicU64::new(0),
            seqs: Mutex::new(HashMap::new()),
            fork_epoch: ForkEpochStamp::current(),
        }))
    }

    pub fn wait_for_event(&self, timeout: Option<Duration>) -> ServeResult<WaitOutcome> {
        self.fork_epoch
            .verify_current()
            .map_err(|(expected_epoch, actual_epoch)| ServeError::ForkedChildInvalid {
                expected_epoch,
                actual_epoch,
            })?;
        Ok(self.wakeup_handle.wait(timeout))
    }

    /// Invoked downward by `162::SeqLayerReady::deliver_to(&sched)` (P9-R5).
    /// Returns `Ok(true)` once all `total_layers` have arrived and the sequence transitions to `Decoding`.
    pub fn notify_seq_layer_ready(
        &self,
        _req_id: RequestId,
        seq_id: SeqId,
        layer_idx: u16,
        total_layers: u16,
        dma_fence: HalEventToken,
    ) -> ServeResult<bool> {
        if total_layers == 0 || layer_idx >= total_layers || total_layers > 256 {
            return Err(ServeError::LayerIndexOutOfBounds {
                layer_idx,
                total_layers,
            });
        }
        let mut seqs = self.seqs.lock().unwrap_or_else(|e| e.into_inner());
        let st = seqs
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        let word = (layer_idx / 64) as usize;
        let bit = 1u64 << (layer_idx % 64);
        if (st.ready_layers_mask[word] & bit) != 0 {
            return Err(ServeError::DuplicateLayerReady { seq_id, layer_idx });
        }
        st.ready_layers_mask[word] |= bit;
        st.ready_layer_count += 1;
        st.last_remote_fence = Some(dma_fence);
        let all_ready = st.ready_layer_count >= total_layers;
        if all_ready && st.phase == SeqExecPhase::WaitingRemoteKv {
            st.prompt_computed = st.req.prompt_len();
            st.phase = SeqExecPhase::Decoding;
            st.admitted_remote_pending = true;
            drop(seqs);
            self.wakeup_handle.notify_one();
            return Ok(true);
        }
        Ok(false)
    }

    pub fn set_seq_dma_pin_count(&self, seq_id: SeqId, pin_count: u32) -> ServeResult<()> {
        let mut seqs = self.seqs.lock().unwrap_or_else(|e| e.into_inner());
        let st = seqs
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        st.dma_pin_count = pin_count;
        Ok(())
    }

    pub fn get_request(&self, seq_id: SeqId) -> Option<AdmissionRequest> {
        self.seqs.lock().unwrap_or_else(|e| e.into_inner()).get(&seq_id).map(|s| s.req.clone())
    }

    pub fn sequence_phase(&self, seq_id: SeqId) -> Option<SeqExecPhase> {
        self.seqs.lock().unwrap_or_else(|e| e.into_inner()).get(&seq_id).map(|s| s.phase)
    }

    pub fn active_sequence_count(&self) -> usize {
        self.seqs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|s| !s.phase.is_terminal())
            .count()
    }

    /// Plans one iteration of continuous batching (decode-priority + chunked prefill + DMA-safe preemption).
    pub fn plan_next_step(
        &self,
        available_kv_pages: u32,
        available_host_swap_pages: u32,
        mut available_state_slots: u32,
    ) -> ServeResult<StepSchedulePlan> {
        let iteration_id = self.iteration_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let mut seqs = self.seqs.lock().unwrap_or_else(|e| e.into_inner());

        // 1. Prune cancelled requests from active map.
        for st in seqs.values_mut() {
            if !st.phase.is_terminal() && self.queue.is_cancelled(st.req.req_id) {
                st.phase = SeqExecPhase::Cancelled;
                self.queue.release_tenant_slot(st.req.tenant_id);
            }
        }

        // 2. Admit new requests from EngineCoreQueue up to max_running_seqs.
        let active_cnt = seqs.values().filter(|s| !s.phase.is_terminal()).count();
        let admit_cap = (self.planner.max_running_seqs as usize).saturating_sub(active_cnt);
        let mut newly_admitted = Vec::new();
        if admit_cap > 0 {
            self.queue.drain_pending(admit_cap, &mut newly_admitted);
        }
        let mut estimated_new_state_slots = 0u32;
        for req in newly_admitted {
            if req.requires_hybrid_state {
                if available_state_slots == 0 {
                    // Put back in queue if state slots are exhausted.
                    let _ = self.queue.submit(req);
                    continue;
                }
                available_state_slots -= 1;
                estimated_new_state_slots += 1;
            }
            let init_phase = if req.disagg_peer_id.is_some() {
                SeqExecPhase::WaitingRemoteKv
            } else {
                SeqExecPhase::PrefillChunked
            };
            seqs.insert(
                req.seq_id,
                SeqSchedState {
                    req,
                    phase: init_phase,
                    prompt_computed: 0,
                    generated_tokens: 0,
                    allocated_kv_pages: 0,
                    dma_pin_count: 0,
                    ready_layers_mask: [0; 4],
                    ready_layer_count: 0,
                    last_remote_fence: None,
                    admitted_remote_pending: false,
                },
            );
        }

        let mut rem_budget = self.planner.step_token_budget;
        let mut avail_pages = available_kv_pages;
        let mut decode_seqs = Vec::new();
        let mut prefill_chunks = Vec::new();
        let mut admitted_from_remote_kv = Vec::new();
        let mut preemptions = Vec::new();
        let mut est_new_kv_pages = 0u32;

        // Collect active sequence IDs ordered by (priority DESC, arrival ASC).
        let mut ordered_ids: Vec<(SeqId, u8, u64)> = seqs
            .values()
            .filter(|s| s.phase.is_active_on_device())
            .map(|s| (s.req.seq_id, s.req.priority, s.req.arrival_ns))
            .collect();
        ordered_ids.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

        // 3. Schedule Decode sequences first (low TPOT latency).
        for &(sid, _, _) in &ordered_ids {
            if rem_budget == 0 {
                break;
            }
            let Some(st) = seqs.get_mut(&sid) else {
                continue;
            };
            if st.phase != SeqExecPhase::Decoding {
                continue;
            }
            if st.admitted_remote_pending {
                if let Some(fence) = st.last_remote_fence {
                    admitted_from_remote_kv.push(RemoteKvAdmitItem {
                        seq_id: sid,
                        dma_fence: fence,
                    });
                }
                st.admitted_remote_pending = false;
            }
            let need = self
                .planner
                .additional_pages_needed(st.total_computed_tokens(), 1);
            if need > avail_pages {
                // Attempt DMA-pin-safe preemption to satisfy deficit.
                let cands: Vec<PreemptionCandidate> = seqs
                    .values()
                    .filter(|c| c.req.seq_id != sid && c.phase.is_active_on_device())
                    .map(|c| PreemptionCandidate {
                        seq_id: c.req.seq_id,
                        priority: c.req.priority,
                        arrival_ns: c.req.arrival_ns,
                        computed_tokens: c.total_computed_tokens(),
                        kv_pages: c.allocated_kv_pages,
                        is_dma_pinned: c.dma_pin_count > 0,
                    })
                    .collect();
                let deficit = need.saturating_sub(avail_pages);
                let (acts, freed) =
                    self.preemption
                        .plan_preemptions(&cands, deficit, available_host_swap_pages);
                if freed >= deficit {
                    for act in &acts {
                        if let Some(v) = seqs.get_mut(&act.seq_id) {
                            v.phase = if act.policy == PreemptionPolicy::SwapToHostPinned {
                                SeqExecPhase::SwappedOut
                            } else {
                                v.prompt_computed = 0;
                                v.allocated_kv_pages = 0;
                                SeqExecPhase::PrefillChunked
                            };
                        }
                    }
                    avail_pages = avail_pages.saturating_add(freed);
                    preemptions.extend(acts);
                } else {
                    continue;
                }
            }
            avail_pages = avail_pages.saturating_sub(need);
            est_new_kv_pages = est_new_kv_pages.saturating_add(need);
            rem_budget = rem_budget.saturating_sub(1);
            decode_seqs.push(DecodeStepItem {
                seq_id: sid,
                num_new_tokens: 1,
            });
        }

        // 4. Schedule Chunked Prefill sequences with remaining token budget.
        let mut batched_prefills = 0u32;
        for &(sid, _, _) in &ordered_ids {
            if rem_budget == 0 || batched_prefills >= self.planner.max_num_batched_prefills {
                break;
            }
            let Some(st) = seqs.get(&sid) else {
                continue;
            };
            if st.phase != SeqExecPhase::PrefillChunked {
                continue;
            }
            let rem_prompt = st.req.prompt_len().saturating_sub(st.prompt_computed);
            let chunk = self.planner.compute_prefill_chunk(
                rem_prompt,
                st.prompt_computed,
                rem_budget,
                avail_pages,
            );
            if chunk == 0 {
                continue;
            }
            let need = self
                .planner
                .additional_pages_needed(st.prompt_computed, chunk);
            avail_pages = avail_pages.saturating_sub(need);
            est_new_kv_pages = est_new_kv_pages.saturating_add(need);
            rem_budget = rem_budget.saturating_sub(chunk);
            batched_prefills += 1;
            prefill_chunks.push(PrefillChunkItem {
                seq_id: sid,
                start_pos: st.prompt_computed,
                chunk_len: chunk,
            });
        }

        let total_scheduled_tokens = self.planner.step_token_budget.saturating_sub(rem_budget);
        let budget_utilization_ppm = ((total_scheduled_tokens as u64 * 1_000_000)
            / (self.planner.step_token_budget.max(1) as u64)) as u32;

        Ok(StepSchedulePlan {
            iteration_id,
            prefill_chunks,
            decode_seqs,
            admitted_from_remote_kv,
            preemptions,
            total_scheduled_tokens,
            estimated_new_kv_pages: est_new_kv_pages,
            estimated_new_state_slots,
            budget_utilization_ppm,
        })
    }

    pub fn commit_step_progress(
        &self,
        seq_id: SeqId,
        prompt_tokens_advanced: u32,
        decode_tokens_added: u32,
        allocated_kv_pages: u32,
        finished: bool,
    ) -> ServeResult<()> {
        let mut seqs = self.seqs.lock().unwrap_or_else(|e| e.into_inner());
        let st = seqs
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        st.prompt_computed = st
            .prompt_computed
            .saturating_add(prompt_tokens_advanced)
            .min(st.req.prompt_len());
        st.generated_tokens = st.generated_tokens.saturating_add(decode_tokens_added);
        st.allocated_kv_pages = allocated_kv_pages;
        if finished || st.generated_tokens >= st.req.max_new_tokens {
            st.phase = SeqExecPhase::Completed;
            self.queue.release_tenant_slot(st.req.tenant_id);
        } else if st.phase == SeqExecPhase::PrefillChunked
            && st.prompt_computed >= st.req.prompt_len()
        {
            st.phase = SeqExecPhase::Decoding;
        }
        Ok(())
    }

    /// Isolates a failed disaggregated peer: cancels ONLY sequences waiting on `peer_id`
    /// and requeues them for local prefill with 0.0ms blast radius to surviving sequences.
    pub fn peer_abort_reschedule(&self, peer_id: u32) -> ServeResult<Vec<(RequestId, SeqId)>> {
        let mut seqs = self.seqs.lock().unwrap_or_else(|e| e.into_inner());
        let mut affected_ids = Vec::new();
        let mut affected_reqs = Vec::new();
        for st in seqs.values_mut() {
            if st.req.disagg_peer_id == Some(peer_id) && !st.phase.is_terminal() {
                st.phase = SeqExecPhase::PeerAbortedReschedule;
                affected_ids.push((st.req.req_id, st.req.seq_id));
                affected_reqs.push(st.req.clone());
            }
        }
        for &(_, sid) in &affected_ids {
            seqs.remove(&sid);
        }
        drop(seqs);
        if !affected_reqs.is_empty() {
            self.queue.requeue_peer_aborted(peer_id, affected_reqs)?;
        }
        Ok(affected_ids)
    }

    pub const fn planner(&self) -> &TokenBudgetPlanner {
        &self.planner
    }

    pub fn queue(&self) -> &Arc<EngineCoreQueue> {
        &self.queue
    }

    pub fn current_iteration(&self) -> u64 {
        self.iteration_counter.load(Ordering::Relaxed)
    }

    pub fn now_ns() -> u64 {
        monotonic_now_ns()
    }
}
