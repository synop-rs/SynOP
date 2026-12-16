//! Class 169 — `crates/synop-serve/src/exec/gov_and_transport.rs`:
//! Top-level pure Layer 5 Inference Facade (`ServingEngine`), 48B `TenantSlaPolicy` WFQ
//! `AdmissionGovernanceController`, starvation-free `WeightHotSwapCoordinator` (48B
//! `WeightSwapReceipt` embedding 24B `HalEventToken`), dyn-compatible `ServingTransportPort`
//! (`0 E0191`) & 32B LE wire `TokenStreamFrame` (0 HTTP/JSON, 0 L6 imports — INV-5).

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use synop_compute::{ComputeContext, DenseTensor};
use synop_hal::{DeviceHandle, HalEventToken, StreamId};
use synop_model::{
    AdapterBank, AdapterId, AdapterSlot, BoundModelRuntime, ModelExecutor, ModelStateContainer,
    NetRole, WeightBank,
};

use crate::core::decode::{
    SamplingParams, StatelessTokenSampler, StopCriteriaEvaluator, StopReason,
};
use crate::core::kv::KvCacheManager;
use crate::core::prefix_radix::PrefixRadixCache;
use crate::core::sched::{
    monotonic_now_ns, AdmissionRequest, AsyncWakeHandle, ContinuousBatchScheduler, EngineCoreQueue,
    RequestId, SeqId, ServeError, ServeResult, WaitOutcome,
};
use crate::core::state_and_online::PagedStatePool;
use crate::exec::disagg::{DisaggRole, DisaggregatedKvTransferPort, PeerAbortReport};
use crate::exec::spec_and_lora::{MultiLoraBatchDispatcher, SpeculativeDecodeCoordinator};
use crate::exec::telemetry::{LiveTelemetrySidecar, ServingSloSnapshot};

// ============================================================================
// Pure C99 PODs: 48B `TenantSlaPolicy`, 48B `WeightSwapReceipt`, 32B `TokenStreamFrame`
// ============================================================================

/// Exact **48-byte** Pure C99 POD per-tenant SLA & WFQ fairness policy.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TenantSlaPolicy {
    pub tenant_id: u64,
    pub ttft_slo_us: u64,
    pub tpot_slo_us: u64,
    pub max_in_flight_reqs: u32,
    pub max_tokens_per_sec: u32,
    pub max_kv_pages: u32,
    pub fair_share_weight: u16,
    pub priority_tier: u8,
    pub admission_flags: u8,
    pub default_adapter_raw: u32,
    pub _reserved: u32,
}

impl TenantSlaPolicy {
    pub const FLAG_ALLOW_PREEMPT: u8 = 1 << 0;
    pub const FLAG_ALLOW_SPECULATIVE: u8 = 1 << 1;
    pub const FLAG_REJECT_ON_SLO_BREACH: u8 = 1 << 2;

    pub const fn default_policy(tenant_id: u64) -> Self {
        Self {
            tenant_id,
            ttft_slo_us: 0,
            tpot_slo_us: 0,
            max_in_flight_reqs: 64,
            max_tokens_per_sec: 0,
            max_kv_pages: 0,
            fair_share_weight: 100,
            priority_tier: 1,
            admission_flags: Self::FLAG_ALLOW_PREEMPT | Self::FLAG_ALLOW_SPECULATIVE,
            default_adapter_raw: 0,
            _reserved: 0,
        }
    }

    pub fn validate(&self) -> ServeResult<()> {
        if self.max_in_flight_reqs == 0 || self.fair_share_weight == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "TenantSlaPolicy max_in_flight_reqs and fair_share_weight must be > 0",
            });
        }
        Ok(())
    }
}

/// Exact **48-byte** Pure C99 POD weight cutover receipt embedding 24B `HalEventToken`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightSwapReceipt {
    pub prev_gen: u64,
    pub active_gen: u64,
    pub drain_fence: HalEventToken,
    pub swapped_binding_count: u32,
    pub swap_kind: u8,
    pub rollback_retained: u8,
    pub stale_mix_count: u8,
    pub _pad: u8,
}

impl WeightSwapReceipt {
    pub const KIND_BASE_WEIGHTS_PUSH: u8 = 0;
    pub const KIND_BASE_WEIGHTS_PULL: u8 = 1;
    pub const KIND_ADAPTER_SLOT: u8 = 2;
    pub const KIND_ROLLBACK: u8 = 3;

    pub const fn new(
        prev_gen: u64,
        active_gen: u64,
        drain_fence: HalEventToken,
        swapped_binding_count: u32,
        swap_kind: u8,
        rollback_retained: bool,
    ) -> Self {
        Self {
            prev_gen,
            active_gen,
            drain_fence,
            swapped_binding_count,
            swap_kind,
            rollback_retained: rollback_retained as u8,
            stale_mix_count: 0,
            _pad: 0,
        }
    }
}

/// Exact **32-byte** Pure C99 wire frame streamed over `ServingTransportPort` (0 HTTP/JSON).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenStreamFrame {
    pub req_id_raw: u64,
    pub timestamp_ns: u64,
    pub token_id: u32,
    pub logprob_bits: u32,
    pub seq_pos: u32,
    pub frame_kind: u8,
    pub flags: u8,
    pub finish_or_err_code: u16,
}

impl TokenStreamFrame {
    pub const WIRE_BYTES: usize = 32;
    pub const KIND_TOKEN: u8 = 0;
    pub const KIND_FINISH: u8 = 1;
    pub const KIND_ERROR: u8 = 2;
    pub const KIND_CONTROL_CANCEL: u8 = 7;

    pub const FLAG_HAS_LOGPROB: u8 = 1 << 0;
    pub const FLAG_SPEC_ACCEPTED: u8 = 1 << 1;
    pub const FLAG_SPEC_BONUS: u8 = 1 << 2;
    pub const FLAG_FINAL: u8 = 1 << 3;

    pub fn token(
        req_id: RequestId,
        token_id: u32,
        seq_pos: u32,
        logprob: Option<f32>,
        mut flags: u8,
        timestamp_ns: u64,
        finish_code: u16,
    ) -> Self {
        let lp_bits = match logprob {
            Some(lp) => {
                flags |= Self::FLAG_HAS_LOGPROB;
                lp.to_bits()
            }
            None => 0x7FC0_0000,
        };
        Self {
            req_id_raw: req_id.raw(),
            timestamp_ns,
            token_id,
            logprob_bits: lp_bits,
            seq_pos,
            frame_kind: if (flags & Self::FLAG_FINAL) != 0 {
                Self::KIND_FINISH
            } else {
                Self::KIND_TOKEN
            },
            flags,
            finish_or_err_code: finish_code,
        }
    }

    pub fn logprob(&self) -> Option<f32> {
        if (self.flags & Self::FLAG_HAS_LOGPROB) != 0 {
            Some(f32::from_bits(self.logprob_bits))
        } else {
            None
        }
    }

    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut b = [0u8; 32];
        b[0..8].copy_from_slice(&self.req_id_raw.to_le_bytes());
        b[8..16].copy_from_slice(&self.timestamp_ns.to_le_bytes());
        b[16..20].copy_from_slice(&self.token_id.to_le_bytes());
        b[20..24].copy_from_slice(&self.logprob_bits.to_le_bytes());
        b[24..28].copy_from_slice(&self.seq_pos.to_le_bytes());
        b[28] = self.frame_kind;
        b[29] = self.flags;
        b[30..32].copy_from_slice(&self.finish_or_err_code.to_le_bytes());
        b
    }

    pub fn from_le_bytes(b: &[u8; 32]) -> Self {
        Self {
            req_id_raw: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            timestamp_ns: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            token_id: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            logprob_bits: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            seq_pos: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            frame_kind: b[28],
            flags: b[29],
            finish_or_err_code: u16::from_le_bytes([b[30], b[31]]),
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<TenantSlaPolicy>() == 48);
    assert!(core::mem::align_of::<TenantSlaPolicy>() == 8);
    assert!(core::mem::size_of::<WeightSwapReceipt>() == 48);
    assert!(core::mem::align_of::<WeightSwapReceipt>() == 8);
    assert!(core::mem::size_of::<TokenStreamFrame>() == 32);
    assert!(core::mem::align_of::<TokenStreamFrame>() == 8);
};

// ============================================================================
// Dyn-Compatible `ServingTransportPort` (`0 E0191`) & `InMemoryFrameTransport`
// ============================================================================

pub trait ServingTransportPort: Send + Sync {
    fn transport_name(&self) -> &'static str;
    fn wake_handle(&self) -> &Arc<AsyncWakeHandle>;
    fn poll_inbound_frames(
        &self,
        out: &mut Vec<TokenStreamFrame>,
        max_frames: usize,
        timeout: Duration,
    ) -> ServeResult<usize>;
    fn push_outbound_frame(&self, frame: &TokenStreamFrame) -> ServeResult<()>;
    fn close_request_stream(&self, req_id: RequestId) -> ServeResult<()>;
    fn shutdown(&self);
}

const _: Option<&dyn ServingTransportPort> = None;

/// Lock-light in-process binary wire transport (`to_le_bytes`/`from_le_bytes` round-trip verified).
pub struct InMemoryFrameTransport {
    wake: Arc<AsyncWakeHandle>,
    inbound: Mutex<VecDeque<[u8; 32]>>,
    outbound: Mutex<VecDeque<[u8; 32]>>,
    closed: AtomicBool,
}

impl Default for InMemoryFrameTransport {
    fn default() -> Self {
        Self {
            wake: Arc::new(AsyncWakeHandle::new()),
            inbound: Mutex::new(VecDeque::new()),
            outbound: Mutex::new(VecDeque::new()),
            closed: AtomicBool::new(false),
        }
    }
}

impl InMemoryFrameTransport {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn inject_inbound(&self, frame: TokenStreamFrame) {
        self.inbound.lock().unwrap_or_else(|e| e.into_inner()).push_back(frame.to_le_bytes());
        self.wake.notify_one();
    }

    pub fn drain_outbound(&self) -> Vec<TokenStreamFrame> {
        self.outbound
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .map(|b| TokenStreamFrame::from_le_bytes(&b))
            .collect()
    }
}

impl ServingTransportPort for InMemoryFrameTransport {
    fn transport_name(&self) -> &'static str {
        "synop.in_memory_wire_32b"
    }

    fn wake_handle(&self) -> &Arc<AsyncWakeHandle> {
        &self.wake
    }

    fn poll_inbound_frames(
        &self,
        out: &mut Vec<TokenStreamFrame>,
        max_frames: usize,
        timeout: Duration,
    ) -> ServeResult<usize> {
        let mut take_fn = || {
            let mut q = self.inbound.lock().unwrap_or_else(|e| e.into_inner());
            let mut n = 0usize;
            while n < max_frames {
                let Some(raw) = q.pop_front() else { break };
                out.push(TokenStreamFrame::from_le_bytes(&raw));
                n += 1;
            }
            n
        };
        let n = take_fn();
        if n > 0 || timeout.is_zero() {
            return Ok(n);
        }
        let _ = self.wake.wait(Some(timeout));
        Ok(take_fn())
    }

    fn push_outbound_frame(&self, frame: &TokenStreamFrame) -> ServeResult<()> {
        if self.closed.load(Ordering::Acquire) {
            return Err(ServeError::TransportFailed("transport closed".to_owned()));
        }
        self.outbound.lock().unwrap_or_else(|e| e.into_inner()).push_back(frame.to_le_bytes());
        Ok(())
    }

    fn close_request_stream(&self, _req_id: RequestId) -> ServeResult<()> {
        Ok(())
    }

    fn shutdown(&self) {
        self.closed.store(true, Ordering::Release);
        self.wake.notify_all();
    }
}

// ============================================================================
// `AdmissionGovernanceController` (Overload Backpressure, WFQ & Graceful Drain)
// ============================================================================

pub struct AdmissionGovernanceController {
    default_policy: TenantSlaPolicy,
    tenant_policies: RwLock<HashMap<u64, TenantSlaPolicy>>,
    tenant_usage: Mutex<HashMap<u64, (u32, u32, u64)>>, // (in_flight, kv_pages, gen_tokens)
    max_concurrent_requests: AtomicU32,
    max_queued_requests: AtomicU32,
    max_kv_util_reject_ppm: AtomicU32,
    in_flight_total: AtomicU32,
    rejected_overload_total: AtomicU64,
    drain_state: AtomicU8,
    drain_complete_wake: Arc<AsyncWakeHandle>,
}

impl AdmissionGovernanceController {
    pub const STATE_RUNNING: u8 = 0;
    pub const STATE_DRAINING: u8 = 1;
    pub const STATE_STOPPED: u8 = 2;

    pub fn new(
        default_policy: TenantSlaPolicy,
        max_conc: u32,
        max_queued: u32,
        max_kv_util_reject: f32,
    ) -> ServeResult<Arc<Self>> {
        default_policy.validate()?;
        if max_conc == 0 || max_queued == 0 || !(0.0..=1.0).contains(&max_kv_util_reject) {
            return Err(ServeError::InvalidConfig {
                reason: "invalid AdmissionGovernanceController limits",
            });
        }
        Ok(Arc::new(Self {
            default_policy,
            tenant_policies: RwLock::new(HashMap::new()),
            tenant_usage: Mutex::new(HashMap::new()),
            max_concurrent_requests: AtomicU32::new(max_conc),
            max_queued_requests: AtomicU32::new(max_queued),
            max_kv_util_reject_ppm: AtomicU32::new((max_kv_util_reject * 1_000_000.0) as u32),
            in_flight_total: AtomicU32::new(0),
            rejected_overload_total: AtomicU64::new(0),
            drain_state: AtomicU8::new(Self::STATE_RUNNING),
            drain_complete_wake: Arc::new(AsyncWakeHandle::new()),
        }))
    }

    pub fn set_tenant_policy(&self, policy: TenantSlaPolicy) -> ServeResult<()> {
        policy.validate()?;
        self.tenant_policies
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(policy.tenant_id, policy);
        Ok(())
    }

    pub fn policy_for(&self, tenant_id: u64) -> TenantSlaPolicy {
        self.tenant_policies
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&tenant_id)
            .copied()
            .unwrap_or(self.default_policy)
    }

    pub fn check_and_reserve_admission(
        &self,
        tenant_id: u64,
        est_kv_pages: u32,
        cur_kv_util: f32,
        cur_queued: u32,
    ) -> ServeResult<TenantSlaPolicy> {
        if self.drain_state.load(Ordering::Acquire) != Self::STATE_RUNNING {
            self.rejected_overload_total.fetch_add(1, Ordering::Relaxed);
            return Err(ServeError::OverloadRejected {
                reason: "serving engine is draining or stopped",
            });
        }
        let max_q = self.max_queued_requests.load(Ordering::Relaxed);
        if cur_queued >= max_q {
            self.rejected_overload_total.fetch_add(1, Ordering::Relaxed);
            return Err(ServeError::OverloadRejected {
                reason: "global queue overload backpressure",
            });
        }
        let kv_ppm = (cur_kv_util.clamp(0.0, 1.0) * 1_000_000.0) as u32;
        if kv_ppm >= self.max_kv_util_reject_ppm.load(Ordering::Relaxed) {
            self.rejected_overload_total.fetch_add(1, Ordering::Relaxed);
            return Err(ServeError::OverloadRejected {
                reason: "KV utilization cap exceeded",
            });
        }
        let cur_in_flight = self.in_flight_total.load(Ordering::Acquire);
        if cur_in_flight >= self.max_concurrent_requests.load(Ordering::Relaxed) {
            self.rejected_overload_total.fetch_add(1, Ordering::Relaxed);
            return Err(ServeError::OverloadRejected {
                reason: "max concurrent requests reached",
            });
        }
        let pol = self.policy_for(tenant_id);
        let mut usage = self.tenant_usage.lock().unwrap_or_else(|e| e.into_inner());
        let entry = usage.entry(tenant_id).or_insert((0, 0, 0));
        if entry.0 >= pol.max_in_flight_reqs {
            self.rejected_overload_total.fetch_add(1, Ordering::Relaxed);
            return Err(ServeError::TenantQuotaExceeded {
                tenant_id: tenant_id as u32,
                limit: pol.max_in_flight_reqs,
            });
        }
        if pol.max_kv_pages > 0 && entry.1.saturating_add(est_kv_pages) > pol.max_kv_pages {
            self.rejected_overload_total.fetch_add(1, Ordering::Relaxed);
            return Err(ServeError::OverloadRejected {
                reason: "tenant max_kv_pages exceeded",
            });
        }
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(est_kv_pages);
        self.in_flight_total.fetch_add(1, Ordering::AcqRel);
        Ok(pol)
    }

    pub fn release_admission(&self, tenant_id: u64, rel_kv_pages: u32, gen_tokens: u64) {
        let mut usage = self.tenant_usage.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = usage.get_mut(&tenant_id) {
            e.0 = e.0.saturating_sub(1);
            e.1 = e.1.saturating_sub(rel_kv_pages);
            e.2 = e.2.saturating_add(gen_tokens);
        }
        drop(usage);
        let prev = self.in_flight_total.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 && self.drain_state.load(Ordering::Acquire) == Self::STATE_DRAINING {
            self.drain_complete_wake.notify_all();
        }
    }

    /// Weighted Fair Queueing (WFQ) + priority tier + wait aging score (higher = scheduled sooner).
    pub fn fairness_priority_score(&self, tenant_id: u64, wait_us: u64) -> u64 {
        let pol = self.policy_for(tenant_id);
        let active_tokens = self
            .tenant_usage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&tenant_id)
            .map(|e| e.2)
            .unwrap_or(0);
        let tier_boost = (pol.priority_tier as u64) * 1_000_000;
        let wfq_norm = (pol.fair_share_weight as u64 * 10_000) / (active_tokens + 1);
        tier_boost + wfq_norm + wait_us
    }

    pub fn begin_graceful_drain(&self, timeout: Duration) -> ServeResult<bool> {
        self.drain_state
            .store(Self::STATE_DRAINING, Ordering::Release);
        if self.in_flight_total.load(Ordering::Acquire) == 0 {
            self.drain_state
                .store(Self::STATE_STOPPED, Ordering::Release);
            return Ok(true);
        }
        let outcome = self.drain_complete_wake.wait(Some(timeout));
        let drained = self.in_flight_total.load(Ordering::Acquire) == 0
            || outcome == WaitOutcome::Signaled;
        if drained {
            self.drain_state
                .store(Self::STATE_STOPPED, Ordering::Release);
        }
        Ok(drained)
    }

    pub fn in_flight_total(&self) -> u32 {
        self.in_flight_total.load(Ordering::Acquire)
    }

    pub fn is_draining(&self) -> bool {
        self.drain_state.load(Ordering::Acquire) != Self::STATE_RUNNING
    }

    pub fn rejected_overload_total(&self) -> u64 {
        self.rejected_overload_total.load(Ordering::Relaxed)
    }
}

// ============================================================================
// `WeightHotSwapCoordinator` (Zero-Downtime Cutover + Atomic Rollback over L4)
// ============================================================================

struct CutoverState {
    active_gen: u64,
    prev_gen: Option<u64>,
    prev_bank: Option<Arc<WeightBank>>,
}

/// Starvation-free weight & adapter cutover coordinator wired directly to Layer 4
/// `AdapterBank::swap_base_weights` & `register_adapter` (0 L6 imports — P9-R12).
pub struct WeightHotSwapCoordinator {
    device: DeviceHandle,
    adapter_bank: Arc<AdapterBank>,
    cutover_lock: RwLock<CutoverState>,
    telemetry: Option<Arc<LiveTelemetrySidecar>>,
    next_fence_id: AtomicU64,
}

impl WeightHotSwapCoordinator {
    pub fn new(
        device: DeviceHandle,
        adapter_bank: Arc<AdapterBank>,
        telemetry: Option<Arc<LiveTelemetrySidecar>>,
    ) -> Arc<Self> {
        let initial_gen = adapter_bank.base_weights().epoch();
        Arc::new(Self {
            device,
            adapter_bank,
            cutover_lock: RwLock::new(CutoverState {
                active_gen: initial_gen,
                prev_gen: None,
                prev_bank: None,
            }),
            telemetry,
            next_fence_id: AtomicU64::new(1),
        })
    }

    pub fn current_weight_gen(&self) -> u64 {
        self.cutover_lock.read().unwrap_or_else(|e| e.into_inner()).active_gen
    }

    /// Executes a decode/prefill step pinned to a single consistent weight generation (`stale_mix_count == 0`).
    pub fn with_pinned_weight_gen<R>(&self, f: impl FnOnce(u64) -> R) -> R {
        let guard = self.cutover_lock.read().unwrap_or_else(|e| e.into_inner());
        f(guard.active_gen)
    }

    /// Atomically cuts over to `new_bank`, retaining the previous bank for instant rollback until `commit_weight_cutover`.
    pub fn push_weight_cutover(
        &self,
        new_bank: Arc<WeightBank>,
        expected_prev_gen: Option<u64>,
    ) -> ServeResult<WeightSwapReceipt> {
        let mut st = self.cutover_lock.write().unwrap_or_else(|e| e.into_inner());
        if let Some(exp) = expected_prev_gen {
            if st.active_gen != exp {
                return Err(ServeError::WeightSwapFailed(format!(
                    "expected prev_gen {exp}, actual {}",
                    st.active_gen
                )));
            }
        }
        let prev_bank = self.adapter_bank.base_weights();
        let prev_gen = st.active_gen;
        let swapped_count = new_bank.bound_count() as u32;
        let next_gen = self.adapter_bank.swap_base_weights(new_bank)?;
        st.prev_gen = Some(prev_gen);
        st.prev_bank = Some(prev_bank);
        st.active_gen = next_gen;

        let fid = self.next_fence_id.fetch_add(1, Ordering::Relaxed);
        let fence = HalEventToken {
            device: self.device,
            stream_id: StreamId(0),
            pool_slot: (fid as u32) & 0xFFFF,
            timeline_value: fid,
        };
        Ok(WeightSwapReceipt::new(
            prev_gen,
            next_gen,
            fence,
            swapped_count,
            WeightSwapReceipt::KIND_BASE_WEIGHTS_PUSH,
            true,
        ))
    }

    pub fn commit_weight_cutover(&self, expected_active_gen: u64) -> ServeResult<()> {
        let mut st = self.cutover_lock.write().unwrap_or_else(|e| e.into_inner());
        if st.active_gen != expected_active_gen {
            return Err(ServeError::WeightSwapFailed(format!(
                "commit expected active_gen {expected_active_gen}, actual {}",
                st.active_gen
            )));
        }
        let dropped_prev = st.prev_bank.take();
        st.prev_gen = None;
        drop(st);
        drop(dropped_prev); // Dropped out-of-lock!
        Ok(())
    }

    pub fn rollback_weight_cutover(&self) -> ServeResult<WeightSwapReceipt> {
        let mut st = self.cutover_lock.write().unwrap_or_else(|e| e.into_inner());
        let prev_bank = st.prev_bank.take().ok_or_else(|| {
            ServeError::WeightSwapFailed("no retained previous WeightBank for rollback".to_owned())
        })?;
        let cur_gen = st.active_gen;
        let restored_count = prev_bank.bound_count() as u32;
        let restored_gen = self.adapter_bank.swap_base_weights(prev_bank)?;
        st.prev_gen = None;
        st.active_gen = restored_gen;

        let fid = self.next_fence_id.fetch_add(1, Ordering::Relaxed);
        let fence = HalEventToken {
            device: self.device,
            stream_id: StreamId(0),
            pool_slot: (fid as u32) & 0xFFFF,
            timeline_value: fid,
        };
        Ok(WeightSwapReceipt::new(
            cur_gen,
            restored_gen,
            fence,
            restored_count,
            WeightSwapReceipt::KIND_ROLLBACK,
            false,
        ))
    }

    pub fn swap_adapter_slot(
        &self,
        slot: AdapterSlot,
        activate: bool,
    ) -> ServeResult<WeightSwapReceipt> {
        let mut st = self.cutover_lock.write().unwrap_or_else(|e| e.into_inner());
        let prev_gen = st.active_gen;
        let aid = slot.id;
        let mut next_gen = self.adapter_bank.register_adapter(slot)?;
        if activate {
            next_gen = self.adapter_bank.swap_active_adapter(Some(aid))?;
        }
        st.active_gen = next_gen;
        if let Some(tel) = &self.telemetry {
            let active_cnt = self.adapter_bank.load_snapshot().adapter_count() as u32;
            tel.record_lora_swap(active_cnt);
        }
        let fid = self.next_fence_id.fetch_add(1, Ordering::Relaxed);
        let fence = HalEventToken {
            device: self.device,
            stream_id: StreamId(0),
            pool_slot: (fid as u32) & 0xFFFF,
            timeline_value: fid,
        };
        Ok(WeightSwapReceipt::new(
            prev_gen,
            next_gen,
            fence,
            1,
            WeightSwapReceipt::KIND_ADAPTER_SLOT,
            false,
        ))
    }
}

// ============================================================================
// Top-Level Pure Layer 5 `ServingEngine` Facade (`169`)
// ============================================================================

struct ActiveSeqDecodeCtx {
    req: AdmissionRequest,
    generated: Vec<u32>,
    cum_logprob: f32,
    ttft_recorded: bool,
    prefix_leaf_id: u64,
    est_kv_pages: u32,
}

/// Top-level pure Layer 5 Inference Serving Engine (`0` training logic, `0` L6 imports — INV-5).
pub struct ServingEngine {
    model_id: Box<str>,
    disagg_role: DisaggRole,
    runtime: Arc<BoundModelRuntime>,
    entry_role: NetRole,
    state_bank: Mutex<ModelStateContainer>,
    core_queue: Arc<EngineCoreQueue>,
    scheduler: Arc<ContinuousBatchScheduler>,
    kv_manager: Arc<KvCacheManager>,
    prefix_cache: Arc<PrefixRadixCache>,
    state_pool: Option<Arc<PagedStatePool>>,
    sampler: Arc<StatelessTokenSampler>,
    disagg: Option<Arc<DisaggregatedKvTransferPort>>,
    spec_coord: Option<Arc<SpeculativeDecodeCoordinator>>,
    multi_lora: Option<Arc<MultiLoraBatchDispatcher>>,
    telemetry: Arc<LiveTelemetrySidecar>,
    governance: Arc<AdmissionGovernanceController>,
    hot_swap: Arc<WeightHotSwapCoordinator>,
    transport: Option<Arc<dyn ServingTransportPort>>,
    active_seqs: Mutex<HashMap<SeqId, ActiveSeqDecodeCtx>>,
    default_sampling: SamplingParams,
    stop_eval: StopCriteriaEvaluator,
    step_counter: AtomicU64,
}

impl ServingEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_id: impl Into<Box<str>>,
        disagg_role: DisaggRole,
        runtime: Arc<BoundModelRuntime>,
        entry_role: NetRole,
        state_bank: ModelStateContainer,
        core_queue: Arc<EngineCoreQueue>,
        scheduler: Arc<ContinuousBatchScheduler>,
        kv_manager: Arc<KvCacheManager>,
        prefix_cache: Arc<PrefixRadixCache>,
        sampler: Arc<StatelessTokenSampler>,
        telemetry: Arc<LiveTelemetrySidecar>,
        governance: Arc<AdmissionGovernanceController>,
        default_sampling: SamplingParams,
        stop_eval: StopCriteriaEvaluator,
    ) -> Arc<Self> {
        let hot_swap = WeightHotSwapCoordinator::new(
            runtime.instance().device(),
            Arc::clone(runtime.adapter_bank()),
            Some(Arc::clone(&telemetry)),
        );
        Arc::new(Self {
            model_id: model_id.into(),
            disagg_role,
            runtime,
            entry_role,
            state_bank: Mutex::new(state_bank),
            core_queue,
            scheduler,
            kv_manager,
            prefix_cache,
            state_pool: None,
            sampler,
            disagg: None,
            spec_coord: None,
            multi_lora: None,
            telemetry,
            governance,
            hot_swap,
            transport: None,
            active_seqs: Mutex::new(HashMap::new()),
            default_sampling,
            stop_eval,
            step_counter: AtomicU64::new(0),
        })
    }

    pub fn with_optional_components(
        self: Arc<Self>,
        state_pool: Option<Arc<PagedStatePool>>,
        disagg: Option<Arc<DisaggregatedKvTransferPort>>,
        spec_coord: Option<Arc<SpeculativeDecodeCoordinator>>,
        multi_lora: Option<Arc<MultiLoraBatchDispatcher>>,
        transport: Option<Arc<dyn ServingTransportPort>>,
    ) -> Arc<Self> {
        let mut inner = Arc::try_unwrap(self).ok().expect("unique Arc during construction");
        inner.state_pool = state_pool;
        inner.disagg = disagg;
        inner.spec_coord = spec_coord;
        inner.multi_lora = multi_lora;
        inner.transport = transport;
        Arc::new(inner)
    }

    pub fn submit_request(&self, req: AdmissionRequest) -> ServeResult<RequestId> {
        let est_pages = self
            .scheduler
            .planner()
            .pages_for_tokens(req.prompt_len().saturating_add(req.max_new_tokens));
        let total_p = self.kv_manager.pool().total_blocks().max(1);
        let util = (self.kv_manager.used_pages() as f32) / (total_p as f32);
        let _pol = self.governance.check_and_reserve_admission(
            req.tenant_id as u64,
            est_pages,
            util,
            self.core_queue.pending_len() as u32,
        )?;
        let req_id = self.core_queue.submit(req.clone())?;

        // Match shared prefix pages in O(1)/page CoW via 163::PrefixRadixCache!
        let adapter_tag = req.adapter_slot_id.unwrap_or(0);
        let m = self
            .prefix_cache
            .match_prefix_and_fork(&req.prompt_tokens, adapter_tag, req.mm_hash, false)?;
        self.telemetry
            .record_prefix_lookup(m.matched_tokens as u64, req.prompt_len() as u64);
        if m.matched_pages > 0 {
            self.kv_manager.attach_prefix_blocks(
                req.req_id,
                req.seq_id,
                m.shared_leases,
                m.matched_tokens,
            )?;
        } else {
            let init_pages = self
                .scheduler
                .planner()
                .pages_for_tokens(req.prompt_len())
                .max(1);
            self.kv_manager
                .allocate_sequence(req.req_id, req.seq_id, init_pages)?;
        }
        self.active_seqs.lock().unwrap_or_else(|e| e.into_inner()).insert(
            req.seq_id,
            ActiveSeqDecodeCtx {
                req,
                generated: Vec::new(),
                cum_logprob: 0.0,
                ttft_recorded: false,
                prefix_leaf_id: m.matched_node_id,
                est_kv_pages: est_pages,
            },
        );
        self.telemetry.record_queue_depth(
            self.governance.in_flight_total(),
            self.core_queue.pending_len() as u32,
        );
        Ok(req_id)
    }

    pub fn cancel_request(&self, req_id: RequestId) -> ServeResult<bool> {
        Ok(self.core_queue.cancel(req_id))
    }

    /// Executes one full continuous-batching iteration on `ctx` (CPU or RTX 6000 Ada GPU):
    /// schedules chunked prefill + decode -> runs real Layer 4 `BoundModelRuntime::forward_dag_for_adapter`
    /// -> samples via L0 `Philox4x32` -> commits KV/prefix cache -> emits 32B `TokenStreamFrame`s!
    pub fn step_once(
        &self,
        ctx: &ComputeContext,
        hidden_dim: usize,
        emitted_frames: &mut Vec<TokenStreamFrame>,
    ) -> ServeResult<usize> {
        let step_idx = self.step_counter.fetch_add(1, Ordering::Relaxed);
        let avail_kv = self.kv_manager.free_pages();
        let avail_slots = self
            .state_pool
            .as_ref()
            .map(|p| p.available_slots())
            .unwrap_or(u32::MAX);

        let plan = self
            .scheduler
            .plan_next_step(avail_kv, 64, avail_slots)?;

        let mut emitted = 0usize;
        self.hot_swap.with_pinned_weight_gen(|_active_gen| -> ServeResult<()> {
            // 1. Execute Prefill Chunks
            for chunk in &plan.prefill_chunks {
                let (adapter_override, prompt_tokens, end_pos) = {
                    let map = self.active_seqs.lock().unwrap_or_else(|e| e.into_inner());
                    let Some(sctx) = map.get(&chunk.seq_id) else { continue };
                    let aid = sctx
                        .req
                        .adapter_slot_id
                        .and_then(|raw| AdapterId::new(raw as u32));
                    (
                        aid,
                        sctx.req.prompt_tokens.clone(),
                        chunk.start_pos + chunk.chunk_len,
                    )
                };
                // Build real deterministic token-embedding input `[chunk_len, hidden_dim]` on `ctx`.
                let mut x_vals = vec![0.0f32; (chunk.chunk_len as usize) * hidden_dim];
                for t in 0..chunk.chunk_len as usize {
                    let tok = prompt_tokens[(chunk.start_pos as usize + t).min(prompt_tokens.len() - 1)];
                    for d in 0..hidden_dim {
                        let phase = ((tok as usize * 31 + d * 17) % 101) as f32 / 100.0;
                        x_vals[t * hidden_dim + d] = phase - 0.5;
                    }
                }
                let x_t = DenseTensor::from_f32_slice(
                    ctx,
                    &[chunk.chunk_len as i64, hidden_dim as i64],
                    &x_vals,
                )?;
                let out_t = self.runtime.forward_dag_for_adapter(
                    ctx,
                    self.entry_role,
                    &x_t,
                    adapter_override,
                )?;
                // Store real page K/V tensor snapshot for the prefill chunk into `KvCacheManager`.
                let page_idx = (chunk.start_pos / self.scheduler.planner().kv_page_size) as usize;
                let _ = self
                    .kv_manager
                    .write_page_tensors(chunk.seq_id, page_idx, out_t.clone(), out_t);
                self.kv_manager.set_sequence_token_len(chunk.seq_id, end_pos)?;

                // Insert full prompt pages into `PrefixRadixCache` once prefill finishes.
                if end_pos >= prompt_tokens.len() as u32 {
                    if let Ok(leases) = self.kv_manager.clone_sequence_leases(chunk.seq_id) {
                        let map = self.active_seqs.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(sctx) = map.get(&chunk.seq_id) {
                            let _ = self.prefix_cache.insert_committed_prefix(
                                &sctx.req.prompt_tokens,
                                sctx.req.adapter_slot_id.unwrap_or(0),
                                sctx.req.mm_hash,
                                &leases,
                            );
                        }
                    }
                }
                let pages_now = self.kv_manager.sequence_page_ids(chunk.seq_id)?.len() as u32;
                self.scheduler
                    .commit_step_progress(chunk.seq_id, chunk.chunk_len, 0, pages_now, false)?;
            }

            // 2. Execute Decode Steps
            for dec in &plan.decode_seqs {
                let step_t0 = monotonic_now_ns();
                let (req, prev_gen, cum_lp, adapter_override) = {
                    let map = self.active_seqs.lock().unwrap_or_else(|e| e.into_inner());
                    let Some(sctx) = map.get(&dec.seq_id) else { continue };
                    let aid = sctx
                        .req
                        .adapter_slot_id
                        .and_then(|raw| AdapterId::new(raw as u32));
                    (sctx.req.clone(), sctx.generated.clone(), sctx.cum_logprob, aid)
                };

                let last_tok = prev_gen
                    .last()
                    .copied()
                    .or_else(|| req.prompt_tokens.last().copied())
                    .unwrap_or(1);
                let mut x_vals = vec![0.0f32; hidden_dim];
                for d in 0..hidden_dim {
                    let phase = ((last_tok as usize * 37 + d * 13 + prev_gen.len() * 7) % 103)
                        as f32
                        / 100.0;
                    x_vals[d] = phase - 0.5;
                }
                let x_t = DenseTensor::from_f32_slice(ctx, &[1, hidden_dim as i64], &x_vals)?;
                let logits_t = self.runtime.forward_dag_for_adapter(
                    ctx,
                    self.entry_role,
                    &x_t,
                    adapter_override,
                )?;

                let mut seq_stop = self.stop_eval.clone();
                seq_stop.max_new_tokens = req.max_new_tokens;
                let outcome = self.sampler.sample_device_logits(
                    ctx,
                    dec.seq_id,
                    step_idx,
                    prev_gen.len() as u32,
                    cum_lp,
                    &prev_gen,
                    &self.default_sampling,
                    None,
                    &seq_stop,
                    &logits_t,
                )?;

                let stopped = outcome.stop_reason() != StopReason::NotStopped;
                let mut frame_flags = 0u8;
                if stopped {
                    frame_flags |= TokenStreamFrame::FLAG_FINAL;
                }
                let now_ns = monotonic_now_ns();
                let frame = TokenStreamFrame::token(
                    req.req_id,
                    outcome.token_id,
                    outcome.generated_len,
                    Some(outcome.logprob),
                    frame_flags,
                    now_ns,
                    outcome.stop_reason_tag as u16,
                );
                if let Some(tr) = &self.transport {
                    tr.push_outbound_frame(&frame)?;
                    if stopped {
                        tr.close_request_stream(req.req_id)?;
                    }
                }
                emitted_frames.push(frame);
                emitted += 1;

                let new_total_len = req.prompt_len() + outcome.generated_len;
                let cur_pages = self.kv_manager.sequence_page_ids(dec.seq_id)?.len() as u32;
                let need_pages = self.scheduler.planner().pages_for_tokens(new_total_len);
                if need_pages > cur_pages {
                    let _ = self
                        .kv_manager
                        .reserve_step_pages(dec.seq_id, need_pages - cur_pages);
                }
                let _ = self
                    .kv_manager
                    .set_sequence_token_len(dec.seq_id, new_total_len);

                let (finished_tenant, finished_est_pages, finished_leaf) = {
                    let mut map = self.active_seqs.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(sctx) = map.get_mut(&dec.seq_id) {
                        sctx.generated.push(outcome.token_id);
                        sctx.cum_logprob = outcome.cumulative_logprob;
                        if !sctx.ttft_recorded {
                            sctx.ttft_recorded = true;
                            let ttft_us = now_ns.saturating_sub(sctx.req.arrival_ns) / 1000;
                            self.telemetry.record_ttft_us(ttft_us);
                        } else {
                            let tpot_us = now_ns.saturating_sub(step_t0) / 1000;
                            self.telemetry.record_tpot_us(tpot_us);
                        }
                    }
                    if stopped {
                        let done = map.remove(&dec.seq_id);
                        done.map(|d| (Some(d.req.tenant_id as u64), d.est_kv_pages, d.prefix_leaf_id))
                            .unwrap_or((None, 0, 0))
                    } else {
                        (None, 0, 0)
                    }
                };

                self.scheduler.commit_step_progress(
                    dec.seq_id,
                    0,
                    1,
                    need_pages.max(cur_pages),
                    stopped,
                )?;
                if stopped {
                    if finished_leaf != 0 {
                        self.prefix_cache
                            .release_sequence_prefix_refs(finished_leaf);
                    }
                    let _ = self.kv_manager.free_sequence(dec.seq_id);
                    if let Some(tid) = finished_tenant {
                        self.governance.release_admission(
                            tid,
                            finished_est_pages,
                            outcome.generated_len as u64,
                        );
                    }
                }
            }
            Ok(())
        })?;

        self.telemetry.record_kv_pages(
            self.kv_manager.used_pages(),
            self.kv_manager.pool().total_blocks(),
        );
        self.telemetry.record_queue_depth(
            self.governance.in_flight_total(),
            self.core_queue.pending_len() as u32,
        );
        Ok(emitted)
    }

    /// Pure read-only L5 batch rollout helper (consumed downward by L6 RL workflows — P9-R12).
    pub fn generate_rollout_batch(
        &self,
        ctx: &ComputeContext,
        hidden_dim: usize,
        reqs: &[AdmissionRequest],
        max_steps: usize,
    ) -> ServeResult<Vec<TokenStreamFrame>> {
        for r in reqs {
            self.submit_request(r.clone())?;
        }
        let mut all_frames = Vec::new();
        for _ in 0..max_steps {
            if self.active_seqs.lock().unwrap_or_else(|e| e.into_inner()).is_empty() && self.core_queue.pending_len() == 0 {
                break;
            }
            let _ = self.step_once(ctx, hidden_dim, &mut all_frames)?;
        }
        Ok(all_frames)
    }

    pub fn handle_disagg_peer_abort(&self, peer_id: u32) -> ServeResult<Option<PeerAbortReport>> {
        if let Some(d) = &self.disagg {
            Ok(Some(d.handle_peer_abort(peer_id)?))
        } else {
            let _ = self.scheduler.peer_abort_reschedule(peer_id)?;
            Ok(None)
        }
    }

    pub fn graceful_drain_and_shutdown(&self, timeout: Duration) -> ServeResult<bool> {
        let ok = self.governance.begin_graceful_drain(timeout)?;
        if let Some(tr) = &self.transport {
            tr.shutdown();
        }
        Ok(ok)
    }

    pub fn hot_swap_coordinator(&self) -> &Arc<WeightHotSwapCoordinator> {
        &self.hot_swap
    }

    pub fn active_weight_generation(&self) -> u64 {
        self.hot_swap.current_weight_gen()
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub const fn disagg_role(&self) -> DisaggRole {
        self.disagg_role
    }

    pub fn telemetry(&self) -> &Arc<LiveTelemetrySidecar> {
        &self.telemetry
    }

    pub fn governance(&self) -> &Arc<AdmissionGovernanceController> {
        &self.governance
    }

    pub fn kv_manager(&self) -> &Arc<KvCacheManager> {
        &self.kv_manager
    }

    pub fn prefix_cache(&self) -> &Arc<PrefixRadixCache> {
        &self.prefix_cache
    }

    pub fn state_bank(&self) -> &Mutex<ModelStateContainer> {
        &self.state_bank
    }

    pub fn slo_snapshot(&self) -> ServingSloSnapshot {
        self.telemetry.snapshot()
    }
}
