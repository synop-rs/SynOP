use core::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use synop_hal::{DeviceHandle, HalEventToken, StreamId};
use synop_model::{AdapterBank, AdapterSlot, WeightBank};
use crate::core::sched::{AsyncWakeHandle, ServeError, ServeResult, WaitOutcome};
use crate::exec::telemetry::LiveTelemetrySidecar;
use super::{TenantSlaPolicy, WeightSwapReceipt};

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
