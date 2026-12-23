use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_dtype::PhiloxKey;
use synop_model::{ModalityHash, SsmRecurrentState, StateSlotId};
use synop_serve::{
    AdmissionGovernanceController, AdmissionRequest, AsyncWakeHandle, ByteVocabDetokenizer,
    ContinuousBatchScheduler, DecodeBucketStats, DecodeGraphBucketRunner, EngineCoreQueue,
    HybridSequenceState, LiveTelemetrySidecar, LockFreeHdrHistogram, OffloadPrefetchStats,
    OffloadedSparseKvPrefetcher, PagedStatePool, PreemptionActionItem, PreemptionCandidate,
    PreemptionCoordinator, PreemptionPolicy, RecurrentStateKind, SeqId, ServingSloSnapshot,
    StateSlotHandle, StateSnapshotToken, StreamingDetokenizer, TelemetryConfig, TenantSlaPolicy,
    TokenBudgetPlanner,
};

use crate::{NativeTensor, cpu_ctx};

use super::sampling::serve_err;

// ============================================================================
// Continuous Batching, Governance, State Pool, Preemption, Offload, Telemetry
// ============================================================================

#[napi(object)]
pub struct SubmittedIds {
    pub req_id: BigInt,
    pub seq_id: BigInt,
}

#[napi(object)]
pub struct StepPlanInfo {
    pub is_empty: bool,
    pub active_seq_count: u32,
    pub prefill_chunks: u32,
    pub decode_seqs: u32,
}

#[napi]
pub struct NativeTokenBudgetPlanner {
    inner: TokenBudgetPlanner,
}

#[napi]
impl NativeTokenBudgetPlanner {
    #[napi(factory)]
    pub fn default_planner() -> Self {
        Self {
            inner: TokenBudgetPlanner::default(),
        }
    }
    #[napi(getter)]
    pub fn step_token_budget(&self) -> u32 {
        self.inner.step_token_budget
    }
    #[napi(getter)]
    pub fn max_prefill_chunk_tokens(&self) -> u32 {
        self.inner.max_prefill_chunk_tokens
    }
    #[napi(getter)]
    pub fn max_running_seqs(&self) -> u32 {
        self.inner.max_running_seqs
    }
    #[napi(getter)]
    pub fn kv_page_size(&self) -> u32 {
        self.inner.kv_page_size
    }
}

#[napi]
pub struct NativeContinuousBatchScheduler {
    queue: Arc<EngineCoreQueue>,
    pub(super) inner: Arc<ContinuousBatchScheduler>,
}

#[napi]
impl NativeContinuousBatchScheduler {
    #[napi(constructor)]
    pub fn new(max_queue_depth: Option<u32>, default_tenant_quota: Option<u32>) -> Result<Self> {
        let wake = Arc::new(AsyncWakeHandle::new());
        let queue = EngineCoreQueue::new(
            max_queue_depth.unwrap_or(256) as usize,
            default_tenant_quota.unwrap_or(64),
            wake,
        )
        .map_err(serve_err)?;
        let inner =
            ContinuousBatchScheduler::new(TokenBudgetPlanner::default(), Arc::clone(&queue))
                .map_err(serve_err)?;
        Ok(Self { queue, inner })
    }

    #[napi(factory)]
    pub fn with_planner(
        planner: &NativeTokenBudgetPlanner,
        max_queue_depth: Option<u32>,
        default_tenant_quota: Option<u32>,
    ) -> Result<Self> {
        let wake = Arc::new(AsyncWakeHandle::new());
        let queue = EngineCoreQueue::new(
            max_queue_depth.unwrap_or(256) as usize,
            default_tenant_quota.unwrap_or(64),
            wake,
        )
        .map_err(serve_err)?;
        let inner =
            ContinuousBatchScheduler::new(planner.inner, Arc::clone(&queue)).map_err(serve_err)?;
        Ok(Self { queue, inner })
    }

    #[napi]
    pub fn submit_request(
        &self,
        prompt_tokens: Vec<u32>,
        max_new_tokens: Option<u32>,
        tenant_id: Option<u32>,
        priority: Option<u32>,
    ) -> Result<SubmittedIds> {
        let (req_id, seq_id) = self.queue.alloc_request_and_seq_id();
        let req = AdmissionRequest {
            req_id,
            seq_id,
            tenant_id: tenant_id.unwrap_or(1),
            priority: priority.unwrap_or(1) as u8,
            prompt_tokens: Arc::from(prompt_tokens),
            max_new_tokens: max_new_tokens.unwrap_or(16),
            adapter_slot_id: None,
            mm_hash: ModalityHash::NONE,
            disagg_peer_id: None,
            total_kv_layers: 0,
            arrival_ns: ContinuousBatchScheduler::now_ns(),
            requires_hybrid_state: false,
            has_guided_grammar: false,
        };
        self.queue.submit(req).map_err(serve_err)?;
        Ok(SubmittedIds {
            req_id: BigInt::from(req_id.raw()),
            seq_id: BigInt::from(seq_id.raw()),
        })
    }

    #[napi]
    pub fn plan_next_step(
        &self,
        available_kv_pages: Option<u32>,
        available_host_swap_pages: Option<u32>,
        available_state_slots: Option<u32>,
    ) -> Result<StepPlanInfo> {
        let plan = self
            .inner
            .plan_next_step(
                available_kv_pages.unwrap_or(64),
                available_host_swap_pages.unwrap_or(64),
                available_state_slots.unwrap_or(64),
            )
            .map_err(serve_err)?;
        Ok(StepPlanInfo {
            is_empty: plan.is_empty(),
            active_seq_count: plan.active_seq_count() as u32,
            prefill_chunks: plan.prefill_chunks.len() as u32,
            decode_seqs: plan.decode_seqs.len() as u32,
        })
    }

    #[napi]
    pub fn commit_step_progress(
        &self,
        seq_id: BigInt,
        prompt_tokens_advanced: u32,
        decode_tokens_added: u32,
        allocated_kv_pages: u32,
        finished: bool,
    ) -> Result<()> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        self.inner
            .commit_step_progress(
                sid,
                prompt_tokens_advanced,
                decode_tokens_added,
                allocated_kv_pages,
                finished,
            )
            .map_err(serve_err)
    }

    #[napi(getter)]
    pub fn active_sequence_count(&self) -> u32 {
        self.inner.active_sequence_count() as u32
    }
}

#[napi(object)]
pub struct DecodeBucketStatsInfo {
    pub bucket_size: u32,
    pub captured: bool,
    pub replay_count: BigInt,
    pub eager_fallback_count: BigInt,
}

#[napi]
pub struct NativeDecodeGraphBucketRunner {
    inner: DecodeGraphBucketRunner,
}

#[napi]
impl NativeDecodeGraphBucketRunner {
    #[napi(constructor)]
    pub fn new(buckets: Option<Vec<u32>>) -> Result<Self> {
        let inner = match buckets {
            Some(b) => DecodeGraphBucketRunner::new(b.into_iter().map(|x| x as usize).collect())
                .map_err(serve_err)?,
            None => DecodeGraphBucketRunner::default(),
        };
        Ok(Self { inner })
    }
    #[napi]
    pub fn select_bucket(&self, actual_batch: u32) -> Option<u32> {
        self.inner.select_bucket(actual_batch as usize).map(|v| v as u32)
    }
    #[napi]
    pub fn mark_captured(&self, bucket: u32) -> Result<()> {
        self.inner.mark_captured(bucket as usize).map_err(serve_err)
    }
    #[napi]
    pub fn snapshot_stats(&self) -> Vec<DecodeBucketStatsInfo> {
        let stats: Vec<DecodeBucketStats> = self.inner.snapshot_stats();
        stats
            .into_iter()
            .map(|s| DecodeBucketStatsInfo {
                bucket_size: s.bucket_size as u32,
                captured: s.captured,
                replay_count: BigInt::from(s.replay_count),
                eager_fallback_count: BigInt::from(s.eager_fallback_count),
            })
            .collect()
    }
}

#[napi]
pub struct NativeByteVocabDetokenizer {
    inner: ByteVocabDetokenizer,
    pending_utf8: Vec<u8>,
    prev_tokens: Vec<u32>,
}

#[napi]
impl NativeByteVocabDetokenizer {
    #[napi(constructor)]
    pub fn new(vocab_bytes: Vec<Buffer>, special_ids: Option<Vec<u32>>) -> Self {
        let vb: Vec<Vec<u8>> = vocab_bytes.into_iter().map(|b| b.as_ref().to_vec()).collect();
        Self {
            inner: ByteVocabDetokenizer::new(vb, special_ids.unwrap_or_default()),
            pending_utf8: Vec::new(),
            prev_tokens: Vec::new(),
        }
    }
    #[napi]
    pub fn push_token(&mut self, token_id: u32) -> Result<String> {
        let mut out = String::new();
        self.inner
            .decode_delta(&self.prev_tokens, token_id, &mut self.pending_utf8, &mut out)
            .map_err(serve_err)?;
        self.prev_tokens.push(token_id);
        Ok(out)
    }
    #[napi]
    pub fn flush(&mut self) -> Result<String> {
        let mut out = String::new();
        self.inner
            .flush_pending(&mut self.pending_utf8, &mut out)
            .map_err(serve_err)?;
        Ok(out)
    }
}

#[napi]
pub struct NativeAdmissionGovernanceController {
    pub(super) inner: Arc<AdmissionGovernanceController>,
}

#[napi]
impl NativeAdmissionGovernanceController {
    #[napi(constructor)]
    pub fn new(
        max_concurrent: Option<u32>,
        max_queued: Option<u32>,
        max_kv_util_reject: Option<f64>,
    ) -> Result<Self> {
        let inner = AdmissionGovernanceController::new(
            TenantSlaPolicy::default_policy(0),
            max_concurrent.unwrap_or(64),
            max_queued.unwrap_or(256),
            max_kv_util_reject.unwrap_or(0.95) as f32,
        )
        .map_err(serve_err)?;
        Ok(Self { inner })
    }
    #[napi]
    pub fn check_and_reserve(
        &self,
        tenant_id: BigInt,
        est_kv_pages: u32,
        cur_kv_util: f64,
        cur_queued: u32,
    ) -> Result<u32> {
        let pol = self
            .inner
            .check_and_reserve_admission(
                tenant_id.get_u64().1,
                est_kv_pages,
                cur_kv_util as f32,
                cur_queued,
            )
            .map_err(serve_err)?;
        Ok(pol.max_in_flight_reqs)
    }
    #[napi]
    pub fn set_tenant_policy(
        &self,
        tenant_id: BigInt,
        max_in_flight_reqs: Option<u32>,
        fair_share_weight: Option<u32>,
        priority_tier: Option<u32>,
    ) -> Result<()> {
        let mut pol = TenantSlaPolicy::default_policy(tenant_id.get_u64().1);
        pol.max_in_flight_reqs = max_in_flight_reqs.unwrap_or(16);
        pol.fair_share_weight = fair_share_weight.unwrap_or(100) as u16;
        pol.priority_tier = priority_tier.unwrap_or(1) as u8;
        self.inner.set_tenant_policy(pol).map_err(serve_err)
    }
    #[napi]
    pub fn release(&self, tenant_id: BigInt, rel_kv_pages: u32, gen_tokens: BigInt) {
        self.inner
            .release_admission(tenant_id.get_u64().1, rel_kv_pages, gen_tokens.get_u64().1);
    }
    #[napi]
    pub fn fairness_priority_score(&self, tenant_id: BigInt, wait_us: BigInt) -> BigInt {
        BigInt::from(
            self.inner
                .fairness_priority_score(tenant_id.get_u64().1, wait_us.get_u64().1),
        )
    }
}

#[napi(object)]
pub struct OffloadPrefetchStatsInfo {
    pub stored_host_pages: u32,
    pub total_host_bytes: BigInt,
    pub prefetch_requests: BigInt,
    pub hbm_cache_hits: BigInt,
    pub hbm_cache_misses: BigInt,
    pub pcie_h2d_bytes: BigInt,
}

#[napi]
pub struct NativeOffloadedSparseKvPrefetcher {
    inner: OffloadedSparseKvPrefetcher,
}

#[napi]
impl NativeOffloadedSparseKvPrefetcher {
    #[napi(constructor)]
    pub fn new(
        block_tokens: Option<u32>,
        head_dim: Option<u32>,
        hbm_cache_capacity_pages: Option<u32>,
    ) -> Self {
        Self {
            inner: OffloadedSparseKvPrefetcher::new(
                block_tokens.unwrap_or(16) as usize,
                head_dim.unwrap_or(64) as usize,
                hbm_cache_capacity_pages.unwrap_or(16) as usize,
            ),
        }
    }
    #[napi]
    pub fn offload_block(
        &mut self,
        layer_idx: u32,
        block_id: u32,
        values: Float32Array,
    ) -> Result<u32> {
        Ok(self
            .inner
            .offload_block_from_f32(layer_idx as u16, block_id, values.as_ref())
            .map_err(serve_err)? as u32)
    }
    #[napi]
    pub fn schedule_lookahead_prefetch(
        &mut self,
        target_layer: u32,
        block_ids: Vec<u32>,
    ) -> Result<u32> {
        let ctx = cpu_ctx()?;
        Ok(self
            .inner
            .schedule_lookahead_prefetch(&ctx, target_layer as u16, &block_ids)
            .map_err(serve_err)? as u32)
    }
    #[napi]
    pub fn stats(&self) -> OffloadPrefetchStatsInfo {
        let s: OffloadPrefetchStats = self.inner.stats();
        OffloadPrefetchStatsInfo {
            stored_host_pages: s.stored_host_pages as u32,
            total_host_bytes: BigInt::from(s.total_host_bytes as u64),
            prefetch_requests: BigInt::from(s.prefetch_requests),
            hbm_cache_hits: BigInt::from(s.hbm_cache_hits),
            hbm_cache_misses: BigInt::from(s.hbm_cache_misses),
            pcie_h2d_bytes: BigInt::from(s.pcie_h2d_bytes),
        }
    }
}

#[napi]
pub struct NativeStateSlotHandle {
    inner: StateSlotHandle,
}
#[napi]
impl NativeStateSlotHandle {
    #[napi(getter)]
    pub fn slot_index(&self) -> u32 {
        self.inner.slot_index
    }
    #[napi(getter)]
    pub fn generation(&self) -> u32 {
        self.inner.generation as u32
    }
}

#[napi]
pub struct NativePagedStatePool {
    pub(super) inner: Arc<PagedStatePool>,
}
#[napi]
impl NativePagedStatePool {
    #[napi(constructor)]
    pub fn new(max_slots: u32) -> Result<Self> {
        let dev = cpu_ctx()?.device().handle();
        let inner = PagedStatePool::new(dev, max_slots).map_err(serve_err)?;
        Ok(Self { inner })
    }
    #[napi(getter)]
    pub fn available_slots(&self) -> u32 {
        self.inner.available_slots()
    }
    #[napi]
    pub fn allocate_ssm_slot(
        &self,
        seq_id: BigInt,
        state: &NativeTensor,
        seq_pos: BigInt,
    ) -> Result<NativeStateSlotHandle> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        let mut ssm = SsmRecurrentState::new(state.tensor_ref()?.clone(), None)
            .map_err(|e| Error::from_reason(format!("{e:?}")))?;
        ssm.step_index = seq_pos.get_u64().1;
        let hs = HybridSequenceState::Ssm {
            kind: RecurrentStateKind::SsmMambaSsd,
            layer_idx: 0,
            slot_id: StateSlotId::new(1).unwrap(),
            state: Arc::new(ssm),
        };
        let handle = self.inner.allocate_slot(sid, hs).map_err(serve_err)?;
        Ok(NativeStateSlotHandle { inner: handle })
    }
    #[napi]
    pub fn create_cow_snapshot(
        &self,
        handle: &NativeStateSlotHandle,
        reason_flags: Option<u32>,
    ) -> Result<BigInt> {
        let tok: StateSnapshotToken = self
            .inner
            .create_cow_snapshot(handle.inner, reason_flags.unwrap_or(0) as u8)
            .map_err(serve_err)?;
        Ok(BigInt::from(tok.snapshot_id))
    }
    #[napi]
    pub fn free_slot(&self, handle: &NativeStateSlotHandle) -> Result<()> {
        self.inner.free_slot(handle.inner).map_err(serve_err)
    }
}

#[napi(object)]
pub struct PreemptionCandidateInput {
    pub seq_id: BigInt,
    pub priority: u32,
    pub arrival_ns: BigInt,
    pub computed_tokens: u32,
    pub kv_pages: u32,
    pub is_dma_pinned: bool,
}

#[napi(object)]
pub struct PreemptionPlanResult {
    pub victim_seq_ids: Vec<BigInt>,
    pub policies: Vec<String>,
    pub reclaimed_pages: u32,
}

#[napi]
pub struct NativePreemptionCoordinator {
    inner: PreemptionCoordinator,
}

#[napi]
impl NativePreemptionCoordinator {
    #[napi(constructor)]
    pub fn new(
        policy: Option<String>,
        swap_recompute_token_threshold: Option<u32>,
        watermark_pages: Option<u32>,
    ) -> Result<Self> {
        let pol = match policy
            .as_deref()
            .unwrap_or("adaptive")
            .to_ascii_lowercase()
            .as_str()
        {
            "recompute" => PreemptionPolicy::Recompute,
            "swap" | "swap_to_host_pinned" => PreemptionPolicy::SwapToHostPinned,
            "adaptive" | "adaptive_recompute_or_swap" => PreemptionPolicy::AdaptiveRecomputeOrSwap,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown PreemptionPolicy '{other}'"),
                ))
            }
        };
        Ok(Self {
            inner: PreemptionCoordinator::new(
                pol,
                swap_recompute_token_threshold.unwrap_or(512),
                watermark_pages.unwrap_or(4),
            ),
        })
    }

    #[napi]
    pub fn plan_preemptions(
        &self,
        candidates: Vec<PreemptionCandidateInput>,
        deficit_pages: u32,
        host_swap_pages_avail: u32,
    ) -> Result<PreemptionPlanResult> {
        let mut cands = Vec::with_capacity(candidates.len());
        for c in candidates {
            let sid = SeqId::new(c.seq_id.get_u64().1)
                .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
            cands.push(PreemptionCandidate {
                seq_id: sid,
                priority: c.priority as u8,
                arrival_ns: c.arrival_ns.get_u64().1,
                computed_tokens: c.computed_tokens,
                kv_pages: c.kv_pages,
                is_dma_pinned: c.is_dma_pinned,
            });
        }
        let (actions, reclaimed_pages): (Vec<PreemptionActionItem>, u32) =
            self.inner
                .plan_preemptions(&cands, deficit_pages, host_swap_pages_avail);
        Ok(PreemptionPlanResult {
            victim_seq_ids: actions.iter().map(|a| BigInt::from(a.seq_id.raw())).collect(),
            policies: actions.iter().map(|a| format!("{:?}", a.policy)).collect(),
            reclaimed_pages,
        })
    }
}

#[napi(object)]
pub struct MinMaxUsInfo {
    pub min_us: BigInt,
    pub max_us: BigInt,
}

#[napi]
pub struct NativeLockFreeHdrHistogram {
    inner: LockFreeHdrHistogram,
}

#[napi]
impl NativeLockFreeHdrHistogram {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: LockFreeHdrHistogram::new(),
        }
    }
    #[napi]
    pub fn record_us(&self, latency_us: BigInt) {
        self.inner.record_us(latency_us.get_u64().1);
    }
    #[napi(getter)]
    pub fn count(&self) -> BigInt {
        BigInt::from(self.inner.count())
    }
    #[napi(getter)]
    pub fn mean_us(&self) -> f64 {
        self.inner.mean_us()
    }
    #[napi]
    pub fn min_max_us(&self) -> MinMaxUsInfo {
        let (min_us, max_us) = self.inner.min_max_us();
        MinMaxUsInfo {
            min_us: BigInt::from(min_us),
            max_us: BigInt::from(max_us),
        }
    }
    #[napi]
    pub fn percentile_us(&self, quantile: f64) -> BigInt {
        BigInt::from(self.inner.percentile_us(quantile))
    }
}

impl Default for NativeLockFreeHdrHistogram {
    fn default() -> Self {
        Self::new()
    }
}

#[napi(object)]
pub struct ServingSloSnapshotInfo {
    pub captured_at_ns: BigInt,
    pub ttft_p50_us: BigInt,
    pub ttft_p99_us: BigInt,
    pub tpot_p50_us: BigInt,
    pub tpot_p99_us: BigInt,
    pub kv_used_pages: u32,
    pub kv_total_pages: u32,
    pub kv_utilization_ratio: f64,
    pub prefix_hit_rate: f64,
    pub spec_accepted_tokens: BigInt,
}

#[napi]
pub struct NativeLiveTelemetrySidecar {
    pub(super) inner: Arc<LiveTelemetrySidecar>,
}

#[napi]
impl NativeLiveTelemetrySidecar {
    #[napi(constructor)]
    pub fn new(seed: Option<BigInt>, sampling_rate_ppm: Option<u32>) -> Result<Self> {
        let mut cfg = TelemetryConfig::default_with_key(PhiloxKey::from_seed_domain(
            seed.map_or(42u64, |b| b.get_u64().1),
            0,
        ));
        cfg.sampling_rate_ppm = sampling_rate_ppm.unwrap_or(1_000_000);
        let inner = LiveTelemetrySidecar::new(cfg).map_err(serve_err)?;
        Ok(Self { inner })
    }
    #[napi]
    pub fn record_ttft_us(&self, us: BigInt) {
        self.inner.record_ttft_us(us.get_u64().1);
    }
    #[napi]
    pub fn record_tpot_us(&self, us: BigInt) {
        self.inner.record_tpot_us(us.get_u64().1);
    }
    #[napi]
    pub fn record_queue_wait_us(&self, us: BigInt) {
        self.inner.record_queue_wait_us(us.get_u64().1);
    }
    #[napi]
    pub fn record_kv_pages(&self, used: u32, total: u32) {
        self.inner.record_kv_pages(used, total);
    }
    #[napi]
    pub fn record_prefix_lookup(&self, hit: BigInt, total: BigInt) {
        self.inner
            .record_prefix_lookup(hit.get_u64().1, total.get_u64().1);
    }
    #[napi]
    pub fn record_spec_verify(&self, acc: BigInt, prop: BigInt) {
        self.inner
            .record_spec_verify(acc.get_u64().1, prop.get_u64().1);
    }
    #[napi]
    pub fn snapshot(&self) -> ServingSloSnapshotInfo {
        let s: ServingSloSnapshot = self.inner.snapshot();
        ServingSloSnapshotInfo {
            captured_at_ns: BigInt::from(s.captured_at_ns),
            ttft_p50_us: BigInt::from(s.ttft_p50_us),
            ttft_p99_us: BigInt::from(s.ttft_p99_us),
            tpot_p50_us: BigInt::from(s.tpot_p50_us),
            tpot_p99_us: BigInt::from(s.tpot_p99_us),
            kv_used_pages: s.kv_used_pages,
            kv_total_pages: s.kv_total_pages,
            kv_utilization_ratio: s.kv_utilization_ratio as f64,
            prefix_hit_rate: s.prefix_hit_rate as f64,
            spec_accepted_tokens: BigInt::from(s.spec_accepted_tokens),
        }
    }
}

// ============================================================================
// LogitProcessorChain, OnlineSequenceStateTable, Disaggregated P/D KV Transfer,
// WeightHotSwap, Multi-LoRA SGMV, Speculative Decode, FrameTransport,
