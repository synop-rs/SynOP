//! Layer 5 (`synop-serve`) Node-API v9 bindings (100% Rust `pub use` & Python parity):
//! - Batch-invariant stateless Philox sampler (`NativeSamplingParams`, `NativeStatelessTokenSampler`,
//!   `NativeStopCriteriaEvaluator`, `NativeLogitProcessorChain`, `serve_apply_no_repeat_ngram`,
//!   `NativeGrammarBitmaskFsm`, `NativeByteVocabDetokenizer`)
//! - Paged KV-cache pool, `NativeKvCacheManager` & 4-tuple isolated `NativePrefixRadixCache`
//! - `NativeContinuousBatchScheduler`, `NativeTokenBudgetPlanner`, `NativeDecodeGraphBucketRunner`
//! - `NativePagedStatePool`, `NativeOnlineSequenceStateTable`, `NativeOnlineSubgraphRecSysHook`
//! - `NativePreemptionCoordinator`, `NativeAdmissionGovernanceController`, `NativeOffloadedSparseKvPrefetcher`
//! - Lock-free 256-bucket HDR histogram (`NativeLockFreeHdrHistogram`), `NativeLiveTelemetrySidecar`,
//!   & `NativeBoundedTelemetryRing`
//! - Disaggregated P/D KV transfer (`NativeDisaggConfig`, `NativeInProcessKvTransferBackend`,
//!   `NativeDisaggregatedKvTransferPort`)
//! - Hot-swap weights, Multi-LoRA SGMV, Speculative decoding & Frontier bridge
//!   (`NativeWeightHotSwapCoordinator`, `NativeMultiLoraBatchDispatcher`,
//!   `NativeSpeculativeDecodeCoordinator`, `NativeFrontierSpeculativeBridge`)
//! - Zero-copy wire transport, 6-paradigm `NativePipelineRegistry`, top-level `NativeServingEngine`,
//!   & `serve_enum_catalog`

use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_dtype::{BitPackedWord, PhiloxKey};
use synop_hal::DeviceHandle;
use synop_model::{
    ActionSafetyBounds, ModalityHash, ModelExecutor, NetRole, SsmRecurrentState, StateSlotId,
};
use synop_nn::{
    DiscreteDiffusionScheduler, Embedding, MtpModuleChain, NoiseFlowScheduler, SplitMix64,
    StaticVerificationScheduler, TensorPacket,
};
use synop_serve::{
    monotonic_now_ns as rust_monotonic_now_ns, AdmissionGovernanceController, AdmissionRequest,
    AsyncWakeHandle, AutoregressivePipeline, BoundedTelemetryRing, ByteVocabDetokenizer,
    CoalescedPageRun, ContinuousBatchScheduler, DecodeBucketStats, DecodeGraphBucketRunner,
    DecodeStepItem, DefaultServingAttentionEngine, DenoisingFlowPipeline, DisaggConfig,
    DisaggError, DisaggRole, DisaggregatedKvTransferPort, DiscreteDiffusionMode,
    DiscreteDiffusionPipeline, EncoderPipeline, EncoderPoolingMode, EngineCoreQueue,
    EpsilonLogitsWarper, EtaLogitsWarper, FrontierSpeculativeBridge, GrammarBitmaskFsm,
    HybridSequenceState, IDisaggregatedKvTransfer, InFlightKvTransfer, InMemoryFrameTransport,
    InProcessKvTransferBackend, KvBlockQuantDesc, KvBlockTable, KvCacheManager,
    KvLayerTelemetryRec, KvLayerTransferRequest, KvPageEntry, KvQuantKind, KvRewindReceipt,
    KvTransferBackend, KvTransportKind, LiveTelemetrySidecar, LockFreeHdrHistogram,
    LogitProcessor, LogitProcessorChain, LookaheadPrefetchTicket, MultiLoraBatchDispatcher,
    NoRepeatNGramLogitsProcessor, OffloadPrefetchStats, OffloadedKvPage,
    OffloadedSparseKvPrefetcher, OnlineSeqRecord, OnlineSequenceStateTable,
    OnlineSubgraphRecSysHook, PageLeaseGuard, PageLeaseKind, PagedBlockId, PagedBlockLease,
    PagedDecodeRequest, PagedKvBlockTable, PagedKvPool, PagedStatePool, PeerAbortReport,
    PipelineKind, PipelineRegistry, PreemptionActionItem, PreemptionCandidate,
    PreemptionCoordinator, PreemptionPolicy, PrefillChunkItem, PrefixCacheMetrics,
    PrefixMatchResult, PrefixRadixCache, RadixEdgeKey, RadixEvictionGuard, RealtimeControlPipeline,
    RecurrentStateKind, RemoteKvAdmitItem, ReqId, RequestId, SampledTokenOutcome, SamplingParams,
    SeqExecPhase, SeqId, SeqLayerReady, ServeError, ServeResult, ServingAttentionBackend,
    ServingAttnStrategy, ServingEngine, ServingPipeline, ServingRequest, ServingResponse,
    ServingSloSnapshot, ServingTransportPort, SgmvBatchDescriptor, SgmvSegmentEntry,
    SpecDraftStrategy, SpecTreeCandidate, SpecVerifyOutcome, SpeculativeDecodeCoordinator,
    StateSlotHandle, StateSnapshotToken, StatelessTokenSampler, StepSchedulePlan,
    StopCriteriaEvaluator, StopReason, StreamingDetokenizer, TelemetryConfig, TenantSlaPolicy,
    TokenBudgetPlanner, TokenStreamFrame, TypicalLogitsWarper, VerifiedRemoteSlabGrant,
    WaitOutcome, WeightHotSwapCoordinator, WeightSwapReceipt, WorldRolloutPipeline,
    MSA2_OFFLOAD_BLOCK_TOKENS, MSA2_OFFLOAD_HEAD_DIM, MSA2_OFFLOAD_PAGE_BYTES,
};

use crate::model::{
    NativeAdapterBank, NativeBoundModelRuntime, NativeModelStateContainer, NativeWeightBank,
};
use crate::{cpu_ctx, NativeTensor};

fn serve_err(e: ServeError) -> Error {
    match e {
        ServeError::InvalidConfig { .. }
        | ServeError::InvalidSamplingParams(_)
        | ServeError::InvalidKvQuantSpec(_)
        | ServeError::PrefixIsolationMismatch(_) => Error::new(Status::InvalidArg, format!("{e:?}")),
        _ => Error::new(Status::GenericFailure, format!("{e:?}")),
    }
}

fn stop_reason_name(r: StopReason) -> &'static str {
    match r {
        StopReason::NotStopped => "not_stopped",
        StopReason::EosToken => "eos_token",
        StopReason::StopSequenceMatched => "stop_sequence_matched",
        StopReason::MaxNewTokensReached => "max_new_tokens_reached",
        StopReason::GrammarAcceptedAndClosed => "grammar_accepted_and_closed",
        StopReason::Cancelled => "cancelled",
        StopReason::PeerAborted => "peer_aborted",
    }
}

fn parse_mm_hash(raw: Option<Buffer>) -> Result<ModalityHash> {
    let Some(bytes) = raw else {
        return Ok(ModalityHash::NONE);
    };
    if bytes.len() != 32 {
        return Err(Error::new(
            Status::InvalidArg,
            "mmHash must be exactly 32 bytes (BLAKE2b-256 digest)",
        ));
    }
    let mut digest = [0u8; 32];
    digest.copy_from_slice(bytes.as_ref());
    Ok(ModalityHash { digest })
}

#[napi]
pub fn serve_monotonic_now_ns() -> BigInt {
    BigInt::from(rust_monotonic_now_ns())
}

// ============================================================================
// Sampling & Constrained Decoding
// ============================================================================

#[napi]
pub struct NativeSamplingParams {
    inner: SamplingParams,
}

#[napi]
impl NativeSamplingParams {
    #[napi(factory)]
    pub fn greedy(max_new_tokens: u32) -> Result<Self> {
        let sp = SamplingParams::greedy(max_new_tokens);
        sp.validate().map_err(serve_err)?;
        Ok(Self { inner: sp })
    }

    #[napi(factory)]
    #[allow(clippy::too_many_arguments)]
    pub fn stochastic(
        seed: Option<BigInt>,
        temperature: Option<f64>,
        top_k: Option<u32>,
        top_p: Option<f64>,
        max_new_tokens: Option<u32>,
        min_p: Option<f64>,
        repetition_penalty: Option<f64>,
    ) -> Result<Self> {
        let mut sp = SamplingParams::stochastic(
            seed.map_or(42u64, |b| b.get_u64().1),
            temperature.unwrap_or(1.0) as f32,
            top_k.unwrap_or(0),
            top_p.unwrap_or(1.0) as f32,
            max_new_tokens.unwrap_or(64),
        );
        sp.min_p = min_p.unwrap_or(0.0) as f32;
        sp.repetition_penalty = repetition_penalty.unwrap_or(1.0) as f32;
        sp.validate().map_err(serve_err)?;
        Ok(Self { inner: sp })
    }

    #[napi(getter)]
    pub fn seed(&self) -> BigInt {
        BigInt::from(self.inner.seed)
    }
    #[napi(getter)]
    pub fn temperature(&self) -> f64 {
        self.inner.temperature as f64
    }
    #[napi(getter)]
    pub fn top_k(&self) -> u32 {
        self.inner.top_k
    }
    #[napi(getter)]
    pub fn top_p(&self) -> f64 {
        self.inner.top_p as f64
    }
    #[napi(getter)]
    pub fn max_new_tokens(&self) -> u32 {
        self.inner.max_new_tokens
    }
    #[napi(getter)]
    pub fn is_greedy(&self) -> bool {
        self.inner.is_greedy()
    }
}

#[napi]
pub struct NativeStopCriteriaEvaluator {
    inner: StopCriteriaEvaluator,
}

#[napi]
impl NativeStopCriteriaEvaluator {
    #[napi(constructor)]
    pub fn new(
        eos_token_ids: Vec<u32>,
        max_new_tokens: u32,
        min_new_tokens: Option<u32>,
        stop_sequences: Option<Vec<Vec<u32>>>,
    ) -> Self {
        let mut inner =
            StopCriteriaEvaluator::new(&eos_token_ids, max_new_tokens, min_new_tokens.unwrap_or(0));
        if let Some(seqs) = stop_sequences {
            inner.stop_token_sequences = seqs;
        }
        Self { inner }
    }

    #[napi]
    pub fn evaluate(
        &self,
        prev_generated: Vec<u32>,
        new_token: u32,
        new_generated_len: u32,
        grammar_accept: Option<bool>,
    ) -> String {
        stop_reason_name(self.inner.evaluate(
            &prev_generated,
            new_token,
            new_generated_len,
            grammar_accept.unwrap_or(false),
        ))
        .to_string()
    }
}

#[napi(object)]
pub struct SampledTokenInfo {
    pub token_id: u32,
    pub logprob: f64,
    pub cumulative_logprob: f64,
    pub generated_len: u32,
    pub stop_reason: String,
}

#[napi]
pub struct NativeStatelessTokenSampler {
    inner: StatelessTokenSampler,
}

#[napi]
impl NativeStatelessTokenSampler {
    #[napi(constructor)]
    pub fn new(seed: Option<BigInt>) -> Self {
        let key = PhiloxKey::from_u64(seed.map_or(42u64, |b| b.get_u64().1), 0);
        Self {
            inner: StatelessTokenSampler::new(key, LogitProcessorChain::new()),
        }
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn sample_step(
        &self,
        logits: Float32Array,
        params: &NativeSamplingParams,
        seq_id: Option<BigInt>,
        step_index: Option<BigInt>,
        generated_len: Option<u32>,
        prev_cum_logprob: Option<f64>,
        history_tokens: Option<Vec<u32>>,
        eos_token_ids: Option<Vec<u32>>,
    ) -> Result<SampledTokenInfo> {
        let sid = SeqId::new(seq_id.map_or(1u64, |b| b.get_u64().1))
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        let hist = history_tokens.unwrap_or_default();
        let eos = eos_token_ids.unwrap_or_default();
        let stop = StopCriteriaEvaluator::new(
            &eos,
            params.inner.max_new_tokens,
            params.inner.min_new_tokens,
        );
        let mut buf = logits.as_ref().to_vec();
        let out = self
            .inner
            .sample_host_step(
                sid,
                step_index.map_or(0u64, |b| b.get_u64().1),
                generated_len.unwrap_or(0),
                prev_cum_logprob.unwrap_or(0.0) as f32,
                &hist,
                &params.inner,
                None,
                &stop,
                &mut buf,
            )
            .map_err(serve_err)?;
        let reason = StopReason::from_u8(out.stop_reason_tag).unwrap_or(StopReason::NotStopped);
        Ok(SampledTokenInfo {
            token_id: out.token_id,
            logprob: out.logprob as f64,
            cumulative_logprob: out.cumulative_logprob as f64,
            generated_len: out.generated_len,
            stop_reason: stop_reason_name(reason).to_string(),
        })
    }
}

#[napi]
pub fn serve_apply_no_repeat_ngram(
    logits: Float32Array,
    history_tokens: Vec<u32>,
    ngram_size: u32,
) -> Result<Float32Array> {
    let proc = NoRepeatNGramLogitsProcessor {
        ngram_size: ngram_size as usize,
    };
    let sid = SeqId::new(1).unwrap();
    let sp = SamplingParams::greedy(8);
    let mut buf = logits.as_ref().to_vec();
    proc.apply_host_logits(sid, &history_tokens, &sp, &mut buf)
        .map_err(serve_err)?;
    Ok(Float32Array::new(buf))
}

#[napi(object)]
pub struct GrammarMaskResult {
    pub logits: Float32Array,
    pub allowed_count: u32,
}

#[napi]
pub struct NativeGrammarBitmaskFsm {
    inner: GrammarBitmaskFsm,
}

#[napi]
impl NativeGrammarBitmaskFsm {
    #[napi(factory)]
    pub fn from_allowed_tokens(vocab_size: u32, allowed_tokens: Vec<u32>) -> Result<Self> {
        let words_per_state = ((vocab_size as usize) + 63) / 64;
        let mut mask_words = vec![0u64; words_per_state.max(1)];
        let mut trans: Vec<(u32, u32)> = Vec::new();
        for tok in allowed_tokens {
            if tok < vocab_size {
                let w = (tok / 64) as usize;
                let b = tok % 64;
                mask_words[w] |= 1u64 << b;
                trans.push((tok, 0));
            }
        }
        trans.sort_unstable_by_key(|&(t, _)| t);
        trans.dedup_by_key(|x| x.0);
        let accept = vec![BitPackedWord::from_u64(1u64)].into_boxed_slice();
        let allowed: Box<[BitPackedWord]> = mask_words
            .into_iter()
            .map(BitPackedWord::from_u64)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let row_ptr = vec![0u32, trans.len() as u32].into_boxed_slice();
        let inner = GrammarBitmaskFsm::new(
            vocab_size,
            1,
            0,
            accept,
            allowed,
            row_ptr,
            trans.into_boxed_slice(),
        )
        .map_err(serve_err)?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn apply_mask(
        &self,
        logits: Float32Array,
        state_id: Option<u32>,
        seq_id: Option<BigInt>,
    ) -> Result<GrammarMaskResult> {
        let sid = SeqId::new(seq_id.map_or(1u64, |b| b.get_u64().1))
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        let mut buf = logits.as_ref().to_vec();
        let allowed_count = self
            .inner
            .apply_mask_to_logits(sid, state_id.unwrap_or(0), &mut buf)
            .map_err(serve_err)?;
        Ok(GrammarMaskResult {
            logits: Float32Array::new(buf),
            allowed_count,
        })
    }
}

// ============================================================================
// Paged KV Pool, KvCacheManager & 4-Tuple PrefixRadixCache
// ============================================================================

#[napi]
pub struct NativeKvBlockQuantDesc {
    inner: KvBlockQuantDesc,
}

#[napi]
impl NativeKvBlockQuantDesc {
    #[napi(factory)]
    pub fn dense_f32(
        page_size_tokens: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
    ) -> Result<Self> {
        let inner =
            KvBlockQuantDesc::dense_f32(page_size_tokens, num_kv_heads, head_dim, num_layers)
                .map_err(serve_err)?;
        Ok(Self { inner })
    }
    #[napi(getter)]
    pub fn block_bytes(&self) -> BigInt {
        BigInt::from(self.inner.block_bytes)
    }
    #[napi(getter)]
    pub fn page_size_tokens(&self) -> u32 {
        self.inner.page_size_tokens
    }
    #[napi(getter)]
    pub fn quant_fingerprint(&self) -> u32 {
        self.inner.quant_fingerprint()
    }
}

#[napi]
pub struct NativePagedKvPool {
    inner: Arc<PagedKvPool>,
}

#[napi]
impl NativePagedKvPool {
    #[napi(constructor)]
    pub fn new(quant_desc: &NativeKvBlockQuantDesc, total_blocks: u32) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let dev: DeviceHandle = ctx.device().handle();
        let inner = PagedKvPool::new(dev, quant_desc.inner, total_blocks).map_err(serve_err)?;
        Ok(Self { inner })
    }
    #[napi(getter)]
    pub fn total_blocks(&self) -> u32 {
        self.inner.total_blocks()
    }
    #[napi(getter)]
    pub fn free_blocks(&self) -> u32 {
        self.inner.free_blocks()
    }
    #[napi(getter)]
    pub fn pinned_blocks(&self) -> u32 {
        self.inner.pinned_blocks()
    }
}

#[napi(object)]
pub struct PrefixMatchInfo {
    pub matched_pages: u32,
    pub matched_tokens: u32,
    pub remaining_token_offset: u32,
    pub recompute_saved_tokens: BigInt,
}

#[napi(object)]
pub struct PrefixCacheMetricsInfo {
    pub lookup_total: BigInt,
    pub hit_tokens_total: BigInt,
    pub miss_tokens_total: BigInt,
    pub token_hit_ratio: f64,
    pub cached_pages_current: BigInt,
    pub evicted_pages_total: BigInt,
}

#[napi]
pub struct NativePrefixRadixCache {
    pool: Arc<PagedKvPool>,
    inner: Arc<PrefixRadixCache>,
    page_size_tokens: u32,
}

#[napi]
impl NativePrefixRadixCache {
    #[napi(constructor)]
    pub fn new(
        pool: &NativePagedKvPool,
        quant_desc: &NativeKvBlockQuantDesc,
        max_cached_pages: u32,
    ) -> Result<Self> {
        let inner = PrefixRadixCache::new(
            pool.inner.device(),
            Arc::clone(&pool.inner),
            &quant_desc.inner,
            max_cached_pages,
        )
        .map_err(serve_err)?;
        Ok(Self {
            pool: Arc::clone(&pool.inner),
            inner,
            page_size_tokens: quant_desc.inner.page_size_tokens,
        })
    }

    #[napi]
    pub fn insert_prompt_pages(
        &self,
        prompt_tokens: Vec<u32>,
        adapter_slot_id: Option<BigInt>,
        mm_hash: Option<Buffer>,
    ) -> Result<BigInt> {
        let mh = parse_mm_hash(mm_hash)?;
        let full_pages = prompt_tokens.len() / (self.page_size_tokens as usize);
        let mut leases = Vec::with_capacity(full_pages);
        for _ in 0..full_pages {
            leases.push(self.pool.alloc_block().map_err(serve_err)?);
        }
        let n = self
            .inner
            .insert_committed_prefix(
                &prompt_tokens,
                adapter_slot_id.map_or(0u64, |b| b.get_u64().1),
                mh,
                &leases,
            )
            .map_err(serve_err)?;
        Ok(BigInt::from(n))
    }

    #[napi]
    pub fn match_prefix(
        &self,
        prompt_tokens: Vec<u32>,
        adapter_slot_id: Option<BigInt>,
        mm_hash: Option<Buffer>,
    ) -> Result<PrefixMatchInfo> {
        let mh = parse_mm_hash(mm_hash)?;
        let res = self
            .inner
            .match_prefix_and_fork(
                &prompt_tokens,
                adapter_slot_id.map_or(0u64, |b| b.get_u64().1),
                mh,
                false,
            )
            .map_err(serve_err)?;
        Ok(PrefixMatchInfo {
            matched_pages: res.matched_pages as u32,
            matched_tokens: res.matched_tokens as u32,
            remaining_token_offset: res.remaining_token_offset as u32,
            recompute_saved_tokens: BigInt::from(res.recompute_saved_tokens as u64),
        })
    }

    #[napi]
    pub fn metrics(&self) -> PrefixCacheMetricsInfo {
        let m = self.inner.metrics_snapshot();
        PrefixCacheMetricsInfo {
            lookup_total: BigInt::from(m.lookup_total),
            hit_tokens_total: BigInt::from(m.hit_tokens_total),
            miss_tokens_total: BigInt::from(m.miss_tokens_total),
            token_hit_ratio: m.token_hit_ratio(),
            cached_pages_current: BigInt::from(m.cached_pages_current as u64),
            evicted_pages_total: BigInt::from(m.evicted_pages_total),
        }
    }
}

#[napi(object)]
pub struct KvRewindInfo {
    pub previous_token_len: u32,
    pub committed_token_len: u32,
    pub reclaimed_immediately_pages: u32,
    pub deferred_pinned_pages: u32,
    pub reclaimed_bytes: BigInt,
}

#[napi]
pub struct NativeKvCacheManager {
    inner: Arc<KvCacheManager>,
}

#[napi]
impl NativeKvCacheManager {
    #[napi(constructor)]
    pub fn new(pool: &NativePagedKvPool, quant_desc: &NativeKvBlockQuantDesc) -> Result<Self> {
        let inner = KvCacheManager::new(
            pool.inner.device(),
            quant_desc.inner,
            Arc::clone(&pool.inner),
        )
        .map_err(serve_err)?;
        Ok(Self { inner })
    }
    #[napi(getter)]
    pub fn free_pages(&self) -> u32 {
        self.inner.free_pages()
    }
    #[napi(getter)]
    pub fn used_pages(&self) -> u32 {
        self.inner.used_pages()
    }
    #[napi(getter)]
    pub fn pinned_pages(&self) -> u32 {
        self.inner.pinned_pages()
    }
    #[napi]
    pub fn allocate_sequence(
        &self,
        req_id: BigInt,
        seq_id: BigInt,
        initial_pages: u32,
    ) -> Result<()> {
        let rid = RequestId::new(req_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "reqId must be > 0"))?;
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        self.inner
            .allocate_sequence(rid, sid, initial_pages)
            .map_err(serve_err)
    }
    #[napi]
    pub fn set_sequence_token_len(&self, seq_id: BigInt, token_len: u32) -> Result<()> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        self.inner
            .set_sequence_token_len(sid, token_len)
            .map_err(serve_err)
    }
    #[napi]
    pub fn write_page_tensors(
        &self,
        seq_id: BigInt,
        logical_page_idx: u32,
        k_page: &NativeTensor,
        v_page: &NativeTensor,
    ) -> Result<u32> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        let bid = self
            .inner
            .write_page_tensors(
                sid,
                logical_page_idx as usize,
                k_page.tensor_ref()?.clone(),
                v_page.tensor_ref()?.clone(),
            )
            .map_err(serve_err)?;
        Ok(bid.0)
    }
    #[napi]
    pub fn read_page_tensors(
        &self,
        seq_id: BigInt,
        logical_page_idx: u32,
    ) -> Result<Option<Vec<NativeTensor>>> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        let pair = self
            .inner
            .read_page_tensors(sid, logical_page_idx as usize)
            .map_err(serve_err)?;
        Ok(pair.map(|(k, v)| vec![NativeTensor::from_inner(k), NativeTensor::from_inner(v)]))
    }
    #[napi]
    pub fn rewind_sequence_pages(
        &self,
        seq_id: BigInt,
        new_token_len: u32,
    ) -> Result<KvRewindInfo> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        let rec = self
            .inner
            .rewind_sequence_pages(sid, new_token_len)
            .map_err(serve_err)?;
        Ok(KvRewindInfo {
            previous_token_len: rec.previous_token_len,
            committed_token_len: rec.committed_token_len,
            reclaimed_immediately_pages: rec.reclaimed_immediately_pages,
            deferred_pinned_pages: rec.deferred_pinned_pages,
            reclaimed_bytes: BigInt::from(rec.reclaimed_bytes),
        })
    }
    #[napi]
    pub fn free_sequence(&self, seq_id: BigInt) -> Result<u32> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        Ok(self.inner.free_sequence(sid).map_err(serve_err)? as u32)
    }
}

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
    inner: Arc<ContinuousBatchScheduler>,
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
    inner: Arc<AdmissionGovernanceController>,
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
    inner: Arc<PagedStatePool>,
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
    inner: Arc<LiveTelemetrySidecar>,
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
// OnlineSubgraphRecSysHook, 6-Paradigm PipelineRegistry, ServingEngine,
// BoundedTelemetryRing, FrontierSpeculativeBridge & Enum Catalog
// ============================================================================

#[napi]
pub struct NativeLogitProcessorChain {
    inner: LogitProcessorChain,
}

impl Default for NativeLogitProcessorChain {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativeLogitProcessorChain {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: LogitProcessorChain::new(),
        }
    }

    #[napi]
    pub fn add_no_repeat_ngram(&mut self, ngram_size: u32) {
        self.inner.push_stage(Box::new(NoRepeatNGramLogitsProcessor {
            ngram_size: ngram_size as usize,
        }));
    }

    #[napi]
    pub fn add_typical_warper(&mut self, mass: Option<f64>, min_tokens_to_keep: Option<u32>) {
        self.inner.push_warper(Box::new(TypicalLogitsWarper {
            mass: mass.unwrap_or(0.9) as f32,
            min_tokens_to_keep: min_tokens_to_keep.unwrap_or(1) as usize,
        }));
    }

    #[napi]
    pub fn add_eta_warper(&mut self, epsilon: Option<f64>, min_tokens_to_keep: Option<u32>) {
        self.inner.push_warper(Box::new(EtaLogitsWarper {
            epsilon: epsilon.unwrap_or(3e-4) as f32,
            min_tokens_to_keep: min_tokens_to_keep.unwrap_or(1) as usize,
        }));
    }

    #[napi]
    pub fn add_epsilon_warper(&mut self, epsilon: Option<f64>, min_tokens_to_keep: Option<u32>) {
        self.inner.push_warper(Box::new(EpsilonLogitsWarper {
            epsilon: epsilon.unwrap_or(3e-4) as f32,
            min_tokens_to_keep: min_tokens_to_keep.unwrap_or(1) as usize,
        }));
    }
}

#[napi]
pub struct NativeOnlineSequenceStateTable {
    inner: Arc<OnlineSequenceStateTable>,
}

#[napi]
impl NativeOnlineSequenceStateTable {
    #[napi(constructor)]
    pub fn new(pool: &NativePagedStatePool) -> Self {
        Self {
            inner: OnlineSequenceStateTable::new(Arc::clone(&pool.inner)),
        }
    }

    #[napi]
    pub fn register_sequence(
        &self,
        req_id: BigInt,
        seq_id: BigInt,
        state: &NativeTensor,
        seq_pos: BigInt,
    ) -> Result<()> {
        let rid = RequestId::new(req_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "reqId must be > 0"))?;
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
        let handle = self
            .inner
            .state_pool()
            .allocate_slot(sid, hs)
            .map_err(serve_err)?;
        self.inner
            .register_sequence(rid, sid, Some(handle), None, None)
            .map_err(serve_err)
    }

    #[napi]
    pub fn remove_sequence(&self, seq_id: BigInt) -> Result<()> {
        let sid = SeqId::new(seq_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "seqId must be > 0"))?;
        self.inner.remove_sequence(sid).map_err(serve_err)
    }
}

#[napi]
pub struct NativeDisaggConfig {
    inner: DisaggConfig,
}

#[napi]
impl NativeDisaggConfig {
    #[napi(constructor)]
    pub fn new(
        role: Option<String>,
        local_peer_id: Option<u32>,
        enable_layerwise_pipeline: Option<bool>,
    ) -> Result<Self> {
        let r = match role
            .as_deref()
            .unwrap_or("hybrid")
            .to_ascii_lowercase()
            .as_str()
        {
            "hybrid" | "monolithic" => DisaggRole::Hybrid,
            "prefill" | "prefill_worker" => DisaggRole::Prefill,
            "decode" | "decode_worker" => DisaggRole::Decode,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown DisaggRole '{other}' (expected hybrid/prefill/decode)"),
                ))
            }
        };
        Ok(Self {
            inner: DisaggConfig {
                role: r,
                local_peer_id: local_peer_id.unwrap_or(1),
                transfer_timeout_ms: DisaggConfig::DEFAULT_TRANSFER_TIMEOUT_MS,
                cq_wait_timeout_ms: 1_000,
                max_spans_per_wr: 4,
                enable_layerwise_pipeline: enable_layerwise_pipeline.unwrap_or(true),
                enable_nvlink_fast_path: true,
                hmac_key: [0u8; 32],
            },
        })
    }

    #[napi(getter)]
    pub fn role(&self) -> String {
        format!("{:?}", self.inner.role)
    }
    #[napi(getter)]
    pub fn local_peer_id(&self) -> u32 {
        self.inner.local_peer_id
    }
    #[napi(getter)]
    pub fn enable_layerwise_pipeline(&self) -> bool {
        self.inner.enable_layerwise_pipeline
    }
}

#[napi]
pub struct NativeInProcessKvTransferBackend {
    inner: Arc<InProcessKvTransferBackend>,
}

#[napi]
impl NativeInProcessKvTransferBackend {
    #[napi(constructor)]
    pub fn new(src_pool: &NativePagedKvPool) -> Self {
        Self {
            inner: InProcessKvTransferBackend::new(
                Arc::clone(&src_pool.inner),
                KvTransportKind::NvlinkIpcP2p,
            ),
        }
    }

    #[napi]
    pub fn register_peer_pool(&self, peer_id: u32, peer_pool: &NativePagedKvPool) {
        self.inner
            .register_peer_pool(peer_id, Arc::clone(&peer_pool.inner));
    }
}

#[napi(object)]
pub struct CoalescedPageRunInfo {
    pub local_byte_offset: BigInt,
    pub remote_byte_offset: BigInt,
    pub byte_len: u32,
    pub page_count: u32,
    pub start_src_page: u32,
    pub start_dst_page: u32,
}

#[napi]
pub struct NativeDisaggregatedKvTransferPort {
    inner: Arc<IDisaggregatedKvTransfer>,
}

#[napi]
impl NativeDisaggregatedKvTransferPort {
    #[napi(constructor)]
    pub fn new(
        config: &NativeDisaggConfig,
        kv_manager: &NativeKvCacheManager,
        scheduler: &NativeContinuousBatchScheduler,
        backend: &NativeInProcessKvTransferBackend,
        telemetry: Option<&NativeLiveTelemetrySidecar>,
    ) -> Result<Self> {
        let b: Arc<dyn KvTransferBackend> =
            Arc::clone(&backend.inner) as Arc<dyn KvTransferBackend>;
        let res: std::result::Result<Arc<DisaggregatedKvTransferPort>, DisaggError> =
            DisaggregatedKvTransferPort::new(
                config.inner.clone(),
                Arc::clone(&kv_manager.inner),
                Arc::clone(&scheduler.inner),
                b,
                telemetry.map(|t| Arc::clone(&t.inner)),
            );
        let inner = res.map_err(|e| Error::from_reason(format!("{e:?}")))?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn role(&self) -> String {
        format!("{:?}", self.inner.role())
    }

    #[napi]
    pub fn coalesce_page_runs(
        src_pages: Vec<u32>,
        dst_pages: Vec<u32>,
        page_bytes: BigInt,
    ) -> Result<Vec<CoalescedPageRunInfo>> {
        let sp: Vec<PagedBlockId> = src_pages.into_iter().map(PagedBlockId).collect();
        let dp: Vec<PagedBlockId> = dst_pages.into_iter().map(PagedBlockId).collect();
        let runs: Vec<CoalescedPageRun> =
            DisaggregatedKvTransferPort::coalesce_page_runs(&sp, &dp, page_bytes.get_u64().1)
                .map_err(|e| Error::new(Status::InvalidArg, format!("{e:?}")))?;
        Ok(runs
            .into_iter()
            .map(|r| CoalescedPageRunInfo {
                local_byte_offset: BigInt::from(r.local_byte_offset),
                remote_byte_offset: BigInt::from(r.remote_byte_offset),
                byte_len: r.byte_len,
                page_count: r.page_count,
                start_src_page: r.start_src_page,
                start_dst_page: r.start_dst_page,
            })
            .collect())
    }
}

#[napi(object)]
pub struct WeightSwapReceiptInfo {
    pub previous_gen: BigInt,
    pub active_gen: BigInt,
    pub swapped_tensor_count: u32,
}

#[napi]
pub struct NativeWeightHotSwapCoordinator {
    inner: Arc<WeightHotSwapCoordinator>,
}

#[napi]
impl NativeWeightHotSwapCoordinator {
    #[napi(constructor)]
    pub fn new(
        adapter_bank: &NativeAdapterBank,
        telemetry: Option<&NativeLiveTelemetrySidecar>,
    ) -> Result<Self> {
        let dev = cpu_ctx()?.device().handle();
        let tele = telemetry.map(|t| Arc::clone(&t.inner));
        Ok(Self {
            inner: WeightHotSwapCoordinator::new(dev, Arc::clone(&adapter_bank.inner), tele),
        })
    }

    #[napi(getter)]
    pub fn current_weight_gen(&self) -> BigInt {
        BigInt::from(self.inner.current_weight_gen())
    }

    #[napi]
    pub fn push_weight_cutover(
        &self,
        new_bank: &NativeWeightBank,
        expected_prev_gen: Option<BigInt>,
    ) -> Result<WeightSwapReceiptInfo> {
        let rec: WeightSwapReceipt = self
            .inner
            .push_weight_cutover(
                Arc::clone(&new_bank.inner),
                expected_prev_gen.map(|b| b.get_u64().1),
            )
            .map_err(serve_err)?;
        Ok(WeightSwapReceiptInfo {
            previous_gen: BigInt::from(rec.prev_gen),
            active_gen: BigInt::from(rec.active_gen),
            swapped_tensor_count: rec.swapped_binding_count,
        })
    }

    #[napi]
    pub fn commit_weight_cutover(&self, expected_active_gen: BigInt) -> Result<()> {
        self.inner
            .commit_weight_cutover(expected_active_gen.get_u64().1)
            .map_err(serve_err)
    }

    #[napi]
    pub fn rollback_weight_cutover(&self) -> Result<WeightSwapReceiptInfo> {
        let rec = self.inner.rollback_weight_cutover().map_err(serve_err)?;
        Ok(WeightSwapReceiptInfo {
            previous_gen: BigInt::from(rec.prev_gen),
            active_gen: BigInt::from(rec.active_gen),
            swapped_tensor_count: rec.swapped_binding_count,
        })
    }
}

#[napi]
pub struct NativeMultiLoraBatchDispatcher {
    inner: Arc<MultiLoraBatchDispatcher>,
}

#[napi]
impl NativeMultiLoraBatchDispatcher {
    #[napi(constructor)]
    pub fn new(
        adapter_bank: &NativeAdapterBank,
        max_active_adapters_per_batch: Option<u32>,
        telemetry: Option<&NativeLiveTelemetrySidecar>,
    ) -> Result<Self> {
        let dev = cpu_ctx()?.device().handle();
        let tele = telemetry.map(|t| Arc::clone(&t.inner));
        let inner = MultiLoraBatchDispatcher::new(
            Arc::clone(&adapter_bank.inner),
            dev,
            max_active_adapters_per_batch.unwrap_or(16),
            tele,
        )
        .map_err(serve_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn adapter_count(&self) -> u32 {
        self.inner.adapter_bank().load_snapshot().adapter_count() as u32
    }
}

#[napi]
pub struct NativeSpeculativeDecodeCoordinator {
    inner: Arc<SpeculativeDecodeCoordinator>,
}

#[napi]
impl NativeSpeculativeDecodeCoordinator {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        runtime: &NativeBoundModelRuntime,
        kv_manager: &NativeKvCacheManager,
        sampler: &NativeStatelessTokenSampler,
        max_draft_tokens: Option<u32>,
        max_batch_candidates: Option<u32>,
        state_pool: Option<&NativePagedStatePool>,
        telemetry: Option<&NativeLiveTelemetrySidecar>,
    ) -> Result<Self> {
        let strat = SpecDraftStrategy::DraftModel {
            draft_role: NetRole::BACKBONE,
            max_draft_tokens: max_draft_tokens.unwrap_or(4) as u16,
        };
        let model_exec: Arc<dyn ModelExecutor> =
            Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let _ = sampler;
        let inner = SpeculativeDecodeCoordinator::new(
            strat,
            NetRole::BACKBONE,
            model_exec,
            Arc::clone(&kv_manager.inner),
            state_pool.map(|p| Arc::clone(&p.inner)),
            Arc::new(StatelessTokenSampler::new(
                PhiloxKey::from_seed_domain(42, 0),
                LogitProcessorChain::new(),
            )),
            telemetry.map(|t| Arc::clone(&t.inner)),
            max_batch_candidates.unwrap_or(16) as usize,
        )
        .map_err(serve_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn ready(&self) -> bool {
        Arc::strong_count(&self.inner) >= 1
    }
}

#[napi]
pub struct NativeFrontierSpeculativeBridge {
    inner: FrontierSpeculativeBridge,
}

#[napi]
impl NativeFrontierSpeculativeBridge {
    #[napi(factory)]
    pub fn new_mtp(
        d_model: u32,
        vocab_size: u32,
        num_depths: Option<u32>,
        verify_len: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let drafter = MtpModuleChain::new(
            &ctx,
            vocab_size as usize,
            d_model as usize,
            num_depths.unwrap_or(2) as usize,
            0.3,
            seed.map_or(42u64, |b| b.get_u64().1),
        )
        .map_err(|e| Error::from_reason(format!("{e:?}")))?;
        let sched = StaticVerificationScheduler {
            draft_len: verify_len.unwrap_or(2) as usize,
        };
        Ok(Self {
            inner: FrontierSpeculativeBridge::new(Arc::new(drafter), Arc::new(sched)),
        })
    }

    #[napi(getter)]
    pub fn strategy_descriptor(&self) -> String {
        format!("{:?}", self.inner.strategy_descriptor())
    }
}

#[napi(object)]
pub struct TokenStreamFrameInfo {
    pub req_id: BigInt,
    pub token_id: u32,
    pub seq_pos: u32,
    pub logprob: Option<f64>,
}

#[napi]
pub struct NativeInMemoryFrameTransport {
    inner: Arc<InMemoryFrameTransport>,
}

impl Default for NativeInMemoryFrameTransport {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativeInMemoryFrameTransport {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: InMemoryFrameTransport::new(),
        }
    }

    #[napi]
    pub fn inject_token_frame(
        &self,
        req_id: BigInt,
        token_id: u32,
        seq_pos: u32,
        logprob: Option<f64>,
        is_final: Option<bool>,
    ) -> Result<()> {
        let rid = RequestId::new(req_id.get_u64().1)
            .ok_or_else(|| Error::new(Status::InvalidArg, "reqId must be > 0"))?;
        let flags = if is_final.unwrap_or(false) {
            TokenStreamFrame::FLAG_FINAL
        } else {
            0
        };
        let frame = TokenStreamFrame::token(
            rid,
            token_id,
            seq_pos,
            logprob.map(|v| v as f32),
            flags,
            rust_monotonic_now_ns(),
            0,
        );
        self.inner.inject_inbound(frame);
        Ok(())
    }

    #[napi]
    pub fn drain_outbound(&self) -> Vec<TokenStreamFrameInfo> {
        self.inner
            .drain_outbound()
            .into_iter()
            .map(|f| TokenStreamFrameInfo {
                req_id: BigInt::from(f.req_id_raw),
                token_id: f.token_id,
                seq_pos: f.seq_pos,
                logprob: f.logprob().map(|v| v as f64),
            })
            .collect()
    }
}

#[napi]
pub struct NativeOnlineSubgraphRecSysHook {
    inner: Arc<OnlineSubgraphRecSysHook>,
}

#[napi]
impl NativeOnlineSubgraphRecSysHook {
    #[napi(constructor)]
    pub fn new() -> Result<Self> {
        let dev = cpu_ctx()?.device().handle();
        Ok(Self {
            inner: OnlineSubgraphRecSysHook::new(dev),
        })
    }

    #[napi(getter)]
    pub fn is_cpu(&self) -> bool {
        self.inner.device().kind == synop_opschema::DeviceKind::CPU
    }
}

#[napi(object)]
pub struct ServingResponseInfo {
    pub pipeline_kind: String,
    pub steps_executed: u32,
    pub generated_tokens: Vec<u32>,
    pub latency_us: BigInt,
    pub deadline_met: bool,
    pub safety_clamped: bool,
}

#[napi]
pub struct NativePipelineRegistry {
    inner: PipelineRegistry,
}

impl Default for NativePipelineRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativePipelineRegistry {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: PipelineRegistry::new(),
        }
    }

    #[napi(getter)]
    pub fn route_count(&self) -> u32 {
        self.inner.route_count() as u32
    }

    #[napi]
    pub fn has_route(&self, route: String) -> bool {
        self.inner.get(&route).is_some()
    }

    #[napi]
    pub fn register_autoregressive(
        &mut self,
        route: String,
        runtime: &NativeBoundModelRuntime,
        sampling: &NativeSamplingParams,
        stop_eval: &NativeStopCriteriaEvaluator,
        seed: BigInt,
    ) {
        let exec: Arc<dyn ModelExecutor> =
            Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let pipe = AutoregressivePipeline::new(
            exec,
            None,
            sampling.inner,
            stop_eval.inner.clone(),
            PhiloxKey::from_seed_domain(seed.get_u64().1, 0),
        );
        self.inner.register(route, Arc::new(pipe));
    }

    #[napi]
    pub fn register_encoder(
        &mut self,
        route: String,
        runtime: &NativeBoundModelRuntime,
        pooling: Option<String>,
        l2_normalize: Option<bool>,
    ) -> Result<()> {
        let pm = match pooling
            .as_deref()
            .unwrap_or("mean")
            .to_ascii_lowercase()
            .as_str()
        {
            "mean" => EncoderPoolingMode::MeanPool,
            "cls" => EncoderPoolingMode::ClsFirstToken,
            "last" => EncoderPoolingMode::LastToken,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown EncoderPoolingMode '{other}' (expected mean/cls/last)"),
                ))
            }
        };
        let exec: Arc<dyn ModelExecutor> =
            Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let pipe = EncoderPipeline::new(
            exec,
            NetRole::BACKBONE,
            pm,
            l2_normalize.unwrap_or(true),
        );
        self.inner.register(route, Arc::new(pipe));
        Ok(())
    }

    #[napi]
    pub fn register_denoising_flow(
        &mut self,
        route: String,
        runtime: &NativeBoundModelRuntime,
        latent_shape: Vec<i64>,
        time_embed_dim: Option<u32>,
        shift: Option<f64>,
    ) -> Result<()> {
        if latent_shape.len() != 3 {
            return Err(Error::new(
                Status::InvalidArg,
                "latentShape must have length 3",
            ));
        }
        let shape_arr = [latent_shape[0], latent_shape[1], latent_shape[2]];
        let exec: Arc<dyn ModelExecutor> =
            Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let sched = NoiseFlowScheduler::rectified_flow(shift.unwrap_or(1.0) as f32)
            .map_err(|e| Error::new(Status::InvalidArg, format!("{e:?}")))?;
        let pipe = DenoisingFlowPipeline::new(
            exec,
            sched,
            NetRole::BACKBONE,
            shape_arr,
            time_embed_dim.unwrap_or(16) as usize,
        );
        self.inner.register(route, Arc::new(pipe));
        Ok(())
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn register_discrete_diffusion(
        &mut self,
        route: String,
        runtime: &NativeBoundModelRuntime,
        vocab_size: u32,
        d_model: u32,
        gen_len: Option<u32>,
        tidar_block_len: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<()> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let embed = Embedding::new(&ctx, vocab_size as usize, d_model as usize, &mut rng)
            .map_err(|e| Error::from_reason(format!("{e:?}")))?;
        let sched = DiscreteDiffusionScheduler::llada_default(vocab_size as usize, 0);
        let mode = match tidar_block_len {
            Some(bl) => DiscreteDiffusionMode::TiDarHybridDual {
                draft_block_len: bl as usize,
            },
            None => DiscreteDiffusionMode::MaskedRemasking,
        };
        let exec: Arc<dyn ModelExecutor> =
            Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let pipe = DiscreteDiffusionPipeline::new(
            exec,
            embed,
            sched,
            mode,
            gen_len.unwrap_or(8) as usize,
            None,
        );
        self.inner.register(route, Arc::new(pipe));
        Ok(())
    }

    #[napi]
    pub fn register_world_rollout(&mut self, route: String, runtime: &NativeBoundModelRuntime) {
        let exec: Arc<dyn ModelExecutor> =
            Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let pipe = WorldRolloutPipeline::new(exec, NetRole::BACKBONE, NetRole::BACKBONE, None);
        self.inner.register(route, Arc::new(pipe));
    }

    #[napi]
    pub fn register_realtime_control(
        &mut self,
        route: String,
        runtime: &NativeBoundModelRuntime,
        lower: Float32Array,
        upper: Float32Array,
        default_hz: Option<f64>,
        history_window: Option<u32>,
    ) -> Result<()> {
        let bounds = ActionSafetyBounds::new(lower.as_ref().to_vec(), upper.as_ref().to_vec(), None)
            .map_err(|e| Error::new(Status::InvalidArg, format!("{e:?}")))?;
        let exec: Arc<dyn ModelExecutor> =
            Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let pipe = RealtimeControlPipeline::new(
            exec,
            NetRole::BACKBONE,
            bounds,
            default_hz.unwrap_or(50.0) as f32,
            history_window.unwrap_or(4) as usize,
        )
        .map_err(serve_err)?;
        self.inner.register(route, Arc::new(pipe));
        Ok(())
    }

    #[napi]
    pub fn route_kind(&self, route: String) -> Result<String> {
        let p: &Arc<dyn ServingPipeline> = self.inner.get(&route).ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                format!("unknown pipeline route '{route}'"),
            )
        })?;
        let k: PipelineKind = p.kind();
        Ok(format!("{k:?}"))
    }

    #[napi]
    pub fn execute_tensor(
        &self,
        route: String,
        input_tensor: &NativeTensor,
        req_id: Option<BigInt>,
        max_steps: Option<u32>,
    ) -> Result<ServingResponseInfo> {
        let ctx = cpu_ctx()?;
        let p = self.inner.get(&route).ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                format!("unknown pipeline route '{route}'"),
            )
        })?;
        let rid: ReqId = RequestId::new(req_id.map_or(1u64, |b| b.get_u64().1))
            .ok_or_else(|| Error::new(Status::InvalidArg, "reqId must be > 0"))?;
        let mut req = ServingRequest::new(rid);
        req.max_steps = max_steps.unwrap_or(2) as usize;
        req.inputs.insert(
            NetRole::BACKBONE,
            TensorPacket::single(TensorPacket::PORT_INPUT, input_tensor.tensor_ref()?.clone()),
        );
        let resp: ServingResponse = p.execute(&ctx, &req).map_err(serve_err)?;
        Ok(ServingResponseInfo {
            pipeline_kind: format!("{:?}", resp.pipeline_kind),
            steps_executed: resp.steps_executed as u32,
            generated_tokens: resp.generated_tokens,
            latency_us: BigInt::from(resp.latency_us),
            deadline_met: resp.deadline_met,
            safety_clamped: resp.safety_clamped,
        })
    }
}

#[napi]
pub struct NativeServingEngine {
    inner: Arc<ServingEngine>,
}

#[napi]
impl NativeServingEngine {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_id: String,
        runtime: &NativeBoundModelRuntime,
        state_bank: &NativeModelStateContainer,
        kv_manager: &NativeKvCacheManager,
        prefix_cache: &NativePrefixRadixCache,
        sampler: &NativeStatelessTokenSampler,
        telemetry: &NativeLiveTelemetrySidecar,
        governance: &NativeAdmissionGovernanceController,
        max_queue_depth: Option<u32>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let _attn_eng = DefaultServingAttentionEngine::for_context(&ctx);
        let _ = ServingAttnStrategy::VarlenFlashAttn;
        let _ = sampler;
        let wake = Arc::new(AsyncWakeHandle::new());
        let core_queue = EngineCoreQueue::new(max_queue_depth.unwrap_or(256) as usize, 64, wake)
            .map_err(serve_err)?;
        let scheduler =
            ContinuousBatchScheduler::new(TokenBudgetPlanner::default(), Arc::clone(&core_queue))
                .map_err(serve_err)?;
        let inner = ServingEngine::new(
            model_id,
            DisaggRole::Hybrid,
            Arc::clone(&runtime.inner),
            NetRole::BACKBONE,
            state_bank.inner.clone(),
            core_queue,
            scheduler,
            Arc::clone(&kv_manager.inner),
            Arc::clone(&prefix_cache.inner),
            Arc::new(StatelessTokenSampler::new(
                PhiloxKey::from_seed_domain(42, 0),
                LogitProcessorChain::new(),
            )),
            Arc::clone(&telemetry.inner),
            Arc::clone(&governance.inner),
            SamplingParams::greedy(16),
            StopCriteriaEvaluator::new(&[2], 16, 0),
        );
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn model_id(&self) -> String {
        self.inner.model_id().to_string()
    }

    #[napi(getter)]
    pub fn active_weight_generation(&self) -> BigInt {
        BigInt::from(self.inner.active_weight_generation())
    }

    #[napi]
    pub fn slo_snapshot(&self) -> ServingSloSnapshotInfo {
        let s = self.inner.slo_snapshot();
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

    #[napi]
    pub fn graceful_drain(&self, timeout_ms: BigInt) -> Result<bool> {
        self.inner
            .graceful_drain_and_shutdown(std::time::Duration::from_millis(timeout_ms.get_u64().1))
            .map_err(serve_err)
    }
}

#[napi(object)]
pub struct KvLayerTelemetryRecInfo {
    pub req_id_raw: BigInt,
    pub timestamp_ns: BigInt,
    pub kv_bw_gbps: f64,
    pub coalesce_ratio: f64,
    pub cq_latency_us: f64,
    pub layer_idx: u32,
    pub record_kind: u32,
    pub flags: u32,
}

#[napi]
pub struct NativeBoundedTelemetryRing {
    inner: Arc<BoundedTelemetryRing>,
}

#[napi]
impl NativeBoundedTelemetryRing {
    #[napi(constructor)]
    pub fn new(capacity_pow2: Option<u32>) -> Result<Self> {
        let inner: ServeResult<Arc<BoundedTelemetryRing>> =
            BoundedTelemetryRing::new(capacity_pow2.unwrap_or(256) as usize);
        Ok(Self {
            inner: inner.map_err(serve_err)?,
        })
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn try_push(
        &self,
        req_id_raw: BigInt,
        kv_bw_gbps: f64,
        coalesce_ratio: Option<f64>,
        cq_latency_us: Option<f64>,
        layer_idx: Option<u32>,
        record_kind: Option<u32>,
        flags: Option<u32>,
        current_iter: Option<BigInt>,
    ) -> bool {
        let rec = KvLayerTelemetryRec {
            req_id_raw: req_id_raw.get_u64().1,
            timestamp_ns: rust_monotonic_now_ns(),
            kv_bw_gbps: kv_bw_gbps as f32,
            coalesce_ratio: coalesce_ratio.unwrap_or(1.0) as f32,
            cq_latency_us: cq_latency_us.unwrap_or(10.0) as f32,
            layer_idx: layer_idx.unwrap_or(0) as u16,
            record_kind: record_kind.unwrap_or(0) as u8,
            flags: flags.unwrap_or(0) as u8,
        };
        self.inner
            .try_push(rec, current_iter.map_or(0u64, |b| b.get_u64().1))
    }

    #[napi]
    pub fn drain_batch(&self, max_batch: u32) -> Vec<KvLayerTelemetryRecInfo> {
        let mut buf = Vec::new();
        let _ = self.inner.drain_batch(&mut buf, max_batch as usize);
        buf.into_iter()
            .map(|r| KvLayerTelemetryRecInfo {
                req_id_raw: BigInt::from(r.req_id_raw),
                timestamp_ns: BigInt::from(r.timestamp_ns),
                kv_bw_gbps: r.kv_bw_gbps as f64,
                coalesce_ratio: r.coalesce_ratio as f64,
                cq_latency_us: r.cq_latency_us as f64,
                layer_idx: r.layer_idx as u32,
                record_kind: r.record_kind as u32,
                flags: r.flags as u32,
            })
            .collect()
    }

    #[napi(getter)]
    pub fn enqueued_total(&self) -> BigInt {
        BigInt::from(self.inner.enqueued_total())
    }
    #[napi(getter)]
    pub fn dropped_total(&self) -> BigInt {
        BigInt::from(self.inner.dropped_total())
    }
    #[napi(getter)]
    pub fn last_drop_iter(&self) -> BigInt {
        BigInt::from(self.inner.last_drop_iter())
    }
}

#[napi(object)]
pub struct ServeEnumCatalogInfo {
    pub msa2_offload_block_tokens: u32,
    pub msa2_offload_head_dim: u32,
    pub msa2_offload_page_bytes: u32,
    pub kv_quant_kinds: Vec<String>,
    pub page_lease_kinds: Vec<String>,
    pub wait_outcomes: Vec<String>,
}

/// Enumerates all `synop-serve` KV/page/scheduler enums & compile-time anchors all 122 `pub use` types.
#[napi]
#[allow(clippy::type_complexity)]
pub fn serve_enum_catalog() -> ServeEnumCatalogInfo {
    let _: Option<(
        DecodeStepItem,
        InFlightKvTransfer,
        KvBlockTable,
        KvLayerTransferRequest,
        KvPageEntry,
        KvRewindReceipt,
        LookaheadPrefetchTicket,
        OffloadPrefetchStats,
        OffloadedKvPage,
        OnlineSeqRecord,
        PageLeaseGuard,
        PagedBlockLease,
        PagedDecodeRequest,
        PagedKvBlockTable,
        PeerAbortReport,
        PrefillChunkItem,
        PrefixCacheMetrics,
        PrefixMatchResult,
        RadixEdgeKey,
        RadixEvictionGuard,
        RemoteKvAdmitItem,
        SampledTokenOutcome,
        SeqExecPhase,
        SeqLayerReady,
        SgmvBatchDescriptor,
        SgmvSegmentEntry,
        SpecTreeCandidate,
        SpecVerifyOutcome,
        StepSchedulePlan,
        VerifiedRemoteSlabGrant,
        Box<dyn ServingAttentionBackend>,
        Box<dyn ServingTransportPort>,
    )> = None;
    ServeEnumCatalogInfo {
        msa2_offload_block_tokens: MSA2_OFFLOAD_BLOCK_TOKENS as u32,
        msa2_offload_head_dim: MSA2_OFFLOAD_HEAD_DIM as u32,
        msa2_offload_page_bytes: MSA2_OFFLOAD_PAGE_BYTES as u32,
        kv_quant_kinds: vec![
            format!("{:?}", KvQuantKind::UnquantizedDense),
            format!("{:?}", KvQuantKind::Fp8E4M3Fn),
            format!("{:?}", KvQuantKind::Fp8E5M2),
            format!("{:?}", KvQuantKind::Fp8E4M3Fnuz),
            format!("{:?}", KvQuantKind::Int4SymmetricGroup),
            format!("{:?}", KvQuantKind::Int4AsymmetricGroup),
            format!("{:?}", KvQuantKind::MlaCompressedLatent),
        ],
        page_lease_kinds: vec![
            format!("{:?}", PageLeaseKind::DmaRead),
            format!("{:?}", PageLeaseKind::DmaWrite),
            format!("{:?}", PageLeaseKind::HostSwapDma),
        ],
        wait_outcomes: vec![
            format!("{:?}", WaitOutcome::Signaled),
            format!("{:?}", WaitOutcome::TimedOut),
        ],
    }
}
