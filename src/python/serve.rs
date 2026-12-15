//! Layer 5 (`synop-serve`) PyO3 bindings exposed as `synop._core.serve`:
//! - Batch-invariant stateless Philox sampler (`SamplingParams`, `StatelessTokenSampler`, `StopCriteriaEvaluator`)
//! - Paged KV-cache pool & 4-tuple isolated `PrefixRadixCache` (`KvBlockQuantDesc`, `PagedKvPool`, `PrefixRadixCache`)
//! - Lock-free 256-bucket HDR latency histogram (`LockFreeHdrHistogram`) & `TokenBudgetPlanner`

use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_dtype::{BitPackedWord, PhiloxKey};
use synop_hal::DeviceHandle;
use synop_model::{
    ActionSafetyBounds, ModalityHash, ModelExecutor, NetRole, SsmRecurrentState, StateSlotId,
};
use synop_nn::{DiscreteDiffusionScheduler, Embedding, NoiseFlowScheduler, SplitMix64};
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

use super::model::{
    PyAdapterBank, PyBoundModelRuntime, PyModelStateContainer, PyWeightBank,
};
use super::{cpu_ctx, PyTensor};

fn serve_err(e: ServeError) -> PyErr {
    match e {
        ServeError::InvalidConfig { .. }
        | ServeError::InvalidSamplingParams(_)
        | ServeError::InvalidKvQuantSpec(_)
        | ServeError::PrefixIsolationMismatch(_) => PyValueError::new_err(format!("{e:?}")),
        _ => PyRuntimeError::new_err(format!("{e:?}")),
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

fn parse_mm_hash(raw: Option<&[u8]>) -> PyResult<ModalityHash> {
    let Some(bytes) = raw else {
        return Ok(ModalityHash::NONE);
    };
    if bytes.len() != 32 {
        return Err(PyValueError::new_err(
            "mm_hash must be exactly 32 bytes (BLAKE2b-256 digest)",
        ));
    }
    let mut digest = [0u8; 32];
    digest.copy_from_slice(bytes);
    Ok(ModalityHash { digest })
}

// ============================================================================
// Sampling & Decode (`SamplingParams`, `StatelessTokenSampler`, `StopCriteriaEvaluator`)
// ============================================================================

#[pyclass(name = "SamplingParams", frozen)]
#[derive(Clone, Copy)]
pub struct PySamplingParams {
    inner: SamplingParams,
}

#[pymethods]
impl PySamplingParams {
    #[staticmethod]
    fn greedy(max_new_tokens: u32) -> PyResult<Self> {
        let sp = SamplingParams::greedy(max_new_tokens);
        sp.validate().map_err(serve_err)?;
        Ok(Self { inner: sp })
    }

    #[staticmethod]
    #[pyo3(signature = (seed=42, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=64, min_p=0.0, repetition_penalty=1.0))]
    fn stochastic(
        seed: u64,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        max_new_tokens: u32,
        min_p: f32,
        repetition_penalty: f32,
    ) -> PyResult<Self> {
        let mut sp = SamplingParams::stochastic(seed, temperature, top_k, top_p, max_new_tokens);
        sp.min_p = min_p;
        sp.repetition_penalty = repetition_penalty;
        sp.validate().map_err(serve_err)?;
        Ok(Self { inner: sp })
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }
    #[getter]
    fn temperature(&self) -> f32 {
        self.inner.temperature
    }
    #[getter]
    fn top_k(&self) -> u32 {
        self.inner.top_k
    }
    #[getter]
    fn top_p(&self) -> f32 {
        self.inner.top_p
    }
    #[getter]
    fn max_new_tokens(&self) -> u32 {
        self.inner.max_new_tokens
    }
    #[getter]
    fn is_greedy(&self) -> bool {
        self.inner.is_greedy()
    }
}

#[pyclass(name = "StopCriteriaEvaluator")]
pub struct PyStopCriteriaEvaluator {
    inner: StopCriteriaEvaluator,
}

#[pymethods]
impl PyStopCriteriaEvaluator {
    #[new]
    #[pyo3(signature = (eos_token_ids, max_new_tokens, min_new_tokens=0, stop_sequences=None))]
    fn new(
        eos_token_ids: Vec<u32>,
        max_new_tokens: u32,
        min_new_tokens: u32,
        stop_sequences: Option<Vec<Vec<u32>>>,
    ) -> Self {
        let mut inner = StopCriteriaEvaluator::new(&eos_token_ids, max_new_tokens, min_new_tokens);
        if let Some(seqs) = stop_sequences {
            inner.stop_token_sequences = seqs;
        }
        Self { inner }
    }

    #[pyo3(signature = (prev_generated, new_token, new_generated_len, grammar_accept=false))]
    fn evaluate(
        &self,
        prev_generated: Vec<u32>,
        new_token: u32,
        new_generated_len: u32,
        grammar_accept: bool,
    ) -> &'static str {
        stop_reason_name(self.inner.evaluate(
            &prev_generated,
            new_token,
            new_generated_len,
            grammar_accept,
        ))
    }
}

#[pyclass(name = "StatelessTokenSampler")]
pub struct PyStatelessTokenSampler {
    inner: StatelessTokenSampler,
}

#[pymethods]
impl PyStatelessTokenSampler {
    #[new]
    #[pyo3(signature = (seed=42))]
    fn new(seed: u64) -> Self {
        let key = PhiloxKey::from_u64(seed, 0);
        let chain = LogitProcessorChain::new();
        Self {
            inner: StatelessTokenSampler::new(key, chain),
        }
    }

    #[pyo3(signature = (logits, params, seq_id=1, step_index=0, generated_len=0, prev_cum_logprob=0.0, history_tokens=None, eos_token_ids=None))]
    #[allow(clippy::too_many_arguments)]
    fn sample_step<'py>(
        &self,
        py: Python<'py>,
        mut logits: Vec<f32>,
        params: &PySamplingParams,
        seq_id: u64,
        step_index: u64,
        generated_len: u32,
        prev_cum_logprob: f32,
        history_tokens: Option<Vec<u32>>,
        eos_token_ids: Option<Vec<u32>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
        let hist = history_tokens.unwrap_or_default();
        let eos = eos_token_ids.unwrap_or_default();
        let stop = StopCriteriaEvaluator::new(&eos, params.inner.max_new_tokens, params.inner.min_new_tokens);
        let out = self
            .inner
            .sample_host_step(
                sid,
                step_index,
                generated_len,
                prev_cum_logprob,
                &hist,
                &params.inner,
                None,
                &stop,
                &mut logits,
            )
            .map_err(serve_err)?;
        let reason = StopReason::from_u8(out.stop_reason_tag).unwrap_or(StopReason::NotStopped);
        let d = PyDict::new(py);
        d.set_item("token_id", out.token_id)?;
        d.set_item("logprob", out.logprob)?;
        d.set_item("cumulative_logprob", out.cumulative_logprob)?;
        d.set_item("generated_len", out.generated_len)?;
        d.set_item("stop_reason", stop_reason_name(reason))?;
        Ok(d)
    }
}

// ============================================================================
// Paged KV Pool & Collision-Proof 4-Tuple PrefixRadixCache
// ============================================================================

#[pyclass(name = "KvBlockQuantDesc", frozen)]
#[derive(Clone, Copy)]
pub struct PyKvBlockQuantDesc {
    inner: KvBlockQuantDesc,
}

#[pymethods]
impl PyKvBlockQuantDesc {
    #[staticmethod]
    fn dense_f32(
        page_size_tokens: u32,
        num_kv_heads: u32,
        head_dim: u32,
        num_layers: u32,
    ) -> PyResult<Self> {
        let inner =
            KvBlockQuantDesc::dense_f32(page_size_tokens, num_kv_heads, head_dim, num_layers)
                .map_err(serve_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn block_bytes(&self) -> u64 {
        self.inner.block_bytes
    }
    #[getter]
    fn page_size_tokens(&self) -> u32 {
        self.inner.page_size_tokens
    }
    #[getter]
    fn quant_fingerprint(&self) -> u32 {
        self.inner.quant_fingerprint()
    }
}

#[pyclass(name = "PagedKvPool")]
pub struct PyPagedKvPool {
    inner: Arc<PagedKvPool>,
}

#[pymethods]
impl PyPagedKvPool {
    #[new]
    fn new(quant_desc: &PyKvBlockQuantDesc, total_blocks: u32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let dev: DeviceHandle = ctx.device().handle();
        let inner = PagedKvPool::new(dev, quant_desc.inner, total_blocks).map_err(serve_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn total_blocks(&self) -> u32 {
        self.inner.total_blocks()
    }
    #[getter]
    fn free_blocks(&self) -> u32 {
        self.inner.free_blocks()
    }
    #[getter]
    fn pinned_blocks(&self) -> u32 {
        self.inner.pinned_blocks()
    }
}

#[pyclass(name = "PrefixRadixCache")]
pub struct PyPrefixRadixCache {
    pool: Arc<PagedKvPool>,
    inner: Arc<PrefixRadixCache>,
    page_size_tokens: u32,
}

#[pymethods]
impl PyPrefixRadixCache {
    #[new]
    fn new(
        pool: &PyPagedKvPool,
        quant_desc: &PyKvBlockQuantDesc,
        max_cached_pages: u32,
    ) -> PyResult<Self> {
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

    /// Allocates blocks from the pool and commits full pages of `prompt_tokens` under
    /// `(tokens, adapter_slot_id, mm_hash, quant_fingerprint)`.
    #[pyo3(signature = (prompt_tokens, adapter_slot_id=0, mm_hash=None))]
    fn insert_prompt_pages(
        &self,
        prompt_tokens: Vec<u32>,
        adapter_slot_id: u64,
        mm_hash: Option<&[u8]>,
    ) -> PyResult<u64> {
        let mh = parse_mm_hash(mm_hash)?;
        let full_pages = prompt_tokens.len() / (self.page_size_tokens as usize);
        let mut leases = Vec::with_capacity(full_pages);
        for _ in 0..full_pages {
            leases.push(self.pool.alloc_block().map_err(serve_err)?);
        }
        self.inner
            .insert_committed_prefix(&prompt_tokens, adapter_slot_id, mh, &leases)
            .map_err(serve_err)
    }

    #[pyo3(signature = (prompt_tokens, adapter_slot_id=0, mm_hash=None))]
    fn match_prefix<'py>(
        &self,
        py: Python<'py>,
        prompt_tokens: Vec<u32>,
        adapter_slot_id: u64,
        mm_hash: Option<&[u8]>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mh = parse_mm_hash(mm_hash)?;
        let res = self
            .inner
            .match_prefix_and_fork(&prompt_tokens, adapter_slot_id, mh, false)
            .map_err(serve_err)?;
        let d = PyDict::new(py);
        d.set_item("matched_pages", res.matched_pages)?;
        d.set_item("matched_tokens", res.matched_tokens)?;
        d.set_item("remaining_token_offset", res.remaining_token_offset)?;
        d.set_item("recompute_saved_tokens", res.recompute_saved_tokens)?;
        Ok(d)
    }

    fn metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = self.inner.metrics_snapshot();
        let d = PyDict::new(py);
        d.set_item("lookup_total", m.lookup_total)?;
        d.set_item("hit_tokens_total", m.hit_tokens_total)?;
        d.set_item("miss_tokens_total", m.miss_tokens_total)?;
        d.set_item("token_hit_ratio", m.token_hit_ratio())?;
        d.set_item("cached_pages_current", m.cached_pages_current)?;
        d.set_item("evicted_pages_total", m.evicted_pages_total)?;
        Ok(d)
    }
}

// ============================================================================
// Telemetry (`LockFreeHdrHistogram`) & Planner (`TokenBudgetPlanner`)
// ============================================================================

#[pyclass(name = "LockFreeHdrHistogram")]
pub struct PyLockFreeHdrHistogram {
    inner: LockFreeHdrHistogram,
}

#[pymethods]
impl PyLockFreeHdrHistogram {
    #[new]
    fn new() -> Self {
        Self {
            inner: LockFreeHdrHistogram::new(),
        }
    }

    fn record_us(&self, latency_us: u64) {
        self.inner.record_us(latency_us);
    }

    #[getter]
    fn count(&self) -> u64 {
        self.inner.count()
    }

    #[getter]
    fn mean_us(&self) -> f64 {
        self.inner.mean_us()
    }

    fn min_max_us(&self) -> (u64, u64) {
        self.inner.min_max_us()
    }

    fn percentile_us(&self, quantile: f64) -> u64 {
        self.inner.percentile_us(quantile)
    }
}

#[pyclass(name = "TokenBudgetPlanner", frozen)]
#[derive(Clone, Copy)]
pub struct PyTokenBudgetPlanner {
    inner: TokenBudgetPlanner,
}

#[pymethods]
impl PyTokenBudgetPlanner {
    #[staticmethod]
    fn default_planner() -> Self {
        Self {
            inner: TokenBudgetPlanner::default(),
        }
    }

    #[getter]
    fn step_token_budget(&self) -> u32 {
        self.inner.step_token_budget
    }
    #[getter]
    fn max_prefill_chunk_tokens(&self) -> u32 {
        self.inner.max_prefill_chunk_tokens
    }
    #[getter]
    fn max_running_seqs(&self) -> u32 {
        self.inner.max_running_seqs
    }
    #[getter]
    fn kv_page_size(&self) -> u32 {
        self.inner.kv_page_size
    }
}

#[pyclass(name = "LogitProcessorChain")]
pub struct PyLogitProcessorChain {
    inner: LogitProcessorChain,
}

#[pymethods]
impl PyLogitProcessorChain {
    #[new]
    fn new() -> Self {
        Self { inner: LogitProcessorChain::new() }
    }

    fn add_no_repeat_ngram(&mut self, ngram_size: usize) {
        self.inner.push_stage(Box::new(NoRepeatNGramLogitsProcessor { ngram_size }));
    }

    #[pyo3(signature = (mass=0.9, min_tokens_to_keep=1))]
    fn add_typical_warper(&mut self, mass: f32, min_tokens_to_keep: usize) {
        self.inner.push_warper(Box::new(TypicalLogitsWarper { mass, min_tokens_to_keep }));
    }

    #[pyo3(signature = (epsilon=3e-4, min_tokens_to_keep=1))]
    fn add_eta_warper(&mut self, epsilon: f32, min_tokens_to_keep: usize) {
        self.inner.push_warper(Box::new(EtaLogitsWarper { epsilon, min_tokens_to_keep }));
    }

    #[pyo3(signature = (epsilon=3e-4, min_tokens_to_keep=1))]
    fn add_epsilon_warper(&mut self, epsilon: f32, min_tokens_to_keep: usize) {
        self.inner.push_warper(Box::new(EpsilonLogitsWarper { epsilon, min_tokens_to_keep }));
    }
}

#[pyfunction]
#[pyo3(signature = (logits, history_tokens, ngram_size))]
fn apply_no_repeat_ngram(
    mut logits: Vec<f32>,
    history_tokens: Vec<u32>,
    ngram_size: usize,
) -> PyResult<Vec<f32>> {
    let proc = NoRepeatNGramLogitsProcessor { ngram_size };
    let sid = SeqId::new(1).unwrap();
    let sp = SamplingParams::greedy(8);
    proc.apply_host_logits(sid, &history_tokens, &sp, &mut logits)
        .map_err(serve_err)?;
    Ok(logits)
}

#[pyclass(name = "ByteVocabDetokenizer")]
pub struct PyByteVocabDetokenizer {
    inner: ByteVocabDetokenizer,
    pending_utf8: Vec<u8>,
    prev_tokens: Vec<u32>,
}

#[pymethods]
impl PyByteVocabDetokenizer {
    #[new]
    #[pyo3(signature = (vocab_bytes, special_ids=vec![]))]
    fn new(vocab_bytes: Vec<Vec<u8>>, special_ids: Vec<u32>) -> Self {
        Self {
            inner: ByteVocabDetokenizer::new(vocab_bytes, special_ids),
            pending_utf8: Vec::new(),
            prev_tokens: Vec::new(),
        }
    }

    fn push_token(&mut self, token_id: u32) -> PyResult<String> {
        let mut out = String::new();
        self.inner
            .decode_delta(&self.prev_tokens, token_id, &mut self.pending_utf8, &mut out)
            .map_err(serve_err)?;
        self.prev_tokens.push(token_id);
        Ok(out)
    }

    fn flush(&mut self) -> PyResult<String> {
        let mut out = String::new();
        self.inner
            .flush_pending(&mut self.pending_utf8, &mut out)
            .map_err(serve_err)?;
        Ok(out)
    }
}

#[pyclass(name = "AdmissionGovernanceController")]
pub struct PyAdmissionGovernanceController {
    inner: Arc<AdmissionGovernanceController>,
}

#[pymethods]
impl PyAdmissionGovernanceController {
    #[new]
    #[pyo3(signature = (max_concurrent=64, max_queued=256, max_kv_util_reject=0.95))]
    fn new(max_concurrent: u32, max_queued: u32, max_kv_util_reject: f32) -> PyResult<Self> {
        let def = TenantSlaPolicy::default_policy(0);
        let inner = AdmissionGovernanceController::new(
            def,
            max_concurrent,
            max_queued,
            max_kv_util_reject,
        )
        .map_err(serve_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (tenant_id, max_in_flight_reqs=16, fair_share_weight=100, priority_tier=1))]
    fn set_tenant_policy(
        &self,
        tenant_id: u64,
        max_in_flight_reqs: u32,
        fair_share_weight: u16,
        priority_tier: u8,
    ) -> PyResult<()> {
        let mut pol = TenantSlaPolicy::default_policy(tenant_id);
        pol.max_in_flight_reqs = max_in_flight_reqs;
        pol.fair_share_weight = fair_share_weight;
        pol.priority_tier = priority_tier;
        self.inner.set_tenant_policy(pol).map_err(serve_err)
    }

    fn check_and_reserve(
        &self,
        tenant_id: u64,
        est_kv_pages: u32,
        cur_kv_util: f32,
        cur_queued: u32,
    ) -> PyResult<u32> {
        let pol = self
            .inner
            .check_and_reserve_admission(tenant_id, est_kv_pages, cur_kv_util, cur_queued)
            .map_err(serve_err)?;
        Ok(pol.max_in_flight_reqs)
    }

    fn release(&self, tenant_id: u64, rel_kv_pages: u32, gen_tokens: u64) {
        self.inner.release_admission(tenant_id, rel_kv_pages, gen_tokens);
    }

    fn fairness_priority_score(&self, tenant_id: u64, wait_us: u64) -> u64 {
        self.inner.fairness_priority_score(tenant_id, wait_us)
    }
}

#[pyclass(name = "OffloadedSparseKvPrefetcher")]
pub struct PyOffloadedSparseKvPrefetcher {
    inner: OffloadedSparseKvPrefetcher,
}

#[pymethods]
impl PyOffloadedSparseKvPrefetcher {
    #[new]
    #[pyo3(signature = (block_tokens=16, head_dim=64, hbm_cache_capacity_pages=16))]
    fn new(block_tokens: usize, head_dim: usize, hbm_cache_capacity_pages: usize) -> Self {
        Self {
            inner: OffloadedSparseKvPrefetcher::new(block_tokens, head_dim, hbm_cache_capacity_pages),
        }
    }

    fn offload_block(&mut self, layer_idx: u16, block_id: u32, values: Vec<f32>) -> PyResult<usize> {
        self.inner
            .offload_block_from_f32(layer_idx, block_id, &values)
            .map_err(serve_err)
    }

    fn schedule_lookahead_prefetch(
        &mut self,
        target_layer: u16,
        block_ids: Vec<u32>,
    ) -> PyResult<usize> {
        let ctx = cpu_ctx()?;
        self.inner
            .schedule_lookahead_prefetch(&ctx, target_layer, &block_ids)
            .map_err(serve_err)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("stored_host_pages", s.stored_host_pages)?;
        d.set_item("total_host_bytes", s.total_host_bytes)?;
        d.set_item("prefetch_requests", s.prefetch_requests)?;
        d.set_item("hbm_cache_hits", s.hbm_cache_hits)?;
        d.set_item("hbm_cache_misses", s.hbm_cache_misses)?;
        Ok(d)
    }
}

#[pyclass(name = "KvCacheManager")]
pub struct PyKvCacheManager {
    inner: Arc<KvCacheManager>,
}

#[pymethods]
impl PyKvCacheManager {
    #[new]
    fn new(pool: &PyPagedKvPool, quant_desc: &PyKvBlockQuantDesc) -> PyResult<Self> {
        let inner = KvCacheManager::new(
            pool.inner.device(),
            quant_desc.inner,
            Arc::clone(&pool.inner),
        )
        .map_err(serve_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn free_pages(&self) -> u32 { self.inner.free_pages() }
    #[getter]
    fn used_pages(&self) -> u32 { self.inner.used_pages() }
    #[getter]
    fn pinned_pages(&self) -> u32 { self.inner.pinned_pages() }

    fn allocate_sequence(&self, req_id: u64, seq_id: u64, initial_pages: u32) -> PyResult<()> {
        let rid = RequestId::new(req_id).ok_or_else(|| PyValueError::new_err("req_id must be > 0"))?;
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
        self.inner.allocate_sequence(rid, sid, initial_pages).map_err(serve_err)
    }

    fn set_sequence_token_len(&self, seq_id: u64, token_len: u32) -> PyResult<()> {
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
        self.inner.set_sequence_token_len(sid, token_len).map_err(serve_err)
    }

    fn write_page_tensors(
        &self,
        seq_id: u64,
        logical_page_idx: usize,
        k_page: &PyTensor,
        v_page: &PyTensor,
    ) -> PyResult<u32> {
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
        let bid = self
            .inner
            .write_page_tensors(sid, logical_page_idx, k_page.inner.clone(), v_page.inner.clone())
            .map_err(serve_err)?;
        Ok(bid.0)
    }

    fn read_page_tensors(
        &self,
        seq_id: u64,
        logical_page_idx: usize,
    ) -> PyResult<Option<(PyTensor, PyTensor)>> {
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
        let pair = self
            .inner
            .read_page_tensors(sid, logical_page_idx)
            .map_err(serve_err)?;
        Ok(pair.map(|(k, v)| (PyTensor { inner: k }, PyTensor { inner: v })))
    }

    fn rewind_sequence_pages<'py>(
        &self,
        py: Python<'py>,
        seq_id: u64,
        new_token_len: u32,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
        let rec = self
            .inner
            .rewind_sequence_pages(sid, new_token_len)
            .map_err(serve_err)?;
        let d = PyDict::new(py);
        d.set_item("previous_token_len", rec.previous_token_len)?;
        d.set_item("committed_token_len", rec.committed_token_len)?;
        d.set_item("reclaimed_immediately_pages", rec.reclaimed_immediately_pages)?;
        d.set_item("deferred_pinned_pages", rec.deferred_pinned_pages)?;
        d.set_item("reclaimed_bytes", rec.reclaimed_bytes)?;
        d.set_item("freed_pages", rec.reclaimed_immediately_pages)?;
        Ok(d)
    }

    fn free_sequence(&self, seq_id: u64) -> PyResult<usize> {
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
        self.inner.free_sequence(sid).map_err(serve_err)
    }
}

#[pyclass(name = "GrammarBitmaskFsm", frozen)]
pub struct PyGrammarBitmaskFsm {
    inner: GrammarBitmaskFsm,
}

#[pymethods]
impl PyGrammarBitmaskFsm {
    /// Builds a single-state vocabulary-allowlist bitmask FSM for constrained decoding.
    #[staticmethod]
    fn from_allowed_tokens(vocab_size: u32, allowed_tokens: Vec<u32>) -> PyResult<Self> {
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

    #[pyo3(signature = (logits, state_id=0, seq_id=1))]
    fn apply_mask(&self, mut logits: Vec<f32>, state_id: u32, seq_id: u64) -> PyResult<(Vec<f32>, u32)> {
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
        let allowed_cnt = self
            .inner
            .apply_mask_to_logits(sid, state_id, &mut logits)
            .map_err(serve_err)?;
        Ok((logits, allowed_cnt))
    }
}

#[pyclass(name = "ContinuousBatchScheduler")]
pub struct PyContinuousBatchScheduler {
    queue: Arc<EngineCoreQueue>,
    inner: Arc<ContinuousBatchScheduler>,
}

#[pymethods]
impl PyContinuousBatchScheduler {
    #[new]
    #[pyo3(signature = (planner=None, max_queue_depth=256, default_tenant_quota=64))]
    fn new(
        planner: Option<&PyTokenBudgetPlanner>,
        max_queue_depth: usize,
        default_tenant_quota: u32,
    ) -> PyResult<Self> {
        let wake = Arc::new(AsyncWakeHandle::new());
        let queue = EngineCoreQueue::new(max_queue_depth, default_tenant_quota, wake)
            .map_err(serve_err)?;
        let p = planner.map(|x| x.inner).unwrap_or_default();
        let inner = ContinuousBatchScheduler::new(p, Arc::clone(&queue)).map_err(serve_err)?;
        Ok(Self { queue, inner })
    }

    #[pyo3(signature = (prompt_tokens, max_new_tokens=16, tenant_id=1, priority=1))]
    fn submit_request(
        &self,
        prompt_tokens: Vec<u32>,
        max_new_tokens: u32,
        tenant_id: u32,
        priority: u8,
    ) -> PyResult<(u64, u64)> {
        let (req_id, seq_id) = self.queue.alloc_request_and_seq_id();
        let req = AdmissionRequest {
            req_id,
            seq_id,
            tenant_id,
            priority,
            prompt_tokens: Arc::from(prompt_tokens),
            max_new_tokens,
            adapter_slot_id: None,
            mm_hash: ModalityHash::NONE,
            disagg_peer_id: None,
            total_kv_layers: 0,
            arrival_ns: ContinuousBatchScheduler::now_ns(),
            requires_hybrid_state: false,
            has_guided_grammar: false,
        };
        self.queue.submit(req).map_err(serve_err)?;
        Ok((req_id.raw(), seq_id.raw()))
    }

    #[pyo3(signature = (available_kv_pages=64, available_host_swap_pages=64, available_state_slots=64))]
    fn plan_next_step<'py>(
        &self,
        py: Python<'py>,
        available_kv_pages: u32,
        available_host_swap_pages: u32,
        available_state_slots: u32,
    ) -> PyResult<Bound<'py, PyDict>> {
        let plan = self
            .inner
            .plan_next_step(available_kv_pages, available_host_swap_pages, available_state_slots)
            .map_err(serve_err)?;
        let d = PyDict::new(py);
        d.set_item("is_empty", plan.is_empty())?;
        d.set_item("active_seq_count", plan.active_seq_count())?;
        d.set_item("prefill_chunks", plan.prefill_chunks.len())?;
        d.set_item("decode_seqs", plan.decode_seqs.len())?;
        d.set_item("symbolic_step_dims", plan.symbolic_step_dims())?;
        Ok(d)
    }

    fn commit_step_progress(
        &self,
        seq_id: u64,
        prompt_tokens_advanced: u32,
        decode_tokens_added: u32,
        allocated_kv_pages: u32,
        finished: bool,
    ) -> PyResult<()> {
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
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

    #[getter]
    fn active_sequence_count(&self) -> usize {
        self.inner.active_sequence_count()
    }
}

#[pyfunction]
fn monotonic_now_ns() -> u64 {
    rust_monotonic_now_ns()
}

#[pyclass(name = "DecodeGraphBucketRunner")]
pub struct PyDecodeGraphBucketRunner {
    inner: DecodeGraphBucketRunner,
}

#[pymethods]
impl PyDecodeGraphBucketRunner {
    #[new]
    #[pyo3(signature = (buckets=None))]
    fn new(buckets: Option<Vec<usize>>) -> PyResult<Self> {
        let inner = match buckets {
            Some(b) => DecodeGraphBucketRunner::new(b).map_err(serve_err)?,
            None => DecodeGraphBucketRunner::default(),
        };
        Ok(Self { inner })
    }

    fn select_bucket(&self, actual_batch: usize) -> Option<usize> {
        self.inner.select_bucket(actual_batch)
    }

    fn mark_captured(&self, bucket: usize) -> PyResult<()> {
        self.inner.mark_captured(bucket).map_err(serve_err)
    }

    fn snapshot_stats<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let stats: Vec<DecodeBucketStats> = self.inner.snapshot_stats();
        let mut out = Vec::with_capacity(stats.len());
        for s in stats {
            let d = PyDict::new(py);
            d.set_item("bucket_size", s.bucket_size)?;
            d.set_item("captured", s.captured)?;
            d.set_item("replay_count", s.replay_count)?;
            d.set_item("eager_fallback_count", s.eager_fallback_count)?;
            out.push(d);
        }
        Ok(out)
    }
}

#[pyclass(name = "StateSlotHandle", frozen)]
#[derive(Clone, Copy)]
pub struct PyStateSlotHandle {
    inner: StateSlotHandle,
}

#[pymethods]
impl PyStateSlotHandle {
    #[getter]
    fn slot_index(&self) -> u32 { self.inner.slot_index }
    #[getter]
    fn generation(&self) -> u16 { self.inner.generation }
}

#[pyclass(name = "PagedStatePool")]
pub struct PyPagedStatePool {
    inner: Arc<PagedStatePool>,
}

#[pymethods]
impl PyPagedStatePool {
    #[new]
    fn new(max_slots: u32) -> PyResult<Self> {
        let dev = cpu_ctx()?.device().handle();
        let inner = PagedStatePool::new(dev, max_slots).map_err(serve_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn available_slots(&self) -> u32 {
        self.inner.available_slots()
    }

    fn allocate_ssm_slot(
        &self,
        seq_id: u64,
        state: &PyTensor,
        seq_pos: u64,
    ) -> PyResult<PyStateSlotHandle> {
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
        let mut ssm = SsmRecurrentState::new(state.inner.clone(), None)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        ssm.step_index = seq_pos;
        let hs = HybridSequenceState::Ssm {
            kind: RecurrentStateKind::SsmMambaSsd,
            layer_idx: 0,
            slot_id: StateSlotId::new(1).unwrap(),
            state: Arc::new(ssm),
        };
        let handle = self.inner.allocate_slot(sid, hs).map_err(serve_err)?;
        Ok(PyStateSlotHandle { inner: handle })
    }

    #[pyo3(signature = (handle, reason_flags=0))]
    fn create_cow_snapshot(&self, handle: &PyStateSlotHandle, reason_flags: u8) -> PyResult<u64> {
        let tok: StateSnapshotToken = self
            .inner
            .create_cow_snapshot(handle.inner, reason_flags)
            .map_err(serve_err)?;
        Ok(tok.snapshot_id)
    }

    fn free_slot(&self, handle: &PyStateSlotHandle) -> PyResult<()> {
        self.inner.free_slot(handle.inner).map_err(serve_err)
    }
}

#[pyclass(name = "OnlineSequenceStateTable")]
pub struct PyOnlineSequenceStateTable {
    inner: Arc<OnlineSequenceStateTable>,
}

#[pymethods]
impl PyOnlineSequenceStateTable {
    #[new]
    fn new(pool: &PyPagedStatePool) -> Self {
        Self {
            inner: OnlineSequenceStateTable::new(Arc::clone(&pool.inner)),
        }
    }

    fn register_sequence(
        &self,
        req_id: u64,
        seq_id: u64,
        state: &PyTensor,
        seq_pos: u64,
    ) -> PyResult<()> {
        let rid = RequestId::new(req_id).ok_or_else(|| PyValueError::new_err("req_id must be > 0"))?;
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
        let mut ssm = SsmRecurrentState::new(state.inner.clone(), None)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        ssm.step_index = seq_pos;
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

    fn remove_sequence(&self, seq_id: u64) -> PyResult<()> {
        let sid = SeqId::new(seq_id).ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
        self.inner.remove_sequence(sid).map_err(serve_err)
    }
}

#[pyclass(name = "PreemptionCoordinator", frozen)]
pub struct PyPreemptionCoordinator {
    inner: PreemptionCoordinator,
}

#[pymethods]
impl PyPreemptionCoordinator {
    #[new]
    #[pyo3(signature = (policy="adaptive", swap_recompute_token_threshold=512, watermark_pages=4))]
    fn new(
        policy: &str,
        swap_recompute_token_threshold: u32,
        watermark_pages: u32,
    ) -> PyResult<Self> {
        let pol = match policy.to_ascii_lowercase().as_str() {
            "recompute" => PreemptionPolicy::Recompute,
            "swap" | "swap_to_host_pinned" => PreemptionPolicy::SwapToHostPinned,
            "adaptive" | "adaptive_recompute_or_swap" => PreemptionPolicy::AdaptiveRecomputeOrSwap,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown PreemptionPolicy '{other}' (expected recompute/swap/adaptive)"
                )))
            }
        };
        Ok(Self {
            inner: PreemptionCoordinator::new(pol, swap_recompute_token_threshold, watermark_pages),
        })
    }

    fn plan_preemptions<'py>(
        &self,
        py: Python<'py>,
        candidates: Vec<(u64, u8, u64, u32, u32, bool)>,
        deficit_pages: u32,
        host_swap_pages_avail: u32,
    ) -> PyResult<(Vec<Bound<'py, PyDict>>, u32)> {
        let mut cands = Vec::with_capacity(candidates.len());
        for (seq_raw, priority, arrival_ns, computed_tokens, kv_pages, is_dma_pinned) in candidates {
            let sid = SeqId::new(seq_raw)
                .ok_or_else(|| PyValueError::new_err("seq_id must be > 0"))?;
            cands.push(PreemptionCandidate {
                seq_id: sid,
                priority,
                arrival_ns,
                computed_tokens,
                kv_pages,
                is_dma_pinned,
            });
        }
        let (actions, reclaimed) =
            self.inner
                .plan_preemptions(&cands, deficit_pages, host_swap_pages_avail);
        let py_actions: Vec<Bound<'py, PyDict>> = actions
            .into_iter()
            .map(|a: PreemptionActionItem| {
                let d = PyDict::new(py);
                d.set_item("seq_id", a.seq_id.raw())?;
                d.set_item("policy", format!("{:?}", a.policy))?;
                Ok(d)
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok((py_actions, reclaimed))
    }
}

#[pyclass(name = "LiveTelemetrySidecar")]
pub struct PyLiveTelemetrySidecar {
    inner: Arc<LiveTelemetrySidecar>,
}

#[pymethods]
impl PyLiveTelemetrySidecar {
    #[new]
    #[pyo3(signature = (seed=42, sampling_rate_ppm=1000000))]
    fn new(seed: u64, sampling_rate_ppm: u32) -> PyResult<Self> {
        let mut cfg = TelemetryConfig::default_with_key(PhiloxKey::from_seed_domain(seed, 0));
        cfg.sampling_rate_ppm = sampling_rate_ppm;
        let inner = LiveTelemetrySidecar::new(cfg).map_err(serve_err)?;
        Ok(Self { inner })
    }

    fn record_ttft_us(&self, us: u64) { self.inner.record_ttft_us(us); }
    fn record_tpot_us(&self, us: u64) { self.inner.record_tpot_us(us); }
    fn record_queue_wait_us(&self, us: u64) { self.inner.record_queue_wait_us(us); }
    fn record_kv_pages(&self, used: u32, total: u32) { self.inner.record_kv_pages(used, total); }
    fn record_prefix_lookup(&self, hit: u64, total: u64) { self.inner.record_prefix_lookup(hit, total); }
    fn record_spec_verify(&self, acc: u64, prop: u64) { self.inner.record_spec_verify(acc, prop); }

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s: ServingSloSnapshot = self.inner.snapshot();
        let d = PyDict::new(py);
        d.set_item("captured_at_ns", s.captured_at_ns)?;
        d.set_item("ttft_p50_us", s.ttft_p50_us)?;
        d.set_item("ttft_p99_us", s.ttft_p99_us)?;
        d.set_item("tpot_p50_us", s.tpot_p50_us)?;
        d.set_item("tpot_p99_us", s.tpot_p99_us)?;
        d.set_item("kv_used_pages", s.kv_used_pages)?;
        d.set_item("kv_total_pages", s.kv_total_pages)?;
        d.set_item("kv_utilization_ratio", s.kv_utilization_ratio)?;
        d.set_item("prefix_hit_rate", s.prefix_hit_rate)?;
        d.set_item("spec_accepted_tokens", s.spec_accepted_tokens)?;
        Ok(d)
    }
}

#[pyclass(name = "DisaggConfig", frozen)]
#[derive(Clone)]
pub struct PyDisaggConfig {
    inner: DisaggConfig,
}

#[pymethods]
impl PyDisaggConfig {
    #[new]
    #[pyo3(signature = (role="hybrid", local_peer_id=1, enable_layerwise_pipeline=true))]
    fn new(role: &str, local_peer_id: u32, enable_layerwise_pipeline: bool) -> PyResult<Self> {
        let r = match role.to_ascii_lowercase().as_str() {
            "hybrid" | "monolithic" => DisaggRole::Hybrid,
            "prefill" | "prefill_worker" => DisaggRole::Prefill,
            "decode" | "decode_worker" => DisaggRole::Decode,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown DisaggRole '{other}' (expected hybrid/prefill/decode)"
                )))
            }
        };
        let _ = PipelineRegistry::new();
        Ok(Self {
            inner: DisaggConfig {
                role: r,
                local_peer_id,
                transfer_timeout_ms: DisaggConfig::DEFAULT_TRANSFER_TIMEOUT_MS,
                cq_wait_timeout_ms: 1_000,
                max_spans_per_wr: 8,
                enable_layerwise_pipeline,
                enable_nvlink_fast_path: true,
                hmac_key: [0u8; 32],
            },
        })
    }

    #[getter]
    fn role(&self) -> String { format!("{:?}", self.inner.role) }
    #[getter]
    fn local_peer_id(&self) -> u32 { self.inner.local_peer_id }
    #[getter]
    fn enable_layerwise_pipeline(&self) -> bool { self.inner.enable_layerwise_pipeline }
}

#[pyclass(name = "InProcessKvTransferBackend")]
pub struct PyInProcessKvTransferBackend {
    inner: Arc<InProcessKvTransferBackend>,
}

#[pymethods]
impl PyInProcessKvTransferBackend {
    #[new]
    fn new(src_pool: &PyPagedKvPool) -> Self {
        Self {
            inner: InProcessKvTransferBackend::new(
                Arc::clone(&src_pool.inner),
                KvTransportKind::NvlinkIpcP2p,
            ),
        }
    }

    fn register_peer_pool(&self, peer_id: u32, peer_pool: &PyPagedKvPool) {
        self.inner.register_peer_pool(peer_id, Arc::clone(&peer_pool.inner));
    }
}

/// Lock-free weight hot-swap coordinator for RLHF online policy cutover (`synop_serve::WeightHotSwapCoordinator`).
#[pyclass(name = "WeightHotSwapCoordinator")]
pub struct PyWeightHotSwapCoordinator {
    inner: Arc<WeightHotSwapCoordinator>,
}

#[pymethods]
impl PyWeightHotSwapCoordinator {
    #[new]
    #[pyo3(signature = (adapter_bank, telemetry=None))]
    fn new(
        adapter_bank: &PyAdapterBank,
        telemetry: Option<&PyLiveTelemetrySidecar>,
    ) -> PyResult<Self> {
        let dev = cpu_ctx()?.device().handle();
        let tele = telemetry.map(|t| Arc::clone(&t.inner));
        Ok(Self {
            inner: WeightHotSwapCoordinator::new(dev, Arc::clone(&adapter_bank.inner), tele),
        })
    }

    #[getter]
    fn current_weight_gen(&self) -> u64 {
        self.inner.current_weight_gen()
    }

    #[pyo3(signature = (new_bank, expected_prev_gen=None))]
    fn push_weight_cutover<'py>(
        &self,
        py: Python<'py>,
        new_bank: &PyWeightBank,
        expected_prev_gen: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rec: WeightSwapReceipt = self
            .inner
            .push_weight_cutover(Arc::clone(&new_bank.inner), expected_prev_gen)
            .map_err(serve_err)?;
        let d = PyDict::new(py);
        d.set_item("previous_gen", rec.prev_gen)?;
        d.set_item("active_gen", rec.active_gen)?;
        d.set_item("swapped_tensor_count", rec.swapped_binding_count)?;
        Ok(d)
    }

    fn commit_weight_cutover(&self, expected_active_gen: u64) -> PyResult<()> {
        self.inner
            .commit_weight_cutover(expected_active_gen)
            .map_err(serve_err)
    }

    fn rollback_weight_cutover<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let rec = self.inner.rollback_weight_cutover().map_err(serve_err)?;
        let d = PyDict::new(py);
        d.set_item("previous_gen", rec.prev_gen)?;
        d.set_item("active_gen", rec.active_gen)?;
        d.set_item("swapped_tensor_count", rec.swapped_binding_count)?;
        Ok(d)
    }
}

/// Multi-LoRA SGMV batch dispatcher (`synop_serve::MultiLoraBatchDispatcher`).
#[pyclass(name = "MultiLoraBatchDispatcher")]
pub struct PyMultiLoraBatchDispatcher {
    inner: Arc<MultiLoraBatchDispatcher>,
}

#[pymethods]
impl PyMultiLoraBatchDispatcher {
    #[new]
    #[pyo3(signature = (adapter_bank, max_active_adapters_per_batch=16, telemetry=None))]
    fn new(
        adapter_bank: &PyAdapterBank,
        max_active_adapters_per_batch: u32,
        telemetry: Option<&PyLiveTelemetrySidecar>,
    ) -> PyResult<Self> {
        let dev = cpu_ctx()?.device().handle();
        let tele = telemetry.map(|t| Arc::clone(&t.inner));
        let inner = MultiLoraBatchDispatcher::new(
            Arc::clone(&adapter_bank.inner),
            dev,
            max_active_adapters_per_batch,
            tele,
        )
        .map_err(serve_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn adapter_count(&self) -> usize {
        self.inner.adapter_bank().load_snapshot().adapter_count()
    }
}

/// Speculative decoding coordinator (`synop_serve::SpeculativeDecodeCoordinator`).
#[pyclass(name = "SpeculativeDecodeCoordinator")]
pub struct PySpeculativeDecodeCoordinator {
    inner: Arc<SpeculativeDecodeCoordinator>,
}

#[pymethods]
impl PySpeculativeDecodeCoordinator {
    #[new]
    #[pyo3(signature = (runtime, kv_manager, sampler, max_draft_tokens=4, max_batch_candidates=16, state_pool=None, telemetry=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        runtime: &PyBoundModelRuntime,
        kv_manager: &PyKvCacheManager,
        sampler: &PyStatelessTokenSampler,
        max_draft_tokens: u16,
        max_batch_candidates: usize,
        state_pool: Option<&PyPagedStatePool>,
        telemetry: Option<&PyLiveTelemetrySidecar>,
    ) -> PyResult<Self> {
        let strat = SpecDraftStrategy::DraftModel {
            draft_role: NetRole::BACKBONE,
            max_draft_tokens,
        };
        let model_exec: Arc<dyn ModelExecutor> = Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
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
            max_batch_candidates,
        )
        .map_err(serve_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn ready(&self) -> bool {
        Arc::strong_count(&self.inner) >= 1
    }
}

/// Zero-copy in-memory 32B `TokenStreamFrame` transport (`synop_serve::InMemoryFrameTransport`).
#[pyclass(name = "InMemoryFrameTransport")]
pub struct PyInMemoryFrameTransport {
    inner: Arc<InMemoryFrameTransport>,
}

#[pymethods]
impl PyInMemoryFrameTransport {
    #[new]
    fn new() -> Self {
        Self {
            inner: InMemoryFrameTransport::new(),
        }
    }

    #[pyo3(signature = (req_id, token_id, seq_pos, logprob=None, is_final=false))]
    fn inject_token_frame(
        &self,
        req_id: u64,
        token_id: u32,
        seq_pos: u32,
        logprob: Option<f32>,
        is_final: bool,
    ) -> PyResult<()> {
        let rid = RequestId::new(req_id).ok_or_else(|| PyValueError::new_err("req_id must be > 0"))?;
        let flags = if is_final { TokenStreamFrame::FLAG_FINAL } else { 0 };
        let frame = TokenStreamFrame::token(
            rid,
            token_id,
            seq_pos,
            logprob,
            flags,
            rust_monotonic_now_ns(),
            0,
        );
        self.inner.inject_inbound(frame);
        Ok(())
    }

    fn drain_outbound<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::new();
        for f in self.inner.drain_outbound() {
            let d = PyDict::new(py);
            d.set_item("req_id", f.req_id_raw)?;
            d.set_item("token_id", f.token_id)?;
            d.set_item("seq_pos", f.seq_pos)?;
            d.set_item("logprob", f.logprob())?;
            out.push(d);
        }
        Ok(out)
    }
}

/// Online subgraph & ragged embedding bag RecSys serving hook (`synop_serve::OnlineSubgraphRecSysHook`).
#[pyclass(name = "OnlineSubgraphRecSysHook")]
pub struct PyOnlineSubgraphRecSysHook {
    inner: Arc<OnlineSubgraphRecSysHook>,
}

#[pymethods]
impl PyOnlineSubgraphRecSysHook {
    #[new]
    fn new() -> PyResult<Self> {
        let dev = cpu_ctx()?.device().handle();
        Ok(Self {
            inner: OnlineSubgraphRecSysHook::new(dev),
        })
    }

    #[getter]
    fn is_cpu(&self) -> bool {
        self.inner.device().kind == synop_opschema::DeviceKind::CPU
    }
}

/// Universal 6-paradigm serving pipeline registry (`synop_serve::PipelineRegistry`).
#[pyclass(name = "PipelineRegistry")]
pub struct PyPipelineRegistry {
    inner: PipelineRegistry,
}

#[pymethods]
impl PyPipelineRegistry {
    #[new]
    fn new() -> Self {
        Self {
            inner: PipelineRegistry::new(),
        }
    }

    #[getter]
    fn route_count(&self) -> usize {
        self.inner.route_count()
    }

    fn has_route(&self, route: &str) -> bool {
        self.inner.get(route).is_some()
    }

    fn register_autoregressive(
        &mut self,
        route: String,
        runtime: &PyBoundModelRuntime,
        sampling: &PySamplingParams,
        stop_eval: &PyStopCriteriaEvaluator,
        seed: u64,
    ) {
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let pipe = AutoregressivePipeline::new(
            exec,
            None,
            sampling.inner,
            stop_eval.inner.clone(),
            PhiloxKey::from_seed_domain(seed, 0),
        );
        self.inner.register(route, Arc::new(pipe));
    }

    #[pyo3(signature = (route, runtime, pooling="mean", l2_normalize=true))]
    fn register_encoder(
        &mut self,
        route: String,
        runtime: &PyBoundModelRuntime,
        pooling: &str,
        l2_normalize: bool,
    ) -> PyResult<()> {
        let pm = match pooling.to_ascii_lowercase().as_str() {
            "mean" => EncoderPoolingMode::MeanPool,
            "cls" => EncoderPoolingMode::ClsFirstToken,
            "last" => EncoderPoolingMode::LastToken,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown EncoderPoolingMode '{other}' (expected mean/cls/last)"
                )))
            }
        };
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let pipe = EncoderPipeline::new(exec, NetRole::BACKBONE, pm, l2_normalize);
        self.inner.register(route, Arc::new(pipe));
        Ok(())
    }

    #[pyo3(signature = (route, runtime, latent_shape, time_embed_dim=16, shift=1.0))]
    fn register_denoising_flow(
        &mut self,
        route: String,
        runtime: &PyBoundModelRuntime,
        latent_shape: [i64; 3],
        time_embed_dim: usize,
        shift: f32,
    ) -> PyResult<()> {
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let sched = NoiseFlowScheduler::rectified_flow(shift)
            .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        let pipe = DenoisingFlowPipeline::new(
            exec,
            sched,
            NetRole::BACKBONE,
            latent_shape,
            time_embed_dim,
        );
        self.inner.register(route, Arc::new(pipe));
        Ok(())
    }

    #[pyo3(signature = (route, runtime, vocab_size, d_model, gen_len=8, tidar_block_len=None, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn register_discrete_diffusion(
        &mut self,
        route: String,
        runtime: &PyBoundModelRuntime,
        vocab_size: usize,
        d_model: usize,
        gen_len: usize,
        tidar_block_len: Option<usize>,
        seed: u64,
    ) -> PyResult<()> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let embed = Embedding::new(&ctx, vocab_size, d_model, &mut rng)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let sched = DiscreteDiffusionScheduler::llada_default(vocab_size, 0);
        let mode = match tidar_block_len {
            Some(bl) => DiscreteDiffusionMode::TiDarHybridDual { draft_block_len: bl },
            None => DiscreteDiffusionMode::MaskedRemasking,
        };
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let pipe = DiscreteDiffusionPipeline::new(exec, embed, sched, mode, gen_len, None);
        self.inner.register(route, Arc::new(pipe));
        Ok(())
    }

    fn register_world_rollout(&mut self, route: String, runtime: &PyBoundModelRuntime) {
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let pipe = WorldRolloutPipeline::new(exec, NetRole::BACKBONE, NetRole::BACKBONE, None);
        self.inner.register(route, Arc::new(pipe));
    }

    #[pyo3(signature = (route, runtime, lower, upper, default_hz=50.0, history_window=4))]
    fn register_realtime_control(
        &mut self,
        route: String,
        runtime: &PyBoundModelRuntime,
        lower: Vec<f32>,
        upper: Vec<f32>,
        default_hz: f32,
        history_window: usize,
    ) -> PyResult<()> {
        let bounds = ActionSafetyBounds::new(lower, upper, None)
            .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&runtime.inner) as Arc<dyn ModelExecutor>;
        let pipe = RealtimeControlPipeline::new(
            exec,
            NetRole::BACKBONE,
            bounds,
            default_hz,
            history_window,
        )
        .map_err(serve_err)?;
        self.inner.register(route, Arc::new(pipe));
        Ok(())
    }

    fn route_kind(&self, route: &str) -> PyResult<String> {
        let p: &Arc<dyn ServingPipeline> = self
            .inner
            .get(route)
            .ok_or_else(|| PyValueError::new_err(format!("unknown pipeline route '{route}'")))?;
        let k: PipelineKind = p.kind();
        Ok(format!("{k:?}"))
    }

    /// Executes a registered pipeline route on a single tensor input (`synop_serve::ServingPipeline::execute`).
    #[pyo3(signature = (route, input_tensor, req_id=1, max_steps=2))]
    fn execute_tensor<'py>(
        &self,
        py: Python<'py>,
        route: &str,
        input_tensor: &PyTensor,
        req_id: u64,
        max_steps: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ctx = cpu_ctx()?;
        let p = self
            .inner
            .get(route)
            .ok_or_else(|| PyValueError::new_err(format!("unknown pipeline route '{route}'")))?;
        let rid: ReqId =
            RequestId::new(req_id).ok_or_else(|| PyValueError::new_err("req_id must be > 0"))?;
        let mut req = ServingRequest::new(rid);
        req.max_steps = max_steps;
        req.inputs.insert(
            NetRole::BACKBONE,
            synop_nn::TensorPacket::single(synop_nn::TensorPacket::PORT_INPUT, input_tensor.inner.clone()),
        );
        let resp: ServingResponse = p.execute(&ctx, &req).map_err(serve_err)?;
        let d = PyDict::new(py);
        d.set_item("pipeline_kind", format!("{:?}", resp.pipeline_kind))?;
        d.set_item("steps_executed", resp.steps_executed)?;
        d.set_item("generated_tokens", resp.generated_tokens)?;
        d.set_item("latency_us", resp.latency_us)?;
        d.set_item("deadline_met", resp.deadline_met)?;
        d.set_item("safety_clamped", resp.safety_clamped)?;
        Ok(d)
    }
}

/// Top-level end-to-end Layer 5 `ServingEngine` (`synop_serve::ServingEngine`).
#[pyclass(name = "ServingEngine")]
pub struct PyServingEngine {
    inner: Arc<ServingEngine>,
}

#[pymethods]
impl PyServingEngine {
    #[new]
    #[pyo3(signature = (model_id, runtime, state_bank, kv_manager, prefix_cache, sampler, telemetry, governance, max_queue_depth=256))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model_id: String,
        runtime: &PyBoundModelRuntime,
        state_bank: &PyModelStateContainer,
        kv_manager: &PyKvCacheManager,
        prefix_cache: &PyPrefixRadixCache,
        sampler: &PyStatelessTokenSampler,
        telemetry: &PyLiveTelemetrySidecar,
        governance: &PyAdmissionGovernanceController,
        max_queue_depth: usize,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let _attn_eng = DefaultServingAttentionEngine::for_context(&ctx);
        let _ = ServingAttnStrategy::VarlenFlashAttn;
        let _ = sampler;
        let wake = Arc::new(AsyncWakeHandle::new());
        let core_queue = EngineCoreQueue::new(max_queue_depth, 64, wake).map_err(serve_err)?;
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

    #[getter]
    fn model_id(&self) -> &str { self.inner.model_id() }

    #[getter]
    fn active_weight_generation(&self) -> u64 { self.inner.active_weight_generation() }

    fn slo_snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.slo_snapshot();
        let d = PyDict::new(py);
        d.set_item("kv_used_pages", s.kv_used_pages)?;
        d.set_item("kv_total_pages", s.kv_total_pages)?;
        d.set_item("prefix_hit_rate", s.prefix_hit_rate)?;
        Ok(d)
    }

    fn graceful_drain(&self, timeout_ms: u64) -> PyResult<bool> {
        self.inner
            .graceful_drain_and_shutdown(std::time::Duration::from_millis(timeout_ms))
            .map_err(serve_err)
    }
}

// ============================================================================
// Wave 7 Batch 7D: BoundedTelemetryRing, DisaggregatedKvTransferPort, FrontierSpeculativeBridge & Enum Catalog
// ============================================================================

/// Wave 7 Batch 7D: Lock-free power-of-2 telemetry ring buffer (`synop_serve::BoundedTelemetryRing`).
#[pyclass(name = "BoundedTelemetryRing")]
pub struct PyBoundedTelemetryRing {
    inner: Arc<BoundedTelemetryRing>,
}

#[pymethods]
impl PyBoundedTelemetryRing {
    #[new]
    #[pyo3(signature = (capacity_pow2=256))]
    fn new(capacity_pow2: usize) -> PyResult<Self> {
        let inner: ServeResult<Arc<BoundedTelemetryRing>> = BoundedTelemetryRing::new(capacity_pow2);
        Ok(Self { inner: inner.map_err(serve_err)? })
    }

    #[pyo3(signature = (req_id_raw, kv_bw_gbps, coalesce_ratio=1.0, cq_latency_us=10.0, layer_idx=0, record_kind=0, flags=0, current_iter=0))]
    #[allow(clippy::too_many_arguments)]
    fn try_push(
        &self,
        req_id_raw: u64,
        kv_bw_gbps: f32,
        coalesce_ratio: f32,
        cq_latency_us: f32,
        layer_idx: u16,
        record_kind: u8,
        flags: u8,
        current_iter: u64,
    ) -> bool {
        let rec = KvLayerTelemetryRec {
            req_id_raw,
            timestamp_ns: rust_monotonic_now_ns(),
            kv_bw_gbps,
            coalesce_ratio,
            cq_latency_us,
            layer_idx,
            record_kind,
            flags,
        };
        self.inner.try_push(rec, current_iter)
    }

    fn drain_batch<'py>(&self, py: Python<'py>, max_batch: usize) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut buf = Vec::new();
        let _ = self.inner.drain_batch(&mut buf, max_batch);
        let mut out = Vec::with_capacity(buf.len());
        for r in buf {
            let d = PyDict::new(py);
            d.set_item("req_id_raw", r.req_id_raw)?;
            d.set_item("timestamp_ns", r.timestamp_ns)?;
            d.set_item("kv_bw_gbps", r.kv_bw_gbps)?;
            d.set_item("coalesce_ratio", r.coalesce_ratio)?;
            d.set_item("cq_latency_us", r.cq_latency_us)?;
            d.set_item("layer_idx", r.layer_idx)?;
            d.set_item("record_kind", r.record_kind)?;
            d.set_item("flags", r.flags)?;
            out.push(d);
        }
        Ok(out)
    }

    #[getter]
    fn enqueued_total(&self) -> u64 { self.inner.enqueued_total() }
    #[getter]
    fn dropped_total(&self) -> u64 { self.inner.dropped_total() }
    #[getter]
    fn last_drop_iter(&self) -> u64 { self.inner.last_drop_iter() }
}

/// Wave 7 Batch 7D: Disaggregated P/D KV-cache transfer port (`synop_serve::DisaggregatedKvTransferPort`).
#[pyclass(name = "DisaggregatedKvTransferPort")]
pub struct PyDisaggregatedKvTransferPort {
    inner: Arc<IDisaggregatedKvTransfer>,
}

#[pymethods]
impl PyDisaggregatedKvTransferPort {
    #[new]
    #[pyo3(signature = (config, kv_manager, scheduler, backend, telemetry=None))]
    fn new(
        config: &PyDisaggConfig,
        kv_manager: &PyKvCacheManager,
        scheduler: &PyContinuousBatchScheduler,
        backend: &PyInProcessKvTransferBackend,
        telemetry: Option<&PyLiveTelemetrySidecar>,
    ) -> PyResult<Self> {
        let b: Arc<dyn KvTransferBackend> = Arc::clone(&backend.inner) as Arc<dyn KvTransferBackend>;
        let res: Result<Arc<DisaggregatedKvTransferPort>, DisaggError> =
            DisaggregatedKvTransferPort::new(
                config.inner.clone(),
                Arc::clone(&kv_manager.inner),
                Arc::clone(&scheduler.inner),
                b,
                telemetry.map(|t| Arc::clone(&t.inner)),
            );
        let inner = res.map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        Ok(Self { inner })
    }

    #[getter]
    fn role(&self) -> String {
        format!("{:?}", self.inner.role())
    }

    #[staticmethod]
    fn coalesce_page_runs<'py>(
        py: Python<'py>,
        src_pages: Vec<u32>,
        dst_pages: Vec<u32>,
        page_bytes: u64,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let sp: Vec<PagedBlockId> = src_pages.into_iter().map(PagedBlockId).collect();
        let dp: Vec<PagedBlockId> = dst_pages.into_iter().map(PagedBlockId).collect();
        let runs: Vec<CoalescedPageRun> =
            DisaggregatedKvTransferPort::coalesce_page_runs(&sp, &dp, page_bytes)
                .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        let mut out = Vec::with_capacity(runs.len());
        for r in runs {
            let d = PyDict::new(py);
            d.set_item("local_byte_offset", r.local_byte_offset)?;
            d.set_item("remote_byte_offset", r.remote_byte_offset)?;
            d.set_item("byte_len", r.byte_len)?;
            d.set_item("page_count", r.page_count)?;
            d.set_item("start_src_page", r.start_src_page)?;
            d.set_item("start_dst_page", r.start_dst_page)?;
            out.push(d);
        }
        Ok(out)
    }
}

/// Wave 7 Batch 7D: Frontier speculative drafter bridge (`synop_serve::FrontierSpeculativeBridge`).
#[pyclass(name = "FrontierSpeculativeBridge")]
pub struct PyFrontierSpeculativeBridge {
    inner: FrontierSpeculativeBridge,
}

#[pymethods]
impl PyFrontierSpeculativeBridge {
    #[staticmethod]
    #[pyo3(signature = (d_model, vocab_size, num_depths=2, verify_len=2, seed=42))]
    fn new_mtp(
        d_model: usize,
        vocab_size: usize,
        num_depths: usize,
        verify_len: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let drafter = synop_nn::MtpModuleChain::new(&ctx, vocab_size, d_model, num_depths, 0.3, seed)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let sched = synop_nn::StaticVerificationScheduler { draft_len: verify_len };
        Ok(Self {
            inner: FrontierSpeculativeBridge::new(Arc::new(drafter), Arc::new(sched)),
        })
    }

    #[getter]
    fn strategy_descriptor(&self) -> String {
        format!("{:?}", self.inner.strategy_descriptor())
    }
}

/// Wave 7 Batch 7D: Enumerate all serving KV/page/scheduler enums & compile-time anchor POD types.
#[pyfunction]
fn serve_enum_catalog<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("msa2_offload_block_tokens", MSA2_OFFLOAD_BLOCK_TOKENS)?;
    d.set_item("msa2_offload_head_dim", MSA2_OFFLOAD_HEAD_DIM)?;
    d.set_item("msa2_offload_page_bytes", MSA2_OFFLOAD_PAGE_BYTES)?;
    d.set_item("kv_quant_kinds", vec![
        format!("{:?}", KvQuantKind::UnquantizedDense),
        format!("{:?}", KvQuantKind::Fp8E4M3Fn),
        format!("{:?}", KvQuantKind::Fp8E5M2),
        format!("{:?}", KvQuantKind::Fp8E4M3Fnuz),
        format!("{:?}", KvQuantKind::Int4SymmetricGroup),
        format!("{:?}", KvQuantKind::Int4AsymmetricGroup),
        format!("{:?}", KvQuantKind::MlaCompressedLatent),
    ])?;
    d.set_item("page_lease_kinds", vec![
        format!("{:?}", PageLeaseKind::DmaRead),
        format!("{:?}", PageLeaseKind::DmaWrite),
        format!("{:?}", PageLeaseKind::HostSwapDma),
    ])?;
    d.set_item("wait_outcomes", vec![
        format!("{:?}", WaitOutcome::Signaled),
        format!("{:?}", WaitOutcome::TimedOut),
    ])?;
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
    Ok(d)
}

pub fn register_serve_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "serve")?;
    m.add("MSA2_OFFLOAD_BLOCK_TOKENS", MSA2_OFFLOAD_BLOCK_TOKENS)?;
    m.add("MSA2_OFFLOAD_HEAD_DIM", MSA2_OFFLOAD_HEAD_DIM)?;
    m.add("MSA2_OFFLOAD_PAGE_BYTES", MSA2_OFFLOAD_PAGE_BYTES)?;
    m.add_class::<PySamplingParams>()?;
    m.add_class::<PyStopCriteriaEvaluator>()?;
    m.add_class::<PyStatelessTokenSampler>()?;
    m.add_class::<PyLogitProcessorChain>()?;
    m.add_class::<PyByteVocabDetokenizer>()?;
    m.add_class::<PyGrammarBitmaskFsm>()?;
    m.add_class::<PyKvBlockQuantDesc>()?;
    m.add_class::<PyPagedKvPool>()?;
    m.add_class::<PyKvCacheManager>()?;
    m.add_class::<PyPrefixRadixCache>()?;
    m.add_class::<PyLockFreeHdrHistogram>()?;
    m.add_class::<PyTokenBudgetPlanner>()?;
    m.add_class::<PyContinuousBatchScheduler>()?;
    m.add_class::<PyAdmissionGovernanceController>()?;
    m.add_class::<PyOffloadedSparseKvPrefetcher>()?;
    m.add_class::<PyDecodeGraphBucketRunner>()?;
    m.add_class::<PyStateSlotHandle>()?;
    m.add_class::<PyPagedStatePool>()?;
    m.add_class::<PyOnlineSequenceStateTable>()?;
    m.add_class::<PyPreemptionCoordinator>()?;
    m.add_class::<PyLiveTelemetrySidecar>()?;
    m.add_class::<PyBoundedTelemetryRing>()?;
    m.add_class::<PyDisaggConfig>()?;
    m.add_class::<PyInProcessKvTransferBackend>()?;
    m.add_class::<PyDisaggregatedKvTransferPort>()?;
    m.add_class::<PyWeightHotSwapCoordinator>()?;
    m.add_class::<PyMultiLoraBatchDispatcher>()?;
    m.add_class::<PySpeculativeDecodeCoordinator>()?;
    m.add_class::<PyFrontierSpeculativeBridge>()?;
    m.add_class::<PyInMemoryFrameTransport>()?;
    m.add_class::<PyOnlineSubgraphRecSysHook>()?;
    m.add_class::<PyPipelineRegistry>()?;
    m.add_class::<PyServingEngine>()?;
    m.add_function(wrap_pyfunction!(apply_no_repeat_ngram, &m)?)?;
    m.add_function(wrap_pyfunction!(monotonic_now_ns, &m)?)?;
    m.add_function(wrap_pyfunction!(serve_enum_catalog, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
