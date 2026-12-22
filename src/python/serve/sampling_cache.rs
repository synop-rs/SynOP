use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_dtype::PhiloxKey;
use synop_hal::DeviceHandle;
use synop_serve::{
    ByteVocabDetokenizer, EpsilonLogitsWarper, EtaLogitsWarper, KvBlockQuantDesc,
    LockFreeHdrHistogram, LogitProcessor, LogitProcessorChain, NoRepeatNGramLogitsProcessor,
    PagedKvPool, PrefixRadixCache, SamplingParams, SeqId, StatelessTokenSampler,
    StopCriteriaEvaluator, StopReason, StreamingDetokenizer, TokenBudgetPlanner,
    TypicalLogitsWarper,
};

use crate::python::cpu_ctx;

use super::{parse_mm_hash, serve_err, stop_reason_name};

// ============================================================================
// Sampling & Decode (`SamplingParams`, `StatelessTokenSampler`, `StopCriteriaEvaluator`)
// ============================================================================

#[pyclass(name = "SamplingParams", frozen)]
#[derive(Clone, Copy)]
pub struct PySamplingParams {
    pub(super) inner: SamplingParams,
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
    pub(super) inner: StopCriteriaEvaluator,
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
    pub(super) inner: StatelessTokenSampler,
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
    pub(super) inner: KvBlockQuantDesc,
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
    pub(super) inner: Arc<PagedKvPool>,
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
    pub(super) inner: Arc<PrefixRadixCache>,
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
    pub(super) inner: TokenBudgetPlanner,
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
pub(super) fn apply_no_repeat_ngram(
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
