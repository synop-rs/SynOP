use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_dtype::BitPackedWord;
use synop_model::ModalityHash;
use synop_serve::{
    AdmissionGovernanceController, AdmissionRequest, AsyncWakeHandle, ContinuousBatchScheduler,
    DecodeBucketStats, DecodeGraphBucketRunner, EngineCoreQueue, GrammarBitmaskFsm,
    KvCacheManager, OffloadedSparseKvPrefetcher, RequestId, SeqId, TenantSlaPolicy,
    monotonic_now_ns as rust_monotonic_now_ns,
};

use crate::python::{PyTensor, cpu_ctx};

use super::serve_err;
use super::sampling_cache::{PyKvBlockQuantDesc, PyPagedKvPool, PyTokenBudgetPlanner};

#[pyclass(name = "AdmissionGovernanceController")]
pub struct PyAdmissionGovernanceController {
    pub(super) inner: Arc<AdmissionGovernanceController>,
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
    pub(super) inner: Arc<KvCacheManager>,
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
    pub(super) inner: Arc<ContinuousBatchScheduler>,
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
pub(super) fn monotonic_now_ns() -> u64 {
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
