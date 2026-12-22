use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_dtype::PhiloxKey;
use synop_model::{ModelExecutor, NetRole, SsmRecurrentState, StateSlotId};
use synop_serve::{
    DisaggConfig, DisaggRole, HybridSequenceState, InMemoryFrameTransport,
    InProcessKvTransferBackend, KvTransportKind, LiveTelemetrySidecar, LogitProcessorChain,
    MultiLoraBatchDispatcher, OnlineSequenceStateTable, OnlineSubgraphRecSysHook, PagedStatePool,
    PipelineRegistry, PreemptionActionItem, PreemptionCandidate, PreemptionCoordinator,
    PreemptionPolicy, RecurrentStateKind, RequestId, SeqId, ServingSloSnapshot,
    SpecDraftStrategy, SpeculativeDecodeCoordinator, StateSlotHandle, StateSnapshotToken,
    StatelessTokenSampler, TelemetryConfig, TokenStreamFrame, WeightHotSwapCoordinator,
    WeightSwapReceipt, monotonic_now_ns as rust_monotonic_now_ns,
};

use crate::python::{PyTensor, cpu_ctx};
use crate::python::model::{PyAdapterBank, PyBoundModelRuntime, PyWeightBank};

use super::serve_err;
use super::kv_scheduler::PyKvCacheManager;
use super::sampling_cache::{PyPagedKvPool, PyStatelessTokenSampler};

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
    pub(super) inner: Arc<LiveTelemetrySidecar>,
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
    pub(super) inner: DisaggConfig,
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
    pub(super) inner: Arc<InProcessKvTransferBackend>,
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
