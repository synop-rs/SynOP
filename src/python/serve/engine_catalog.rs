use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_dtype::PhiloxKey;
use synop_model::{ActionSafetyBounds, ModelExecutor, NetRole};
use synop_nn::{DiscreteDiffusionScheduler, Embedding, NoiseFlowScheduler, SplitMix64};
use synop_serve::{
    AsyncWakeHandle, AutoregressivePipeline, BoundedTelemetryRing, CoalescedPageRun,
    ContinuousBatchScheduler, DecodeStepItem, DefaultServingAttentionEngine,
    DenoisingFlowPipeline, DisaggError, DisaggRole, DisaggregatedKvTransferPort,
    DiscreteDiffusionMode, DiscreteDiffusionPipeline, EncoderPipeline, EncoderPoolingMode,
    EngineCoreQueue, FrontierSpeculativeBridge, IDisaggregatedKvTransfer, InFlightKvTransfer,
    KvBlockTable, KvLayerTelemetryRec, KvLayerTransferRequest, KvPageEntry, KvQuantKind,
    KvRewindReceipt, KvTransferBackend, LogitProcessorChain, LookaheadPrefetchTicket,
    MSA2_OFFLOAD_BLOCK_TOKENS, MSA2_OFFLOAD_HEAD_DIM, MSA2_OFFLOAD_PAGE_BYTES,
    OffloadPrefetchStats, OffloadedKvPage, OnlineSeqRecord, PageLeaseGuard, PageLeaseKind,
    PagedBlockId, PagedBlockLease, PagedDecodeRequest, PagedKvBlockTable, PeerAbortReport,
    PipelineKind, PipelineRegistry, PrefillChunkItem, PrefixCacheMetrics, PrefixMatchResult,
    RadixEdgeKey, RadixEvictionGuard, RealtimeControlPipeline, RemoteKvAdmitItem, ReqId,
    RequestId, SampledTokenOutcome, SamplingParams, SeqExecPhase, SeqLayerReady, ServeResult,
    ServingAttentionBackend, ServingAttnStrategy, ServingEngine, ServingPipeline, ServingRequest,
    ServingResponse, ServingTransportPort, SgmvBatchDescriptor, SgmvSegmentEntry,
    SpecTreeCandidate, SpecVerifyOutcome, StatelessTokenSampler, StepSchedulePlan,
    StopCriteriaEvaluator, TokenBudgetPlanner, VerifiedRemoteSlabGrant, WaitOutcome,
    WorldRolloutPipeline, monotonic_now_ns as rust_monotonic_now_ns,
};

use crate::python::{PyTensor, cpu_ctx};
use crate::python::model::{PyBoundModelRuntime, PyModelStateContainer};

use super::serve_err;
use super::kv_scheduler::{
    PyAdmissionGovernanceController, PyContinuousBatchScheduler, PyKvCacheManager,
};
use super::sampling_cache::{
    PyPrefixRadixCache, PySamplingParams, PyStatelessTokenSampler, PyStopCriteriaEvaluator,
};
use super::state_disagg::{PyDisaggConfig, PyInProcessKvTransferBackend, PyLiveTelemetrySidecar};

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
pub(super) fn serve_enum_catalog<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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
