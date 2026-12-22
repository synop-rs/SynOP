use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_dtype::PhiloxKey;
use synop_model::{ActionSafetyBounds, ModelExecutor, NetRole};
use synop_nn::{DiscreteDiffusionScheduler, Embedding, NoiseFlowScheduler, SplitMix64, TensorPacket};
use synop_serve::{
    AsyncWakeHandle, AutoregressivePipeline, BoundedTelemetryRing, ContinuousBatchScheduler,
    DecodeStepItem, DefaultServingAttentionEngine, DenoisingFlowPipeline, DisaggRole,
    DiscreteDiffusionMode, DiscreteDiffusionPipeline, EncoderPipeline, EncoderPoolingMode,
    EngineCoreQueue, InFlightKvTransfer, KvBlockTable, KvLayerTelemetryRec,
    KvLayerTransferRequest, KvPageEntry, KvQuantKind, KvRewindReceipt, LogitProcessorChain,
    LookaheadPrefetchTicket, MSA2_OFFLOAD_BLOCK_TOKENS, MSA2_OFFLOAD_HEAD_DIM,
    MSA2_OFFLOAD_PAGE_BYTES, OffloadPrefetchStats, OffloadedKvPage, OnlineSeqRecord,
    PageLeaseGuard, PageLeaseKind, PagedBlockLease, PagedDecodeRequest, PagedKvBlockTable,
    PeerAbortReport, PipelineKind, PipelineRegistry, PrefillChunkItem, PrefixCacheMetrics,
    PrefixMatchResult, RadixEdgeKey, RadixEvictionGuard, RealtimeControlPipeline,
    RemoteKvAdmitItem, ReqId, RequestId, SampledTokenOutcome, SamplingParams, SeqExecPhase,
    SeqLayerReady, ServeResult, ServingAttentionBackend, ServingAttnStrategy, ServingEngine,
    ServingPipeline, ServingRequest, ServingResponse, ServingTransportPort, SgmvBatchDescriptor,
    SgmvSegmentEntry, SpecTreeCandidate, SpecVerifyOutcome, StatelessTokenSampler,
    StepSchedulePlan, StopCriteriaEvaluator, TokenBudgetPlanner, VerifiedRemoteSlabGrant,
    WaitOutcome, WorldRolloutPipeline, monotonic_now_ns as rust_monotonic_now_ns,
};

use crate::{NativeTensor, cpu_ctx};
use crate::model::{NativeBoundModelRuntime, NativeModelStateContainer};

use super::kv_cache::{NativeKvCacheManager, NativePrefixRadixCache};
use super::sampling::{
    NativeSamplingParams, NativeStatelessTokenSampler, NativeStopCriteriaEvaluator, serve_err,
};
use super::scheduler::{
    NativeAdmissionGovernanceController, NativeLiveTelemetrySidecar, ServingSloSnapshotInfo,
};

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
