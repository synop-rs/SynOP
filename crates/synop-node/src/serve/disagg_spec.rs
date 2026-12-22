use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_dtype::PhiloxKey;
use synop_model::{ModelExecutor, NetRole, SsmRecurrentState, StateSlotId};
use synop_nn::{MtpModuleChain, StaticVerificationScheduler};
use synop_serve::{
    CoalescedPageRun, DisaggConfig, DisaggError, DisaggRole, DisaggregatedKvTransferPort,
    EpsilonLogitsWarper, EtaLogitsWarper, FrontierSpeculativeBridge, HybridSequenceState,
    IDisaggregatedKvTransfer, InMemoryFrameTransport, InProcessKvTransferBackend,
    KvTransferBackend, KvTransportKind, LogitProcessorChain, MultiLoraBatchDispatcher,
    NoRepeatNGramLogitsProcessor, OnlineSequenceStateTable, OnlineSubgraphRecSysHook,
    PagedBlockId, RecurrentStateKind, RequestId, SeqId, SpecDraftStrategy,
    SpeculativeDecodeCoordinator, StatelessTokenSampler, TokenStreamFrame, TypicalLogitsWarper,
    WeightHotSwapCoordinator, WeightSwapReceipt, monotonic_now_ns as rust_monotonic_now_ns,
};

use crate::{NativeTensor, cpu_ctx};
use crate::model::{NativeAdapterBank, NativeBoundModelRuntime, NativeWeightBank};

use super::kv_cache::{NativeKvCacheManager, NativePagedKvPool};
use super::sampling::{NativeStatelessTokenSampler, serve_err};
use super::scheduler::{
    NativeContinuousBatchScheduler, NativeLiveTelemetrySidecar, NativePagedStatePool,
};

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
