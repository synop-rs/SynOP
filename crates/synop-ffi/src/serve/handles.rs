use core::ptr::NonNull;
use std::sync::Arc;
use synop_model::{AdapterBank, BoundModelRuntime, BuiltArchitecture, StateBank, WeightBank};
use synop_serve::{
    AdmissionGovernanceController, BoundedTelemetryRing, ByteVocabDetokenizer,
    ContinuousBatchScheduler, DecodeGraphBucketRunner, EngineCoreQueue,
    FrontierSpeculativeBridge, GrammarBitmaskFsm, IDisaggregatedKvTransfer,
    InMemoryFrameTransport, InProcessKvTransferBackend, KvBlockQuantDesc, KvCacheManager,
    LiveTelemetrySidecar, LockFreeHdrHistogram, LogitProcessorChain, MultiLoraBatchDispatcher,
    OffloadedSparseKvPrefetcher, OnlineSequenceStateTable, OnlineSubgraphRecSysHook,
    PagedKvPool, PagedStatePool, PipelineRegistry, PreemptionCoordinator, PrefixRadixCache,
    ServingEngine, SpeculativeDecodeCoordinator, StatelessTokenSampler, StopCriteriaEvaluator,
    WeightHotSwapCoordinator,
};

// ============================================================================
// Opaque 8-Byte RAII Handles
// ============================================================================

pub struct SynopServeStopCriteriaHandle {
    pub(super) inner: StopCriteriaEvaluator,
}

pub struct SynopServeLogitProcessorChainHandle {
    pub(super) inner: LogitProcessorChain,
}

pub struct SynopServeTokenSamplerHandle {
    pub(super) inner: StatelessTokenSampler,
}

pub struct SynopServeGrammarFsmHandle {
    pub(super) inner: GrammarBitmaskFsm,
}

pub struct SynopServeDetokenizerHandle {
    pub(super) inner: ByteVocabDetokenizer,
    pub(super) pending_utf8: Vec<u8>,
    pub(super) prev_tokens: Vec<u32>,
}

pub struct SynopServeKvQuantDescHandle {
    pub(super) inner: KvBlockQuantDesc,
}

pub struct SynopServePagedKvPoolHandle {
    pub(super) inner: Arc<PagedKvPool>,
}

pub struct SynopServePrefixRadixCacheHandle {
    pub(super) pool: Arc<PagedKvPool>,
    pub(super) inner: Arc<PrefixRadixCache>,
    pub(super) page_size_tokens: u32,
}

pub struct SynopServeKvCacheManagerHandle {
    pub(super) inner: Arc<KvCacheManager>,
}

pub struct SynopServeSchedulerHandle {
    pub(super) queue: Arc<EngineCoreQueue>,
    pub(super) inner: Arc<ContinuousBatchScheduler>,
}

pub struct SynopServeDecodeBucketRunnerHandle {
    pub(super) inner: DecodeGraphBucketRunner,
}

pub struct SynopServeGovernanceHandle {
    pub(super) inner: Arc<AdmissionGovernanceController>,
}

pub struct SynopServeOffloadPrefetcherHandle {
    pub(super) inner: OffloadedSparseKvPrefetcher,
}

pub struct SynopServePagedStatePoolHandle {
    pub(super) inner: Arc<PagedStatePool>,
}

pub struct SynopServeOnlineStateTableHandle {
    pub(super) inner: Arc<OnlineSequenceStateTable>,
}

pub struct SynopServePreemptionCoordHandle {
    pub(super) inner: PreemptionCoordinator,
}

pub struct SynopServeHdrHistogramHandle {
    pub(super) inner: LockFreeHdrHistogram,
}

pub struct SynopServeTelemetrySidecarHandle {
    pub(super) inner: Arc<LiveTelemetrySidecar>,
}

pub struct SynopServeTelemetryRingHandle {
    pub(super) inner: Arc<BoundedTelemetryRing>,
}

pub struct SynopServeInProcessTransferBackendHandle {
    pub(super) inner: Arc<InProcessKvTransferBackend>,
}

pub struct SynopServeDisaggPortHandle {
    pub(super) inner: Arc<IDisaggregatedKvTransfer>,
}

pub struct SynopServeFrameTransportHandle {
    pub(super) inner: Arc<InMemoryFrameTransport>,
}

pub struct SynopServeRecSysHookHandle {
    pub(super) inner: Arc<OnlineSubgraphRecSysHook>,
}

pub struct SynopServeFrontierBridgeHandle {
    pub(super) inner: FrontierSpeculativeBridge,
}

/// Self-contained Layer 4 runtime bundle (built from HF JSON via `synop_model::ArchitectureRegistry`)
/// so Layer 5 serving coordinators, pipelines, and `ServingEngine` run end-to-end without
/// cross-module handle coupling.
pub struct SynopServeRuntimeBundleHandle {
    pub(super) built: BuiltArchitecture,
    pub(super) weight_bank: Arc<WeightBank>,
    pub(super) adapter_bank: Arc<AdapterBank>,
    pub(super) runtime: Arc<BoundModelRuntime>,
    pub(super) state_bank: StateBank,
}

pub struct SynopServeWeightHotSwapHandle {
    pub(super) inner: Arc<WeightHotSwapCoordinator>,
}

pub struct SynopServeMultiLoraDispatcherHandle {
    pub(super) inner: Arc<MultiLoraBatchDispatcher>,
}

pub struct SynopServeSpeculativeCoordHandle {
    pub(super) inner: Arc<SpeculativeDecodeCoordinator>,
}

pub struct SynopServePipelineRegistryHandle {
    pub(super) inner: PipelineRegistry,
}

pub struct SynopServeEngineHandle {
    pub(super) inner: Arc<ServingEngine>,
}

macro_rules! impl_free_fn {
    ($fn_name:ident, $ty:ty) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(handle: *mut $ty) {
            if let Some(nn) = NonNull::new(handle) {
                // SAFETY: `nn` was created by `Box::into_raw` in the matching `*_new` / `*_from_*`
                // constructor and is freed at most once.
                unsafe {
                    drop(Box::from_raw(nn.as_ptr()));
                }
            }
        }
    };
}

impl_free_fn!(synop_serve_stop_criteria_free, SynopServeStopCriteriaHandle);
impl_free_fn!(synop_serve_logit_chain_free, SynopServeLogitProcessorChainHandle);
impl_free_fn!(synop_serve_token_sampler_free, SynopServeTokenSamplerHandle);
impl_free_fn!(synop_serve_grammar_fsm_free, SynopServeGrammarFsmHandle);
impl_free_fn!(synop_serve_detokenizer_free, SynopServeDetokenizerHandle);
impl_free_fn!(synop_serve_kv_quant_desc_free, SynopServeKvQuantDescHandle);
impl_free_fn!(synop_serve_paged_kv_pool_free, SynopServePagedKvPoolHandle);
impl_free_fn!(synop_serve_prefix_radix_cache_free, SynopServePrefixRadixCacheHandle);
impl_free_fn!(synop_serve_kv_cache_manager_free, SynopServeKvCacheManagerHandle);
impl_free_fn!(synop_serve_scheduler_free, SynopServeSchedulerHandle);
impl_free_fn!(synop_serve_decode_bucket_runner_free, SynopServeDecodeBucketRunnerHandle);
impl_free_fn!(synop_serve_governance_free, SynopServeGovernanceHandle);
impl_free_fn!(synop_serve_offload_prefetcher_free, SynopServeOffloadPrefetcherHandle);
impl_free_fn!(synop_serve_paged_state_pool_free, SynopServePagedStatePoolHandle);
impl_free_fn!(synop_serve_online_state_table_free, SynopServeOnlineStateTableHandle);
impl_free_fn!(synop_serve_preemption_coord_free, SynopServePreemptionCoordHandle);
impl_free_fn!(synop_serve_hdr_histogram_free, SynopServeHdrHistogramHandle);
impl_free_fn!(synop_serve_telemetry_sidecar_free, SynopServeTelemetrySidecarHandle);
impl_free_fn!(synop_serve_telemetry_ring_free, SynopServeTelemetryRingHandle);
impl_free_fn!(
    synop_serve_inprocess_transfer_backend_free,
    SynopServeInProcessTransferBackendHandle
);
impl_free_fn!(synop_serve_disagg_port_free, SynopServeDisaggPortHandle);
impl_free_fn!(synop_serve_frame_transport_free, SynopServeFrameTransportHandle);
impl_free_fn!(synop_serve_recsys_hook_free, SynopServeRecSysHookHandle);
impl_free_fn!(synop_serve_frontier_bridge_free, SynopServeFrontierBridgeHandle);
impl_free_fn!(synop_serve_runtime_bundle_free, SynopServeRuntimeBundleHandle);
impl_free_fn!(synop_serve_weight_hotswap_free, SynopServeWeightHotSwapHandle);
impl_free_fn!(synop_serve_multi_lora_dispatcher_free, SynopServeMultiLoraDispatcherHandle);
impl_free_fn!(synop_serve_speculative_coord_free, SynopServeSpeculativeCoordHandle);
impl_free_fn!(synop_serve_pipeline_registry_free, SynopServePipelineRegistryHandle);
impl_free_fn!(synop_serve_engine_free, SynopServeEngineHandle);

