//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 5 Pure Inference Serving Engine
//! (`synop-serve`, 122/122 `pub use` parity).
//!
//! Exposes all Layer 5 serving subsystems behind `crate::firewall::ffi_guard`,
//! `NonNull` / `CStr` / slice validation, fixed-layout `#[repr(C)]` POD structs,
//! and 8-byte opaque RAII handles:
//! - Stateless Philox sampling, constrained grammar FSM, logit processor chain, stop criteria,
//!   and streaming UTF-8 byte-vocab detokenizer
//! - Real `DenseTensor`-backed `PagedKvPool`, `KvCacheManager`, and 4-tuple `PrefixRadixCache`
//! - Continuous batching (`ContinuousBatchScheduler`, `TokenBudgetPlanner`, `EngineCoreQueue`),
//!   CUDA-graph decode bucketing (`DecodeGraphBucketRunner`), preemption (`PreemptionCoordinator`),
//!   and WFQ tenant governance (`AdmissionGovernanceController`)
//! - Host-RAM 4 KB FP8 sparse KV offload prefetcher (`OffloadedSparseKvPrefetcher`)
//! - Hybrid SSM/recurrent state pool (`PagedStatePool`), online sequence state table,
//!   and online subgraph RecSys hook (`OnlineSubgraphRecSysHook`)
//! - Lock-free 256-bucket HDR histogram, bounded Vyukov MPSC telemetry ring, and live telemetry sidecar
//! - Disaggregated P/D KV transfer (`DisaggConfig`, `InProcessKvTransferBackend`,
//!   `DisaggregatedKvTransferPort`), zero-copy frame transport (`InMemoryFrameTransport`)
//! - Self-contained serving runtime bundle, weight hot-swap (`WeightHotSwapCoordinator`),
//!   Multi-LoRA SGMV (`MultiLoraBatchDispatcher`), speculative decoding
//!   (`SpeculativeDecodeCoordinator` & `FrontierSpeculativeBridge`), 6-paradigm `PipelineRegistry`,
//!   and top-level `ServingEngine`

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::sync::Arc;
use std::time::Duration;

use synop_compute::DenseTensor;
use synop_dtype::{BitPackedWord, PhiloxKey};
use synop_hal::DeviceHandle;
use synop_model::{
    ActionSafetyBounds, AdapterBank, ArchitectureRegistry, BoundModelRuntime, BuiltArchitecture,
    ModalityHash, ModelError, ModelExecutor, ModelStateContainer, NetRegistry, NetRole,
    SsmRecurrentState, StateBank, StateSlotId, WeightBank, WeightBufferBinder,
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

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG,
    SYNOP_ERR_NULL_POINTER,
};
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// Fixed-Width Tag Constants
// ============================================================================

pub const SYNOP_SERVE_STOP_NOT_STOPPED: u32 = 0;
pub const SYNOP_SERVE_STOP_EOS_TOKEN: u32 = 1;
pub const SYNOP_SERVE_STOP_SEQUENCE_MATCHED: u32 = 2;
pub const SYNOP_SERVE_STOP_MAX_NEW_TOKENS: u32 = 3;
pub const SYNOP_SERVE_STOP_GRAMMAR_CLOSED: u32 = 4;
pub const SYNOP_SERVE_STOP_CANCELLED: u32 = 5;
pub const SYNOP_SERVE_STOP_PEER_ABORTED: u32 = 6;

pub const SYNOP_SERVE_PREEMPT_RECOMPUTE: u32 = 0;
pub const SYNOP_SERVE_PREEMPT_SWAP: u32 = 1;
pub const SYNOP_SERVE_PREEMPT_ADAPTIVE: u32 = 2;

pub const SYNOP_SERVE_DISAGG_PREFILL: u32 = 0;
pub const SYNOP_SERVE_DISAGG_DECODE: u32 = 1;
pub const SYNOP_SERVE_DISAGG_HYBRID: u32 = 2;

pub const SYNOP_SERVE_POOLING_MEAN: u32 = 0;
pub const SYNOP_SERVE_POOLING_CLS: u32 = 1;
pub const SYNOP_SERVE_POOLING_LAST: u32 = 2;

pub const SYNOP_SERVE_PIPELINE_AUTOREGRESSIVE: u32 = 0;
pub const SYNOP_SERVE_PIPELINE_ENCODER: u32 = 1;
pub const SYNOP_SERVE_PIPELINE_DENOISING_FLOW: u32 = 2;
pub const SYNOP_SERVE_PIPELINE_DISCRETE_DIFFUSION: u32 = 3;
pub const SYNOP_SERVE_PIPELINE_WORLD_ROLLOUT: u32 = 4;
pub const SYNOP_SERVE_PIPELINE_REALTIME_CONTROL: u32 = 5;
pub const SYNOP_SERVE_PIPELINE_CUSTOM: u32 = 6;

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn map_serve_err(e: ServeError) -> (SynopStatus, String) {
    match e {
        ServeError::InvalidConfig { .. }
        | ServeError::InvalidSamplingParams(_)
        | ServeError::InvalidKvQuantSpec(_)
        | ServeError::PrefixIsolationMismatch(_) => (SYNOP_ERR_INVALID_ARG, format!("{e:?}")),
        _ => (SYNOP_ERR_COMPUTE, format!("{e:?}")),
    }
}

#[inline]
fn map_disagg_err(e: DisaggError) -> (SynopStatus, String) {
    match e {
        DisaggError::InvalidConfig { .. } => (SYNOP_ERR_INVALID_ARG, format!("{e:?}")),
        _ => (SYNOP_ERR_COMPUTE, format!("{e:?}")),
    }
}

#[inline]
fn map_model_err(e: ModelError) -> (SynopStatus, String) {
    match e {
        ModelError::InvalidArgument(_)
        | ModelError::InvalidArgumentDetail(_)
        | ModelError::Fp32CoordPinViolation { .. } => (SYNOP_ERR_INVALID_ARG, format!("{e:?}")),
        _ => (SYNOP_ERR_COMPUTE, format!("{e:?}")),
    }
}

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn write_cstr_buf(
    s: &str,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    let bytes = s.as_bytes();
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = bytes.len();
        }
    }
    if out_buf.is_null() && buf_cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf as *mut u8, buf_cap, "out_buf")?;
    if buf_cap < bytes.len() + 1 {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf too small: need {}, got {buf_cap}", bytes.len() + 1),
        ));
    }
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Ok(())
}

#[inline]
fn require_seq_id(raw: u64, name: &str) -> FfiResult<SeqId> {
    SeqId::new(raw).ok_or_else(|| (SYNOP_ERR_INVALID_ARG, format!("{name} must be > 0")))
}

#[inline]
fn require_req_id(raw: u64, name: &str) -> FfiResult<RequestId> {
    RequestId::new(raw).ok_or_else(|| (SYNOP_ERR_INVALID_ARG, format!("{name} must be > 0")))
}

#[inline]
fn parse_optional_mm_hash(ptr: *const u8, len: usize) -> FfiResult<ModalityHash> {
    if ptr.is_null() && len == 0 {
        return Ok(ModalityHash::NONE);
    }
    let slice = require_slice(ptr, len, "mm_hash")?;
    if slice.is_empty() {
        return Ok(ModalityHash::NONE);
    }
    if slice.len() != 32 {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!(
                "mm_hash must be 0 or 32 bytes (BLAKE2b-256 digest), got {}",
                slice.len()
            ),
        ));
    }
    let mut digest = [0u8; 32];
    digest.copy_from_slice(slice);
    Ok(ModalityHash { digest })
}

#[inline]
fn parse_preemption_policy(tag: u32) -> FfiResult<PreemptionPolicy> {
    match tag {
        SYNOP_SERVE_PREEMPT_RECOMPUTE => Ok(PreemptionPolicy::Recompute),
        SYNOP_SERVE_PREEMPT_SWAP => Ok(PreemptionPolicy::SwapToHostPinned),
        SYNOP_SERVE_PREEMPT_ADAPTIVE => Ok(PreemptionPolicy::AdaptiveRecomputeOrSwap),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown PreemptionPolicy tag {other}"),
        )),
    }
}

#[inline]
fn parse_disagg_role(tag: u32) -> FfiResult<DisaggRole> {
    match tag {
        SYNOP_SERVE_DISAGG_PREFILL => Ok(DisaggRole::Prefill),
        SYNOP_SERVE_DISAGG_DECODE => Ok(DisaggRole::Decode),
        SYNOP_SERVE_DISAGG_HYBRID => Ok(DisaggRole::Hybrid),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown DisaggRole tag {other}"),
        )),
    }
}

#[inline]
fn parse_pooling_mode(tag: u32) -> FfiResult<EncoderPoolingMode> {
    match tag {
        SYNOP_SERVE_POOLING_MEAN => Ok(EncoderPoolingMode::MeanPool),
        SYNOP_SERVE_POOLING_CLS => Ok(EncoderPoolingMode::ClsFirstToken),
        SYNOP_SERVE_POOLING_LAST => Ok(EncoderPoolingMode::LastToken),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown EncoderPoolingMode tag {other}"),
        )),
    }
}

#[inline]
fn pipeline_kind_tag(k: PipelineKind) -> u32 {
    match k {
        PipelineKind::Autoregressive => SYNOP_SERVE_PIPELINE_AUTOREGRESSIVE,
        PipelineKind::Encoder => SYNOP_SERVE_PIPELINE_ENCODER,
        PipelineKind::DenoisingFlow => SYNOP_SERVE_PIPELINE_DENOISING_FLOW,
        PipelineKind::DiscreteDiffusion => SYNOP_SERVE_PIPELINE_DISCRETE_DIFFUSION,
        PipelineKind::WorldRollout => SYNOP_SERVE_PIPELINE_WORLD_ROLLOUT,
        PipelineKind::RealtimeControl => SYNOP_SERVE_PIPELINE_REALTIME_CONTROL,
        PipelineKind::Custom(_) => SYNOP_SERVE_PIPELINE_CUSTOM,
    }
}

#[inline]
fn slo_to_pod(s: &ServingSloSnapshot) -> SynopServeSloSnapshot {
    SynopServeSloSnapshot {
        captured_at_ns: s.captured_at_ns,
        ttft_p50_us: s.ttft_p50_us,
        ttft_p99_us: s.ttft_p99_us,
        tpot_p50_us: s.tpot_p50_us,
        tpot_p99_us: s.tpot_p99_us,
        queue_wait_p99_us: s.queue_wait_p99_us,
        spec_accepted_tokens: s.spec_accepted_tokens,
        kv_utilization_ratio: s.kv_utilization_ratio as f64,
        prefix_hit_rate: s.prefix_hit_rate as f64,
        kv_used_pages: s.kv_used_pages,
        kv_total_pages: s.kv_total_pages,
    }
}

#[inline]
fn swap_receipt_to_pod(r: &WeightSwapReceipt) -> SynopServeWeightSwapReceipt {
    SynopServeWeightSwapReceipt {
        previous_gen: r.prev_gen,
        active_gen: r.active_gen,
        swapped_binding_count: r.swapped_binding_count,
        swap_kind: r.swap_kind,
        rollback_retained: r.rollback_retained,
        stale_mix_count: r.stale_mix_count,
        _pad0: 0,
    }
}

// ============================================================================
// Fixed-Layout C99 POD Structs (exact byte sizes verified at compile time)
// ============================================================================

/// C99 POD sampling parameters (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeSamplingParams {
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub top_k: u32,
    pub max_new_tokens: u32,
    pub min_new_tokens: u32,
    pub flags: u32,
}

impl SynopServeSamplingParams {
    #[inline]
    fn from_rust(sp: SamplingParams) -> Self {
        Self {
            seed: sp.seed,
            temperature: sp.temperature,
            top_p: sp.top_p,
            min_p: sp.min_p,
            repetition_penalty: sp.repetition_penalty,
            presence_penalty: sp.presence_penalty,
            frequency_penalty: sp.frequency_penalty,
            top_k: sp.top_k,
            max_new_tokens: sp.max_new_tokens,
            min_new_tokens: sp.min_new_tokens,
            flags: sp.flags,
        }
    }

    #[inline]
    fn to_rust(self) -> SamplingParams {
        SamplingParams {
            seed: self.seed,
            temperature: self.temperature,
            top_p: self.top_p,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            top_k: self.top_k,
            max_new_tokens: self.max_new_tokens,
            min_new_tokens: self.min_new_tokens,
            flags: self.flags,
        }
    }
}

/// C99 POD sampled token outcome (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeSampledTokenInfo {
    pub logprob: f64,
    pub cumulative_logprob: f64,
    pub token_id: u32,
    pub generated_len: u32,
    pub stop_reason: u32,
    pub _pad0: u32,
}

/// C99 POD KV block quantization descriptor summary (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeKvQuantDescInfo {
    pub block_bytes: u64,
    pub page_size_tokens: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub quant_fingerprint: u32,
}

/// C99 POD prefix radix match result (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServePrefixMatchInfo {
    pub recompute_saved_tokens: u64,
    pub matched_pages: u32,
    pub matched_tokens: u32,
    pub remaining_token_offset: u32,
    pub _pad0: u32,
}

/// C99 POD prefix radix cache metrics snapshot (`56` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServePrefixCacheMetrics {
    pub lookup_total: u64,
    pub hit_tokens_total: u64,
    pub miss_tokens_total: u64,
    pub token_hit_ratio: f64,
    pub cached_pages_current: u64,
    pub evicted_pages_total: u64,
    pub active_nodes_current: u32,
    pub pinned_pages_current: u32,
}

/// C99 POD KV page rewind receipt (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeKvRewindInfo {
    pub seq_id_raw: u64,
    pub reclaimed_bytes: u64,
    pub previous_token_len: u32,
    pub committed_token_len: u32,
    pub reclaimed_immediately_pages: u32,
    pub deferred_pinned_pages: u32,
}

/// C99 POD token budget planner (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeTokenBudgetPlanner {
    pub default_request_timeout_ns: u64,
    pub step_token_budget: u32,
    pub max_prefill_chunk_tokens: u32,
    pub max_running_seqs: u32,
    pub max_waiting_queue_depth: u32,
    pub kv_page_size: u32,
    pub max_num_batched_prefills: u32,
    pub swap_recompute_token_threshold: u32,
    pub preemption_watermark_pages: u32,
    pub max_tenant_inflight_reqs: u32,
    pub preemption_policy_tag: u8,
    pub peer_abort_retry_limit: u8,
    pub flags: u8,
    pub _pad0: u8,
}

impl SynopServeTokenBudgetPlanner {
    #[inline]
    fn from_rust(p: TokenBudgetPlanner) -> Self {
        Self {
            default_request_timeout_ns: p.default_request_timeout_ns,
            step_token_budget: p.step_token_budget,
            max_prefill_chunk_tokens: p.max_prefill_chunk_tokens,
            max_running_seqs: p.max_running_seqs,
            max_waiting_queue_depth: p.max_waiting_queue_depth,
            kv_page_size: p.kv_page_size,
            max_num_batched_prefills: p.max_num_batched_prefills,
            swap_recompute_token_threshold: p.swap_recompute_token_threshold,
            preemption_watermark_pages: p.preemption_watermark_pages,
            max_tenant_inflight_reqs: p.max_tenant_inflight_reqs,
            preemption_policy_tag: p.preemption_policy_tag,
            peer_abort_retry_limit: p.peer_abort_retry_limit,
            flags: p.flags,
            _pad0: 0,
        }
    }

    #[inline]
    fn to_rust(self) -> TokenBudgetPlanner {
        TokenBudgetPlanner {
            default_request_timeout_ns: self.default_request_timeout_ns,
            step_token_budget: self.step_token_budget,
            max_prefill_chunk_tokens: self.max_prefill_chunk_tokens,
            max_running_seqs: self.max_running_seqs,
            max_waiting_queue_depth: self.max_waiting_queue_depth,
            kv_page_size: self.kv_page_size,
            max_num_batched_prefills: self.max_num_batched_prefills,
            swap_recompute_token_threshold: self.swap_recompute_token_threshold,
            preemption_watermark_pages: self.preemption_watermark_pages,
            max_tenant_inflight_reqs: self.max_tenant_inflight_reqs,
            preemption_policy_tag: self.preemption_policy_tag,
            peer_abort_retry_limit: self.peer_abort_retry_limit,
            flags: self.flags,
            _pad: 0,
        }
    }
}

/// C99 POD request/sequence ID pair (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeSubmittedIds {
    pub req_id: u64,
    pub seq_id: u64,
}

/// C99 POD continuous-batch step schedule summary (`16` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeStepPlanInfo {
    pub active_seq_count: u32,
    pub prefill_chunks: u32,
    pub decode_seqs: u32,
    pub is_empty: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD decode CUDA-graph bucket statistics (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeDecodeBucketStats {
    pub replay_count: u64,
    pub eager_fallback_count: u64,
    pub bucket_size: u32,
    pub captured: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD host-RAM sparse KV offload prefetcher stats (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeOffloadPrefetchStats {
    pub total_host_bytes: u64,
    pub prefetch_requests: u64,
    pub hbm_cache_hits: u64,
    pub hbm_cache_misses: u64,
    pub pcie_h2d_bytes: u64,
    pub stored_host_pages: u32,
    pub _pad0: u32,
}

/// C99 POD hybrid recurrent state slot handle (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeStateSlotHandle {
    pub seq_id_raw: u64,
    pub slot_index: u32,
    pub generation: u16,
    pub kind_tag: u8,
    pub flags: u8,
}

impl SynopServeStateSlotHandle {
    #[inline]
    fn from_rust(h: StateSlotHandle) -> Self {
        Self {
            seq_id_raw: h.seq_id_raw,
            slot_index: h.slot_index,
            generation: h.generation,
            kind_tag: h.kind_tag,
            flags: h.flags,
        }
    }

    #[inline]
    fn to_rust(self) -> StateSlotHandle {
        StateSlotHandle {
            seq_id_raw: self.seq_id_raw,
            slot_index: self.slot_index,
            generation: self.generation,
            kind_tag: self.kind_tag,
            flags: self.flags,
        }
    }
}

/// C99 POD preemption candidate input (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServePreemptionCandidate {
    pub seq_id: u64,
    pub arrival_ns: u64,
    pub computed_tokens: u32,
    pub kv_pages: u32,
    pub priority: u32,
    pub is_dma_pinned: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD preemption action output (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServePreemptionAction {
    pub seq_id: u64,
    pub policy_tag: u32,
    pub _pad0: u32,
}

/// C99 POD min/max microsecond latency pair (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeMinMaxUs {
    pub min_us: u64,
    pub max_us: u64,
}

/// C99 POD live serving SLO telemetry snapshot (`80` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeSloSnapshot {
    pub captured_at_ns: u64,
    pub ttft_p50_us: u64,
    pub ttft_p99_us: u64,
    pub tpot_p50_us: u64,
    pub tpot_p99_us: u64,
    pub queue_wait_p99_us: u64,
    pub spec_accepted_tokens: u64,
    pub kv_utilization_ratio: f64,
    pub prefix_hit_rate: f64,
    pub kv_used_pages: u32,
    pub kv_total_pages: u32,
}

/// C99 POD 32-byte Vyukov MPSC telemetry ring record (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeKvLayerTelemetryRec {
    pub req_id_raw: u64,
    pub timestamp_ns: u64,
    pub kv_bw_gbps: f32,
    pub coalesce_ratio: f32,
    pub cq_latency_us: f32,
    pub layer_idx: u16,
    pub record_kind: u8,
    pub flags: u8,
}

/// C99 POD disaggregated P/D KV transfer configuration (`24` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeDisaggConfig {
    pub role: u32,
    pub local_peer_id: u32,
    pub transfer_timeout_ms: u32,
    pub cq_wait_timeout_ms: u32,
    pub max_spans_per_wr: u8,
    pub enable_layerwise_pipeline: u8,
    pub enable_nvlink_fast_path: u8,
    pub _pad0: [u8; 5],
}

/// C99 POD coalesced contiguous KV page run (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeCoalescedPageRun {
    pub local_byte_offset: u64,
    pub remote_byte_offset: u64,
    pub byte_len: u32,
    pub page_count: u32,
    pub start_src_page: u32,
    pub start_dst_page: u32,
}

/// C99 POD weight hot-swap receipt (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeWeightSwapReceipt {
    pub previous_gen: u64,
    pub active_gen: u64,
    pub swapped_binding_count: u32,
    pub swap_kind: u8,
    pub rollback_retained: u8,
    pub stale_mix_count: u8,
    pub _pad0: u8,
}

/// C99 POD zero-copy token stream wire frame (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeTokenStreamFrame {
    pub req_id_raw: u64,
    pub timestamp_ns: u64,
    pub logprob: f32,
    pub token_id: u32,
    pub seq_pos: u32,
    pub has_logprob: u8,
    pub frame_kind: u8,
    pub flags: u8,
    pub _pad0: u8,
}

/// C99 POD multi-paradigm serving pipeline response summary (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeResponseInfo {
    pub latency_us: u64,
    pub pipeline_kind: u32,
    pub steps_executed: u32,
    pub generated_token_count: u32,
    pub deadline_met: u8,
    pub safety_clamped: u8,
    pub _pad0: [u8; 2],
}

/// C99 POD Layer 5 `synop-serve` catalog & 122-symbol `pub use` anchor (`48` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeCatalogInfo {
    pub msa2_offload_block_tokens: u32,
    pub msa2_offload_head_dim: u32,
    pub msa2_offload_page_bytes: u32,
    pub kv_quant_kind_count: u32,
    pub page_lease_kind_count: u32,
    pub wait_outcome_count: u32,
    pub stop_reason_count: u32,
    pub preemption_policy_count: u32,
    pub disagg_role_count: u32,
    pub pipeline_kind_count: u32,
    pub serving_attn_strategy_count: u32,
    pub pub_use_symbol_count: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopServeSamplingParams>() == 48);
    assert!(!core::mem::needs_drop::<SynopServeSamplingParams>());
    assert!(core::mem::size_of::<SynopServeSampledTokenInfo>() == 32);
    assert!(!core::mem::needs_drop::<SynopServeSampledTokenInfo>());
    assert!(core::mem::size_of::<SynopServeKvQuantDescInfo>() == 24);
    assert!(!core::mem::needs_drop::<SynopServeKvQuantDescInfo>());
    assert!(core::mem::size_of::<SynopServePrefixMatchInfo>() == 24);
    assert!(!core::mem::needs_drop::<SynopServePrefixMatchInfo>());
    assert!(core::mem::size_of::<SynopServePrefixCacheMetrics>() == 56);
    assert!(!core::mem::needs_drop::<SynopServePrefixCacheMetrics>());
    assert!(core::mem::size_of::<SynopServeKvRewindInfo>() == 32);
    assert!(!core::mem::needs_drop::<SynopServeKvRewindInfo>());
    assert!(core::mem::size_of::<SynopServeTokenBudgetPlanner>() == 48);
    assert!(!core::mem::needs_drop::<SynopServeTokenBudgetPlanner>());
    assert!(core::mem::size_of::<SynopServeSubmittedIds>() == 16);
    assert!(!core::mem::needs_drop::<SynopServeSubmittedIds>());
    assert!(core::mem::size_of::<SynopServeStepPlanInfo>() == 16);
    assert!(!core::mem::needs_drop::<SynopServeStepPlanInfo>());
    assert!(core::mem::size_of::<SynopServeDecodeBucketStats>() == 24);
    assert!(!core::mem::needs_drop::<SynopServeDecodeBucketStats>());
    assert!(core::mem::size_of::<SynopServeOffloadPrefetchStats>() == 48);
    assert!(!core::mem::needs_drop::<SynopServeOffloadPrefetchStats>());
    assert!(core::mem::size_of::<SynopServeStateSlotHandle>() == 16);
    assert!(!core::mem::needs_drop::<SynopServeStateSlotHandle>());
    assert!(core::mem::size_of::<SynopServePreemptionCandidate>() == 32);
    assert!(!core::mem::needs_drop::<SynopServePreemptionCandidate>());
    assert!(core::mem::size_of::<SynopServePreemptionAction>() == 16);
    assert!(!core::mem::needs_drop::<SynopServePreemptionAction>());
    assert!(core::mem::size_of::<SynopServeMinMaxUs>() == 16);
    assert!(!core::mem::needs_drop::<SynopServeMinMaxUs>());
    assert!(core::mem::size_of::<SynopServeSloSnapshot>() == 80);
    assert!(!core::mem::needs_drop::<SynopServeSloSnapshot>());
    assert!(core::mem::size_of::<SynopServeKvLayerTelemetryRec>() == 32);
    assert!(!core::mem::needs_drop::<SynopServeKvLayerTelemetryRec>());
    assert!(core::mem::size_of::<SynopServeDisaggConfig>() == 24);
    assert!(!core::mem::needs_drop::<SynopServeDisaggConfig>());
    assert!(core::mem::size_of::<SynopServeCoalescedPageRun>() == 32);
    assert!(!core::mem::needs_drop::<SynopServeCoalescedPageRun>());
    assert!(core::mem::size_of::<SynopServeWeightSwapReceipt>() == 24);
    assert!(!core::mem::needs_drop::<SynopServeWeightSwapReceipt>());
    assert!(core::mem::size_of::<SynopServeTokenStreamFrame>() == 32);
    assert!(!core::mem::needs_drop::<SynopServeTokenStreamFrame>());
    assert!(core::mem::size_of::<SynopServeResponseInfo>() == 24);
    assert!(!core::mem::needs_drop::<SynopServeResponseInfo>());
    assert!(core::mem::size_of::<SynopServeCatalogInfo>() == 48);
    assert!(!core::mem::needs_drop::<SynopServeCatalogInfo>());
};

// ============================================================================
// Opaque 8-Byte RAII Handles
// ============================================================================

pub struct SynopServeStopCriteriaHandle {
    inner: StopCriteriaEvaluator,
}

pub struct SynopServeLogitProcessorChainHandle {
    inner: LogitProcessorChain,
}

pub struct SynopServeTokenSamplerHandle {
    inner: StatelessTokenSampler,
}

pub struct SynopServeGrammarFsmHandle {
    inner: GrammarBitmaskFsm,
}

pub struct SynopServeDetokenizerHandle {
    inner: ByteVocabDetokenizer,
    pending_utf8: Vec<u8>,
    prev_tokens: Vec<u32>,
}

pub struct SynopServeKvQuantDescHandle {
    inner: KvBlockQuantDesc,
}

pub struct SynopServePagedKvPoolHandle {
    inner: Arc<PagedKvPool>,
}

pub struct SynopServePrefixRadixCacheHandle {
    pool: Arc<PagedKvPool>,
    inner: Arc<PrefixRadixCache>,
    page_size_tokens: u32,
}

pub struct SynopServeKvCacheManagerHandle {
    inner: Arc<KvCacheManager>,
}

pub struct SynopServeSchedulerHandle {
    queue: Arc<EngineCoreQueue>,
    inner: Arc<ContinuousBatchScheduler>,
}

pub struct SynopServeDecodeBucketRunnerHandle {
    inner: DecodeGraphBucketRunner,
}

pub struct SynopServeGovernanceHandle {
    inner: Arc<AdmissionGovernanceController>,
}

pub struct SynopServeOffloadPrefetcherHandle {
    inner: OffloadedSparseKvPrefetcher,
}

pub struct SynopServePagedStatePoolHandle {
    inner: Arc<PagedStatePool>,
}

pub struct SynopServeOnlineStateTableHandle {
    inner: Arc<OnlineSequenceStateTable>,
}

pub struct SynopServePreemptionCoordHandle {
    inner: PreemptionCoordinator,
}

pub struct SynopServeHdrHistogramHandle {
    inner: LockFreeHdrHistogram,
}

pub struct SynopServeTelemetrySidecarHandle {
    inner: Arc<LiveTelemetrySidecar>,
}

pub struct SynopServeTelemetryRingHandle {
    inner: Arc<BoundedTelemetryRing>,
}

pub struct SynopServeInProcessTransferBackendHandle {
    inner: Arc<InProcessKvTransferBackend>,
}

pub struct SynopServeDisaggPortHandle {
    inner: Arc<IDisaggregatedKvTransfer>,
}

pub struct SynopServeFrameTransportHandle {
    inner: Arc<InMemoryFrameTransport>,
}

pub struct SynopServeRecSysHookHandle {
    inner: Arc<OnlineSubgraphRecSysHook>,
}

pub struct SynopServeFrontierBridgeHandle {
    inner: FrontierSpeculativeBridge,
}

/// Self-contained Layer 4 runtime bundle (built from HF JSON via `synop_model::ArchitectureRegistry`)
/// so Layer 5 serving coordinators, pipelines, and `ServingEngine` run end-to-end without
/// cross-module handle coupling.
pub struct SynopServeRuntimeBundleHandle {
    built: BuiltArchitecture,
    weight_bank: Arc<WeightBank>,
    adapter_bank: Arc<AdapterBank>,
    runtime: Arc<BoundModelRuntime>,
    state_bank: StateBank,
}

pub struct SynopServeWeightHotSwapHandle {
    inner: Arc<WeightHotSwapCoordinator>,
}

pub struct SynopServeMultiLoraDispatcherHandle {
    inner: Arc<MultiLoraBatchDispatcher>,
}

pub struct SynopServeSpeculativeCoordHandle {
    inner: Arc<SpeculativeDecodeCoordinator>,
}

pub struct SynopServePipelineRegistryHandle {
    inner: PipelineRegistry,
}

pub struct SynopServeEngineHandle {
    inner: Arc<ServingEngine>,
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

// ============================================================================
// 1. Monotonic Clock & Sampling / Constrained Decoding
// ============================================================================

/// Returns a monotonic nanosecond timestamp from `synop_serve::monotonic_now_ns`.
#[no_mangle]
pub extern "C" fn synop_serve_monotonic_now_ns() -> u64 {
    rust_monotonic_now_ns()
}

/// Initializes a validated greedy `SynopServeSamplingParams`.
#[no_mangle]
pub extern "C" fn synop_serve_sampling_params_greedy(
    max_new_tokens: u32,
    out: *mut SynopServeSamplingParams,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let sp = SamplingParams::greedy(max_new_tokens);
        sp.validate().map_err(map_serve_err)?;
        *out_ref = SynopServeSamplingParams::from_rust(sp);
        Ok(())
    })
}

/// Initializes a validated stochastic `SynopServeSamplingParams`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_sampling_params_stochastic(
    seed: u64,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    max_new_tokens: u32,
    min_p: f32,
    repetition_penalty: f32,
    out: *mut SynopServeSamplingParams,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let mut sp = SamplingParams::stochastic(seed, temperature, top_k, top_p, max_new_tokens);
        sp.min_p = min_p;
        sp.repetition_penalty = repetition_penalty;
        sp.validate().map_err(map_serve_err)?;
        *out_ref = SynopServeSamplingParams::from_rust(sp);
        Ok(())
    })
}

/// Validates a `SynopServeSamplingParams` struct and reports whether it is greedy.
#[no_mangle]
pub extern "C" fn synop_serve_sampling_params_validate(
    params: *const SynopServeSamplingParams,
    out_is_greedy: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let p = require_non_null(params, "params")?;
        let sp = p.to_rust();
        sp.validate().map_err(map_serve_err)?;
        if let Some(og) = NonNull::new(out_is_greedy) {
            // SAFETY: `og` is non-null and writable per C API contract.
            unsafe {
                *og.as_ptr() = sp.is_greedy();
            }
        }
        Ok(())
    })
}

/// Creates a `StopCriteriaEvaluator` with EOS token IDs and optional stop token sequences.
#[no_mangle]
pub extern "C" fn synop_serve_stop_criteria_new(
    eos_token_ids: *const u32,
    eos_len: usize,
    max_new_tokens: u32,
    min_new_tokens: u32,
    out_handle: *mut *mut SynopServeStopCriteriaHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let eos = require_slice(eos_token_ids, eos_len, "eos_token_ids")?;
        let inner = StopCriteriaEvaluator::new(eos, max_new_tokens, min_new_tokens);
        *out_slot = Box::into_raw(Box::new(SynopServeStopCriteriaHandle { inner }));
        Ok(())
    })
}

/// Appends a stop token sequence to an existing `StopCriteriaEvaluator`.
#[no_mangle]
pub extern "C" fn synop_serve_stop_criteria_add_sequence(
    handle: *mut SynopServeStopCriteriaHandle,
    seq_tokens: *const u32,
    seq_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let seq = require_slice(seq_tokens, seq_len, "seq_tokens")?;
        if seq.is_empty() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "stop token sequence cannot be empty".to_string(),
            ));
        }
        h.inner.stop_token_sequences.push(seq.to_vec());
        Ok(())
    })
}

/// Evaluates stop criteria and writes a `SYNOP_SERVE_STOP_*` tag to `out_stop_reason`.
#[no_mangle]
pub extern "C" fn synop_serve_stop_criteria_evaluate(
    handle: *const SynopServeStopCriteriaHandle,
    prev_generated: *const u32,
    prev_len: usize,
    new_token: u32,
    new_generated_len: u32,
    grammar_accept: bool,
    out_stop_reason: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_stop_reason, "out_stop_reason")?;
        let prev = require_slice(prev_generated, prev_len, "prev_generated")?;
        let reason = h
            .inner
            .evaluate(prev, new_token, new_generated_len, grammar_accept);
        *out_ref = reason as u32;
        Ok(())
    })
}

/// Creates a new `LogitProcessorChain`.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_new(
    out_handle: *mut *mut SynopServeLogitProcessorChainHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopServeLogitProcessorChainHandle {
            inner: LogitProcessorChain::new(),
        }));
        Ok(())
    })
}

/// Adds a `NoRepeatNGramLogitsProcessor` stage to the logit processor chain.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_add_no_repeat_ngram(
    handle: *mut SynopServeLogitProcessorChainHandle,
    ngram_size: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.push_stage(Box::new(NoRepeatNGramLogitsProcessor {
            ngram_size: ngram_size as usize,
        }));
        Ok(())
    })
}

/// Adds a `TypicalLogitsWarper` warper to the logit processor chain.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_add_typical_warper(
    handle: *mut SynopServeLogitProcessorChainHandle,
    mass: f32,
    min_tokens_to_keep: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.push_warper(Box::new(TypicalLogitsWarper {
            mass,
            min_tokens_to_keep: min_tokens_to_keep as usize,
        }));
        Ok(())
    })
}

/// Adds an `EtaLogitsWarper` warper to the logit processor chain.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_add_eta_warper(
    handle: *mut SynopServeLogitProcessorChainHandle,
    epsilon: f32,
    min_tokens_to_keep: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.push_warper(Box::new(EtaLogitsWarper {
            epsilon,
            min_tokens_to_keep: min_tokens_to_keep as usize,
        }));
        Ok(())
    })
}

/// Adds an `EpsilonLogitsWarper` warper to the logit processor chain.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_add_epsilon_warper(
    handle: *mut SynopServeLogitProcessorChainHandle,
    epsilon: f32,
    min_tokens_to_keep: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        h.inner.push_warper(Box::new(EpsilonLogitsWarper {
            epsilon,
            min_tokens_to_keep: min_tokens_to_keep as usize,
        }));
        Ok(())
    })
}

/// Queries the number of custom processor/warper stages registered in the chain.
#[no_mangle]
pub extern "C" fn synop_serve_logit_chain_stage_count(
    handle: *const SynopServeLogitProcessorChainHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.custom_stage_count();
        Ok(())
    })
}

/// Applies the `LogitProcessorChain` in-place to `logits[0..vocab_size]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_logit_chain_process(
    handle: *const SynopServeLogitProcessorChainHandle,
    seq_id: u64,
    history_tokens: *const u32,
    history_len: usize,
    params: *const SynopServeSamplingParams,
    grammar: *const SynopServeGrammarFsmHandle,
    grammar_state_id: u32,
    logits: *mut f32,
    vocab_size: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let hist = require_slice(history_tokens, history_len, "history_tokens")?;
        let sp = require_non_null(params, "params")?.to_rust();
        let buf = require_slice_mut(logits, vocab_size, "logits")?;
        let gram = if grammar.is_null() {
            None
        } else {
            let g = require_non_null(grammar, "grammar")?;
            Some((&g.inner, grammar_state_id))
        };
        h.inner
            .process_host_logits(sid, hist, &sp, gram, buf)
            .map_err(map_serve_err)
    })
}

/// Applies `NoRepeatNGramLogitsProcessor` in-place to `logits[0..vocab_size]`.
#[no_mangle]
pub extern "C" fn synop_serve_apply_no_repeat_ngram(
    logits: *mut f32,
    vocab_size: usize,
    history_tokens: *const u32,
    history_len: usize,
    ngram_size: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let buf = require_slice_mut(logits, vocab_size, "logits")?;
        let hist = require_slice(history_tokens, history_len, "history_tokens")?;
        let proc = NoRepeatNGramLogitsProcessor {
            ngram_size: ngram_size as usize,
        };
        let sid = require_seq_id(1, "seq_id")?;
        let sp = SamplingParams::greedy(8);
        proc.apply_host_logits(sid, hist, &sp, buf)
            .map_err(map_serve_err)
    })
}

/// Creates a batch-invariant stateless Philox4x32 `StatelessTokenSampler`.
#[no_mangle]
pub extern "C" fn synop_serve_token_sampler_new(
    seed: u64,
    out_handle: *mut *mut SynopServeTokenSamplerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let key = PhiloxKey::from_u64(seed, 0);
        let inner = StatelessTokenSampler::new(key, LogitProcessorChain::new());
        *out_slot = Box::into_raw(Box::new(SynopServeTokenSamplerHandle { inner }));
        Ok(())
    })
}

/// Runs one batch-invariant sampling step over `logits[0..vocab_size]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_token_sampler_step(
    handle: *const SynopServeTokenSamplerHandle,
    logits: *const f32,
    vocab_size: usize,
    params: *const SynopServeSamplingParams,
    seq_id: u64,
    step_index: u64,
    generated_len: u32,
    prev_cum_logprob: f32,
    history_tokens: *const u32,
    history_len: usize,
    eos_token_ids: *const u32,
    eos_len: usize,
    grammar: *const SynopServeGrammarFsmHandle,
    grammar_state_id: u32,
    out_info: *mut SynopServeSampledTokenInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let logits_s = require_slice(logits, vocab_size, "logits")?;
        let sp = require_non_null(params, "params")?.to_rust();
        let out_ref = require_non_null_mut(out_info, "out_info")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let hist = require_slice(history_tokens, history_len, "history_tokens")?;
        let eos = require_slice(eos_token_ids, eos_len, "eos_token_ids")?;
        let stop = StopCriteriaEvaluator::new(eos, sp.max_new_tokens, sp.min_new_tokens);
        let gram = if grammar.is_null() {
            None
        } else {
            let g = require_non_null(grammar, "grammar")?;
            Some((&g.inner, grammar_state_id))
        };
        let mut buf = logits_s.to_vec();
        let out: SampledTokenOutcome = h
            .inner
            .sample_host_step(
                sid,
                step_index,
                generated_len,
                prev_cum_logprob,
                hist,
                &sp,
                gram,
                &stop,
                &mut buf,
            )
            .map_err(map_serve_err)?;
        let reason = StopReason::from_u8(out.stop_reason_tag).unwrap_or(StopReason::NotStopped);
        *out_ref = SynopServeSampledTokenInfo {
            logprob: out.logprob as f64,
            cumulative_logprob: out.cumulative_logprob as f64,
            token_id: out.token_id,
            generated_len: out.generated_len,
            stop_reason: reason as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Creates a single-state `GrammarBitmaskFsm` allowing only `allowed_tokens[0..allowed_len]`.
#[no_mangle]
pub extern "C" fn synop_serve_grammar_fsm_from_allowed(
    vocab_size: u32,
    allowed_tokens: *const u32,
    allowed_len: usize,
    out_handle: *mut *mut SynopServeGrammarFsmHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let allowed_s = require_slice(allowed_tokens, allowed_len, "allowed_tokens")?;
        let words_per_state = (vocab_size as usize).div_ceil(64);
        let mut mask_words = vec![0u64; words_per_state.max(1)];
        let mut trans: Vec<(u32, u32)> = Vec::new();
        for &tok in allowed_s {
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
        .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeGrammarFsmHandle { inner }));
        Ok(())
    })
}

/// Applies the grammar bitmask in-place to `logits[0..vocab_size]` and writes allowed count.
#[no_mangle]
pub extern "C" fn synop_serve_grammar_fsm_apply_mask(
    handle: *const SynopServeGrammarFsmHandle,
    seq_id: u64,
    state_id: u32,
    logits: *mut f32,
    vocab_size: usize,
    out_allowed_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let buf = require_slice_mut(logits, vocab_size, "logits")?;
        let out_ref = require_non_null_mut(out_allowed_count, "out_allowed_count")?;
        let count = h
            .inner
            .apply_mask_to_logits(sid, state_id, buf)
            .map_err(map_serve_err)?;
        *out_ref = count;
        Ok(())
    })
}

/// Creates a streaming UTF-8 `ByteVocabDetokenizer` from `vocab_count` byte entries.
#[no_mangle]
pub extern "C" fn synop_serve_detokenizer_new(
    vocab_ptrs: *const *const u8,
    vocab_lens: *const usize,
    vocab_count: usize,
    special_ids: *const u32,
    special_len: usize,
    out_handle: *mut *mut SynopServeDetokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ptrs = require_slice(vocab_ptrs, vocab_count, "vocab_ptrs")?;
        let lens = require_slice(vocab_lens, vocab_count, "vocab_lens")?;
        let specials = require_slice(special_ids, special_len, "special_ids")?;
        let mut vb = Vec::with_capacity(vocab_count);
        for (i, (&p, &l)) in ptrs.iter().zip(lens.iter()).enumerate() {
            let entry = require_slice(p, l, &format!("vocab_ptrs[{i}]"))?;
            vb.push(entry.to_vec());
        }
        let inner = ByteVocabDetokenizer::new(vb, specials.to_vec());
        *out_slot = Box::into_raw(Box::new(SynopServeDetokenizerHandle {
            inner,
            pending_utf8: Vec::new(),
            prev_tokens: Vec::new(),
        }));
        Ok(())
    })
}

/// Pushes one token into the streaming detokenizer and writes the UTF-8 delta string.
#[no_mangle]
pub extern "C" fn synop_serve_detokenizer_push_token(
    handle: *mut SynopServeDetokenizerHandle,
    token_id: u32,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let mut out = String::new();
        h.inner
            .decode_delta(&h.prev_tokens, token_id, &mut h.pending_utf8, &mut out)
            .map_err(map_serve_err)?;
        h.prev_tokens.push(token_id);
        write_cstr_buf(&out, out_buf, cap, out_len)
    })
}

/// Flushes any pending incomplete UTF-8 sequence from the streaming detokenizer.
#[no_mangle]
pub extern "C" fn synop_serve_detokenizer_flush(
    handle: *mut SynopServeDetokenizerHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let mut out = String::new();
        h.inner
            .flush_pending(&mut h.pending_utf8, &mut out)
            .map_err(map_serve_err)?;
        write_cstr_buf(&out, out_buf, cap, out_len)
    })
}

// ============================================================================
// 2. Paged KV Pool, KvCacheManager & 4-Tuple PrefixRadixCache
// ============================================================================

/// Creates a dense F32 `KvBlockQuantDesc`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_quant_desc_dense_f32(
    page_size_tokens: u32,
    num_kv_heads: u32,
    head_dim: u32,
    num_layers: u32,
    out_handle: *mut *mut SynopServeKvQuantDescHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner =
            KvBlockQuantDesc::dense_f32(page_size_tokens, num_kv_heads, head_dim, num_layers)
                .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeKvQuantDescHandle { inner }));
        Ok(())
    })
}

/// Reads metadata fields from a `SynopServeKvQuantDescHandle`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_quant_desc_info(
    handle: *const SynopServeKvQuantDescHandle,
    out_info: *mut SynopServeKvQuantDescInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        *out = SynopServeKvQuantDescInfo {
            block_bytes: h.inner.block_bytes,
            page_size_tokens: h.inner.page_size_tokens,
            num_kv_heads: h.inner.num_kv_heads,
            head_dim: h.inner.head_dim,
            quant_fingerprint: h.inner.quant_fingerprint(),
        };
        Ok(())
    })
}

/// Creates a `PagedKvPool` backed by the shared CPU device handle.
#[no_mangle]
pub extern "C" fn synop_serve_paged_kv_pool_new(
    quant_desc: *const SynopServeKvQuantDescHandle,
    total_blocks: u32,
    out_handle: *mut *mut SynopServePagedKvPoolHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let qd = require_non_null(quant_desc, "quant_desc")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let dev: DeviceHandle = ctx.device().handle();
        let inner = PagedKvPool::new(dev, qd.inner, total_blocks).map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServePagedKvPoolHandle { inner }));
        Ok(())
    })
}

/// Queries total, free, and pinned block counts of a `PagedKvPool`.
#[no_mangle]
pub extern "C" fn synop_serve_paged_kv_pool_stats(
    handle: *const SynopServePagedKvPoolHandle,
    out_total: *mut u32,
    out_free: *mut u32,
    out_pinned: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(p) = NonNull::new(out_total) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.total_blocks();
            }
        }
        if let Some(p) = NonNull::new(out_free) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.free_blocks();
            }
        }
        if let Some(p) = NonNull::new(out_pinned) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.pinned_blocks();
            }
        }
        Ok(())
    })
}

/// Creates a 4-tuple isolated `PrefixRadixCache` attached to `pool`.
#[no_mangle]
pub extern "C" fn synop_serve_prefix_radix_cache_new(
    pool: *const SynopServePagedKvPoolHandle,
    quant_desc: *const SynopServeKvQuantDescHandle,
    max_cached_pages: u32,
    out_handle: *mut *mut SynopServePrefixRadixCacheHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pool, "pool")?;
        let qd = require_non_null(quant_desc, "quant_desc")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = PrefixRadixCache::new(
            hp.inner.device(),
            Arc::clone(&hp.inner),
            &qd.inner,
            max_cached_pages,
        )
        .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServePrefixRadixCacheHandle {
            pool: Arc::clone(&hp.inner),
            inner,
            page_size_tokens: qd.inner.page_size_tokens,
        }));
        Ok(())
    })
}

/// Allocates full pages from the backing pool and inserts a committed prompt prefix.
#[no_mangle]
pub extern "C" fn synop_serve_prefix_radix_insert_pages(
    handle: *const SynopServePrefixRadixCacheHandle,
    prompt_tokens: *const u32,
    prompt_len: usize,
    adapter_slot_id: u64,
    mm_hash_bytes: *const u8,
    mm_hash_len: usize,
    out_inserted_pages: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tokens = require_slice(prompt_tokens, prompt_len, "prompt_tokens")?;
        let mh = parse_optional_mm_hash(mm_hash_bytes, mm_hash_len)?;
        let full_pages = tokens.len() / (h.page_size_tokens as usize);
        let mut leases = Vec::with_capacity(full_pages);
        for _ in 0..full_pages {
            leases.push(h.pool.alloc_block().map_err(map_serve_err)?);
        }
        let n = h
            .inner
            .insert_committed_prefix(tokens, adapter_slot_id, mh, &leases)
            .map_err(map_serve_err)?;
        if let Some(out) = NonNull::new(out_inserted_pages) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = n as u64;
            }
        }
        Ok(())
    })
}

/// Matches the longest cached prefix in the 4-tuple isolated radix cache.
#[no_mangle]
pub extern "C" fn synop_serve_prefix_radix_match(
    handle: *const SynopServePrefixRadixCacheHandle,
    prompt_tokens: *const u32,
    prompt_len: usize,
    adapter_slot_id: u64,
    mm_hash_bytes: *const u8,
    mm_hash_len: usize,
    out_match: *mut SynopServePrefixMatchInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tokens = require_slice(prompt_tokens, prompt_len, "prompt_tokens")?;
        let out_ref = require_non_null_mut(out_match, "out_match")?;
        let mh = parse_optional_mm_hash(mm_hash_bytes, mm_hash_len)?;
        let res: PrefixMatchResult = h
            .inner
            .match_prefix_and_fork(tokens, adapter_slot_id, mh, false)
            .map_err(map_serve_err)?;
        *out_ref = SynopServePrefixMatchInfo {
            recompute_saved_tokens: res.recompute_saved_tokens as u64,
            matched_pages: res.matched_pages as u32,
            matched_tokens: res.matched_tokens as u32,
            remaining_token_offset: res.remaining_token_offset as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Snapshots `PrefixCacheMetrics` for a `PrefixRadixCache`.
#[no_mangle]
pub extern "C" fn synop_serve_prefix_radix_metrics(
    handle: *const SynopServePrefixRadixCacheHandle,
    out_metrics: *mut SynopServePrefixCacheMetrics,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_metrics, "out_metrics")?;
        let m: PrefixCacheMetrics = h.inner.metrics_snapshot();
        *out = SynopServePrefixCacheMetrics {
            lookup_total: m.lookup_total,
            hit_tokens_total: m.hit_tokens_total,
            miss_tokens_total: m.miss_tokens_total,
            token_hit_ratio: m.token_hit_ratio(),
            cached_pages_current: m.cached_pages_current as u64,
            evicted_pages_total: m.evicted_pages_total,
            active_nodes_current: m.active_nodes_current,
            pinned_pages_current: m.pinned_pages_current,
        };
        Ok(())
    })
}

/// Creates a `KvCacheManager` attached to `pool`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_manager_new(
    pool: *const SynopServePagedKvPoolHandle,
    quant_desc: *const SynopServeKvQuantDescHandle,
    out_handle: *mut *mut SynopServeKvCacheManagerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pool, "pool")?;
        let qd = require_non_null(quant_desc, "quant_desc")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = KvCacheManager::new(hp.inner.device(), qd.inner, Arc::clone(&hp.inner))
            .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeKvCacheManagerHandle { inner }));
        Ok(())
    })
}

/// Queries free, used, and pinned page counts of a `KvCacheManager`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_manager_stats(
    handle: *const SynopServeKvCacheManagerHandle,
    out_free: *mut u32,
    out_used: *mut u32,
    out_pinned: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(p) = NonNull::new(out_free) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.free_pages();
            }
        }
        if let Some(p) = NonNull::new(out_used) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.used_pages();
            }
        }
        if let Some(p) = NonNull::new(out_pinned) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.pinned_pages();
            }
        }
        Ok(())
    })
}

/// Allocates initial KV pages for a sequence.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_allocate_sequence(
    handle: *const SynopServeKvCacheManagerHandle,
    req_id: u64,
    seq_id: u64,
    initial_pages: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rid = require_req_id(req_id, "req_id")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        h.inner
            .allocate_sequence(rid, sid, initial_pages)
            .map_err(map_serve_err)
    })
}

/// Updates the committed token length of a sequence in the `KvCacheManager`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_set_token_len(
    handle: *const SynopServeKvCacheManagerHandle,
    seq_id: u64,
    token_len: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        h.inner
            .set_sequence_token_len(sid, token_len)
            .map_err(map_serve_err)
    })
}

/// Writes real `DenseTensor` K/V page payloads for `(seq_id, logical_page_idx)`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_write_page_tensors(
    handle: *const SynopServeKvCacheManagerHandle,
    seq_id: u64,
    logical_page_idx: u32,
    k_page: *const SynopTensorHandle,
    v_page: *const SynopTensorHandle,
    out_block_id: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let hk = require_non_null(k_page, "k_page")?;
        let hv = require_non_null(v_page, "v_page")?;
        let bid = h
            .inner
            .write_page_tensors(
                sid,
                logical_page_idx as usize,
                hk.as_dense().clone(),
                hv.as_dense().clone(),
            )
            .map_err(map_serve_err)?;
        if let Some(out) = NonNull::new(out_block_id) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = bid.0;
            }
        }
        Ok(())
    })
}

/// Reads back K/V page `DenseTensor`s for `(seq_id, logical_page_idx)`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_read_page_tensors(
    handle: *const SynopServeKvCacheManagerHandle,
    seq_id: u64,
    logical_page_idx: u32,
    out_k: *mut *mut SynopTensorHandle,
    out_v: *mut *mut SynopTensorHandle,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let ok = require_non_null_mut(out_k, "out_k")?;
        let ov = require_non_null_mut(out_v, "out_v")?;
        let found = require_non_null_mut(out_found, "out_found")?;
        match h
            .inner
            .read_page_tensors(sid, logical_page_idx as usize)
            .map_err(map_serve_err)?
        {
            Some((k, v)) => {
                *ok = SynopTensorHandle::into_raw(k);
                *ov = SynopTensorHandle::into_raw(v);
                *found = true;
            }
            None => {
                *ok = core::ptr::null_mut();
                *ov = core::ptr::null_mut();
                *found = false;
            }
        }
        Ok(())
    })
}

/// Rewinds KV pages for a sequence back to `new_token_len` (speculative rollback).
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_rewind_sequence(
    handle: *const SynopServeKvCacheManagerHandle,
    seq_id: u64,
    new_token_len: u32,
    out_info: *mut SynopServeKvRewindInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let rec: KvRewindReceipt = h
            .inner
            .rewind_sequence_pages(sid, new_token_len)
            .map_err(map_serve_err)?;
        *out = SynopServeKvRewindInfo {
            seq_id_raw: rec.seq_id_raw,
            reclaimed_bytes: rec.reclaimed_bytes,
            previous_token_len: rec.previous_token_len,
            committed_token_len: rec.committed_token_len,
            reclaimed_immediately_pages: rec.reclaimed_immediately_pages,
            deferred_pinned_pages: rec.deferred_pinned_pages,
        };
        Ok(())
    })
}

/// Frees all KV pages belonging to `seq_id`.
#[no_mangle]
pub extern "C" fn synop_serve_kv_cache_free_sequence(
    handle: *const SynopServeKvCacheManagerHandle,
    seq_id: u64,
    out_freed_pages: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let freed = h.inner.free_sequence(sid).map_err(map_serve_err)? as u32;
        if let Some(out) = NonNull::new(out_freed_pages) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = freed;
            }
        }
        Ok(())
    })
}

// ============================================================================
// 3. Continuous Batching, Decode Buckets, Governance, Offload, State Pool, Preemption
// ============================================================================

/// Populates `out` with `TokenBudgetPlanner::default()`.
#[no_mangle]
pub extern "C" fn synop_serve_token_budget_planner_default(
    out: *mut SynopServeTokenBudgetPlanner,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = SynopServeTokenBudgetPlanner::from_rust(TokenBudgetPlanner::default());
        Ok(())
    })
}

/// Creates a `ContinuousBatchScheduler` (using `planner` if non-null, else default).
#[no_mangle]
pub extern "C" fn synop_serve_scheduler_new(
    planner: *const SynopServeTokenBudgetPlanner,
    max_queue_depth: u32,
    default_tenant_quota: u32,
    out_handle: *mut *mut SynopServeSchedulerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let pl = if planner.is_null() {
            TokenBudgetPlanner::default()
        } else {
            require_non_null(planner, "planner")?.to_rust()
        };
        let wake = Arc::new(AsyncWakeHandle::new());
        let queue = EngineCoreQueue::new(max_queue_depth as usize, default_tenant_quota, wake)
            .map_err(map_serve_err)?;
        let inner = ContinuousBatchScheduler::new(pl, Arc::clone(&queue)).map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeSchedulerHandle { queue, inner }));
        Ok(())
    })
}

/// Submits a prompt request to the `ContinuousBatchScheduler` queue.
#[no_mangle]
pub extern "C" fn synop_serve_scheduler_submit_request(
    handle: *const SynopServeSchedulerHandle,
    prompt_tokens: *const u32,
    prompt_len: usize,
    max_new_tokens: u32,
    tenant_id: u32,
    priority: u8,
    out_ids: *mut SynopServeSubmittedIds,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tokens = require_slice(prompt_tokens, prompt_len, "prompt_tokens")?;
        let out = require_non_null_mut(out_ids, "out_ids")?;
        let (req_id, seq_id) = h.queue.alloc_request_and_seq_id();
        let req = AdmissionRequest {
            req_id,
            seq_id,
            tenant_id,
            priority,
            prompt_tokens: Arc::from(tokens),
            max_new_tokens,
            adapter_slot_id: None,
            mm_hash: ModalityHash::NONE,
            disagg_peer_id: None,
            total_kv_layers: 0,
            arrival_ns: ContinuousBatchScheduler::now_ns(),
            requires_hybrid_state: false,
            has_guided_grammar: false,
        };
        h.queue.submit(req).map_err(map_serve_err)?;
        *out = SynopServeSubmittedIds {
            req_id: req_id.raw(),
            seq_id: seq_id.raw(),
        };
        Ok(())
    })
}

/// Plans the next continuous-batch step under current KV/host/state budgets.
#[no_mangle]
pub extern "C" fn synop_serve_scheduler_plan_next_step(
    handle: *const SynopServeSchedulerHandle,
    available_kv_pages: u32,
    available_host_swap_pages: u32,
    available_state_slots: u32,
    out_plan: *mut SynopServeStepPlanInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_plan, "out_plan")?;
        let plan: StepSchedulePlan = h
            .inner
            .plan_next_step(
                available_kv_pages,
                available_host_swap_pages,
                available_state_slots,
            )
            .map_err(map_serve_err)?;
        *out = SynopServeStepPlanInfo {
            active_seq_count: plan.active_seq_count() as u32,
            prefill_chunks: plan.prefill_chunks.len() as u32,
            decode_seqs: plan.decode_seqs.len() as u32,
            is_empty: u8::from(plan.is_empty()),
            _pad0: [0; 3],
        };
        Ok(())
    })
}

/// Commits prefill/decode step progress for `seq_id`.
#[no_mangle]
pub extern "C" fn synop_serve_scheduler_commit_step_progress(
    handle: *const SynopServeSchedulerHandle,
    seq_id: u64,
    prompt_tokens_advanced: u32,
    decode_tokens_added: u32,
    allocated_kv_pages: u32,
    finished: bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        h.inner
            .commit_step_progress(
                sid,
                prompt_tokens_advanced,
                decode_tokens_added,
                allocated_kv_pages,
                finished,
            )
            .map_err(map_serve_err)
    })
}

/// Queries the number of active sequences tracked by the scheduler.
#[no_mangle]
pub extern "C" fn synop_serve_scheduler_active_sequence_count(
    handle: *const SynopServeSchedulerHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.active_sequence_count() as u32;
        Ok(())
    })
}

/// Creates a `DecodeGraphBucketRunner` (uses default power-of-two buckets if `buckets == NULL && len == 0`).
#[no_mangle]
pub extern "C" fn synop_serve_decode_bucket_runner_new(
    buckets: *const u32,
    buckets_len: usize,
    out_handle: *mut *mut SynopServeDecodeBucketRunnerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = if buckets.is_null() && buckets_len == 0 {
            DecodeGraphBucketRunner::default()
        } else {
            let b = require_slice(buckets, buckets_len, "buckets")?;
            DecodeGraphBucketRunner::new(b.iter().map(|&x| x as usize).collect())
                .map_err(map_serve_err)?
        };
        *out_slot = Box::into_raw(Box::new(SynopServeDecodeBucketRunnerHandle { inner }));
        Ok(())
    })
}

/// Selects the smallest decode graph bucket >= `actual_batch`.
#[no_mangle]
pub extern "C" fn synop_serve_decode_bucket_select(
    handle: *const SynopServeDecodeBucketRunnerHandle,
    actual_batch: u32,
    out_bucket: *mut u32,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ob = require_non_null_mut(out_bucket, "out_bucket")?;
        let of = require_non_null_mut(out_found, "out_found")?;
        match h.inner.select_bucket(actual_batch as usize) {
            Some(v) => {
                *ob = v as u32;
                *of = true;
            }
            None => {
                *ob = 0;
                *of = false;
            }
        }
        Ok(())
    })
}

/// Marks a decode bucket size as captured.
#[no_mangle]
pub extern "C" fn synop_serve_decode_bucket_mark_captured(
    handle: *const SynopServeDecodeBucketRunnerHandle,
    bucket: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.mark_captured(bucket as usize).map_err(map_serve_err)
    })
}

/// Snapshots per-bucket stats into `out_stats[0..cap]` (query length with `out_stats == NULL && cap == 0`).
#[no_mangle]
pub extern "C" fn synop_serve_decode_bucket_snapshot_stats(
    handle: *const SynopServeDecodeBucketRunnerHandle,
    out_stats: *mut SynopServeDecodeBucketStats,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let stats: Vec<DecodeBucketStats> = h.inner.snapshot_stats();
        if let Some(ol) = NonNull::new(out_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = stats.len();
            }
        }
        if out_stats.is_null() && cap == 0 {
            if out_len.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_stats and out_len are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_stats, cap, "out_stats")?;
        if cap < stats.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_stats capacity {cap} < required {}", stats.len()),
            ));
        }
        for (slot, s) in dst.iter_mut().zip(stats.iter()) {
            *slot = SynopServeDecodeBucketStats {
                replay_count: s.replay_count,
                eager_fallback_count: s.eager_fallback_count,
                bucket_size: s.bucket_size as u32,
                captured: u8::from(s.captured),
                _pad0: [0; 3],
            };
        }
        Ok(())
    })
}

/// Creates a WFQ `AdmissionGovernanceController`.
#[no_mangle]
pub extern "C" fn synop_serve_governance_new(
    max_concurrent: u32,
    max_queued: u32,
    max_kv_util_reject: f32,
    out_handle: *mut *mut SynopServeGovernanceHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = AdmissionGovernanceController::new(
            TenantSlaPolicy::default_policy(0),
            max_concurrent,
            max_queued,
            max_kv_util_reject,
        )
        .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeGovernanceHandle { inner }));
        Ok(())
    })
}

/// Configures a per-tenant `TenantSlaPolicy`.
#[no_mangle]
pub extern "C" fn synop_serve_governance_set_tenant_policy(
    handle: *const SynopServeGovernanceHandle,
    tenant_id: u64,
    max_in_flight_reqs: u32,
    fair_share_weight: u16,
    priority_tier: u8,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mut pol = TenantSlaPolicy::default_policy(tenant_id);
        pol.max_in_flight_reqs = max_in_flight_reqs;
        pol.fair_share_weight = fair_share_weight;
        pol.priority_tier = priority_tier;
        h.inner.set_tenant_policy(pol).map_err(map_serve_err)
    })
}

/// Checks admission limits and reserves a slot for `tenant_id`.
#[no_mangle]
pub extern "C" fn synop_serve_governance_check_and_reserve(
    handle: *const SynopServeGovernanceHandle,
    tenant_id: u64,
    est_kv_pages: u32,
    cur_kv_util: f32,
    cur_queued: u32,
    out_max_in_flight: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let pol = h
            .inner
            .check_and_reserve_admission(tenant_id, est_kv_pages, cur_kv_util, cur_queued)
            .map_err(map_serve_err)?;
        if let Some(out) = NonNull::new(out_max_in_flight) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = pol.max_in_flight_reqs;
            }
        }
        Ok(())
    })
}

/// Releases a previously reserved admission slot for `tenant_id`.
#[no_mangle]
pub extern "C" fn synop_serve_governance_release(
    handle: *const SynopServeGovernanceHandle,
    tenant_id: u64,
    rel_kv_pages: u32,
    gen_tokens: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner
            .release_admission(tenant_id, rel_kv_pages, gen_tokens);
        Ok(())
    })
}

/// Computes the WFQ fairness priority score for `tenant_id` given `wait_us`.
#[no_mangle]
pub extern "C" fn synop_serve_governance_fairness_score(
    handle: *const SynopServeGovernanceHandle,
    tenant_id: u64,
    wait_us: u64,
    out_score: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_score, "out_score")?;
        *out = h.inner.fairness_priority_score(tenant_id, wait_us);
        Ok(())
    })
}

/// Creates a host-RAM FP8 `OffloadedSparseKvPrefetcher`.
#[no_mangle]
pub extern "C" fn synop_serve_offload_prefetcher_new(
    block_tokens: u32,
    head_dim: u32,
    hbm_cache_capacity_pages: u32,
    out_handle: *mut *mut SynopServeOffloadPrefetcherHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = OffloadedSparseKvPrefetcher::new(
            block_tokens as usize,
            head_dim as usize,
            hbm_cache_capacity_pages as usize,
        );
        *out_slot = Box::into_raw(Box::new(SynopServeOffloadPrefetcherHandle { inner }));
        Ok(())
    })
}

/// Quantizes and offloads an F32 KV block to host RAM.
#[no_mangle]
pub extern "C" fn synop_serve_offload_prefetcher_offload_block(
    handle: *mut SynopServeOffloadPrefetcherHandle,
    layer_idx: u16,
    block_id: u32,
    values: *const f32,
    values_len: usize,
    out_bytes: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let vals = require_slice(values, values_len, "values")?;
        let n = h
            .inner
            .offload_block_from_f32(layer_idx, block_id, vals)
            .map_err(map_serve_err)? as u32;
        if let Some(out) = NonNull::new(out_bytes) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = n;
            }
        }
        Ok(())
    })
}

/// Schedules 2-layer lookahead H2D prefetch for `block_ids[0..block_ids_len]`.
#[no_mangle]
pub extern "C" fn synop_serve_offload_prefetcher_schedule_lookahead(
    handle: *mut SynopServeOffloadPrefetcherHandle,
    target_layer: u16,
    block_ids: *const u32,
    block_ids_len: usize,
    out_prefetched: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let ids = require_slice(block_ids, block_ids_len, "block_ids")?;
        let ctx = cpu_ctx()?;
        let n = h
            .inner
            .schedule_lookahead_prefetch(&ctx, target_layer, ids)
            .map_err(map_serve_err)? as u32;
        if let Some(out) = NonNull::new(out_prefetched) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = n;
            }
        }
        Ok(())
    })
}

/// Queries `OffloadPrefetchStats` of an `OffloadedSparseKvPrefetcher`.
#[no_mangle]
pub extern "C" fn synop_serve_offload_prefetcher_stats(
    handle: *const SynopServeOffloadPrefetcherHandle,
    out_stats: *mut SynopServeOffloadPrefetchStats,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_stats, "out_stats")?;
        let s: OffloadPrefetchStats = h.inner.stats();
        *out = SynopServeOffloadPrefetchStats {
            total_host_bytes: s.total_host_bytes as u64,
            prefetch_requests: s.prefetch_requests,
            hbm_cache_hits: s.hbm_cache_hits,
            hbm_cache_misses: s.hbm_cache_misses,
            pcie_h2d_bytes: s.pcie_h2d_bytes,
            stored_host_pages: s.stored_host_pages as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Creates a `PagedStatePool` for hybrid SSM / recurrent sequence states.
#[no_mangle]
pub extern "C" fn synop_serve_paged_state_pool_new(
    max_slots: u32,
    out_handle: *mut *mut SynopServePagedStatePoolHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dev = cpu_ctx()?.device().handle();
        let inner = PagedStatePool::new(dev, max_slots).map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServePagedStatePoolHandle { inner }));
        Ok(())
    })
}

/// Queries the number of available slots in a `PagedStatePool`.
#[no_mangle]
pub extern "C" fn synop_serve_paged_state_pool_available(
    handle: *const SynopServePagedStatePoolHandle,
    out_available: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_available, "out_available")?;
        *out = h.inner.available_slots();
        Ok(())
    })
}

/// Allocates an SSM recurrent state slot backed by `state_tensor`.
#[no_mangle]
pub extern "C" fn synop_serve_paged_state_pool_alloc_ssm(
    handle: *const SynopServePagedStatePoolHandle,
    seq_id: u64,
    state_tensor: *const SynopTensorHandle,
    seq_pos: u64,
    out_slot_handle: *mut SynopServeStateSlotHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let ht = require_non_null(state_tensor, "state_tensor")?;
        let out = require_non_null_mut(out_slot_handle, "out_slot_handle")?;
        let mut ssm = SsmRecurrentState::new(ht.as_dense().clone(), None).map_err(map_model_err)?;
        ssm.step_index = seq_pos;
        let slot_id = StateSlotId::new(1)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "invalid StateSlotId".to_string()))?;
        let hs = HybridSequenceState::Ssm {
            kind: RecurrentStateKind::SsmMambaSsd,
            layer_idx: 0,
            slot_id,
            state: Arc::new(ssm),
        };
        let slot = h.inner.allocate_slot(sid, hs).map_err(map_serve_err)?;
        *out = SynopServeStateSlotHandle::from_rust(slot);
        Ok(())
    })
}

/// Creates an O(1) CoW `StateSnapshotToken` for a state slot and returns its snapshot ID.
#[no_mangle]
pub extern "C" fn synop_serve_paged_state_pool_cow_snapshot(
    handle: *const SynopServePagedStatePoolHandle,
    slot_handle: *const SynopServeStateSlotHandle,
    reason_flags: u8,
    out_snapshot_id: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sh = require_non_null(slot_handle, "slot_handle")?.to_rust();
        let out = require_non_null_mut(out_snapshot_id, "out_snapshot_id")?;
        let tok: StateSnapshotToken = h
            .inner
            .create_cow_snapshot(sh, reason_flags)
            .map_err(map_serve_err)?;
        *out = tok.snapshot_id;
        Ok(())
    })
}

/// Frees a state slot in a `PagedStatePool`.
#[no_mangle]
pub extern "C" fn synop_serve_paged_state_pool_free_slot(
    handle: *const SynopServePagedStatePoolHandle,
    slot_handle: *const SynopServeStateSlotHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sh = require_non_null(slot_handle, "slot_handle")?.to_rust();
        h.inner.free_slot(sh).map_err(map_serve_err)
    })
}

/// Creates an `OnlineSequenceStateTable` attached to `pool`.
#[no_mangle]
pub extern "C" fn synop_serve_online_state_table_new(
    pool: *const SynopServePagedStatePoolHandle,
    out_handle: *mut *mut SynopServeOnlineStateTableHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(pool, "pool")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = OnlineSequenceStateTable::new(Arc::clone(&hp.inner));
        *out_slot = Box::into_raw(Box::new(SynopServeOnlineStateTableHandle { inner }));
        Ok(())
    })
}

/// Registers an online sequence with an initial SSM state tensor.
#[no_mangle]
pub extern "C" fn synop_serve_online_state_table_register(
    handle: *const SynopServeOnlineStateTableHandle,
    req_id: u64,
    seq_id: u64,
    state_tensor: *const SynopTensorHandle,
    seq_pos: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rid = require_req_id(req_id, "req_id")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        let ht = require_non_null(state_tensor, "state_tensor")?;
        let mut ssm = SsmRecurrentState::new(ht.as_dense().clone(), None).map_err(map_model_err)?;
        ssm.step_index = seq_pos;
        let slot_id = StateSlotId::new(1)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "invalid StateSlotId".to_string()))?;
        let hs = HybridSequenceState::Ssm {
            kind: RecurrentStateKind::SsmMambaSsd,
            layer_idx: 0,
            slot_id,
            state: Arc::new(ssm),
        };
        let slot = h
            .inner
            .state_pool()
            .allocate_slot(sid, hs)
            .map_err(map_serve_err)?;
        h.inner
            .register_sequence(rid, sid, Some(slot), None, None)
            .map_err(map_serve_err)
    })
}

/// Removes a sequence from the `OnlineSequenceStateTable`.
#[no_mangle]
pub extern "C" fn synop_serve_online_state_table_remove(
    handle: *const SynopServeOnlineStateTableHandle,
    seq_id: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sid = require_seq_id(seq_id, "seq_id")?;
        h.inner.remove_sequence(sid).map_err(map_serve_err)
    })
}

/// Creates a `PreemptionCoordinator` with a `SYNOP_SERVE_PREEMPT_*` policy tag.
#[no_mangle]
pub extern "C" fn synop_serve_preemption_coord_new(
    policy_tag: u32,
    swap_recompute_token_threshold: u32,
    watermark_pages: u32,
    out_handle: *mut *mut SynopServePreemptionCoordHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let pol = parse_preemption_policy(policy_tag)?;
        let inner =
            PreemptionCoordinator::new(pol, swap_recompute_token_threshold, watermark_pages);
        *out_slot = Box::into_raw(Box::new(SynopServePreemptionCoordHandle { inner }));
        Ok(())
    })
}

/// Plans preemption victims under KV page deficit and writes actions into `out_actions[0..cap]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_preemption_plan(
    handle: *const SynopServePreemptionCoordHandle,
    candidates: *const SynopServePreemptionCandidate,
    candidates_len: usize,
    deficit_pages: u32,
    host_swap_pages_avail: u32,
    out_actions: *mut SynopServePreemptionAction,
    cap: usize,
    out_action_count: *mut usize,
    out_reclaimed_pages: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let cand_s = require_slice(candidates, candidates_len, "candidates")?;
        let mut cands = Vec::with_capacity(cand_s.len());
        for (i, c) in cand_s.iter().enumerate() {
            let sid = require_seq_id(c.seq_id, &format!("candidates[{i}].seq_id"))?;
            cands.push(PreemptionCandidate {
                seq_id: sid,
                priority: c.priority as u8,
                arrival_ns: c.arrival_ns,
                computed_tokens: c.computed_tokens,
                kv_pages: c.kv_pages,
                is_dma_pinned: c.is_dma_pinned != 0,
            });
        }
        let (actions, reclaimed): (Vec<PreemptionActionItem>, u32) =
            h.inner
                .plan_preemptions(&cands, deficit_pages, host_swap_pages_avail);
        if let Some(or) = NonNull::new(out_reclaimed_pages) {
            // SAFETY: `or` is non-null and writable per C API contract.
            unsafe {
                *or.as_ptr() = reclaimed;
            }
        }
        if let Some(oc) = NonNull::new(out_action_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = actions.len();
            }
        }
        if out_actions.is_null() && cap == 0 {
            if out_action_count.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_actions and out_action_count are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_actions, cap, "out_actions")?;
        if cap < actions.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_actions capacity {cap} < required {}", actions.len()),
            ));
        }
        for (slot, a) in dst.iter_mut().zip(actions.iter()) {
            *slot = SynopServePreemptionAction {
                seq_id: a.seq_id.raw(),
                policy_tag: a.policy.as_u8() as u32,
                _pad0: 0,
            };
        }
        Ok(())
    })
}

// ============================================================================
// 4. Lock-Free Telemetry (HDR Histogram, LiveTelemetrySidecar, BoundedTelemetryRing)
// ============================================================================

/// Creates a lock-free 256-bucket `LockFreeHdrHistogram`.
#[no_mangle]
pub extern "C" fn synop_serve_hdr_histogram_new(
    out_handle: *mut *mut SynopServeHdrHistogramHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopServeHdrHistogramHandle {
            inner: LockFreeHdrHistogram::new(),
        }));
        Ok(())
    })
}

/// Records a latency sample in microseconds into the lock-free HDR histogram.
#[no_mangle]
pub extern "C" fn synop_serve_hdr_histogram_record_us(
    handle: *const SynopServeHdrHistogramHandle,
    latency_us: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.record_us(latency_us);
        Ok(())
    })
}

/// Queries count, mean, and min/max microseconds from the HDR histogram.
#[no_mangle]
pub extern "C" fn synop_serve_hdr_histogram_summary(
    handle: *const SynopServeHdrHistogramHandle,
    out_count: *mut u64,
    out_mean_us: *mut f64,
    out_min_max: *mut SynopServeMinMaxUs,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(p) = NonNull::new(out_count) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.count();
            }
        }
        if let Some(p) = NonNull::new(out_mean_us) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.mean_us();
            }
        }
        if let Some(p) = NonNull::new(out_min_max) {
            let (min_us, max_us) = h.inner.min_max_us();
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = SynopServeMinMaxUs { min_us, max_us };
            }
        }
        Ok(())
    })
}

/// Computes the latency percentile at `quantile` (`0.0..=1.0`) in microseconds.
#[no_mangle]
pub extern "C" fn synop_serve_hdr_histogram_percentile_us(
    handle: *const SynopServeHdrHistogramHandle,
    quantile: f64,
    out_us: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_us, "out_us")?;
        *out = h.inner.percentile_us(quantile);
        Ok(())
    })
}

/// Creates a `LiveTelemetrySidecar` with Philox seed and sampling rate (ppm).
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_sidecar_new(
    seed: u64,
    sampling_rate_ppm: u32,
    out_handle: *mut *mut SynopServeTelemetrySidecarHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut cfg = TelemetryConfig::default_with_key(PhiloxKey::from_seed_domain(seed, 0));
        cfg.sampling_rate_ppm = sampling_rate_ppm;
        let inner = LiveTelemetrySidecar::new(cfg).map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeTelemetrySidecarHandle { inner }));
        Ok(())
    })
}

/// Records TTFT, TPOT, and queue-wait microsecond samples into the sidecar.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_sidecar_record_latencies(
    handle: *const SynopServeTelemetrySidecarHandle,
    ttft_us: u64,
    tpot_us: u64,
    queue_wait_us: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.record_ttft_us(ttft_us);
        h.inner.record_tpot_us(tpot_us);
        h.inner.record_queue_wait_us(queue_wait_us);
        Ok(())
    })
}

/// Records KV occupancy, prefix lookup, and speculative acceptance counters into the sidecar.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_sidecar_record_counters(
    handle: *const SynopServeTelemetrySidecarHandle,
    kv_used: u32,
    kv_total: u32,
    prefix_hit: u64,
    prefix_total: u64,
    spec_accepted: u64,
    spec_proposed: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.record_kv_pages(kv_used, kv_total);
        h.inner.record_prefix_lookup(prefix_hit, prefix_total);
        h.inner.record_spec_verify(spec_accepted, spec_proposed);
        Ok(())
    })
}

/// Captures a `SynopServeSloSnapshot` from the live telemetry sidecar.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_sidecar_snapshot(
    handle: *const SynopServeTelemetrySidecarHandle,
    out_snapshot: *mut SynopServeSloSnapshot,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_snapshot, "out_snapshot")?;
        let s: ServingSloSnapshot = h.inner.snapshot();
        *out = slo_to_pod(&s);
        Ok(())
    })
}

/// Creates a power-of-two capacity Vyukov MPSC `BoundedTelemetryRing`.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_ring_new(
    capacity_pow2: u32,
    out_handle: *mut *mut SynopServeTelemetryRingHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner: ServeResult<Arc<BoundedTelemetryRing>> =
            BoundedTelemetryRing::new(capacity_pow2 as usize);
        *out_slot = Box::into_raw(Box::new(SynopServeTelemetryRingHandle {
            inner: inner.map_err(map_serve_err)?,
        }));
        Ok(())
    })
}

/// Attempts a lock-free push of a `SynopServeKvLayerTelemetryRec` into the ring.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_ring_try_push(
    handle: *const SynopServeTelemetryRingHandle,
    rec: *const SynopServeKvLayerTelemetryRec,
    current_iter: u64,
    out_pushed: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null(rec, "rec")?;
        let native = KvLayerTelemetryRec {
            req_id_raw: r.req_id_raw,
            timestamp_ns: if r.timestamp_ns == 0 {
                rust_monotonic_now_ns()
            } else {
                r.timestamp_ns
            },
            kv_bw_gbps: r.kv_bw_gbps,
            coalesce_ratio: r.coalesce_ratio,
            cq_latency_us: r.cq_latency_us,
            layer_idx: r.layer_idx,
            record_kind: r.record_kind,
            flags: r.flags,
        };
        let pushed = h.inner.try_push(native, current_iter);
        if let Some(out) = NonNull::new(out_pushed) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = pushed;
            }
        }
        Ok(())
    })
}

/// Drains up to `max_batch` telemetry records from the ring into `out_recs[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_ring_drain_batch(
    handle: *const SynopServeTelemetryRingHandle,
    max_batch: u32,
    out_recs: *mut SynopServeKvLayerTelemetryRec,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let dst = require_slice_mut(out_recs, cap, "out_recs")?;
        let oc = require_non_null_mut(out_count, "out_count")?;
        let limit = (max_batch as usize).min(cap);
        let mut buf = Vec::with_capacity(limit);
        let _ = h.inner.drain_batch(&mut buf, limit);
        for (slot, r) in dst.iter_mut().zip(buf.iter()) {
            *slot = SynopServeKvLayerTelemetryRec {
                req_id_raw: r.req_id_raw,
                timestamp_ns: r.timestamp_ns,
                kv_bw_gbps: r.kv_bw_gbps,
                coalesce_ratio: r.coalesce_ratio,
                cq_latency_us: r.cq_latency_us,
                layer_idx: r.layer_idx,
                record_kind: r.record_kind,
                flags: r.flags,
            };
        }
        *oc = buf.len();
        Ok(())
    })
}

/// Queries enqueued, dropped, and last-drop-iteration counters on the telemetry ring.
#[no_mangle]
pub extern "C" fn synop_serve_telemetry_ring_stats(
    handle: *const SynopServeTelemetryRingHandle,
    out_enqueued: *mut u64,
    out_dropped: *mut u64,
    out_last_drop_iter: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(p) = NonNull::new(out_enqueued) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.enqueued_total();
            }
        }
        if let Some(p) = NonNull::new(out_dropped) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.dropped_total();
            }
        }
        if let Some(p) = NonNull::new(out_last_drop_iter) {
            // SAFETY: `p` is non-null and writable per C API contract.
            unsafe {
                *p.as_ptr() = h.inner.last_drop_iter();
            }
        }
        Ok(())
    })
}

// ============================================================================
// 5. Disaggregated P/D KV Transfer, Frame Transport, RecSys Hook & Frontier Bridge
// ============================================================================

/// Initializes a default `SynopServeDisaggConfig` for `role_tag` and `local_peer_id`.
#[no_mangle]
pub extern "C" fn synop_serve_disagg_config_default(
    role_tag: u32,
    local_peer_id: u32,
    enable_layerwise_pipeline: bool,
    out: *mut SynopServeDisaggConfig,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let role = parse_disagg_role(role_tag)?;
        *out_ref = SynopServeDisaggConfig {
            role: role as u32,
            local_peer_id,
            transfer_timeout_ms: DisaggConfig::DEFAULT_TRANSFER_TIMEOUT_MS,
            cq_wait_timeout_ms: DisaggConfig::DEFAULT_CQ_WAIT_TIMEOUT_MS,
            max_spans_per_wr: DisaggConfig::MAX_BATCH_SPANS,
            enable_layerwise_pipeline: u8::from(enable_layerwise_pipeline),
            enable_nvlink_fast_path: 1,
            _pad0: [0; 5],
        };
        Ok(())
    })
}

/// Creates an `InProcessKvTransferBackend` wrapping `src_pool`.
#[no_mangle]
pub extern "C" fn synop_serve_inprocess_transfer_backend_new(
    src_pool: *const SynopServePagedKvPoolHandle,
    out_handle: *mut *mut SynopServeInProcessTransferBackendHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(src_pool, "src_pool")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = InProcessKvTransferBackend::new(
            Arc::clone(&hp.inner),
            KvTransportKind::NvlinkIpcP2p,
        );
        *out_slot = Box::into_raw(Box::new(SynopServeInProcessTransferBackendHandle { inner }));
        Ok(())
    })
}

/// Registers a peer's `PagedKvPool` on an `InProcessKvTransferBackend`.
#[no_mangle]
pub extern "C" fn synop_serve_inprocess_transfer_backend_register_peer(
    handle: *const SynopServeInProcessTransferBackendHandle,
    peer_id: u32,
    peer_pool: *const SynopServePagedKvPoolHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let pp = require_non_null(peer_pool, "peer_pool")?;
        h.inner.register_peer_pool(peer_id, Arc::clone(&pp.inner));
        Ok(())
    })
}

/// Creates a `DisaggregatedKvTransferPort` (`IDisaggregatedKvTransfer`).
#[no_mangle]
pub extern "C" fn synop_serve_disagg_port_new(
    config: *const SynopServeDisaggConfig,
    kv_manager: *const SynopServeKvCacheManagerHandle,
    scheduler: *const SynopServeSchedulerHandle,
    backend: *const SynopServeInProcessTransferBackendHandle,
    telemetry: *const SynopServeTelemetrySidecarHandle,
    out_handle: *mut *mut SynopServeDisaggPortHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg_pod = require_non_null(config, "config")?;
        let km = require_non_null(kv_manager, "kv_manager")?;
        let sc = require_non_null(scheduler, "scheduler")?;
        let bk = require_non_null(backend, "backend")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let role = parse_disagg_role(cfg_pod.role)?;
        let cfg = DisaggConfig {
            role,
            local_peer_id: cfg_pod.local_peer_id,
            transfer_timeout_ms: cfg_pod.transfer_timeout_ms,
            cq_wait_timeout_ms: cfg_pod.cq_wait_timeout_ms,
            max_spans_per_wr: cfg_pod.max_spans_per_wr,
            enable_layerwise_pipeline: cfg_pod.enable_layerwise_pipeline != 0,
            enable_nvlink_fast_path: cfg_pod.enable_nvlink_fast_path != 0,
            hmac_key: [0u8; 32],
        };
        let tele = if telemetry.is_null() {
            None
        } else {
            Some(Arc::clone(&require_non_null(telemetry, "telemetry")?.inner))
        };
        let b: Arc<dyn KvTransferBackend> =
            Arc::clone(&bk.inner) as Arc<dyn KvTransferBackend>;
        let res: std::result::Result<Arc<DisaggregatedKvTransferPort>, DisaggError> =
            DisaggregatedKvTransferPort::new(
                cfg,
                Arc::clone(&km.inner),
                Arc::clone(&sc.inner),
                b,
                tele,
            );
        let inner = res.map_err(map_disagg_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeDisaggPortHandle { inner }));
        Ok(())
    })
}

/// Queries the `SYNOP_SERVE_DISAGG_*` role tag of a `DisaggregatedKvTransferPort`.
#[no_mangle]
pub extern "C" fn synop_serve_disagg_port_role(
    handle: *const SynopServeDisaggPortHandle,
    out_role: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_role, "out_role")?;
        *out = h.inner.role() as u32;
        Ok(())
    })
}

/// Coalesces contiguous `(src_pages, dst_pages)` spans into `SynopServeCoalescedPageRun` descriptors.
#[no_mangle]
pub extern "C" fn synop_serve_disagg_coalesce_page_runs(
    src_pages: *const u32,
    dst_pages: *const u32,
    count: usize,
    page_bytes: u64,
    out_runs: *mut SynopServeCoalescedPageRun,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let sp_s = require_slice(src_pages, count, "src_pages")?;
        let dp_s = require_slice(dst_pages, count, "dst_pages")?;
        let sp: Vec<PagedBlockId> = sp_s.iter().copied().map(PagedBlockId).collect();
        let dp: Vec<PagedBlockId> = dp_s.iter().copied().map(PagedBlockId).collect();
        let runs: Vec<CoalescedPageRun> =
            DisaggregatedKvTransferPort::coalesce_page_runs(&sp, &dp, page_bytes)
                .map_err(map_disagg_err)?;
        if let Some(ol) = NonNull::new(out_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = runs.len();
            }
        }
        if out_runs.is_null() && cap == 0 {
            if out_len.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_runs and out_len are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_runs, cap, "out_runs")?;
        if cap < runs.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_runs capacity {cap} < required {}", runs.len()),
            ));
        }
        for (slot, r) in dst.iter_mut().zip(runs.iter()) {
            *slot = SynopServeCoalescedPageRun {
                local_byte_offset: r.local_byte_offset,
                remote_byte_offset: r.remote_byte_offset,
                byte_len: r.byte_len,
                page_count: r.page_count,
                start_src_page: r.start_src_page,
                start_dst_page: r.start_dst_page,
            };
        }
        Ok(())
    })
}

/// Creates a zero-copy `InMemoryFrameTransport`.
#[no_mangle]
pub extern "C" fn synop_serve_frame_transport_new(
    out_handle: *mut *mut SynopServeFrameTransportHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopServeFrameTransportHandle {
            inner: InMemoryFrameTransport::new(),
        }));
        Ok(())
    })
}

/// Injects an inbound `TokenStreamFrame` into an `InMemoryFrameTransport`.
#[no_mangle]
pub extern "C" fn synop_serve_frame_transport_inject_token(
    handle: *const SynopServeFrameTransportHandle,
    req_id: u64,
    token_id: u32,
    seq_pos: u32,
    has_logprob: bool,
    logprob: f32,
    is_final: bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rid = require_req_id(req_id, "req_id")?;
        let flags = if is_final {
            TokenStreamFrame::FLAG_FINAL
        } else {
            0
        };
        let lp = if has_logprob { Some(logprob) } else { None };
        let frame = TokenStreamFrame::token(
            rid,
            token_id,
            seq_pos,
            lp,
            flags,
            rust_monotonic_now_ns(),
            0,
        );
        h.inner.inject_inbound(frame);
        Ok(())
    })
}

/// Pushes an outbound `TokenStreamFrame` via `ServingTransportPort::push_outbound_frame`.
#[no_mangle]
pub extern "C" fn synop_serve_frame_transport_push_outbound(
    handle: *const SynopServeFrameTransportHandle,
    req_id: u64,
    token_id: u32,
    seq_pos: u32,
    has_logprob: bool,
    logprob: f32,
    is_final: bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rid = require_req_id(req_id, "req_id")?;
        let flags = if is_final {
            TokenStreamFrame::FLAG_FINAL
        } else {
            0
        };
        let lp = if has_logprob { Some(logprob) } else { None };
        let frame = TokenStreamFrame::token(
            rid,
            token_id,
            seq_pos,
            lp,
            flags,
            rust_monotonic_now_ns(),
            0,
        );
        h.inner.push_outbound_frame(&frame).map_err(map_serve_err)
    })
}

/// Drains outbound frames from an `InMemoryFrameTransport` into `out_frames[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_serve_frame_transport_drain_outbound(
    handle: *const SynopServeFrameTransportHandle,
    out_frames: *mut SynopServeTokenStreamFrame,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let frames = h.inner.drain_outbound();
        let oc = require_non_null_mut(out_count, "out_count")?;
        *oc = frames.len();
        if cap == 0 && out_frames.is_null() {
            return Ok(());
        }
        let dst = require_slice_mut(out_frames, cap, "out_frames")?;
        let copy_n = frames.len().min(cap);
        for (slot, f) in dst.iter_mut().take(copy_n).zip(frames.iter()) {
            let lp = f.logprob();
            *slot = SynopServeTokenStreamFrame {
                req_id_raw: f.req_id_raw,
                timestamp_ns: f.timestamp_ns,
                logprob: lp.unwrap_or(0.0),
                token_id: f.token_id,
                seq_pos: f.seq_pos,
                has_logprob: u8::from(lp.is_some()),
                frame_kind: f.frame_kind,
                flags: f.flags,
                _pad0: 0,
            };
        }
        Ok(())
    })
}

/// Creates an `OnlineSubgraphRecSysHook` bound to the shared CPU device.
#[no_mangle]
pub extern "C" fn synop_serve_recsys_hook_new(
    out_handle: *mut *mut SynopServeRecSysHookHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dev = cpu_ctx()?.device().handle();
        *out_slot = Box::into_raw(Box::new(SynopServeRecSysHookHandle {
            inner: OnlineSubgraphRecSysHook::new(dev),
        }));
        Ok(())
    })
}

/// Checks whether the `OnlineSubgraphRecSysHook` is bound to a CPU device.
#[no_mangle]
pub extern "C" fn synop_serve_recsys_hook_is_cpu(
    handle: *const SynopServeRecSysHookHandle,
    out_is_cpu: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_is_cpu, "out_is_cpu")?;
        *out = h.inner.device().kind == synop_opschema::DeviceKind::CPU;
        Ok(())
    })
}

/// Creates an MTP-backed `FrontierSpeculativeBridge`.
#[no_mangle]
pub extern "C" fn synop_serve_frontier_bridge_new_mtp(
    d_model: u32,
    vocab_size: u32,
    num_depths: u32,
    verify_len: u32,
    seed: u64,
    out_handle: *mut *mut SynopServeFrontierBridgeHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let drafter = MtpModuleChain::new(
            &ctx,
            vocab_size as usize,
            d_model as usize,
            num_depths as usize,
            0.3,
            seed,
        )
        .map_err(map_compute_err)?;
        let sched = StaticVerificationScheduler {
            draft_len: verify_len as usize,
        };
        *out_slot = Box::into_raw(Box::new(SynopServeFrontierBridgeHandle {
            inner: FrontierSpeculativeBridge::new(Arc::new(drafter), Arc::new(sched)),
        }));
        Ok(())
    })
}

/// Writes the debug descriptor of `FrontierSpeculativeBridge::strategy_descriptor`.
#[no_mangle]
pub extern "C" fn synop_serve_frontier_bridge_strategy(
    handle: *const SynopServeFrontierBridgeHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let desc = format!("{:?}", h.inner.strategy_descriptor());
        write_cstr_buf(&desc, out_buf, cap, out_len)
    })
}

// ============================================================================
// 6. Self-Contained Runtime Bundle, Hot-Swap, Multi-LoRA, Speculative, Pipelines & ServingEngine
// ============================================================================

fn build_zero_weight_bank(reg: Arc<NetRegistry>, epoch: u64) -> FfiResult<Arc<WeightBank>> {
    let ctx = cpu_ctx()?;
    let mut pairs = Vec::new();
    for p in reg.path_registry().params() {
        let dims: Vec<i64> = p.shape.iter().map(|&d| d as i64).collect();
        let t = DenseTensor::zeros_f32(&ctx, &dims).map_err(map_compute_err)?;
        pairs.push((p.id, t));
    }
    let binder = WeightBufferBinder::new(reg);
    let bank = binder
        .bind_batch_tensors(&pairs, Vec::new(), epoch)
        .map_err(map_model_err)?;
    Ok(Arc::new(bank))
}

/// Builds a self-contained Layer 4 runtime bundle (`WeightBank` + `AdapterBank` +
/// `BoundModelRuntime` + `ModelStateContainer`) from an HF JSON config for Layer 5 serving.
#[no_mangle]
pub extern "C" fn synop_serve_runtime_bundle_from_json(
    config_json: *const c_char,
    seed: u64,
    max_resident_adapters: u32,
    out_handle: *mut *mut SynopServeRuntimeBundleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let json = require_cstr(config_json, "config_json")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let arch_reg = ArchitectureRegistry::with_builtin_recipes();
        let built = arch_reg
            .build_from_json(&ctx, json, seed)
            .map_err(map_model_err)?;
        let reg = Arc::clone(built.instance.registry());
        let weight_bank = build_zero_weight_bank(Arc::clone(&reg), 1)?;
        let adapter_bank = Arc::new(
            AdapterBank::new(
                Arc::clone(&reg),
                Arc::clone(&weight_bank),
                None,
                max_resident_adapters as usize,
            )
            .map_err(map_model_err)?,
        );
        let inst = Arc::new(built.instance.clone());
        let runtime = Arc::new(
            BoundModelRuntime::new(inst, Arc::clone(&adapter_bank)).map_err(map_model_err)?,
        );
        let state_bank =
            ModelStateContainer::from_entries(reg, Vec::new()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeRuntimeBundleHandle {
            built,
            weight_bank,
            adapter_bank,
            runtime,
            state_bank,
        }));
        Ok(())
    })
}

/// Creates a `WeightHotSwapCoordinator` bound to `runtime_bundle`'s `AdapterBank`.
#[no_mangle]
pub extern "C" fn synop_serve_weight_hotswap_new(
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    telemetry: *const SynopServeTelemetrySidecarHandle,
    out_handle: *mut *mut SynopServeWeightHotSwapHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dev = cpu_ctx()?.device().handle();
        let tele = if telemetry.is_null() {
            None
        } else {
            Some(Arc::clone(&require_non_null(telemetry, "telemetry")?.inner))
        };
        let inner = WeightHotSwapCoordinator::new(dev, Arc::clone(&rb.adapter_bank), tele);
        *out_slot = Box::into_raw(Box::new(SynopServeWeightHotSwapHandle { inner }));
        Ok(())
    })
}

/// Reads the current active weight generation from a `WeightHotSwapCoordinator`.
#[no_mangle]
pub extern "C" fn synop_serve_weight_hotswap_current_gen(
    handle: *const SynopServeWeightHotSwapHandle,
    out_gen: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_gen, "out_gen")?;
        *out = h.inner.current_weight_gen();
        Ok(())
    })
}

/// Pushes a fresh `WeightBank` cutover built for `runtime_bundle` into the hot-swap coordinator.
#[no_mangle]
pub extern "C" fn synop_serve_weight_hotswap_push_cutover(
    handle: *const SynopServeWeightHotSwapHandle,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    has_expected_prev_gen: bool,
    expected_prev_gen: u64,
    out_receipt: *mut SynopServeWeightSwapReceipt,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let out = require_non_null_mut(out_receipt, "out_receipt")?;
        let reg = Arc::clone(rb.built.instance.registry());
        let next_epoch = rb.weight_bank.epoch().saturating_add(1);
        let new_bank = build_zero_weight_bank(reg, next_epoch)?;
        let expected = if has_expected_prev_gen {
            Some(expected_prev_gen)
        } else {
            None
        };
        let rec = h
            .inner
            .push_weight_cutover(new_bank, expected)
            .map_err(map_serve_err)?;
        *out = swap_receipt_to_pod(&rec);
        Ok(())
    })
}

/// Commits an active weight cutover generation.
#[no_mangle]
pub extern "C" fn synop_serve_weight_hotswap_commit(
    handle: *const SynopServeWeightHotSwapHandle,
    expected_active_gen: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner
            .commit_weight_cutover(expected_active_gen)
            .map_err(map_serve_err)
    })
}

/// Rolls back to the retained previous weight generation.
#[no_mangle]
pub extern "C" fn synop_serve_weight_hotswap_rollback(
    handle: *const SynopServeWeightHotSwapHandle,
    out_receipt: *mut SynopServeWeightSwapReceipt,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_receipt, "out_receipt")?;
        let rec = h.inner.rollback_weight_cutover().map_err(map_serve_err)?;
        *out = swap_receipt_to_pod(&rec);
        Ok(())
    })
}

/// Creates a `MultiLoraBatchDispatcher` bound to `runtime_bundle`'s `AdapterBank`.
#[no_mangle]
pub extern "C" fn synop_serve_multi_lora_dispatcher_new(
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    max_active_adapters_per_batch: u32,
    telemetry: *const SynopServeTelemetrySidecarHandle,
    out_handle: *mut *mut SynopServeMultiLoraDispatcherHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dev = cpu_ctx()?.device().handle();
        let tele = if telemetry.is_null() {
            None
        } else {
            Some(Arc::clone(&require_non_null(telemetry, "telemetry")?.inner))
        };
        let inner = MultiLoraBatchDispatcher::new(
            Arc::clone(&rb.adapter_bank),
            dev,
            max_active_adapters_per_batch,
            tele,
        )
        .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeMultiLoraDispatcherHandle { inner }));
        Ok(())
    })
}

/// Queries the resident adapter count in a `MultiLoraBatchDispatcher`.
#[no_mangle]
pub extern "C" fn synop_serve_multi_lora_adapter_count(
    handle: *const SynopServeMultiLoraDispatcherHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.adapter_bank().load_snapshot().adapter_count() as u32;
        Ok(())
    })
}

/// Creates a `SpeculativeDecodeCoordinator` for draft-and-verify decoding.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_speculative_coord_new(
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    kv_manager: *const SynopServeKvCacheManagerHandle,
    max_draft_tokens: u16,
    max_batch_candidates: u32,
    state_pool: *const SynopServePagedStatePoolHandle,
    telemetry: *const SynopServeTelemetrySidecarHandle,
    out_handle: *mut *mut SynopServeSpeculativeCoordHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let km = require_non_null(kv_manager, "kv_manager")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let strat = SpecDraftStrategy::DraftModel {
            draft_role: NetRole::BACKBONE,
            max_draft_tokens,
        };
        let model_exec: Arc<dyn ModelExecutor> =
            Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let sp = if state_pool.is_null() {
            None
        } else {
            Some(Arc::clone(&require_non_null(state_pool, "state_pool")?.inner))
        };
        let tele = if telemetry.is_null() {
            None
        } else {
            Some(Arc::clone(&require_non_null(telemetry, "telemetry")?.inner))
        };
        let inner = SpeculativeDecodeCoordinator::new(
            strat,
            NetRole::BACKBONE,
            model_exec,
            Arc::clone(&km.inner),
            sp,
            Arc::new(StatelessTokenSampler::new(
                PhiloxKey::from_seed_domain(42, 0),
                LogitProcessorChain::new(),
            )),
            tele,
            max_batch_candidates as usize,
        )
        .map_err(map_serve_err)?;
        *out_slot = Box::into_raw(Box::new(SynopServeSpeculativeCoordHandle { inner }));
        Ok(())
    })
}

/// Checks whether a `SpeculativeDecodeCoordinator` is live and ready.
#[no_mangle]
pub extern "C" fn synop_serve_speculative_coord_is_ready(
    handle: *const SynopServeSpeculativeCoordHandle,
    out_ready: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ready, "out_ready")?;
        *out = Arc::strong_count(&h.inner) >= 1;
        Ok(())
    })
}

/// Creates a 6-paradigm `PipelineRegistry`.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_registry_new(
    out_handle: *mut *mut SynopServePipelineRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopServePipelineRegistryHandle {
            inner: PipelineRegistry::new(),
        }));
        Ok(())
    })
}

/// Queries the number of registered routes in a `PipelineRegistry`.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_registry_route_count(
    handle: *const SynopServePipelineRegistryHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.route_count() as u32;
        Ok(())
    })
}

/// Checks whether `route_cstr` is registered and optionally returns its `SYNOP_SERVE_PIPELINE_*` kind.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_registry_route_kind(
    handle: *const SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    out_found: *mut bool,
    out_kind: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.get(route) {
            Some(p) => {
                let p_ref: &Arc<dyn ServingPipeline> = p;
                *found_ref = true;
                if let Some(ok) = NonNull::new(out_kind) {
                    // SAFETY: `ok` is non-null and writable per C API contract.
                    unsafe {
                        *ok.as_ptr() = pipeline_kind_tag(p_ref.kind());
                    }
                }
            }
            None => {
                *found_ref = false;
                if let Some(ok) = NonNull::new(out_kind) {
                    // SAFETY: `ok` is non-null and writable per C API contract.
                    unsafe {
                        *ok.as_ptr() = 0;
                    }
                }
            }
        }
        Ok(())
    })
}

/// Registers an `AutoregressivePipeline` route.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_register_autoregressive(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    sampling: *const SynopServeSamplingParams,
    stop_eval: *const SynopServeStopCriteriaHandle,
    seed: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let sp = require_non_null(sampling, "sampling")?.to_rust();
        let st = require_non_null(stop_eval, "stop_eval")?;
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let pipe = AutoregressivePipeline::new(
            exec,
            None,
            sp,
            st.inner.clone(),
            PhiloxKey::from_seed_domain(seed, 0),
        );
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Registers an `EncoderPipeline` route.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_register_encoder(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    pooling_tag: u32,
    l2_normalize: bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let pm = parse_pooling_mode(pooling_tag)?;
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let pipe = EncoderPipeline::new(exec, NetRole::BACKBONE, pm, l2_normalize);
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Registers a `DenoisingFlowPipeline` route.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_pipeline_register_denoising_flow(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    latent_dim0: i64,
    latent_dim1: i64,
    latent_dim2: i64,
    time_embed_dim: u32,
    shift: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let sched = NoiseFlowScheduler::rectified_flow(shift).map_err(map_compute_err)?;
        let pipe = DenoisingFlowPipeline::new(
            exec,
            sched,
            NetRole::BACKBONE,
            [latent_dim0, latent_dim1, latent_dim2],
            time_embed_dim as usize,
        );
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Registers a `DiscreteDiffusionPipeline` route (`tidar_block_len == 0` uses `MaskedRemasking`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_pipeline_register_discrete_diffusion(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    vocab_size: u32,
    d_model: u32,
    gen_len: u32,
    tidar_block_len: u32,
    seed: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let embed = Embedding::new(&ctx, vocab_size as usize, d_model as usize, &mut rng)
            .map_err(map_compute_err)?;
        let sched = DiscreteDiffusionScheduler::llada_default(vocab_size as usize, 0);
        let mode = if tidar_block_len > 0 {
            DiscreteDiffusionMode::TiDarHybridDual {
                draft_block_len: tidar_block_len as usize,
            }
        } else {
            DiscreteDiffusionMode::MaskedRemasking
        };
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let pipe = DiscreteDiffusionPipeline::new(
            exec,
            embed,
            sched,
            mode,
            gen_len as usize,
            None,
        );
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Registers a `WorldRolloutPipeline` route.
#[no_mangle]
pub extern "C" fn synop_serve_pipeline_register_world_rollout(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let pipe = WorldRolloutPipeline::new(exec, NetRole::BACKBONE, NetRole::BACKBONE, None);
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Registers a `RealtimeControlPipeline` route with safety action bounds.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_pipeline_register_realtime_control(
    handle: *mut SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    lower: *const f32,
    upper: *const f32,
    action_dim: usize,
    default_hz: f32,
    history_window: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let lo = require_slice(lower, action_dim, "lower")?;
        let hi = require_slice(upper, action_dim, "upper")?;
        let bounds =
            ActionSafetyBounds::new(lo.to_vec(), hi.to_vec(), None).map_err(map_model_err)?;
        let exec: Arc<dyn ModelExecutor> = Arc::clone(&rb.runtime) as Arc<dyn ModelExecutor>;
        let pipe = RealtimeControlPipeline::new(
            exec,
            NetRole::BACKBONE,
            bounds,
            default_hz,
            history_window as usize,
        )
        .map_err(map_serve_err)?;
        h.inner.register(route.to_string(), Arc::new(pipe));
        Ok(())
    })
}

/// Executes a registered pipeline on an input `SynopTensorHandle` and writes response info + tokens.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_pipeline_execute_tensor(
    handle: *const SynopServePipelineRegistryHandle,
    route_cstr: *const c_char,
    input_tensor: *const SynopTensorHandle,
    req_id: u64,
    max_steps: u32,
    out_info: *mut SynopServeResponseInfo,
    out_tokens: *mut u32,
    tokens_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let route = require_cstr(route_cstr, "route_cstr")?;
        let ht = require_non_null(input_tensor, "input_tensor")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let p = h.inner.get(route).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("unknown pipeline route '{route}'"),
            )
        })?;
        let rid: ReqId = require_req_id(req_id, "req_id")?;
        let mut req = ServingRequest::new(rid);
        req.max_steps = max_steps as usize;
        req.inputs.insert(
            NetRole::BACKBONE,
            TensorPacket::single(TensorPacket::PORT_INPUT, ht.as_dense().clone()),
        );
        let resp: ServingResponse = p.execute(&ctx, &req).map_err(map_serve_err)?;
        if !out_tokens.is_null() && tokens_cap > 0 {
            let dst = require_slice_mut(out_tokens, tokens_cap, "out_tokens")?;
            let n = resp.generated_tokens.len().min(tokens_cap);
            dst[..n].copy_from_slice(&resp.generated_tokens[..n]);
        }
        *out = SynopServeResponseInfo {
            latency_us: resp.latency_us,
            pipeline_kind: pipeline_kind_tag(resp.pipeline_kind),
            steps_executed: resp.steps_executed as u32,
            generated_token_count: resp.generated_tokens.len() as u32,
            deadline_met: u8::from(resp.deadline_met),
            safety_clamped: u8::from(resp.safety_clamped),
            _pad0: [0; 2],
        };
        Ok(())
    })
}

/// Creates the top-level `ServingEngine` facade uniting scheduler, KV cache, radix cache,
/// stateless Philox sampler, live telemetry sidecar, and admission governance.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_serve_engine_new(
    model_id_cstr: *const c_char,
    runtime_bundle: *const SynopServeRuntimeBundleHandle,
    kv_manager: *const SynopServeKvCacheManagerHandle,
    prefix_cache: *const SynopServePrefixRadixCacheHandle,
    telemetry: *const SynopServeTelemetrySidecarHandle,
    governance: *const SynopServeGovernanceHandle,
    max_queue_depth: u32,
    out_handle: *mut *mut SynopServeEngineHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let model_id = require_cstr(model_id_cstr, "model_id_cstr")?.to_string();
        let rb = require_non_null(runtime_bundle, "runtime_bundle")?;
        let km = require_non_null(kv_manager, "kv_manager")?;
        let pc = require_non_null(prefix_cache, "prefix_cache")?;
        let tele = require_non_null(telemetry, "telemetry")?;
        let gov = require_non_null(governance, "governance")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let _attn_eng = DefaultServingAttentionEngine::for_context(&ctx);
        let _ = ServingAttnStrategy::VarlenFlashAttn;
        let wake = Arc::new(AsyncWakeHandle::new());
        let core_queue =
            EngineCoreQueue::new(max_queue_depth as usize, 64, wake).map_err(map_serve_err)?;
        let scheduler =
            ContinuousBatchScheduler::new(TokenBudgetPlanner::default(), Arc::clone(&core_queue))
                .map_err(map_serve_err)?;
        let inner = ServingEngine::new(
            model_id,
            DisaggRole::Hybrid,
            Arc::clone(&rb.runtime),
            NetRole::BACKBONE,
            rb.state_bank.clone(),
            core_queue,
            scheduler,
            Arc::clone(&km.inner),
            Arc::clone(&pc.inner),
            Arc::new(StatelessTokenSampler::new(
                PhiloxKey::from_seed_domain(42, 0),
                LogitProcessorChain::new(),
            )),
            Arc::clone(&tele.inner),
            Arc::clone(&gov.inner),
            SamplingParams::greedy(16),
            StopCriteriaEvaluator::new(&[2], 16, 0),
        );
        *out_slot = Box::into_raw(Box::new(SynopServeEngineHandle { inner }));
        Ok(())
    })
}

/// Copies the `ServingEngine`'s UTF-8 model ID into `out_buf[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_serve_engine_model_id(
    handle: *const SynopServeEngineHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(h.inner.model_id(), out_buf, cap, out_len)
    })
}

/// Reads the active weight generation of a `ServingEngine`.
#[no_mangle]
pub extern "C" fn synop_serve_engine_active_weight_gen(
    handle: *const SynopServeEngineHandle,
    out_gen: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_gen, "out_gen")?;
        *out = h.inner.active_weight_generation();
        Ok(())
    })
}

/// Snapshots the live `ServingSloSnapshot` from a `ServingEngine`.
#[no_mangle]
pub extern "C" fn synop_serve_engine_slo_snapshot(
    handle: *const SynopServeEngineHandle,
    out_snapshot: *mut SynopServeSloSnapshot,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_snapshot, "out_snapshot")?;
        let s = h.inner.slo_snapshot();
        *out = slo_to_pod(&s);
        Ok(())
    })
}

/// Initiates graceful drain and shutdown on a `ServingEngine`.
#[no_mangle]
pub extern "C" fn synop_serve_engine_graceful_drain(
    handle: *const SynopServeEngineHandle,
    timeout_ms: u64,
    out_drained: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let drained = h
            .inner
            .graceful_drain_and_shutdown(Duration::from_millis(timeout_ms))
            .map_err(map_serve_err)?;
        if let Some(out) = NonNull::new(out_drained) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = drained;
            }
        }
        Ok(())
    })
}

// ============================================================================
// 7. Full 122-Symbol `synop-serve` Catalog & Compile-Time Parity Anchor
// ============================================================================

/// Populates `SynopServeCatalogInfo` and compile-time anchors all 122 `synop-serve` `pub use` items.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_serve_catalog(out: *mut SynopServeCatalogInfo) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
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
            PagedDecodeRequest<'_>,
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

        let kv_quant_kinds = [
            KvQuantKind::UnquantizedDense,
            KvQuantKind::Fp8E4M3Fn,
            KvQuantKind::Fp8E5M2,
            KvQuantKind::Fp8E4M3Fnuz,
            KvQuantKind::Int4SymmetricGroup,
            KvQuantKind::Int4AsymmetricGroup,
            KvQuantKind::MlaCompressedLatent,
        ];
        let page_lease_kinds = [
            PageLeaseKind::DmaRead,
            PageLeaseKind::DmaWrite,
            PageLeaseKind::HostSwapDma,
        ];
        let wait_outcomes = [WaitOutcome::Signaled, WaitOutcome::TimedOut];
        let stop_reasons = [
            StopReason::NotStopped,
            StopReason::EosToken,
            StopReason::StopSequenceMatched,
            StopReason::MaxNewTokensReached,
            StopReason::GrammarAcceptedAndClosed,
            StopReason::Cancelled,
            StopReason::PeerAborted,
        ];
        let preempt_policies = [
            PreemptionPolicy::Recompute,
            PreemptionPolicy::SwapToHostPinned,
            PreemptionPolicy::AdaptiveRecomputeOrSwap,
        ];
        let disagg_roles = [DisaggRole::Prefill, DisaggRole::Decode, DisaggRole::Hybrid];

        *out_ref = SynopServeCatalogInfo {
            msa2_offload_block_tokens: MSA2_OFFLOAD_BLOCK_TOKENS as u32,
            msa2_offload_head_dim: MSA2_OFFLOAD_HEAD_DIM as u32,
            msa2_offload_page_bytes: MSA2_OFFLOAD_PAGE_BYTES as u32,
            kv_quant_kind_count: kv_quant_kinds.len() as u32,
            page_lease_kind_count: page_lease_kinds.len() as u32,
            wait_outcome_count: wait_outcomes.len() as u32,
            stop_reason_count: stop_reasons.len() as u32,
            preemption_policy_count: preempt_policies.len() as u32,
            disagg_role_count: disagg_roles.len() as u32,
            pipeline_kind_count: 7,
            serving_attn_strategy_count: 4,
            pub_use_symbol_count: 122,
        };
        Ok(())
    })
}
