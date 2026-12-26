use core::ffi::{CStr, c_char};
use core::ptr::NonNull;
use synop_model::{ModalityHash, ModelError};
use synop_serve::{
    DisaggError, DisaggRole, EncoderPoolingMode, PipelineKind, PreemptionPolicy, RequestId,
    SamplingParams, SeqId, ServeError, ServingSloSnapshot, StateSlotHandle, TokenBudgetPlanner,
    WeightSwapReceipt,
};
use crate::firewall::{
    FfiResult, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus,
    require_slice, require_slice_mut,
};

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

pub const SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE: u8 = 1 << 0;
pub const SYNOP_SERVE_ESCALATE_NARROW_MARGIN: u8 = 1 << 1;
pub const SYNOP_SERVE_ESCALATE_HIGH_ENTROPY: u8 = 1 << 2;
pub const SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION: u8 = 1 << 3;

pub const SYNOP_SERVE_RECURRENT_KV_PER_LOOP: u32 = 0;
pub const SYNOP_SERVE_RECURRENT_KV_LAST_LOOP: u32 = 1;

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
pub(super) fn map_serve_err(e: ServeError) -> (SynopStatus, String) {
    match e {
        ServeError::InvalidConfig { .. }
        | ServeError::InvalidSamplingParams(_)
        | ServeError::InvalidKvQuantSpec(_)
        | ServeError::PrefixIsolationMismatch(_) => (SYNOP_ERR_INVALID_ARG, format!("{e:?}")),
        _ => (SYNOP_ERR_COMPUTE, format!("{e:?}")),
    }
}

#[inline]
pub(super) fn map_disagg_err(e: DisaggError) -> (SynopStatus, String) {
    match e {
        DisaggError::InvalidConfig { .. } => (SYNOP_ERR_INVALID_ARG, format!("{e:?}")),
        _ => (SYNOP_ERR_COMPUTE, format!("{e:?}")),
    }
}

#[inline]
pub(super) fn map_model_err(e: ModelError) -> (SynopStatus, String) {
    match e {
        ModelError::InvalidArgument(_)
        | ModelError::InvalidArgumentDetail(_)
        | ModelError::Fp32CoordPinViolation { .. } => (SYNOP_ERR_INVALID_ARG, format!("{e:?}")),
        _ => (SYNOP_ERR_COMPUTE, format!("{e:?}")),
    }
}

#[inline]
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn write_cstr_buf(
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
pub(super) fn require_seq_id(raw: u64, name: &str) -> FfiResult<SeqId> {
    SeqId::new(raw).ok_or_else(|| (SYNOP_ERR_INVALID_ARG, format!("{name} must be > 0")))
}

#[inline]
pub(super) fn require_req_id(raw: u64, name: &str) -> FfiResult<RequestId> {
    RequestId::new(raw).ok_or_else(|| (SYNOP_ERR_INVALID_ARG, format!("{name} must be > 0")))
}

#[inline]
pub(super) fn parse_optional_mm_hash(ptr: *const u8, len: usize) -> FfiResult<ModalityHash> {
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
pub(super) fn parse_preemption_policy(tag: u32) -> FfiResult<PreemptionPolicy> {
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
pub(super) fn parse_disagg_role(tag: u32) -> FfiResult<DisaggRole> {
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
pub(super) fn parse_pooling_mode(tag: u32) -> FfiResult<EncoderPoolingMode> {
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
pub(super) fn pipeline_kind_tag(k: PipelineKind) -> u32 {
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
pub(super) fn slo_to_pod(s: &ServingSloSnapshot) -> SynopServeSloSnapshot {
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
pub(super) fn swap_receipt_to_pod(r: &WeightSwapReceipt) -> SynopServeWeightSwapReceipt {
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
    pub(super) fn from_rust(sp: SamplingParams) -> Self {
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
    pub(super) fn to_rust(self) -> SamplingParams {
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
    pub(super) fn from_rust(p: TokenBudgetPlanner) -> Self {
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
    pub(super) fn to_rust(self) -> TokenBudgetPlanner {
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
    pub(super) fn from_rust(h: StateSlotHandle) -> Self {
        Self {
            seq_id_raw: h.seq_id_raw,
            slot_index: h.slot_index,
            generation: h.generation,
            kind_tag: h.kind_tag,
            flags: h.flags,
        }
    }

    #[inline]
    pub(super) fn to_rust(self) -> StateSlotHandle {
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

/// C99 POD multi-class calibration metrics (`56` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeCalibrationMetrics {
    pub sample_count: u64,
    pub accuracy: f64,
    pub mean_confidence: f64,
    pub ece: f64,
    pub mce: f64,
    pub brier_score: f64,
    pub nll: f64,
}

/// C99 POD calibrated candidate decision summary (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeDecisionSummary {
    pub best_index: u64,
    pub confidence: f64,
    pub margin: f64,
    pub entropy: f64,
    pub normalized_entropy: f64,
    pub expected_score: f64,
}

/// C99 POD System-1 -> System-2 escalation gate evaluation result (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopServeEscalationResult {
    pub fast_accepted: u8,
    pub reason_bits: u8,
    pub _pad: [u8; 6],
    pub confidence: f64,
    pub margin: f64,
    pub normalized_entropy: f64,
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
    assert!(core::mem::size_of::<SynopServeCalibrationMetrics>() == 56);
    assert!(core::mem::align_of::<SynopServeCalibrationMetrics>() == 8);
    assert!(!core::mem::needs_drop::<SynopServeCalibrationMetrics>());
    assert!(core::mem::size_of::<SynopServeDecisionSummary>() == 48);
    assert!(core::mem::align_of::<SynopServeDecisionSummary>() == 8);
    assert!(!core::mem::needs_drop::<SynopServeDecisionSummary>());
    assert!(core::mem::size_of::<SynopServeEscalationResult>() == 32);
    assert!(core::mem::align_of::<SynopServeEscalationResult>() == 8);
    assert!(!core::mem::needs_drop::<SynopServeEscalationResult>());
};

