package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;

/**
 * Exact Panama FFM struct layouts and downcall {@link MethodHandle} bindings for
 * {@code cpp/include/synop/synop_c_serve.h} (26 C99 POD structs, 154 functions).
 */
public final class NativeServe {
    private NativeServe() {}

    // =========================================================================
    // Constants (matching synop_c_serve.h)
    // =========================================================================

    public static final int SYNOP_SERVE_STOP_NOT_STOPPED = 0;
    public static final int SYNOP_SERVE_STOP_EOS_TOKEN = 1;
    public static final int SYNOP_SERVE_STOP_SEQUENCE_MATCHED = 2;
    public static final int SYNOP_SERVE_STOP_MAX_NEW_TOKENS = 3;
    public static final int SYNOP_SERVE_STOP_GRAMMAR_CLOSED = 4;
    public static final int SYNOP_SERVE_STOP_CANCELLED = 5;
    public static final int SYNOP_SERVE_STOP_PEER_ABORTED = 6;

    public static final int SYNOP_SERVE_PREEMPT_RECOMPUTE = 0;
    public static final int SYNOP_SERVE_PREEMPT_SWAP = 1;
    public static final int SYNOP_SERVE_PREEMPT_ADAPTIVE = 2;

    public static final int SYNOP_SERVE_DISAGG_PREFILL = 0;
    public static final int SYNOP_SERVE_DISAGG_DECODE = 1;
    public static final int SYNOP_SERVE_DISAGG_HYBRID = 2;

    public static final int SYNOP_SERVE_POOLING_MEAN = 0;
    public static final int SYNOP_SERVE_POOLING_CLS = 1;
    public static final int SYNOP_SERVE_POOLING_LAST = 2;

    public static final int SYNOP_SERVE_PIPELINE_AUTOREGRESSIVE = 0;
    public static final int SYNOP_SERVE_PIPELINE_ENCODER = 1;
    public static final int SYNOP_SERVE_PIPELINE_DENOISING_FLOW = 2;
    public static final int SYNOP_SERVE_PIPELINE_DISCRETE_DIFFUSION = 3;
    public static final int SYNOP_SERVE_PIPELINE_WORLD_ROLLOUT = 4;
    public static final int SYNOP_SERVE_PIPELINE_REALTIME_CONTROL = 5;
    public static final int SYNOP_SERVE_PIPELINE_CUSTOM = 6;

    public static final int SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE = 1 << 0;
    public static final int SYNOP_SERVE_ESCALATE_NARROW_MARGIN = 1 << 1;
    public static final int SYNOP_SERVE_ESCALATE_HIGH_ENTROPY = 1 << 2;
    public static final int SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION = 1 << 3;

    public static final int SYNOP_SERVE_RECURRENT_KV_PER_LOOP = 0;
    public static final int SYNOP_SERVE_RECURRENT_KV_LAST_LOOP = 1;

    // =========================================================================
    // C99 POD Struct Layouts (23/23 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** {@code SynopServeSamplingParams}: 48 bytes, align 8. */
    public static final StructLayout SAMPLING_PARAMS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("seed"),
            ValueLayout.JAVA_FLOAT.withName("temperature"),
            ValueLayout.JAVA_FLOAT.withName("top_p"),
            ValueLayout.JAVA_FLOAT.withName("min_p"),
            ValueLayout.JAVA_FLOAT.withName("repetition_penalty"),
            ValueLayout.JAVA_FLOAT.withName("presence_penalty"),
            ValueLayout.JAVA_FLOAT.withName("frequency_penalty"),
            ValueLayout.JAVA_INT.withName("top_k"),
            ValueLayout.JAVA_INT.withName("max_new_tokens"),
            ValueLayout.JAVA_INT.withName("min_new_tokens"),
            ValueLayout.JAVA_INT.withName("flags"));

    public static final VarHandle VH_SP_SEED =
            SAMPLING_PARAMS_LAYOUT.varHandle(PathElement.groupElement("seed"));
    public static final VarHandle VH_SP_TEMPERATURE =
            SAMPLING_PARAMS_LAYOUT.varHandle(PathElement.groupElement("temperature"));
    public static final VarHandle VH_SP_TOP_P =
            SAMPLING_PARAMS_LAYOUT.varHandle(PathElement.groupElement("top_p"));
    public static final VarHandle VH_SP_MIN_P =
            SAMPLING_PARAMS_LAYOUT.varHandle(PathElement.groupElement("min_p"));
    public static final VarHandle VH_SP_REPETITION_PENALTY =
            SAMPLING_PARAMS_LAYOUT.varHandle(PathElement.groupElement("repetition_penalty"));
    public static final VarHandle VH_SP_PRESENCE_PENALTY =
            SAMPLING_PARAMS_LAYOUT.varHandle(PathElement.groupElement("presence_penalty"));
    public static final VarHandle VH_SP_FREQUENCY_PENALTY =
            SAMPLING_PARAMS_LAYOUT.varHandle(PathElement.groupElement("frequency_penalty"));
    public static final VarHandle VH_SP_TOP_K =
            SAMPLING_PARAMS_LAYOUT.varHandle(PathElement.groupElement("top_k"));
    public static final VarHandle VH_SP_MAX_NEW_TOKENS =
            SAMPLING_PARAMS_LAYOUT.varHandle(PathElement.groupElement("max_new_tokens"));
    public static final VarHandle VH_SP_MIN_NEW_TOKENS =
            SAMPLING_PARAMS_LAYOUT.varHandle(PathElement.groupElement("min_new_tokens"));
    public static final VarHandle VH_SP_FLAGS =
            SAMPLING_PARAMS_LAYOUT.varHandle(PathElement.groupElement("flags"));

    /** {@code SynopServeSampledTokenInfo}: 32 bytes, align 8. */
    public static final StructLayout SAMPLED_TOKEN_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("logprob"),
            ValueLayout.JAVA_DOUBLE.withName("cumulative_logprob"),
            ValueLayout.JAVA_INT.withName("token_id"),
            ValueLayout.JAVA_INT.withName("generated_len"),
            ValueLayout.JAVA_INT.withName("stop_reason"),
            MemoryLayout.paddingLayout(4));

    public static final VarHandle VH_STI_LOGPROB =
            SAMPLED_TOKEN_INFO_LAYOUT.varHandle(PathElement.groupElement("logprob"));
    public static final VarHandle VH_STI_CUMULATIVE_LOGPROB =
            SAMPLED_TOKEN_INFO_LAYOUT.varHandle(PathElement.groupElement("cumulative_logprob"));
    public static final VarHandle VH_STI_TOKEN_ID =
            SAMPLED_TOKEN_INFO_LAYOUT.varHandle(PathElement.groupElement("token_id"));
    public static final VarHandle VH_STI_GENERATED_LEN =
            SAMPLED_TOKEN_INFO_LAYOUT.varHandle(PathElement.groupElement("generated_len"));
    public static final VarHandle VH_STI_STOP_REASON =
            SAMPLED_TOKEN_INFO_LAYOUT.varHandle(PathElement.groupElement("stop_reason"));

    /** {@code SynopServeKvQuantDescInfo}: 24 bytes, align 8. */
    public static final StructLayout KV_QUANT_DESC_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("block_bytes"),
            ValueLayout.JAVA_INT.withName("page_size_tokens"),
            ValueLayout.JAVA_INT.withName("num_kv_heads"),
            ValueLayout.JAVA_INT.withName("head_dim"),
            ValueLayout.JAVA_INT.withName("quant_fingerprint"));

    public static final VarHandle VH_KQD_BLOCK_BYTES =
            KV_QUANT_DESC_INFO_LAYOUT.varHandle(PathElement.groupElement("block_bytes"));
    public static final VarHandle VH_KQD_PAGE_SIZE_TOKENS =
            KV_QUANT_DESC_INFO_LAYOUT.varHandle(PathElement.groupElement("page_size_tokens"));
    public static final VarHandle VH_KQD_NUM_KV_HEADS =
            KV_QUANT_DESC_INFO_LAYOUT.varHandle(PathElement.groupElement("num_kv_heads"));
    public static final VarHandle VH_KQD_HEAD_DIM =
            KV_QUANT_DESC_INFO_LAYOUT.varHandle(PathElement.groupElement("head_dim"));
    public static final VarHandle VH_KQD_QUANT_FINGERPRINT =
            KV_QUANT_DESC_INFO_LAYOUT.varHandle(PathElement.groupElement("quant_fingerprint"));

    /** {@code SynopServePrefixMatchInfo}: 24 bytes, align 8. */
    public static final StructLayout PREFIX_MATCH_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("recompute_saved_tokens"),
            ValueLayout.JAVA_INT.withName("matched_pages"),
            ValueLayout.JAVA_INT.withName("matched_tokens"),
            ValueLayout.JAVA_INT.withName("remaining_token_offset"),
            MemoryLayout.paddingLayout(4));

    public static final VarHandle VH_PMI_RECOMPUTE_SAVED_TOKENS =
            PREFIX_MATCH_INFO_LAYOUT.varHandle(PathElement.groupElement("recompute_saved_tokens"));
    public static final VarHandle VH_PMI_MATCHED_PAGES =
            PREFIX_MATCH_INFO_LAYOUT.varHandle(PathElement.groupElement("matched_pages"));
    public static final VarHandle VH_PMI_MATCHED_TOKENS =
            PREFIX_MATCH_INFO_LAYOUT.varHandle(PathElement.groupElement("matched_tokens"));
    public static final VarHandle VH_PMI_REMAINING_TOKEN_OFFSET =
            PREFIX_MATCH_INFO_LAYOUT.varHandle(PathElement.groupElement("remaining_token_offset"));

    /** {@code SynopServePrefixCacheMetrics}: 56 bytes, align 8. */
    public static final StructLayout PREFIX_CACHE_METRICS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("lookup_total"),
            ValueLayout.JAVA_LONG.withName("hit_tokens_total"),
            ValueLayout.JAVA_LONG.withName("miss_tokens_total"),
            ValueLayout.JAVA_DOUBLE.withName("token_hit_ratio"),
            ValueLayout.JAVA_LONG.withName("cached_pages_current"),
            ValueLayout.JAVA_LONG.withName("evicted_pages_total"),
            ValueLayout.JAVA_INT.withName("active_nodes_current"),
            ValueLayout.JAVA_INT.withName("pinned_pages_current"));

    public static final VarHandle VH_PCM_LOOKUP_TOTAL =
            PREFIX_CACHE_METRICS_LAYOUT.varHandle(PathElement.groupElement("lookup_total"));
    public static final VarHandle VH_PCM_HIT_TOKENS_TOTAL =
            PREFIX_CACHE_METRICS_LAYOUT.varHandle(PathElement.groupElement("hit_tokens_total"));
    public static final VarHandle VH_PCM_MISS_TOKENS_TOTAL =
            PREFIX_CACHE_METRICS_LAYOUT.varHandle(PathElement.groupElement("miss_tokens_total"));
    public static final VarHandle VH_PCM_TOKEN_HIT_RATIO =
            PREFIX_CACHE_METRICS_LAYOUT.varHandle(PathElement.groupElement("token_hit_ratio"));
    public static final VarHandle VH_PCM_CACHED_PAGES_CURRENT =
            PREFIX_CACHE_METRICS_LAYOUT.varHandle(PathElement.groupElement("cached_pages_current"));
    public static final VarHandle VH_PCM_EVICTED_PAGES_TOTAL =
            PREFIX_CACHE_METRICS_LAYOUT.varHandle(PathElement.groupElement("evicted_pages_total"));
    public static final VarHandle VH_PCM_ACTIVE_NODES_CURRENT =
            PREFIX_CACHE_METRICS_LAYOUT.varHandle(PathElement.groupElement("active_nodes_current"));
    public static final VarHandle VH_PCM_PINNED_PAGES_CURRENT =
            PREFIX_CACHE_METRICS_LAYOUT.varHandle(PathElement.groupElement("pinned_pages_current"));

    /** {@code SynopServeKvRewindInfo}: 32 bytes, align 8. */
    public static final StructLayout KV_REWIND_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("seq_id_raw"),
            ValueLayout.JAVA_LONG.withName("reclaimed_bytes"),
            ValueLayout.JAVA_INT.withName("previous_token_len"),
            ValueLayout.JAVA_INT.withName("committed_token_len"),
            ValueLayout.JAVA_INT.withName("reclaimed_immediately_pages"),
            ValueLayout.JAVA_INT.withName("deferred_pinned_pages"));

    public static final VarHandle VH_KRI_SEQ_ID_RAW =
            KV_REWIND_INFO_LAYOUT.varHandle(PathElement.groupElement("seq_id_raw"));
    public static final VarHandle VH_KRI_RECLAIMED_BYTES =
            KV_REWIND_INFO_LAYOUT.varHandle(PathElement.groupElement("reclaimed_bytes"));
    public static final VarHandle VH_KRI_PREVIOUS_TOKEN_LEN =
            KV_REWIND_INFO_LAYOUT.varHandle(PathElement.groupElement("previous_token_len"));
    public static final VarHandle VH_KRI_COMMITTED_TOKEN_LEN =
            KV_REWIND_INFO_LAYOUT.varHandle(PathElement.groupElement("committed_token_len"));
    public static final VarHandle VH_KRI_RECLAIMED_IMMEDIATELY_PAGES =
            KV_REWIND_INFO_LAYOUT.varHandle(PathElement.groupElement("reclaimed_immediately_pages"));
    public static final VarHandle VH_KRI_DEFERRED_PINNED_PAGES =
            KV_REWIND_INFO_LAYOUT.varHandle(PathElement.groupElement("deferred_pinned_pages"));

    /** {@code SynopServeTokenBudgetPlanner}: 48 bytes, align 8. */
    public static final StructLayout TOKEN_BUDGET_PLANNER_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("default_request_timeout_ns"),
            ValueLayout.JAVA_INT.withName("step_token_budget"),
            ValueLayout.JAVA_INT.withName("max_prefill_chunk_tokens"),
            ValueLayout.JAVA_INT.withName("max_running_seqs"),
            ValueLayout.JAVA_INT.withName("max_waiting_queue_depth"),
            ValueLayout.JAVA_INT.withName("kv_page_size"),
            ValueLayout.JAVA_INT.withName("max_num_batched_prefills"),
            ValueLayout.JAVA_INT.withName("swap_recompute_token_threshold"),
            ValueLayout.JAVA_INT.withName("preemption_watermark_pages"),
            ValueLayout.JAVA_INT.withName("max_tenant_inflight_reqs"),
            ValueLayout.JAVA_BYTE.withName("preemption_policy_tag"),
            ValueLayout.JAVA_BYTE.withName("peer_abort_retry_limit"),
            ValueLayout.JAVA_BYTE.withName("flags"),
            MemoryLayout.paddingLayout(1));

    public static final VarHandle VH_TBP_DEFAULT_REQUEST_TIMEOUT_NS =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("default_request_timeout_ns"));
    public static final VarHandle VH_TBP_STEP_TOKEN_BUDGET =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("step_token_budget"));
    public static final VarHandle VH_TBP_MAX_PREFILL_CHUNK_TOKENS =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("max_prefill_chunk_tokens"));
    public static final VarHandle VH_TBP_MAX_RUNNING_SEQS =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("max_running_seqs"));
    public static final VarHandle VH_TBP_MAX_WAITING_QUEUE_DEPTH =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("max_waiting_queue_depth"));
    public static final VarHandle VH_TBP_KV_PAGE_SIZE =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("kv_page_size"));
    public static final VarHandle VH_TBP_MAX_NUM_BATCHED_PREFILLS =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("max_num_batched_prefills"));
    public static final VarHandle VH_TBP_SWAP_RECOMPUTE_TOKEN_THRESHOLD =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("swap_recompute_token_threshold"));
    public static final VarHandle VH_TBP_PREEMPTION_WATERMARK_PAGES =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("preemption_watermark_pages"));
    public static final VarHandle VH_TBP_MAX_TENANT_INFLIGHT_REQS =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("max_tenant_inflight_reqs"));
    public static final VarHandle VH_TBP_PREEMPTION_POLICY_TAG =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("preemption_policy_tag"));
    public static final VarHandle VH_TBP_PEER_ABORT_RETRY_LIMIT =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("peer_abort_retry_limit"));
    public static final VarHandle VH_TBP_FLAGS =
            TOKEN_BUDGET_PLANNER_LAYOUT.varHandle(PathElement.groupElement("flags"));

    /** {@code SynopServeSubmittedIds}: 16 bytes, align 8. */
    public static final StructLayout SUBMITTED_IDS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("req_id"),
            ValueLayout.JAVA_LONG.withName("seq_id"));

    public static final VarHandle VH_SID_REQ_ID =
            SUBMITTED_IDS_LAYOUT.varHandle(PathElement.groupElement("req_id"));
    public static final VarHandle VH_SID_SEQ_ID =
            SUBMITTED_IDS_LAYOUT.varHandle(PathElement.groupElement("seq_id"));

    /** {@code SynopServeStepPlanInfo}: 16 bytes, align 4. */
    public static final StructLayout STEP_PLAN_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("active_seq_count"),
            ValueLayout.JAVA_INT.withName("prefill_chunks"),
            ValueLayout.JAVA_INT.withName("decode_seqs"),
            ValueLayout.JAVA_BYTE.withName("is_empty"),
            MemoryLayout.paddingLayout(3));

    public static final VarHandle VH_SPI_ACTIVE_SEQ_COUNT =
            STEP_PLAN_INFO_LAYOUT.varHandle(PathElement.groupElement("active_seq_count"));
    public static final VarHandle VH_SPI_PREFILL_CHUNKS =
            STEP_PLAN_INFO_LAYOUT.varHandle(PathElement.groupElement("prefill_chunks"));
    public static final VarHandle VH_SPI_DECODE_SEQS =
            STEP_PLAN_INFO_LAYOUT.varHandle(PathElement.groupElement("decode_seqs"));
    public static final VarHandle VH_SPI_IS_EMPTY =
            STEP_PLAN_INFO_LAYOUT.varHandle(PathElement.groupElement("is_empty"));

    /** {@code SynopServeDecodeBucketStats}: 24 bytes, align 8. */
    public static final StructLayout DECODE_BUCKET_STATS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("replay_count"),
            ValueLayout.JAVA_LONG.withName("eager_fallback_count"),
            ValueLayout.JAVA_INT.withName("bucket_size"),
            ValueLayout.JAVA_BYTE.withName("captured"),
            MemoryLayout.paddingLayout(3));

    public static final VarHandle VH_DBS_REPLAY_COUNT =
            DECODE_BUCKET_STATS_LAYOUT.varHandle(PathElement.groupElement("replay_count"));
    public static final VarHandle VH_DBS_EAGER_FALLBACK_COUNT =
            DECODE_BUCKET_STATS_LAYOUT.varHandle(PathElement.groupElement("eager_fallback_count"));
    public static final VarHandle VH_DBS_BUCKET_SIZE =
            DECODE_BUCKET_STATS_LAYOUT.varHandle(PathElement.groupElement("bucket_size"));
    public static final VarHandle VH_DBS_CAPTURED =
            DECODE_BUCKET_STATS_LAYOUT.varHandle(PathElement.groupElement("captured"));

    /** {@code SynopServeOffloadPrefetchStats}: 48 bytes, align 8. */
    public static final StructLayout OFFLOAD_PREFETCH_STATS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("total_host_bytes"),
            ValueLayout.JAVA_LONG.withName("prefetch_requests"),
            ValueLayout.JAVA_LONG.withName("hbm_cache_hits"),
            ValueLayout.JAVA_LONG.withName("hbm_cache_misses"),
            ValueLayout.JAVA_LONG.withName("pcie_h2d_bytes"),
            ValueLayout.JAVA_INT.withName("stored_host_pages"),
            MemoryLayout.paddingLayout(4));

    public static final VarHandle VH_OPS_TOTAL_HOST_BYTES =
            OFFLOAD_PREFETCH_STATS_LAYOUT.varHandle(PathElement.groupElement("total_host_bytes"));
    public static final VarHandle VH_OPS_PREFETCH_REQUESTS =
            OFFLOAD_PREFETCH_STATS_LAYOUT.varHandle(PathElement.groupElement("prefetch_requests"));
    public static final VarHandle VH_OPS_HBM_CACHE_HITS =
            OFFLOAD_PREFETCH_STATS_LAYOUT.varHandle(PathElement.groupElement("hbm_cache_hits"));
    public static final VarHandle VH_OPS_HBM_CACHE_MISSES =
            OFFLOAD_PREFETCH_STATS_LAYOUT.varHandle(PathElement.groupElement("hbm_cache_misses"));
    public static final VarHandle VH_OPS_PCIE_H2D_BYTES =
            OFFLOAD_PREFETCH_STATS_LAYOUT.varHandle(PathElement.groupElement("pcie_h2d_bytes"));
    public static final VarHandle VH_OPS_STORED_HOST_PAGES =
            OFFLOAD_PREFETCH_STATS_LAYOUT.varHandle(PathElement.groupElement("stored_host_pages"));

    /** {@code SynopServeStateSlotHandle}: 16 bytes, align 8. */
    public static final StructLayout STATE_SLOT_HANDLE_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("seq_id_raw"),
            ValueLayout.JAVA_INT.withName("slot_index"),
            ValueLayout.JAVA_SHORT.withName("generation"),
            ValueLayout.JAVA_BYTE.withName("kind_tag"),
            ValueLayout.JAVA_BYTE.withName("flags"));

    public static final VarHandle VH_SSH_SEQ_ID_RAW =
            STATE_SLOT_HANDLE_LAYOUT.varHandle(PathElement.groupElement("seq_id_raw"));
    public static final VarHandle VH_SSH_SLOT_INDEX =
            STATE_SLOT_HANDLE_LAYOUT.varHandle(PathElement.groupElement("slot_index"));
    public static final VarHandle VH_SSH_GENERATION =
            STATE_SLOT_HANDLE_LAYOUT.varHandle(PathElement.groupElement("generation"));
    public static final VarHandle VH_SSH_KIND_TAG =
            STATE_SLOT_HANDLE_LAYOUT.varHandle(PathElement.groupElement("kind_tag"));
    public static final VarHandle VH_SSH_FLAGS =
            STATE_SLOT_HANDLE_LAYOUT.varHandle(PathElement.groupElement("flags"));

    /** {@code SynopServePreemptionCandidate}: 32 bytes, align 8. */
    public static final StructLayout PREEMPTION_CANDIDATE_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("seq_id"),
            ValueLayout.JAVA_LONG.withName("arrival_ns"),
            ValueLayout.JAVA_INT.withName("computed_tokens"),
            ValueLayout.JAVA_INT.withName("kv_pages"),
            ValueLayout.JAVA_INT.withName("priority"),
            ValueLayout.JAVA_BYTE.withName("is_dma_pinned"),
            MemoryLayout.paddingLayout(3));

    public static final VarHandle VH_PC_SEQ_ID =
            PREEMPTION_CANDIDATE_LAYOUT.varHandle(PathElement.groupElement("seq_id"));
    public static final VarHandle VH_PC_ARRIVAL_NS =
            PREEMPTION_CANDIDATE_LAYOUT.varHandle(PathElement.groupElement("arrival_ns"));
    public static final VarHandle VH_PC_COMPUTED_TOKENS =
            PREEMPTION_CANDIDATE_LAYOUT.varHandle(PathElement.groupElement("computed_tokens"));
    public static final VarHandle VH_PC_KV_PAGES =
            PREEMPTION_CANDIDATE_LAYOUT.varHandle(PathElement.groupElement("kv_pages"));
    public static final VarHandle VH_PC_PRIORITY =
            PREEMPTION_CANDIDATE_LAYOUT.varHandle(PathElement.groupElement("priority"));
    public static final VarHandle VH_PC_IS_DMA_PINNED =
            PREEMPTION_CANDIDATE_LAYOUT.varHandle(PathElement.groupElement("is_dma_pinned"));

    /** {@code SynopServePreemptionAction}: 16 bytes, align 8. */
    public static final StructLayout PREEMPTION_ACTION_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("seq_id"),
            ValueLayout.JAVA_INT.withName("policy_tag"),
            MemoryLayout.paddingLayout(4));

    public static final VarHandle VH_PA_SEQ_ID =
            PREEMPTION_ACTION_LAYOUT.varHandle(PathElement.groupElement("seq_id"));
    public static final VarHandle VH_PA_POLICY_TAG =
            PREEMPTION_ACTION_LAYOUT.varHandle(PathElement.groupElement("policy_tag"));

    /** {@code SynopServeMinMaxUs}: 16 bytes, align 8. */
    public static final StructLayout MIN_MAX_US_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("min_us"),
            ValueLayout.JAVA_LONG.withName("max_us"));

    public static final VarHandle VH_MMU_MIN_US =
            MIN_MAX_US_LAYOUT.varHandle(PathElement.groupElement("min_us"));
    public static final VarHandle VH_MMU_MAX_US =
            MIN_MAX_US_LAYOUT.varHandle(PathElement.groupElement("max_us"));

    /** {@code SynopServeSloSnapshot}: 80 bytes, align 8. */
    public static final StructLayout SLO_SNAPSHOT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("captured_at_ns"),
            ValueLayout.JAVA_LONG.withName("ttft_p50_us"),
            ValueLayout.JAVA_LONG.withName("ttft_p99_us"),
            ValueLayout.JAVA_LONG.withName("tpot_p50_us"),
            ValueLayout.JAVA_LONG.withName("tpot_p99_us"),
            ValueLayout.JAVA_LONG.withName("queue_wait_p99_us"),
            ValueLayout.JAVA_LONG.withName("spec_accepted_tokens"),
            ValueLayout.JAVA_DOUBLE.withName("kv_utilization_ratio"),
            ValueLayout.JAVA_DOUBLE.withName("prefix_hit_rate"),
            ValueLayout.JAVA_INT.withName("kv_used_pages"),
            ValueLayout.JAVA_INT.withName("kv_total_pages"));

    public static final VarHandle VH_SLO_CAPTURED_AT_NS =
            SLO_SNAPSHOT_LAYOUT.varHandle(PathElement.groupElement("captured_at_ns"));
    public static final VarHandle VH_SLO_TTFT_P50_US =
            SLO_SNAPSHOT_LAYOUT.varHandle(PathElement.groupElement("ttft_p50_us"));
    public static final VarHandle VH_SLO_TTFT_P99_US =
            SLO_SNAPSHOT_LAYOUT.varHandle(PathElement.groupElement("ttft_p99_us"));
    public static final VarHandle VH_SLO_TPOT_P50_US =
            SLO_SNAPSHOT_LAYOUT.varHandle(PathElement.groupElement("tpot_p50_us"));
    public static final VarHandle VH_SLO_TPOT_P99_US =
            SLO_SNAPSHOT_LAYOUT.varHandle(PathElement.groupElement("tpot_p99_us"));
    public static final VarHandle VH_SLO_QUEUE_WAIT_P99_US =
            SLO_SNAPSHOT_LAYOUT.varHandle(PathElement.groupElement("queue_wait_p99_us"));
    public static final VarHandle VH_SLO_SPEC_ACCEPTED_TOKENS =
            SLO_SNAPSHOT_LAYOUT.varHandle(PathElement.groupElement("spec_accepted_tokens"));
    public static final VarHandle VH_SLO_KV_UTILIZATION_RATIO =
            SLO_SNAPSHOT_LAYOUT.varHandle(PathElement.groupElement("kv_utilization_ratio"));
    public static final VarHandle VH_SLO_PREFIX_HIT_RATE =
            SLO_SNAPSHOT_LAYOUT.varHandle(PathElement.groupElement("prefix_hit_rate"));
    public static final VarHandle VH_SLO_KV_USED_PAGES =
            SLO_SNAPSHOT_LAYOUT.varHandle(PathElement.groupElement("kv_used_pages"));
    public static final VarHandle VH_SLO_KV_TOTAL_PAGES =
            SLO_SNAPSHOT_LAYOUT.varHandle(PathElement.groupElement("kv_total_pages"));

    /** {@code SynopServeKvLayerTelemetryRec}: 32 bytes, align 8. */
    public static final StructLayout KV_LAYER_TELEMETRY_REC_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("req_id_raw"),
            ValueLayout.JAVA_LONG.withName("timestamp_ns"),
            ValueLayout.JAVA_FLOAT.withName("kv_bw_gbps"),
            ValueLayout.JAVA_FLOAT.withName("coalesce_ratio"),
            ValueLayout.JAVA_FLOAT.withName("cq_latency_us"),
            ValueLayout.JAVA_SHORT.withName("layer_idx"),
            ValueLayout.JAVA_BYTE.withName("record_kind"),
            ValueLayout.JAVA_BYTE.withName("flags"));

    public static final VarHandle VH_KLTR_REQ_ID_RAW =
            KV_LAYER_TELEMETRY_REC_LAYOUT.varHandle(PathElement.groupElement("req_id_raw"));
    public static final VarHandle VH_KLTR_TIMESTAMP_NS =
            KV_LAYER_TELEMETRY_REC_LAYOUT.varHandle(PathElement.groupElement("timestamp_ns"));
    public static final VarHandle VH_KLTR_KV_BW_GBPS =
            KV_LAYER_TELEMETRY_REC_LAYOUT.varHandle(PathElement.groupElement("kv_bw_gbps"));
    public static final VarHandle VH_KLTR_COALESCE_RATIO =
            KV_LAYER_TELEMETRY_REC_LAYOUT.varHandle(PathElement.groupElement("coalesce_ratio"));
    public static final VarHandle VH_KLTR_CQ_LATENCY_US =
            KV_LAYER_TELEMETRY_REC_LAYOUT.varHandle(PathElement.groupElement("cq_latency_us"));
    public static final VarHandle VH_KLTR_LAYER_IDX =
            KV_LAYER_TELEMETRY_REC_LAYOUT.varHandle(PathElement.groupElement("layer_idx"));
    public static final VarHandle VH_KLTR_RECORD_KIND =
            KV_LAYER_TELEMETRY_REC_LAYOUT.varHandle(PathElement.groupElement("record_kind"));
    public static final VarHandle VH_KLTR_FLAGS =
            KV_LAYER_TELEMETRY_REC_LAYOUT.varHandle(PathElement.groupElement("flags"));

    /** {@code SynopServeDisaggConfig}: 24 bytes, align 4. */
    public static final StructLayout DISAGG_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("role"),
            ValueLayout.JAVA_INT.withName("local_peer_id"),
            ValueLayout.JAVA_INT.withName("transfer_timeout_ms"),
            ValueLayout.JAVA_INT.withName("cq_wait_timeout_ms"),
            ValueLayout.JAVA_BYTE.withName("max_spans_per_wr"),
            ValueLayout.JAVA_BYTE.withName("enable_layerwise_pipeline"),
            ValueLayout.JAVA_BYTE.withName("enable_nvlink_fast_path"),
            MemoryLayout.paddingLayout(5));

    public static final VarHandle VH_DC_ROLE =
            DISAGG_CONFIG_LAYOUT.varHandle(PathElement.groupElement("role"));
    public static final VarHandle VH_DC_LOCAL_PEER_ID =
            DISAGG_CONFIG_LAYOUT.varHandle(PathElement.groupElement("local_peer_id"));
    public static final VarHandle VH_DC_TRANSFER_TIMEOUT_MS =
            DISAGG_CONFIG_LAYOUT.varHandle(PathElement.groupElement("transfer_timeout_ms"));
    public static final VarHandle VH_DC_CQ_WAIT_TIMEOUT_MS =
            DISAGG_CONFIG_LAYOUT.varHandle(PathElement.groupElement("cq_wait_timeout_ms"));
    public static final VarHandle VH_DC_MAX_SPANS_PER_WR =
            DISAGG_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_spans_per_wr"));
    public static final VarHandle VH_DC_ENABLE_LAYERWISE_PIPELINE =
            DISAGG_CONFIG_LAYOUT.varHandle(PathElement.groupElement("enable_layerwise_pipeline"));
    public static final VarHandle VH_DC_ENABLE_NVLINK_FAST_PATH =
            DISAGG_CONFIG_LAYOUT.varHandle(PathElement.groupElement("enable_nvlink_fast_path"));

    /** {@code SynopServeCoalescedPageRun}: 32 bytes, align 8. */
    public static final StructLayout COALESCED_PAGE_RUN_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("local_byte_offset"),
            ValueLayout.JAVA_LONG.withName("remote_byte_offset"),
            ValueLayout.JAVA_INT.withName("byte_len"),
            ValueLayout.JAVA_INT.withName("page_count"),
            ValueLayout.JAVA_INT.withName("start_src_page"),
            ValueLayout.JAVA_INT.withName("start_dst_page"));

    public static final VarHandle VH_CPR_LOCAL_BYTE_OFFSET =
            COALESCED_PAGE_RUN_LAYOUT.varHandle(PathElement.groupElement("local_byte_offset"));
    public static final VarHandle VH_CPR_REMOTE_BYTE_OFFSET =
            COALESCED_PAGE_RUN_LAYOUT.varHandle(PathElement.groupElement("remote_byte_offset"));
    public static final VarHandle VH_CPR_BYTE_LEN =
            COALESCED_PAGE_RUN_LAYOUT.varHandle(PathElement.groupElement("byte_len"));
    public static final VarHandle VH_CPR_PAGE_COUNT =
            COALESCED_PAGE_RUN_LAYOUT.varHandle(PathElement.groupElement("page_count"));
    public static final VarHandle VH_CPR_START_SRC_PAGE =
            COALESCED_PAGE_RUN_LAYOUT.varHandle(PathElement.groupElement("start_src_page"));
    public static final VarHandle VH_CPR_START_DST_PAGE =
            COALESCED_PAGE_RUN_LAYOUT.varHandle(PathElement.groupElement("start_dst_page"));

    /** {@code SynopServeWeightSwapReceipt}: 24 bytes, align 8. */
    public static final StructLayout WEIGHT_SWAP_RECEIPT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("previous_gen"),
            ValueLayout.JAVA_LONG.withName("active_gen"),
            ValueLayout.JAVA_INT.withName("swapped_binding_count"),
            ValueLayout.JAVA_BYTE.withName("swap_kind"),
            ValueLayout.JAVA_BYTE.withName("rollback_retained"),
            ValueLayout.JAVA_BYTE.withName("stale_mix_count"),
            MemoryLayout.paddingLayout(1));

    public static final VarHandle VH_WSR_PREVIOUS_GEN =
            WEIGHT_SWAP_RECEIPT_LAYOUT.varHandle(PathElement.groupElement("previous_gen"));
    public static final VarHandle VH_WSR_ACTIVE_GEN =
            WEIGHT_SWAP_RECEIPT_LAYOUT.varHandle(PathElement.groupElement("active_gen"));
    public static final VarHandle VH_WSR_SWAPPED_BINDING_COUNT =
            WEIGHT_SWAP_RECEIPT_LAYOUT.varHandle(PathElement.groupElement("swapped_binding_count"));
    public static final VarHandle VH_WSR_SWAP_KIND =
            WEIGHT_SWAP_RECEIPT_LAYOUT.varHandle(PathElement.groupElement("swap_kind"));
    public static final VarHandle VH_WSR_ROLLBACK_RETAINED =
            WEIGHT_SWAP_RECEIPT_LAYOUT.varHandle(PathElement.groupElement("rollback_retained"));
    public static final VarHandle VH_WSR_STALE_MIX_COUNT =
            WEIGHT_SWAP_RECEIPT_LAYOUT.varHandle(PathElement.groupElement("stale_mix_count"));

    /** {@code SynopServeTokenStreamFrame}: 32 bytes, align 8. */
    public static final StructLayout TOKEN_STREAM_FRAME_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("req_id_raw"),
            ValueLayout.JAVA_LONG.withName("timestamp_ns"),
            ValueLayout.JAVA_FLOAT.withName("logprob"),
            ValueLayout.JAVA_INT.withName("token_id"),
            ValueLayout.JAVA_INT.withName("seq_pos"),
            ValueLayout.JAVA_BYTE.withName("has_logprob"),
            ValueLayout.JAVA_BYTE.withName("frame_kind"),
            ValueLayout.JAVA_BYTE.withName("flags"),
            MemoryLayout.paddingLayout(1));

    public static final VarHandle VH_TSF_REQ_ID_RAW =
            TOKEN_STREAM_FRAME_LAYOUT.varHandle(PathElement.groupElement("req_id_raw"));
    public static final VarHandle VH_TSF_TIMESTAMP_NS =
            TOKEN_STREAM_FRAME_LAYOUT.varHandle(PathElement.groupElement("timestamp_ns"));
    public static final VarHandle VH_TSF_LOGPROB =
            TOKEN_STREAM_FRAME_LAYOUT.varHandle(PathElement.groupElement("logprob"));
    public static final VarHandle VH_TSF_TOKEN_ID =
            TOKEN_STREAM_FRAME_LAYOUT.varHandle(PathElement.groupElement("token_id"));
    public static final VarHandle VH_TSF_SEQ_POS =
            TOKEN_STREAM_FRAME_LAYOUT.varHandle(PathElement.groupElement("seq_pos"));
    public static final VarHandle VH_TSF_HAS_LOGPROB =
            TOKEN_STREAM_FRAME_LAYOUT.varHandle(PathElement.groupElement("has_logprob"));
    public static final VarHandle VH_TSF_FRAME_KIND =
            TOKEN_STREAM_FRAME_LAYOUT.varHandle(PathElement.groupElement("frame_kind"));
    public static final VarHandle VH_TSF_FLAGS =
            TOKEN_STREAM_FRAME_LAYOUT.varHandle(PathElement.groupElement("flags"));

    /** {@code SynopServeResponseInfo}: 24 bytes, align 8. */
    public static final StructLayout RESPONSE_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("latency_us"),
            ValueLayout.JAVA_INT.withName("pipeline_kind"),
            ValueLayout.JAVA_INT.withName("steps_executed"),
            ValueLayout.JAVA_INT.withName("generated_token_count"),
            ValueLayout.JAVA_BYTE.withName("deadline_met"),
            ValueLayout.JAVA_BYTE.withName("safety_clamped"),
            MemoryLayout.paddingLayout(2));

    public static final VarHandle VH_RI_LATENCY_US =
            RESPONSE_INFO_LAYOUT.varHandle(PathElement.groupElement("latency_us"));
    public static final VarHandle VH_RI_PIPELINE_KIND =
            RESPONSE_INFO_LAYOUT.varHandle(PathElement.groupElement("pipeline_kind"));
    public static final VarHandle VH_RI_STEPS_EXECUTED =
            RESPONSE_INFO_LAYOUT.varHandle(PathElement.groupElement("steps_executed"));
    public static final VarHandle VH_RI_GENERATED_TOKEN_COUNT =
            RESPONSE_INFO_LAYOUT.varHandle(PathElement.groupElement("generated_token_count"));
    public static final VarHandle VH_RI_DEADLINE_MET =
            RESPONSE_INFO_LAYOUT.varHandle(PathElement.groupElement("deadline_met"));
    public static final VarHandle VH_RI_SAFETY_CLAMPED =
            RESPONSE_INFO_LAYOUT.varHandle(PathElement.groupElement("safety_clamped"));

    /** {@code SynopServeCatalogInfo}: 48 bytes, align 4. */
    public static final StructLayout CATALOG_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("msa2_offload_block_tokens"),
            ValueLayout.JAVA_INT.withName("msa2_offload_head_dim"),
            ValueLayout.JAVA_INT.withName("msa2_offload_page_bytes"),
            ValueLayout.JAVA_INT.withName("kv_quant_kind_count"),
            ValueLayout.JAVA_INT.withName("page_lease_kind_count"),
            ValueLayout.JAVA_INT.withName("wait_outcome_count"),
            ValueLayout.JAVA_INT.withName("stop_reason_count"),
            ValueLayout.JAVA_INT.withName("preemption_policy_count"),
            ValueLayout.JAVA_INT.withName("disagg_role_count"),
            ValueLayout.JAVA_INT.withName("pipeline_kind_count"),
            ValueLayout.JAVA_INT.withName("serving_attn_strategy_count"),
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count"));

    public static final VarHandle VH_CAT_MSA2_OFFLOAD_BLOCK_TOKENS =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("msa2_offload_block_tokens"));
    public static final VarHandle VH_CAT_MSA2_OFFLOAD_HEAD_DIM =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("msa2_offload_head_dim"));
    public static final VarHandle VH_CAT_MSA2_OFFLOAD_PAGE_BYTES =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("msa2_offload_page_bytes"));
    public static final VarHandle VH_CAT_KV_QUANT_KIND_COUNT =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("kv_quant_kind_count"));
    public static final VarHandle VH_CAT_PAGE_LEASE_KIND_COUNT =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("page_lease_kind_count"));
    public static final VarHandle VH_CAT_WAIT_OUTCOME_COUNT =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("wait_outcome_count"));
    public static final VarHandle VH_CAT_STOP_REASON_COUNT =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("stop_reason_count"));
    public static final VarHandle VH_CAT_PREEMPTION_POLICY_COUNT =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("preemption_policy_count"));
    public static final VarHandle VH_CAT_DISAGG_ROLE_COUNT =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("disagg_role_count"));
    public static final VarHandle VH_CAT_PIPELINE_KIND_COUNT =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("pipeline_kind_count"));
    public static final VarHandle VH_CAT_SERVING_ATTN_STRATEGY_COUNT =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("serving_attn_strategy_count"));
    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            CATALOG_INFO_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));

    /** {@code SynopServeCalibrationMetrics}: 56 bytes, align 8. */
    public static final StructLayout CALIBRATION_METRICS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("sample_count"),
            ValueLayout.JAVA_DOUBLE.withName("accuracy"),
            ValueLayout.JAVA_DOUBLE.withName("mean_confidence"),
            ValueLayout.JAVA_DOUBLE.withName("ece"),
            ValueLayout.JAVA_DOUBLE.withName("mce"),
            ValueLayout.JAVA_DOUBLE.withName("brier_score"),
            ValueLayout.JAVA_DOUBLE.withName("nll"));

    public static final VarHandle VH_CM_SAMPLE_COUNT =
            CALIBRATION_METRICS_LAYOUT.varHandle(PathElement.groupElement("sample_count"));
    public static final VarHandle VH_CM_ACCURACY =
            CALIBRATION_METRICS_LAYOUT.varHandle(PathElement.groupElement("accuracy"));
    public static final VarHandle VH_CM_MEAN_CONFIDENCE =
            CALIBRATION_METRICS_LAYOUT.varHandle(PathElement.groupElement("mean_confidence"));
    public static final VarHandle VH_CM_ECE =
            CALIBRATION_METRICS_LAYOUT.varHandle(PathElement.groupElement("ece"));
    public static final VarHandle VH_CM_MCE =
            CALIBRATION_METRICS_LAYOUT.varHandle(PathElement.groupElement("mce"));
    public static final VarHandle VH_CM_BRIER_SCORE =
            CALIBRATION_METRICS_LAYOUT.varHandle(PathElement.groupElement("brier_score"));
    public static final VarHandle VH_CM_NLL =
            CALIBRATION_METRICS_LAYOUT.varHandle(PathElement.groupElement("nll"));

    /** {@code SynopServeDecisionSummary}: 48 bytes, align 8. */
    public static final StructLayout DECISION_SUMMARY_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("best_index"),
            ValueLayout.JAVA_DOUBLE.withName("confidence"),
            ValueLayout.JAVA_DOUBLE.withName("margin"),
            ValueLayout.JAVA_DOUBLE.withName("entropy"),
            ValueLayout.JAVA_DOUBLE.withName("normalized_entropy"),
            ValueLayout.JAVA_DOUBLE.withName("expected_score"));

    public static final VarHandle VH_DS_BEST_INDEX =
            DECISION_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("best_index"));
    public static final VarHandle VH_DS_CONFIDENCE =
            DECISION_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("confidence"));
    public static final VarHandle VH_DS_MARGIN =
            DECISION_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("margin"));
    public static final VarHandle VH_DS_ENTROPY =
            DECISION_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("entropy"));
    public static final VarHandle VH_DS_NORMALIZED_ENTROPY =
            DECISION_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("normalized_entropy"));
    public static final VarHandle VH_DS_EXPECTED_SCORE =
            DECISION_SUMMARY_LAYOUT.varHandle(PathElement.groupElement("expected_score"));

    /** {@code SynopServeEscalationResult}: 32 bytes, align 8. */
    public static final StructLayout ESCALATION_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_BYTE.withName("fast_accepted"),
            ValueLayout.JAVA_BYTE.withName("reason_bits"),
            MemoryLayout.paddingLayout(6),
            ValueLayout.JAVA_DOUBLE.withName("confidence"),
            ValueLayout.JAVA_DOUBLE.withName("margin"),
            ValueLayout.JAVA_DOUBLE.withName("normalized_entropy"));

    public static final VarHandle VH_ER_FAST_ACCEPTED =
            ESCALATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("fast_accepted"));
    public static final VarHandle VH_ER_REASON_BITS =
            ESCALATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("reason_bits"));
    public static final VarHandle VH_ER_CONFIDENCE =
            ESCALATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("confidence"));
    public static final VarHandle VH_ER_MARGIN =
            ESCALATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("margin"));
    public static final VarHandle VH_ER_NORMALIZED_ENTROPY =
            ESCALATION_RESULT_LAYOUT.varHandle(PathElement.groupElement("normalized_entropy"));

    // =========================================================================
    // 1. Monotonic Clock & Sampling / Constrained Decoding (27 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_SERVE_MONOTONIC_NOW_NS = SynopNativeLib.downcall(
            "synop_serve_monotonic_now_ns",
            FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_SAMPLING_PARAMS_GREEDY = SynopNativeLib.downcall(
            "synop_serve_sampling_params_greedy",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_SAMPLING_PARAMS_STOCHASTIC = SynopNativeLib.downcall(
            "synop_serve_sampling_params_stochastic",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_SAMPLING_PARAMS_VALIDATE = SynopNativeLib.downcall(
            "synop_serve_sampling_params_validate",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_STOP_CRITERIA_NEW = SynopNativeLib.downcall(
            "synop_serve_stop_criteria_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_STOP_CRITERIA_FREE = SynopNativeLib.downcall(
            "synop_serve_stop_criteria_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_STOP_CRITERIA_ADD_SEQUENCE = SynopNativeLib.downcall(
            "synop_serve_stop_criteria_add_sequence",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_STOP_CRITERIA_EVALUATE = SynopNativeLib.downcall(
            "synop_serve_stop_criteria_evaluate",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_LOGIT_CHAIN_NEW = SynopNativeLib.downcall(
            "synop_serve_logit_chain_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_LOGIT_CHAIN_FREE = SynopNativeLib.downcall(
            "synop_serve_logit_chain_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_LOGIT_CHAIN_ADD_NO_REPEAT_NGRAM = SynopNativeLib.downcall(
            "synop_serve_logit_chain_add_no_repeat_ngram",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_SERVE_LOGIT_CHAIN_ADD_TYPICAL_WARPER = SynopNativeLib.downcall(
            "synop_serve_logit_chain_add_typical_warper",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_SERVE_LOGIT_CHAIN_ADD_ETA_WARPER = SynopNativeLib.downcall(
            "synop_serve_logit_chain_add_eta_warper",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_SERVE_LOGIT_CHAIN_ADD_EPSILON_WARPER = SynopNativeLib.downcall(
            "synop_serve_logit_chain_add_epsilon_warper",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_SERVE_LOGIT_CHAIN_STAGE_COUNT = SynopNativeLib.downcall(
            "synop_serve_logit_chain_stage_count",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_LOGIT_CHAIN_PROCESS = SynopNativeLib.downcall(
            "synop_serve_logit_chain_process",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_APPLY_NO_REPEAT_NGRAM = SynopNativeLib.downcall(
            "synop_serve_apply_no_repeat_ngram",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_SERVE_TOKEN_SAMPLER_NEW = SynopNativeLib.downcall(
            "synop_serve_token_sampler_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_TOKEN_SAMPLER_FREE = SynopNativeLib.downcall(
            "synop_serve_token_sampler_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_TOKEN_SAMPLER_STEP = SynopNativeLib.downcall(
            "synop_serve_token_sampler_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_GRAMMAR_FSM_FROM_ALLOWED = SynopNativeLib.downcall(
            "synop_serve_grammar_fsm_from_allowed",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_GRAMMAR_FSM_FREE = SynopNativeLib.downcall(
            "synop_serve_grammar_fsm_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_GRAMMAR_FSM_APPLY_MASK = SynopNativeLib.downcall(
            "synop_serve_grammar_fsm_apply_mask",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DETOKENIZER_NEW = SynopNativeLib.downcall(
            "synop_serve_detokenizer_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DETOKENIZER_FREE = SynopNativeLib.downcall(
            "synop_serve_detokenizer_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DETOKENIZER_PUSH_TOKEN = SynopNativeLib.downcall(
            "synop_serve_detokenizer_push_token",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DETOKENIZER_FLUSH = SynopNativeLib.downcall(
            "synop_serve_detokenizer_flush",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 2. Paged KV Pool, KvCacheManager & 4-Tuple PrefixRadixCache (20 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_SERVE_KV_QUANT_DESC_DENSE_F32 = SynopNativeLib.downcall(
            "synop_serve_kv_quant_desc_dense_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_KV_QUANT_DESC_FREE = SynopNativeLib.downcall(
            "synop_serve_kv_quant_desc_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_KV_QUANT_DESC_INFO = SynopNativeLib.downcall(
            "synop_serve_kv_quant_desc_info",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PAGED_KV_POOL_NEW = SynopNativeLib.downcall(
            "synop_serve_paged_kv_pool_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PAGED_KV_POOL_FREE = SynopNativeLib.downcall(
            "synop_serve_paged_kv_pool_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PAGED_KV_POOL_STATS = SynopNativeLib.downcall(
            "synop_serve_paged_kv_pool_stats",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PREFIX_RADIX_CACHE_NEW = SynopNativeLib.downcall(
            "synop_serve_prefix_radix_cache_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PREFIX_RADIX_CACHE_FREE = SynopNativeLib.downcall(
            "synop_serve_prefix_radix_cache_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PREFIX_RADIX_INSERT_PAGES = SynopNativeLib.downcall(
            "synop_serve_prefix_radix_insert_pages",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PREFIX_RADIX_MATCH = SynopNativeLib.downcall(
            "synop_serve_prefix_radix_match",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PREFIX_RADIX_METRICS = SynopNativeLib.downcall(
            "synop_serve_prefix_radix_metrics",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_KV_CACHE_MANAGER_NEW = SynopNativeLib.downcall(
            "synop_serve_kv_cache_manager_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_KV_CACHE_MANAGER_FREE = SynopNativeLib.downcall(
            "synop_serve_kv_cache_manager_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_KV_CACHE_MANAGER_STATS = SynopNativeLib.downcall(
            "synop_serve_kv_cache_manager_stats",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_KV_CACHE_ALLOCATE_SEQUENCE = SynopNativeLib.downcall(
            "synop_serve_kv_cache_allocate_sequence",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_SERVE_KV_CACHE_SET_TOKEN_LEN = SynopNativeLib.downcall(
            "synop_serve_kv_cache_set_token_len",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_SERVE_KV_CACHE_WRITE_PAGE_TENSORS = SynopNativeLib.downcall(
            "synop_serve_kv_cache_write_page_tensors",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_KV_CACHE_READ_PAGE_TENSORS = SynopNativeLib.downcall(
            "synop_serve_kv_cache_read_page_tensors",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_KV_CACHE_REWIND_SEQUENCE = SynopNativeLib.downcall(
            "synop_serve_kv_cache_rewind_sequence",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_KV_CACHE_FREE_SEQUENCE = SynopNativeLib.downcall(
            "synop_serve_kv_cache_free_sequence",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 3. Continuous Batching, Buckets, Governance, Offload, State, Preemption (36 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_SERVE_TOKEN_BUDGET_PLANNER_DEFAULT = SynopNativeLib.downcall(
            "synop_serve_token_budget_planner_default",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_SCHEDULER_NEW = SynopNativeLib.downcall(
            "synop_serve_scheduler_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_SCHEDULER_FREE = SynopNativeLib.downcall(
            "synop_serve_scheduler_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_SCHEDULER_SUBMIT_REQUEST = SynopNativeLib.downcall(
            "synop_serve_scheduler_submit_request",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_SCHEDULER_PLAN_NEXT_STEP = SynopNativeLib.downcall(
            "synop_serve_scheduler_plan_next_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_SCHEDULER_COMMIT_STEP_PROGRESS = SynopNativeLib.downcall(
            "synop_serve_scheduler_commit_step_progress",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN));

    public static final MethodHandle SYNOP_SERVE_SCHEDULER_ACTIVE_SEQUENCE_COUNT = SynopNativeLib.downcall(
            "synop_serve_scheduler_active_sequence_count",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DECODE_BUCKET_RUNNER_NEW = SynopNativeLib.downcall(
            "synop_serve_decode_bucket_runner_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DECODE_BUCKET_RUNNER_FREE = SynopNativeLib.downcall(
            "synop_serve_decode_bucket_runner_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DECODE_BUCKET_SELECT = SynopNativeLib.downcall(
            "synop_serve_decode_bucket_select",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DECODE_BUCKET_MARK_CAPTURED = SynopNativeLib.downcall(
            "synop_serve_decode_bucket_mark_captured",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_SERVE_DECODE_BUCKET_SNAPSHOT_STATS = SynopNativeLib.downcall(
            "synop_serve_decode_bucket_snapshot_stats",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_GOVERNANCE_NEW = SynopNativeLib.downcall(
            "synop_serve_governance_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_GOVERNANCE_FREE = SynopNativeLib.downcall(
            "synop_serve_governance_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_GOVERNANCE_SET_TENANT_POLICY = SynopNativeLib.downcall(
            "synop_serve_governance_set_tenant_policy",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_SHORT,
                    ValueLayout.JAVA_BYTE));

    public static final MethodHandle SYNOP_SERVE_GOVERNANCE_CHECK_AND_RESERVE = SynopNativeLib.downcall(
            "synop_serve_governance_check_and_reserve",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_GOVERNANCE_RELEASE = SynopNativeLib.downcall(
            "synop_serve_governance_release",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_GOVERNANCE_FAIRNESS_SCORE = SynopNativeLib.downcall(
            "synop_serve_governance_fairness_score",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_OFFLOAD_PREFETCHER_NEW = SynopNativeLib.downcall(
            "synop_serve_offload_prefetcher_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_OFFLOAD_PREFETCHER_FREE = SynopNativeLib.downcall(
            "synop_serve_offload_prefetcher_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_OFFLOAD_PREFETCHER_OFFLOAD_BLOCK = SynopNativeLib.downcall(
            "synop_serve_offload_prefetcher_offload_block",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_SHORT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_OFFLOAD_PREFETCHER_SCHEDULE_LOOKAHEAD = SynopNativeLib.downcall(
            "synop_serve_offload_prefetcher_schedule_lookahead",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_SHORT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_OFFLOAD_PREFETCHER_STATS = SynopNativeLib.downcall(
            "synop_serve_offload_prefetcher_stats",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PAGED_STATE_POOL_NEW = SynopNativeLib.downcall(
            "synop_serve_paged_state_pool_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PAGED_STATE_POOL_FREE = SynopNativeLib.downcall(
            "synop_serve_paged_state_pool_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PAGED_STATE_POOL_AVAILABLE = SynopNativeLib.downcall(
            "synop_serve_paged_state_pool_available",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PAGED_STATE_POOL_ALLOC_SSM = SynopNativeLib.downcall(
            "synop_serve_paged_state_pool_alloc_ssm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PAGED_STATE_POOL_COW_SNAPSHOT = SynopNativeLib.downcall(
            "synop_serve_paged_state_pool_cow_snapshot",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BYTE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PAGED_STATE_POOL_FREE_SLOT = SynopNativeLib.downcall(
            "synop_serve_paged_state_pool_free_slot",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_ONLINE_STATE_TABLE_NEW = SynopNativeLib.downcall(
            "synop_serve_online_state_table_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_ONLINE_STATE_TABLE_FREE = SynopNativeLib.downcall(
            "synop_serve_online_state_table_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_ONLINE_STATE_TABLE_REGISTER = SynopNativeLib.downcall(
            "synop_serve_online_state_table_register",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_ONLINE_STATE_TABLE_REMOVE = SynopNativeLib.downcall(
            "synop_serve_online_state_table_remove",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_PREEMPTION_COORD_NEW = SynopNativeLib.downcall(
            "synop_serve_preemption_coord_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PREEMPTION_COORD_FREE = SynopNativeLib.downcall(
            "synop_serve_preemption_coord_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PREEMPTION_PLAN = SynopNativeLib.downcall(
            "synop_serve_preemption_plan",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 4. Lock-Free Telemetry (15 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_SERVE_HDR_HISTOGRAM_NEW = SynopNativeLib.downcall(
            "synop_serve_hdr_histogram_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_HDR_HISTOGRAM_FREE = SynopNativeLib.downcall(
            "synop_serve_hdr_histogram_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_HDR_HISTOGRAM_RECORD_US = SynopNativeLib.downcall(
            "synop_serve_hdr_histogram_record_us",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_HDR_HISTOGRAM_SUMMARY = SynopNativeLib.downcall(
            "synop_serve_hdr_histogram_summary",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_HDR_HISTOGRAM_PERCENTILE_US = SynopNativeLib.downcall(
            "synop_serve_hdr_histogram_percentile_us",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_TELEMETRY_SIDECAR_NEW = SynopNativeLib.downcall(
            "synop_serve_telemetry_sidecar_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_TELEMETRY_SIDECAR_FREE = SynopNativeLib.downcall(
            "synop_serve_telemetry_sidecar_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_TELEMETRY_SIDECAR_RECORD_LATENCIES = SynopNativeLib.downcall(
            "synop_serve_telemetry_sidecar_record_latencies",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_TELEMETRY_SIDECAR_RECORD_COUNTERS = SynopNativeLib.downcall(
            "synop_serve_telemetry_sidecar_record_counters",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_TELEMETRY_SIDECAR_SNAPSHOT = SynopNativeLib.downcall(
            "synop_serve_telemetry_sidecar_snapshot",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_TELEMETRY_RING_NEW = SynopNativeLib.downcall(
            "synop_serve_telemetry_ring_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_TELEMETRY_RING_FREE = SynopNativeLib.downcall(
            "synop_serve_telemetry_ring_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_TELEMETRY_RING_TRY_PUSH = SynopNativeLib.downcall(
            "synop_serve_telemetry_ring_try_push",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_TELEMETRY_RING_DRAIN_BATCH = SynopNativeLib.downcall(
            "synop_serve_telemetry_ring_drain_batch",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_TELEMETRY_RING_STATS = SynopNativeLib.downcall(
            "synop_serve_telemetry_ring_stats",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 5. Disaggregated P/D KV Transfer, Frame Transport, RecSys & Frontier (19 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_SERVE_DISAGG_CONFIG_DEFAULT = SynopNativeLib.downcall(
            "synop_serve_disagg_config_default",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_INPROCESS_TRANSFER_BACKEND_NEW = SynopNativeLib.downcall(
            "synop_serve_inprocess_transfer_backend_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_INPROCESS_TRANSFER_BACKEND_FREE = SynopNativeLib.downcall(
            "synop_serve_inprocess_transfer_backend_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_INPROCESS_TRANSFER_BACKEND_REGISTER_PEER = SynopNativeLib.downcall(
            "synop_serve_inprocess_transfer_backend_register_peer",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DISAGG_PORT_NEW = SynopNativeLib.downcall(
            "synop_serve_disagg_port_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DISAGG_PORT_FREE = SynopNativeLib.downcall(
            "synop_serve_disagg_port_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DISAGG_PORT_ROLE = SynopNativeLib.downcall(
            "synop_serve_disagg_port_role",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_DISAGG_COALESCE_PAGE_RUNS = SynopNativeLib.downcall(
            "synop_serve_disagg_coalesce_page_runs",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_FRAME_TRANSPORT_NEW = SynopNativeLib.downcall(
            "synop_serve_frame_transport_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_FRAME_TRANSPORT_FREE = SynopNativeLib.downcall(
            "synop_serve_frame_transport_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_FRAME_TRANSPORT_INJECT_TOKEN = SynopNativeLib.downcall(
            "synop_serve_frame_transport_inject_token",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN));

    public static final MethodHandle SYNOP_SERVE_FRAME_TRANSPORT_PUSH_OUTBOUND = SynopNativeLib.downcall(
            "synop_serve_frame_transport_push_outbound",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_BOOLEAN));

    public static final MethodHandle SYNOP_SERVE_FRAME_TRANSPORT_DRAIN_OUTBOUND = SynopNativeLib.downcall(
            "synop_serve_frame_transport_drain_outbound",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_RECSYS_HOOK_NEW = SynopNativeLib.downcall(
            "synop_serve_recsys_hook_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_RECSYS_HOOK_FREE = SynopNativeLib.downcall(
            "synop_serve_recsys_hook_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_RECSYS_HOOK_IS_CPU = SynopNativeLib.downcall(
            "synop_serve_recsys_hook_is_cpu",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_FRONTIER_BRIDGE_NEW_MTP = SynopNativeLib.downcall(
            "synop_serve_frontier_bridge_new_mtp",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_FRONTIER_BRIDGE_FREE = SynopNativeLib.downcall(
            "synop_serve_frontier_bridge_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_FRONTIER_BRIDGE_STRATEGY = SynopNativeLib.downcall(
            "synop_serve_frontier_bridge_strategy",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 6. Runtime Bundle, Hot-Swap, Multi-LoRA, Speculative, Pipelines, Engine (31 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_SERVE_RUNTIME_BUNDLE_FROM_JSON = SynopNativeLib.downcall(
            "synop_serve_runtime_bundle_from_json",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_RUNTIME_BUNDLE_FREE = SynopNativeLib.downcall(
            "synop_serve_runtime_bundle_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_WEIGHT_HOTSWAP_NEW = SynopNativeLib.downcall(
            "synop_serve_weight_hotswap_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_WEIGHT_HOTSWAP_FREE = SynopNativeLib.downcall(
            "synop_serve_weight_hotswap_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_WEIGHT_HOTSWAP_CURRENT_GEN = SynopNativeLib.downcall(
            "synop_serve_weight_hotswap_current_gen",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_WEIGHT_HOTSWAP_PUSH_CUTOVER = SynopNativeLib.downcall(
            "synop_serve_weight_hotswap_push_cutover",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_WEIGHT_HOTSWAP_COMMIT = SynopNativeLib.downcall(
            "synop_serve_weight_hotswap_commit",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_WEIGHT_HOTSWAP_ROLLBACK = SynopNativeLib.downcall(
            "synop_serve_weight_hotswap_rollback",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_MULTI_LORA_DISPATCHER_NEW = SynopNativeLib.downcall(
            "synop_serve_multi_lora_dispatcher_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_MULTI_LORA_DISPATCHER_FREE = SynopNativeLib.downcall(
            "synop_serve_multi_lora_dispatcher_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_MULTI_LORA_ADAPTER_COUNT = SynopNativeLib.downcall(
            "synop_serve_multi_lora_adapter_count",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_SPECULATIVE_COORD_NEW = SynopNativeLib.downcall(
            "synop_serve_speculative_coord_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_SHORT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_SPECULATIVE_COORD_FREE = SynopNativeLib.downcall(
            "synop_serve_speculative_coord_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_SPECULATIVE_COORD_IS_READY = SynopNativeLib.downcall(
            "synop_serve_speculative_coord_is_ready",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PIPELINE_REGISTRY_NEW = SynopNativeLib.downcall(
            "synop_serve_pipeline_registry_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PIPELINE_REGISTRY_FREE = SynopNativeLib.downcall(
            "synop_serve_pipeline_registry_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PIPELINE_REGISTRY_ROUTE_COUNT = SynopNativeLib.downcall(
            "synop_serve_pipeline_registry_route_count",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PIPELINE_REGISTRY_ROUTE_KIND = SynopNativeLib.downcall(
            "synop_serve_pipeline_registry_route_kind",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PIPELINE_REGISTER_AUTOREGRESSIVE = SynopNativeLib.downcall(
            "synop_serve_pipeline_register_autoregressive",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_PIPELINE_REGISTER_ENCODER = SynopNativeLib.downcall(
            "synop_serve_pipeline_register_encoder",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_BOOLEAN));

    public static final MethodHandle SYNOP_SERVE_PIPELINE_REGISTER_DENOISING_FLOW = SynopNativeLib.downcall(
            "synop_serve_pipeline_register_denoising_flow",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT));

    public static final MethodHandle SYNOP_SERVE_PIPELINE_REGISTER_DISCRETE_DIFFUSION = SynopNativeLib.downcall(
            "synop_serve_pipeline_register_discrete_diffusion",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_PIPELINE_REGISTER_WORLD_ROLLOUT = SynopNativeLib.downcall(
            "synop_serve_pipeline_register_world_rollout",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_PIPELINE_REGISTER_REALTIME_CONTROL = SynopNativeLib.downcall(
            "synop_serve_pipeline_register_realtime_control",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_SERVE_PIPELINE_EXECUTE_TENSOR = SynopNativeLib.downcall(
            "synop_serve_pipeline_execute_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_SERVE_ENGINE_NEW = SynopNativeLib.downcall(
            "synop_serve_engine_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_ENGINE_FREE = SynopNativeLib.downcall(
            "synop_serve_engine_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_ENGINE_MODEL_ID = SynopNativeLib.downcall(
            "synop_serve_engine_model_id",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_ENGINE_ACTIVE_WEIGHT_GEN = SynopNativeLib.downcall(
            "synop_serve_engine_active_weight_gen",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_ENGINE_SLO_SNAPSHOT = SynopNativeLib.downcall(
            "synop_serve_engine_slo_snapshot",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_ENGINE_GRACEFUL_DRAIN = SynopNativeLib.downcall(
            "synop_serve_engine_graceful_drain",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 7. Full 122-Symbol Catalog (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_SERVE_CATALOG = SynopNativeLib.downcall(
            "synop_serve_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    // =========================================================================
    // 8. Calibrated Decision Scoring, Statistical Calibration & Escalation Gate (4 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_SERVE_SCORE_DECISION_CANDIDATES = SynopNativeLib.downcall(
            "synop_serve_score_decision_candidates",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_COMPUTE_CALIBRATION_METRICS = SynopNativeLib.downcall(
            "synop_serve_compute_calibration_metrics",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_FIT_TEMPERATURE_NEWTON = SynopNativeLib.downcall(
            "synop_serve_fit_temperature_newton",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SERVE_EVALUATE_ESCALATION_GATE = SynopNativeLib.downcall(
            "synop_serve_evaluate_escalation_gate",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 9. Recurrent / Elastic-Depth KV-Cache Slot Policy (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_SERVE_RECURRENT_KV_EFFECTIVE_SLOTS = SynopNativeLib.downcall(
            "synop_serve_recurrent_kv_effective_slots",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 10. SubCubic-LLM (arXiv:2612.40290) Dyadic Weight Input-Sum Eviction Order (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_SUBCUBIC_DYADIC_EVICTION_ORDER = SynopNativeLib.downcall(
            "synop_subcubic_dyadic_eviction_order",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));
}
