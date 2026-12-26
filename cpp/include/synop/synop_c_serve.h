/* Pure ISO C99 ABI subheader for SynOP Layer 5 Pure Inference Serving Engine
 * (`synop-serve`, 122/122 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `SynopTensorHandle` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_SERVE_H_
#define SYNOP_C_SERVE_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed-width tag macros (no raw C enum >= 0x80000000). */
#define SYNOP_SERVE_STOP_NOT_STOPPED       0u
#define SYNOP_SERVE_STOP_EOS_TOKEN         1u
#define SYNOP_SERVE_STOP_SEQUENCE_MATCHED  2u
#define SYNOP_SERVE_STOP_MAX_NEW_TOKENS    3u
#define SYNOP_SERVE_STOP_GRAMMAR_CLOSED    4u
#define SYNOP_SERVE_STOP_CANCELLED         5u
#define SYNOP_SERVE_STOP_PEER_ABORTED      6u

#define SYNOP_SERVE_PREEMPT_RECOMPUTE      0u
#define SYNOP_SERVE_PREEMPT_SWAP           1u
#define SYNOP_SERVE_PREEMPT_ADAPTIVE       2u

#define SYNOP_SERVE_DISAGG_PREFILL         0u
#define SYNOP_SERVE_DISAGG_DECODE          1u
#define SYNOP_SERVE_DISAGG_HYBRID          2u

#define SYNOP_SERVE_POOLING_MEAN           0u
#define SYNOP_SERVE_POOLING_CLS            1u
#define SYNOP_SERVE_POOLING_LAST           2u

#define SYNOP_SERVE_PIPELINE_AUTOREGRESSIVE    0u
#define SYNOP_SERVE_PIPELINE_ENCODER           1u
#define SYNOP_SERVE_PIPELINE_DENOISING_FLOW    2u
#define SYNOP_SERVE_PIPELINE_DISCRETE_DIFFUSION 3u
#define SYNOP_SERVE_PIPELINE_WORLD_ROLLOUT     4u
#define SYNOP_SERVE_PIPELINE_REALTIME_CONTROL  5u
#define SYNOP_SERVE_PIPELINE_CUSTOM            6u

#define SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE          (1u << 0)
#define SYNOP_SERVE_ESCALATE_NARROW_MARGIN           (1u << 1)
#define SYNOP_SERVE_ESCALATE_HIGH_ENTROPY            (1u << 2)
#define SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION (1u << 3)

#define SYNOP_SERVE_RECURRENT_KV_PER_LOOP            0u
#define SYNOP_SERVE_RECURRENT_KV_LAST_LOOP           1u

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopServeStopCriteriaHandle SynopServeStopCriteriaHandle;
typedef struct SynopServeLogitProcessorChainHandle SynopServeLogitProcessorChainHandle;
typedef struct SynopServeTokenSamplerHandle SynopServeTokenSamplerHandle;
typedef struct SynopServeGrammarFsmHandle SynopServeGrammarFsmHandle;
typedef struct SynopServeDetokenizerHandle SynopServeDetokenizerHandle;
typedef struct SynopServeKvQuantDescHandle SynopServeKvQuantDescHandle;
typedef struct SynopServePagedKvPoolHandle SynopServePagedKvPoolHandle;
typedef struct SynopServePrefixRadixCacheHandle SynopServePrefixRadixCacheHandle;
typedef struct SynopServeKvCacheManagerHandle SynopServeKvCacheManagerHandle;
typedef struct SynopServeSchedulerHandle SynopServeSchedulerHandle;
typedef struct SynopServeDecodeBucketRunnerHandle SynopServeDecodeBucketRunnerHandle;
typedef struct SynopServeGovernanceHandle SynopServeGovernanceHandle;
typedef struct SynopServeOffloadPrefetcherHandle SynopServeOffloadPrefetcherHandle;
typedef struct SynopServePagedStatePoolHandle SynopServePagedStatePoolHandle;
typedef struct SynopServeOnlineStateTableHandle SynopServeOnlineStateTableHandle;
typedef struct SynopServePreemptionCoordHandle SynopServePreemptionCoordHandle;
typedef struct SynopServeHdrHistogramHandle SynopServeHdrHistogramHandle;
typedef struct SynopServeTelemetrySidecarHandle SynopServeTelemetrySidecarHandle;
typedef struct SynopServeTelemetryRingHandle SynopServeTelemetryRingHandle;
typedef struct SynopServeInProcessTransferBackendHandle SynopServeInProcessTransferBackendHandle;
typedef struct SynopServeDisaggPortHandle SynopServeDisaggPortHandle;
typedef struct SynopServeFrameTransportHandle SynopServeFrameTransportHandle;
typedef struct SynopServeRecSysHookHandle SynopServeRecSysHookHandle;
typedef struct SynopServeFrontierBridgeHandle SynopServeFrontierBridgeHandle;
typedef struct SynopServeRuntimeBundleHandle SynopServeRuntimeBundleHandle;
typedef struct SynopServeWeightHotSwapHandle SynopServeWeightHotSwapHandle;
typedef struct SynopServeMultiLoraDispatcherHandle SynopServeMultiLoraDispatcherHandle;
typedef struct SynopServeSpeculativeCoordHandle SynopServeSpeculativeCoordHandle;
typedef struct SynopServePipelineRegistryHandle SynopServePipelineRegistryHandle;
typedef struct SynopServeEngineHandle SynopServeEngineHandle;

/* Fixed-layout POD structs matching `crates/synop-ffi/src/serve.rs` `#[repr(C)]` exact sizes. */

typedef struct SynopServeSamplingParams {
    uint64_t seed;
    float temperature;
    float top_p;
    float min_p;
    float repetition_penalty;
    float presence_penalty;
    float frequency_penalty;
    uint32_t top_k;
    uint32_t max_new_tokens;
    uint32_t min_new_tokens;
    uint32_t flags;
} SynopServeSamplingParams;
SYNOP_STATIC_ASSERT(sizeof(SynopServeSamplingParams) == 48, "SynopServeSamplingParams size");

typedef struct SynopServeSampledTokenInfo {
    double logprob;
    double cumulative_logprob;
    uint32_t token_id;
    uint32_t generated_len;
    uint32_t stop_reason;
    uint32_t _pad0;
} SynopServeSampledTokenInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopServeSampledTokenInfo) == 32, "SynopServeSampledTokenInfo size");

typedef struct SynopServeKvQuantDescInfo {
    uint64_t block_bytes;
    uint32_t page_size_tokens;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t quant_fingerprint;
} SynopServeKvQuantDescInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopServeKvQuantDescInfo) == 24, "SynopServeKvQuantDescInfo size");

typedef struct SynopServePrefixMatchInfo {
    uint64_t recompute_saved_tokens;
    uint32_t matched_pages;
    uint32_t matched_tokens;
    uint32_t remaining_token_offset;
    uint32_t _pad0;
} SynopServePrefixMatchInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopServePrefixMatchInfo) == 24, "SynopServePrefixMatchInfo size");

typedef struct SynopServePrefixCacheMetrics {
    uint64_t lookup_total;
    uint64_t hit_tokens_total;
    uint64_t miss_tokens_total;
    double token_hit_ratio;
    uint64_t cached_pages_current;
    uint64_t evicted_pages_total;
    uint32_t active_nodes_current;
    uint32_t pinned_pages_current;
} SynopServePrefixCacheMetrics;
SYNOP_STATIC_ASSERT(sizeof(SynopServePrefixCacheMetrics) == 56, "SynopServePrefixCacheMetrics size");

typedef struct SynopServeKvRewindInfo {
    uint64_t seq_id_raw;
    uint64_t reclaimed_bytes;
    uint32_t previous_token_len;
    uint32_t committed_token_len;
    uint32_t reclaimed_immediately_pages;
    uint32_t deferred_pinned_pages;
} SynopServeKvRewindInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopServeKvRewindInfo) == 32, "SynopServeKvRewindInfo size");

typedef struct SynopServeTokenBudgetPlanner {
    uint64_t default_request_timeout_ns;
    uint32_t step_token_budget;
    uint32_t max_prefill_chunk_tokens;
    uint32_t max_running_seqs;
    uint32_t max_waiting_queue_depth;
    uint32_t kv_page_size;
    uint32_t max_num_batched_prefills;
    uint32_t swap_recompute_token_threshold;
    uint32_t preemption_watermark_pages;
    uint32_t max_tenant_inflight_reqs;
    uint8_t preemption_policy_tag;
    uint8_t peer_abort_retry_limit;
    uint8_t flags;
    uint8_t _pad0;
} SynopServeTokenBudgetPlanner;
SYNOP_STATIC_ASSERT(sizeof(SynopServeTokenBudgetPlanner) == 48, "SynopServeTokenBudgetPlanner size");

typedef struct SynopServeSubmittedIds {
    uint64_t req_id;
    uint64_t seq_id;
} SynopServeSubmittedIds;
SYNOP_STATIC_ASSERT(sizeof(SynopServeSubmittedIds) == 16, "SynopServeSubmittedIds size");

typedef struct SynopServeStepPlanInfo {
    uint32_t active_seq_count;
    uint32_t prefill_chunks;
    uint32_t decode_seqs;
    uint8_t is_empty;
    uint8_t _pad0[3];
} SynopServeStepPlanInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopServeStepPlanInfo) == 16, "SynopServeStepPlanInfo size");

typedef struct SynopServeDecodeBucketStats {
    uint64_t replay_count;
    uint64_t eager_fallback_count;
    uint32_t bucket_size;
    uint8_t captured;
    uint8_t _pad0[3];
} SynopServeDecodeBucketStats;
SYNOP_STATIC_ASSERT(sizeof(SynopServeDecodeBucketStats) == 24, "SynopServeDecodeBucketStats size");

typedef struct SynopServeOffloadPrefetchStats {
    uint64_t total_host_bytes;
    uint64_t prefetch_requests;
    uint64_t hbm_cache_hits;
    uint64_t hbm_cache_misses;
    uint64_t pcie_h2d_bytes;
    uint32_t stored_host_pages;
    uint32_t _pad0;
} SynopServeOffloadPrefetchStats;
SYNOP_STATIC_ASSERT(sizeof(SynopServeOffloadPrefetchStats) == 48, "SynopServeOffloadPrefetchStats size");

typedef struct SynopServeStateSlotHandle {
    uint64_t seq_id_raw;
    uint32_t slot_index;
    uint16_t generation;
    uint8_t kind_tag;
    uint8_t flags;
} SynopServeStateSlotHandle;
SYNOP_STATIC_ASSERT(sizeof(SynopServeStateSlotHandle) == 16, "SynopServeStateSlotHandle size");

typedef struct SynopServePreemptionCandidate {
    uint64_t seq_id;
    uint64_t arrival_ns;
    uint32_t computed_tokens;
    uint32_t kv_pages;
    uint32_t priority;
    uint8_t is_dma_pinned;
    uint8_t _pad0[3];
} SynopServePreemptionCandidate;
SYNOP_STATIC_ASSERT(sizeof(SynopServePreemptionCandidate) == 32, "SynopServePreemptionCandidate size");

typedef struct SynopServePreemptionAction {
    uint64_t seq_id;
    uint32_t policy_tag;
    uint32_t _pad0;
} SynopServePreemptionAction;
SYNOP_STATIC_ASSERT(sizeof(SynopServePreemptionAction) == 16, "SynopServePreemptionAction size");

typedef struct SynopServeMinMaxUs {
    uint64_t min_us;
    uint64_t max_us;
} SynopServeMinMaxUs;
SYNOP_STATIC_ASSERT(sizeof(SynopServeMinMaxUs) == 16, "SynopServeMinMaxUs size");

typedef struct SynopServeSloSnapshot {
    uint64_t captured_at_ns;
    uint64_t ttft_p50_us;
    uint64_t ttft_p99_us;
    uint64_t tpot_p50_us;
    uint64_t tpot_p99_us;
    uint64_t queue_wait_p99_us;
    uint64_t spec_accepted_tokens;
    double kv_utilization_ratio;
    double prefix_hit_rate;
    uint32_t kv_used_pages;
    uint32_t kv_total_pages;
} SynopServeSloSnapshot;
SYNOP_STATIC_ASSERT(sizeof(SynopServeSloSnapshot) == 80, "SynopServeSloSnapshot size");

typedef struct SynopServeKvLayerTelemetryRec {
    uint64_t req_id_raw;
    uint64_t timestamp_ns;
    float kv_bw_gbps;
    float coalesce_ratio;
    float cq_latency_us;
    uint16_t layer_idx;
    uint8_t record_kind;
    uint8_t flags;
} SynopServeKvLayerTelemetryRec;
SYNOP_STATIC_ASSERT(sizeof(SynopServeKvLayerTelemetryRec) == 32, "SynopServeKvLayerTelemetryRec size");

typedef struct SynopServeDisaggConfig {
    uint32_t role;
    uint32_t local_peer_id;
    uint32_t transfer_timeout_ms;
    uint32_t cq_wait_timeout_ms;
    uint8_t max_spans_per_wr;
    uint8_t enable_layerwise_pipeline;
    uint8_t enable_nvlink_fast_path;
    uint8_t _pad0[5];
} SynopServeDisaggConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopServeDisaggConfig) == 24, "SynopServeDisaggConfig size");

typedef struct SynopServeCoalescedPageRun {
    uint64_t local_byte_offset;
    uint64_t remote_byte_offset;
    uint32_t byte_len;
    uint32_t page_count;
    uint32_t start_src_page;
    uint32_t start_dst_page;
} SynopServeCoalescedPageRun;
SYNOP_STATIC_ASSERT(sizeof(SynopServeCoalescedPageRun) == 32, "SynopServeCoalescedPageRun size");

typedef struct SynopServeWeightSwapReceipt {
    uint64_t previous_gen;
    uint64_t active_gen;
    uint32_t swapped_binding_count;
    uint8_t swap_kind;
    uint8_t rollback_retained;
    uint8_t stale_mix_count;
    uint8_t _pad0;
} SynopServeWeightSwapReceipt;
SYNOP_STATIC_ASSERT(sizeof(SynopServeWeightSwapReceipt) == 24, "SynopServeWeightSwapReceipt size");

typedef struct SynopServeTokenStreamFrame {
    uint64_t req_id_raw;
    uint64_t timestamp_ns;
    float logprob;
    uint32_t token_id;
    uint32_t seq_pos;
    uint8_t has_logprob;
    uint8_t frame_kind;
    uint8_t flags;
    uint8_t _pad0;
} SynopServeTokenStreamFrame;
SYNOP_STATIC_ASSERT(sizeof(SynopServeTokenStreamFrame) == 32, "SynopServeTokenStreamFrame size");

typedef struct SynopServeResponseInfo {
    uint64_t latency_us;
    uint32_t pipeline_kind;
    uint32_t steps_executed;
    uint32_t generated_token_count;
    uint8_t deadline_met;
    uint8_t safety_clamped;
    uint8_t _pad0[2];
} SynopServeResponseInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopServeResponseInfo) == 24, "SynopServeResponseInfo size");

typedef struct SynopServeCatalogInfo {
    uint32_t msa2_offload_block_tokens;
    uint32_t msa2_offload_head_dim;
    uint32_t msa2_offload_page_bytes;
    uint32_t kv_quant_kind_count;
    uint32_t page_lease_kind_count;
    uint32_t wait_outcome_count;
    uint32_t stop_reason_count;
    uint32_t preemption_policy_count;
    uint32_t disagg_role_count;
    uint32_t pipeline_kind_count;
    uint32_t serving_attn_strategy_count;
    uint32_t pub_use_symbol_count;
} SynopServeCatalogInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopServeCatalogInfo) == 48, "SynopServeCatalogInfo size");

typedef struct SynopServeCalibrationMetrics {
    uint64_t sample_count;
    double accuracy;
    double mean_confidence;
    double ece;
    double mce;
    double brier_score;
    double nll;
} SynopServeCalibrationMetrics;
SYNOP_STATIC_ASSERT(
    sizeof(SynopServeCalibrationMetrics) == 56,
    "SynopServeCalibrationMetrics size"
);

typedef struct SynopServeDecisionSummary {
    uint64_t best_index;
    double confidence;
    double margin;
    double entropy;
    double normalized_entropy;
    double expected_score;
} SynopServeDecisionSummary;
SYNOP_STATIC_ASSERT(sizeof(SynopServeDecisionSummary) == 48, "SynopServeDecisionSummary size");

typedef struct SynopServeEscalationResult {
    uint8_t fast_accepted;
    uint8_t reason_bits;
    uint8_t _pad[6];
    double confidence;
    double margin;
    double normalized_entropy;
} SynopServeEscalationResult;
SYNOP_STATIC_ASSERT(sizeof(SynopServeEscalationResult) == 32, "SynopServeEscalationResult size");

/* 1. Monotonic Clock & Sampling / Constrained Decoding */
uint64_t synop_serve_monotonic_now_ns(void);

SynopStatus synop_serve_sampling_params_greedy(
    uint32_t max_new_tokens,
    SynopServeSamplingParams* out
);
SynopStatus synop_serve_sampling_params_stochastic(
    uint64_t seed,
    float temperature,
    uint32_t top_k,
    float top_p,
    uint32_t max_new_tokens,
    float min_p,
    float repetition_penalty,
    SynopServeSamplingParams* out
);
SynopStatus synop_serve_sampling_params_validate(
    const SynopServeSamplingParams* params,
    bool* out_is_greedy
);

SynopStatus synop_serve_stop_criteria_new(
    const uint32_t* eos_token_ids,
    size_t eos_len,
    uint32_t max_new_tokens,
    uint32_t min_new_tokens,
    SynopServeStopCriteriaHandle** out_handle
);
void synop_serve_stop_criteria_free(SynopServeStopCriteriaHandle* handle);
SynopStatus synop_serve_stop_criteria_add_sequence(
    SynopServeStopCriteriaHandle* handle,
    const uint32_t* seq_tokens,
    size_t seq_len
);
SynopStatus synop_serve_stop_criteria_evaluate(
    const SynopServeStopCriteriaHandle* handle,
    const uint32_t* prev_generated,
    size_t prev_len,
    uint32_t new_token,
    uint32_t new_generated_len,
    bool grammar_accept,
    uint32_t* out_stop_reason
);

SynopStatus synop_serve_logit_chain_new(SynopServeLogitProcessorChainHandle** out_handle);
void synop_serve_logit_chain_free(SynopServeLogitProcessorChainHandle* handle);
SynopStatus synop_serve_logit_chain_add_no_repeat_ngram(
    SynopServeLogitProcessorChainHandle* handle,
    uint32_t ngram_size
);
SynopStatus synop_serve_logit_chain_add_typical_warper(
    SynopServeLogitProcessorChainHandle* handle,
    float mass,
    uint32_t min_tokens_to_keep
);
SynopStatus synop_serve_logit_chain_add_eta_warper(
    SynopServeLogitProcessorChainHandle* handle,
    float epsilon,
    uint32_t min_tokens_to_keep
);
SynopStatus synop_serve_logit_chain_add_epsilon_warper(
    SynopServeLogitProcessorChainHandle* handle,
    float epsilon,
    uint32_t min_tokens_to_keep
);
SynopStatus synop_serve_logit_chain_stage_count(
    const SynopServeLogitProcessorChainHandle* handle,
    size_t* out_count
);
SynopStatus synop_serve_logit_chain_process(
    const SynopServeLogitProcessorChainHandle* handle,
    uint64_t seq_id,
    const uint32_t* history_tokens,
    size_t history_len,
    const SynopServeSamplingParams* params,
    const SynopServeGrammarFsmHandle* grammar,
    uint32_t grammar_state_id,
    float* logits,
    size_t vocab_size
);

SynopStatus synop_serve_apply_no_repeat_ngram(
    float* logits,
    size_t vocab_size,
    const uint32_t* history_tokens,
    size_t history_len,
    uint32_t ngram_size
);

SynopStatus synop_serve_token_sampler_new(
    uint64_t seed,
    SynopServeTokenSamplerHandle** out_handle
);
void synop_serve_token_sampler_free(SynopServeTokenSamplerHandle* handle);
SynopStatus synop_serve_token_sampler_step(
    const SynopServeTokenSamplerHandle* handle,
    const float* logits,
    size_t vocab_size,
    const SynopServeSamplingParams* params,
    uint64_t seq_id,
    uint64_t step_index,
    uint32_t generated_len,
    float prev_cum_logprob,
    const uint32_t* history_tokens,
    size_t history_len,
    const uint32_t* eos_token_ids,
    size_t eos_len,
    const SynopServeGrammarFsmHandle* grammar,
    uint32_t grammar_state_id,
    SynopServeSampledTokenInfo* out_info
);

SynopStatus synop_serve_grammar_fsm_from_allowed(
    uint32_t vocab_size,
    const uint32_t* allowed_tokens,
    size_t allowed_len,
    SynopServeGrammarFsmHandle** out_handle
);
void synop_serve_grammar_fsm_free(SynopServeGrammarFsmHandle* handle);
SynopStatus synop_serve_grammar_fsm_apply_mask(
    const SynopServeGrammarFsmHandle* handle,
    uint64_t seq_id,
    uint32_t state_id,
    float* logits,
    size_t vocab_size,
    uint32_t* out_allowed_count
);

SynopStatus synop_serve_detokenizer_new(
    const uint8_t* const* vocab_ptrs,
    const size_t* vocab_lens,
    size_t vocab_count,
    const uint32_t* special_ids,
    size_t special_len,
    SynopServeDetokenizerHandle** out_handle
);
void synop_serve_detokenizer_free(SynopServeDetokenizerHandle* handle);
SynopStatus synop_serve_detokenizer_push_token(
    SynopServeDetokenizerHandle* handle,
    uint32_t token_id,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_serve_detokenizer_flush(
    SynopServeDetokenizerHandle* handle,
    char* out_buf,
    size_t cap,
    size_t* out_len
);

/* 2. Paged KV Pool, KvCacheManager & 4-Tuple PrefixRadixCache */
SynopStatus synop_serve_kv_quant_desc_dense_f32(
    uint32_t page_size_tokens,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t num_layers,
    SynopServeKvQuantDescHandle** out_handle
);
void synop_serve_kv_quant_desc_free(SynopServeKvQuantDescHandle* handle);
SynopStatus synop_serve_kv_quant_desc_info(
    const SynopServeKvQuantDescHandle* handle,
    SynopServeKvQuantDescInfo* out_info
);

SynopStatus synop_serve_paged_kv_pool_new(
    const SynopServeKvQuantDescHandle* quant_desc,
    uint32_t total_blocks,
    SynopServePagedKvPoolHandle** out_handle
);
void synop_serve_paged_kv_pool_free(SynopServePagedKvPoolHandle* handle);
SynopStatus synop_serve_paged_kv_pool_stats(
    const SynopServePagedKvPoolHandle* handle,
    uint32_t* out_total,
    uint32_t* out_free,
    uint32_t* out_pinned
);

SynopStatus synop_serve_prefix_radix_cache_new(
    const SynopServePagedKvPoolHandle* pool,
    const SynopServeKvQuantDescHandle* quant_desc,
    uint32_t max_cached_pages,
    SynopServePrefixRadixCacheHandle** out_handle
);
void synop_serve_prefix_radix_cache_free(SynopServePrefixRadixCacheHandle* handle);
SynopStatus synop_serve_prefix_radix_insert_pages(
    const SynopServePrefixRadixCacheHandle* handle,
    const uint32_t* prompt_tokens,
    size_t prompt_len,
    uint64_t adapter_slot_id,
    const uint8_t* mm_hash_bytes,
    size_t mm_hash_len,
    uint64_t* out_inserted_pages
);
SynopStatus synop_serve_prefix_radix_match(
    const SynopServePrefixRadixCacheHandle* handle,
    const uint32_t* prompt_tokens,
    size_t prompt_len,
    uint64_t adapter_slot_id,
    const uint8_t* mm_hash_bytes,
    size_t mm_hash_len,
    SynopServePrefixMatchInfo* out_match
);
SynopStatus synop_serve_prefix_radix_metrics(
    const SynopServePrefixRadixCacheHandle* handle,
    SynopServePrefixCacheMetrics* out_metrics
);

SynopStatus synop_serve_kv_cache_manager_new(
    const SynopServePagedKvPoolHandle* pool,
    const SynopServeKvQuantDescHandle* quant_desc,
    SynopServeKvCacheManagerHandle** out_handle
);
void synop_serve_kv_cache_manager_free(SynopServeKvCacheManagerHandle* handle);
SynopStatus synop_serve_kv_cache_manager_stats(
    const SynopServeKvCacheManagerHandle* handle,
    uint32_t* out_free,
    uint32_t* out_used,
    uint32_t* out_pinned
);
SynopStatus synop_serve_kv_cache_allocate_sequence(
    const SynopServeKvCacheManagerHandle* handle,
    uint64_t req_id,
    uint64_t seq_id,
    uint32_t initial_pages
);
SynopStatus synop_serve_kv_cache_set_token_len(
    const SynopServeKvCacheManagerHandle* handle,
    uint64_t seq_id,
    uint32_t token_len
);
SynopStatus synop_serve_kv_cache_write_page_tensors(
    const SynopServeKvCacheManagerHandle* handle,
    uint64_t seq_id,
    uint32_t logical_page_idx,
    const SynopTensorHandle* k_page,
    const SynopTensorHandle* v_page,
    uint32_t* out_block_id
);
SynopStatus synop_serve_kv_cache_read_page_tensors(
    const SynopServeKvCacheManagerHandle* handle,
    uint64_t seq_id,
    uint32_t logical_page_idx,
    SynopTensorHandle** out_k,
    SynopTensorHandle** out_v,
    bool* out_found
);
SynopStatus synop_serve_kv_cache_rewind_sequence(
    const SynopServeKvCacheManagerHandle* handle,
    uint64_t seq_id,
    uint32_t new_token_len,
    SynopServeKvRewindInfo* out_info
);
SynopStatus synop_serve_kv_cache_free_sequence(
    const SynopServeKvCacheManagerHandle* handle,
    uint64_t seq_id,
    uint32_t* out_freed_pages
);

/* 3. Continuous Batching, Decode Buckets, Governance, Offload, State Pool, Preemption */
SynopStatus synop_serve_token_budget_planner_default(SynopServeTokenBudgetPlanner* out);

SynopStatus synop_serve_scheduler_new(
    const SynopServeTokenBudgetPlanner* planner,
    uint32_t max_queue_depth,
    uint32_t default_tenant_quota,
    SynopServeSchedulerHandle** out_handle
);
void synop_serve_scheduler_free(SynopServeSchedulerHandle* handle);
SynopStatus synop_serve_scheduler_submit_request(
    const SynopServeSchedulerHandle* handle,
    const uint32_t* prompt_tokens,
    size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t tenant_id,
    uint8_t priority,
    SynopServeSubmittedIds* out_ids
);
SynopStatus synop_serve_scheduler_plan_next_step(
    const SynopServeSchedulerHandle* handle,
    uint32_t available_kv_pages,
    uint32_t available_host_swap_pages,
    uint32_t available_state_slots,
    SynopServeStepPlanInfo* out_plan
);
SynopStatus synop_serve_scheduler_commit_step_progress(
    const SynopServeSchedulerHandle* handle,
    uint64_t seq_id,
    uint32_t prompt_tokens_advanced,
    uint32_t decode_tokens_added,
    uint32_t allocated_kv_pages,
    bool finished
);
SynopStatus synop_serve_scheduler_active_sequence_count(
    const SynopServeSchedulerHandle* handle,
    uint32_t* out_count
);

SynopStatus synop_serve_decode_bucket_runner_new(
    const uint32_t* buckets,
    size_t buckets_len,
    SynopServeDecodeBucketRunnerHandle** out_handle
);
void synop_serve_decode_bucket_runner_free(SynopServeDecodeBucketRunnerHandle* handle);
SynopStatus synop_serve_decode_bucket_select(
    const SynopServeDecodeBucketRunnerHandle* handle,
    uint32_t actual_batch,
    uint32_t* out_bucket,
    bool* out_found
);
SynopStatus synop_serve_decode_bucket_mark_captured(
    const SynopServeDecodeBucketRunnerHandle* handle,
    uint32_t bucket
);
SynopStatus synop_serve_decode_bucket_snapshot_stats(
    const SynopServeDecodeBucketRunnerHandle* handle,
    SynopServeDecodeBucketStats* out_stats,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_serve_governance_new(
    uint32_t max_concurrent,
    uint32_t max_queued,
    float max_kv_util_reject,
    SynopServeGovernanceHandle** out_handle
);
void synop_serve_governance_free(SynopServeGovernanceHandle* handle);
SynopStatus synop_serve_governance_set_tenant_policy(
    const SynopServeGovernanceHandle* handle,
    uint64_t tenant_id,
    uint32_t max_in_flight_reqs,
    uint16_t fair_share_weight,
    uint8_t priority_tier
);
SynopStatus synop_serve_governance_check_and_reserve(
    const SynopServeGovernanceHandle* handle,
    uint64_t tenant_id,
    uint32_t est_kv_pages,
    float cur_kv_util,
    uint32_t cur_queued,
    uint32_t* out_max_in_flight
);
SynopStatus synop_serve_governance_release(
    const SynopServeGovernanceHandle* handle,
    uint64_t tenant_id,
    uint32_t rel_kv_pages,
    uint64_t gen_tokens
);
SynopStatus synop_serve_governance_fairness_score(
    const SynopServeGovernanceHandle* handle,
    uint64_t tenant_id,
    uint64_t wait_us,
    uint64_t* out_score
);

SynopStatus synop_serve_offload_prefetcher_new(
    uint32_t block_tokens,
    uint32_t head_dim,
    uint32_t hbm_cache_capacity_pages,
    SynopServeOffloadPrefetcherHandle** out_handle
);
void synop_serve_offload_prefetcher_free(SynopServeOffloadPrefetcherHandle* handle);
SynopStatus synop_serve_offload_prefetcher_offload_block(
    SynopServeOffloadPrefetcherHandle* handle,
    uint16_t layer_idx,
    uint32_t block_id,
    const float* values,
    size_t values_len,
    uint32_t* out_bytes
);
SynopStatus synop_serve_offload_prefetcher_schedule_lookahead(
    SynopServeOffloadPrefetcherHandle* handle,
    uint16_t target_layer,
    const uint32_t* block_ids,
    size_t block_ids_len,
    uint32_t* out_prefetched
);
SynopStatus synop_serve_offload_prefetcher_stats(
    const SynopServeOffloadPrefetcherHandle* handle,
    SynopServeOffloadPrefetchStats* out_stats
);

SynopStatus synop_serve_paged_state_pool_new(
    uint32_t max_slots,
    SynopServePagedStatePoolHandle** out_handle
);
void synop_serve_paged_state_pool_free(SynopServePagedStatePoolHandle* handle);
SynopStatus synop_serve_paged_state_pool_available(
    const SynopServePagedStatePoolHandle* handle,
    uint32_t* out_available
);
SynopStatus synop_serve_paged_state_pool_alloc_ssm(
    const SynopServePagedStatePoolHandle* handle,
    uint64_t seq_id,
    const SynopTensorHandle* state_tensor,
    uint64_t seq_pos,
    SynopServeStateSlotHandle* out_slot_handle
);
SynopStatus synop_serve_paged_state_pool_cow_snapshot(
    const SynopServePagedStatePoolHandle* handle,
    const SynopServeStateSlotHandle* slot_handle,
    uint8_t reason_flags,
    uint64_t* out_snapshot_id
);
SynopStatus synop_serve_paged_state_pool_free_slot(
    const SynopServePagedStatePoolHandle* handle,
    const SynopServeStateSlotHandle* slot_handle
);

SynopStatus synop_serve_online_state_table_new(
    const SynopServePagedStatePoolHandle* pool,
    SynopServeOnlineStateTableHandle** out_handle
);
void synop_serve_online_state_table_free(SynopServeOnlineStateTableHandle* handle);
SynopStatus synop_serve_online_state_table_register(
    const SynopServeOnlineStateTableHandle* handle,
    uint64_t req_id,
    uint64_t seq_id,
    const SynopTensorHandle* state_tensor,
    uint64_t seq_pos
);
SynopStatus synop_serve_online_state_table_remove(
    const SynopServeOnlineStateTableHandle* handle,
    uint64_t seq_id
);

SynopStatus synop_serve_preemption_coord_new(
    uint32_t policy_tag,
    uint32_t swap_recompute_token_threshold,
    uint32_t watermark_pages,
    SynopServePreemptionCoordHandle** out_handle
);
void synop_serve_preemption_coord_free(SynopServePreemptionCoordHandle* handle);
SynopStatus synop_serve_preemption_plan(
    const SynopServePreemptionCoordHandle* handle,
    const SynopServePreemptionCandidate* candidates,
    size_t candidates_len,
    uint32_t deficit_pages,
    uint32_t host_swap_pages_avail,
    SynopServePreemptionAction* out_actions,
    size_t cap,
    size_t* out_action_count,
    uint32_t* out_reclaimed_pages
);

/* 4. Lock-Free Telemetry */
SynopStatus synop_serve_hdr_histogram_new(SynopServeHdrHistogramHandle** out_handle);
void synop_serve_hdr_histogram_free(SynopServeHdrHistogramHandle* handle);
SynopStatus synop_serve_hdr_histogram_record_us(
    const SynopServeHdrHistogramHandle* handle,
    uint64_t latency_us
);
SynopStatus synop_serve_hdr_histogram_summary(
    const SynopServeHdrHistogramHandle* handle,
    uint64_t* out_count,
    double* out_mean_us,
    SynopServeMinMaxUs* out_min_max
);
SynopStatus synop_serve_hdr_histogram_percentile_us(
    const SynopServeHdrHistogramHandle* handle,
    double quantile,
    uint64_t* out_us
);

SynopStatus synop_serve_telemetry_sidecar_new(
    uint64_t seed,
    uint32_t sampling_rate_ppm,
    SynopServeTelemetrySidecarHandle** out_handle
);
void synop_serve_telemetry_sidecar_free(SynopServeTelemetrySidecarHandle* handle);
SynopStatus synop_serve_telemetry_sidecar_record_latencies(
    const SynopServeTelemetrySidecarHandle* handle,
    uint64_t ttft_us,
    uint64_t tpot_us,
    uint64_t queue_wait_us
);
SynopStatus synop_serve_telemetry_sidecar_record_counters(
    const SynopServeTelemetrySidecarHandle* handle,
    uint32_t kv_used,
    uint32_t kv_total,
    uint64_t prefix_hit,
    uint64_t prefix_total,
    uint64_t spec_accepted,
    uint64_t spec_proposed
);
SynopStatus synop_serve_telemetry_sidecar_snapshot(
    const SynopServeTelemetrySidecarHandle* handle,
    SynopServeSloSnapshot* out_snapshot
);

SynopStatus synop_serve_telemetry_ring_new(
    uint32_t capacity_pow2,
    SynopServeTelemetryRingHandle** out_handle
);
void synop_serve_telemetry_ring_free(SynopServeTelemetryRingHandle* handle);
SynopStatus synop_serve_telemetry_ring_try_push(
    const SynopServeTelemetryRingHandle* handle,
    const SynopServeKvLayerTelemetryRec* rec,
    uint64_t current_iter,
    bool* out_pushed
);
SynopStatus synop_serve_telemetry_ring_drain_batch(
    const SynopServeTelemetryRingHandle* handle,
    uint32_t max_batch,
    SynopServeKvLayerTelemetryRec* out_recs,
    size_t cap,
    size_t* out_count
);
SynopStatus synop_serve_telemetry_ring_stats(
    const SynopServeTelemetryRingHandle* handle,
    uint64_t* out_enqueued,
    uint64_t* out_dropped,
    uint64_t* out_last_drop_iter
);

/* 5. Disaggregated P/D KV Transfer, Frame Transport, RecSys Hook & Frontier Bridge */
SynopStatus synop_serve_disagg_config_default(
    uint32_t role_tag,
    uint32_t local_peer_id,
    bool enable_layerwise_pipeline,
    SynopServeDisaggConfig* out
);

SynopStatus synop_serve_inprocess_transfer_backend_new(
    const SynopServePagedKvPoolHandle* src_pool,
    SynopServeInProcessTransferBackendHandle** out_handle
);
void synop_serve_inprocess_transfer_backend_free(
    SynopServeInProcessTransferBackendHandle* handle
);
SynopStatus synop_serve_inprocess_transfer_backend_register_peer(
    const SynopServeInProcessTransferBackendHandle* handle,
    uint32_t peer_id,
    const SynopServePagedKvPoolHandle* peer_pool
);

SynopStatus synop_serve_disagg_port_new(
    const SynopServeDisaggConfig* config,
    const SynopServeKvCacheManagerHandle* kv_manager,
    const SynopServeSchedulerHandle* scheduler,
    const SynopServeInProcessTransferBackendHandle* backend,
    const SynopServeTelemetrySidecarHandle* telemetry,
    SynopServeDisaggPortHandle** out_handle
);
void synop_serve_disagg_port_free(SynopServeDisaggPortHandle* handle);
SynopStatus synop_serve_disagg_port_role(
    const SynopServeDisaggPortHandle* handle,
    uint32_t* out_role
);
SynopStatus synop_serve_disagg_coalesce_page_runs(
    const uint32_t* src_pages,
    const uint32_t* dst_pages,
    size_t count,
    uint64_t page_bytes,
    SynopServeCoalescedPageRun* out_runs,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_serve_frame_transport_new(SynopServeFrameTransportHandle** out_handle);
void synop_serve_frame_transport_free(SynopServeFrameTransportHandle* handle);
SynopStatus synop_serve_frame_transport_inject_token(
    const SynopServeFrameTransportHandle* handle,
    uint64_t req_id,
    uint32_t token_id,
    uint32_t seq_pos,
    bool has_logprob,
    float logprob,
    bool is_final
);
SynopStatus synop_serve_frame_transport_push_outbound(
    const SynopServeFrameTransportHandle* handle,
    uint64_t req_id,
    uint32_t token_id,
    uint32_t seq_pos,
    bool has_logprob,
    float logprob,
    bool is_final
);
SynopStatus synop_serve_frame_transport_drain_outbound(
    const SynopServeFrameTransportHandle* handle,
    SynopServeTokenStreamFrame* out_frames,
    size_t cap,
    size_t* out_count
);

SynopStatus synop_serve_recsys_hook_new(SynopServeRecSysHookHandle** out_handle);
void synop_serve_recsys_hook_free(SynopServeRecSysHookHandle* handle);
SynopStatus synop_serve_recsys_hook_is_cpu(
    const SynopServeRecSysHookHandle* handle,
    bool* out_is_cpu
);

SynopStatus synop_serve_frontier_bridge_new_mtp(
    uint32_t d_model,
    uint32_t vocab_size,
    uint32_t num_depths,
    uint32_t verify_len,
    uint64_t seed,
    SynopServeFrontierBridgeHandle** out_handle
);
void synop_serve_frontier_bridge_free(SynopServeFrontierBridgeHandle* handle);
SynopStatus synop_serve_frontier_bridge_strategy(
    const SynopServeFrontierBridgeHandle* handle,
    char* out_buf,
    size_t cap,
    size_t* out_len
);

/* 6. Self-Contained Runtime Bundle, Hot-Swap, Multi-LoRA, Speculative, Pipelines & ServingEngine */
SynopStatus synop_serve_runtime_bundle_from_json(
    const char* config_json,
    uint64_t seed,
    uint32_t max_resident_adapters,
    SynopServeRuntimeBundleHandle** out_handle
);
void synop_serve_runtime_bundle_free(SynopServeRuntimeBundleHandle* handle);

SynopStatus synop_serve_weight_hotswap_new(
    const SynopServeRuntimeBundleHandle* runtime_bundle,
    const SynopServeTelemetrySidecarHandle* telemetry,
    SynopServeWeightHotSwapHandle** out_handle
);
void synop_serve_weight_hotswap_free(SynopServeWeightHotSwapHandle* handle);
SynopStatus synop_serve_weight_hotswap_current_gen(
    const SynopServeWeightHotSwapHandle* handle,
    uint64_t* out_gen
);
SynopStatus synop_serve_weight_hotswap_push_cutover(
    const SynopServeWeightHotSwapHandle* handle,
    const SynopServeRuntimeBundleHandle* runtime_bundle,
    bool has_expected_prev_gen,
    uint64_t expected_prev_gen,
    SynopServeWeightSwapReceipt* out_receipt
);
SynopStatus synop_serve_weight_hotswap_commit(
    const SynopServeWeightHotSwapHandle* handle,
    uint64_t expected_active_gen
);
SynopStatus synop_serve_weight_hotswap_rollback(
    const SynopServeWeightHotSwapHandle* handle,
    SynopServeWeightSwapReceipt* out_receipt
);

SynopStatus synop_serve_multi_lora_dispatcher_new(
    const SynopServeRuntimeBundleHandle* runtime_bundle,
    uint32_t max_active_adapters_per_batch,
    const SynopServeTelemetrySidecarHandle* telemetry,
    SynopServeMultiLoraDispatcherHandle** out_handle
);
void synop_serve_multi_lora_dispatcher_free(SynopServeMultiLoraDispatcherHandle* handle);
SynopStatus synop_serve_multi_lora_adapter_count(
    const SynopServeMultiLoraDispatcherHandle* handle,
    uint32_t* out_count
);

SynopStatus synop_serve_speculative_coord_new(
    const SynopServeRuntimeBundleHandle* runtime_bundle,
    const SynopServeKvCacheManagerHandle* kv_manager,
    uint16_t max_draft_tokens,
    uint32_t max_batch_candidates,
    const SynopServePagedStatePoolHandle* state_pool,
    const SynopServeTelemetrySidecarHandle* telemetry,
    SynopServeSpeculativeCoordHandle** out_handle
);
void synop_serve_speculative_coord_free(SynopServeSpeculativeCoordHandle* handle);
SynopStatus synop_serve_speculative_coord_is_ready(
    const SynopServeSpeculativeCoordHandle* handle,
    bool* out_ready
);

SynopStatus synop_serve_pipeline_registry_new(SynopServePipelineRegistryHandle** out_handle);
void synop_serve_pipeline_registry_free(SynopServePipelineRegistryHandle* handle);
SynopStatus synop_serve_pipeline_registry_route_count(
    const SynopServePipelineRegistryHandle* handle,
    uint32_t* out_count
);
SynopStatus synop_serve_pipeline_registry_route_kind(
    const SynopServePipelineRegistryHandle* handle,
    const char* route_cstr,
    bool* out_found,
    uint32_t* out_kind
);
SynopStatus synop_serve_pipeline_register_autoregressive(
    SynopServePipelineRegistryHandle* handle,
    const char* route_cstr,
    const SynopServeRuntimeBundleHandle* runtime_bundle,
    const SynopServeSamplingParams* sampling,
    const SynopServeStopCriteriaHandle* stop_eval,
    uint64_t seed
);
SynopStatus synop_serve_pipeline_register_encoder(
    SynopServePipelineRegistryHandle* handle,
    const char* route_cstr,
    const SynopServeRuntimeBundleHandle* runtime_bundle,
    uint32_t pooling_tag,
    bool l2_normalize
);
SynopStatus synop_serve_pipeline_register_denoising_flow(
    SynopServePipelineRegistryHandle* handle,
    const char* route_cstr,
    const SynopServeRuntimeBundleHandle* runtime_bundle,
    int64_t latent_dim0,
    int64_t latent_dim1,
    int64_t latent_dim2,
    uint32_t time_embed_dim,
    float shift
);
SynopStatus synop_serve_pipeline_register_discrete_diffusion(
    SynopServePipelineRegistryHandle* handle,
    const char* route_cstr,
    const SynopServeRuntimeBundleHandle* runtime_bundle,
    uint32_t vocab_size,
    uint32_t d_model,
    uint32_t gen_len,
    uint32_t tidar_block_len,
    uint64_t seed
);
SynopStatus synop_serve_pipeline_register_world_rollout(
    SynopServePipelineRegistryHandle* handle,
    const char* route_cstr,
    const SynopServeRuntimeBundleHandle* runtime_bundle
);
SynopStatus synop_serve_pipeline_register_realtime_control(
    SynopServePipelineRegistryHandle* handle,
    const char* route_cstr,
    const SynopServeRuntimeBundleHandle* runtime_bundle,
    const float* lower,
    const float* upper,
    size_t action_dim,
    float default_hz,
    uint32_t history_window
);
SynopStatus synop_serve_pipeline_execute_tensor(
    const SynopServePipelineRegistryHandle* handle,
    const char* route_cstr,
    const SynopTensorHandle* input_tensor,
    uint64_t req_id,
    uint32_t max_steps,
    SynopServeResponseInfo* out_info,
    uint32_t* out_tokens,
    size_t tokens_cap
);

SynopStatus synop_serve_engine_new(
    const char* model_id_cstr,
    const SynopServeRuntimeBundleHandle* runtime_bundle,
    const SynopServeKvCacheManagerHandle* kv_manager,
    const SynopServePrefixRadixCacheHandle* prefix_cache,
    const SynopServeTelemetrySidecarHandle* telemetry,
    const SynopServeGovernanceHandle* governance,
    uint32_t max_queue_depth,
    SynopServeEngineHandle** out_handle
);
void synop_serve_engine_free(SynopServeEngineHandle* handle);
SynopStatus synop_serve_engine_model_id(
    const SynopServeEngineHandle* handle,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_serve_engine_active_weight_gen(
    const SynopServeEngineHandle* handle,
    uint64_t* out_gen
);
SynopStatus synop_serve_engine_slo_snapshot(
    const SynopServeEngineHandle* handle,
    SynopServeSloSnapshot* out_snapshot
);
SynopStatus synop_serve_engine_graceful_drain(
    const SynopServeEngineHandle* handle,
    uint64_t timeout_ms,
    bool* out_drained
);

/* 7. Full 122-Symbol Catalog */
SynopStatus synop_serve_catalog(SynopServeCatalogInfo* out);

/* 8. Calibrated Decision Scoring, Statistical Calibration & Escalation Gate */
SynopStatus synop_serve_score_decision_candidates(
    const double* raw_log_scores,
    size_t num_candidates,
    double temperature,
    const double* ordinal_levels,
    double* out_probs,
    SynopServeDecisionSummary* out_summary
);
SynopStatus synop_serve_compute_calibration_metrics(
    const double* probs_flat,
    size_t num_samples,
    size_t num_classes,
    const size_t* targets,
    size_t num_bins,
    SynopServeCalibrationMetrics* out_metrics
);
SynopStatus synop_serve_fit_temperature_newton(
    const double* logits_flat,
    size_t num_samples,
    size_t num_classes,
    const size_t* targets,
    size_t max_iters,
    double* out_temperature
);
SynopStatus synop_serve_evaluate_escalation_gate(
    const double* probs,
    size_t num_classes,
    double min_confidence,
    double min_margin,
    double max_normalized_entropy,
    SynopServeEscalationResult* out_result
);

/* 9. Recurrent / Elastic-Depth KV-Cache Slot Policy */
SynopStatus synop_serve_recurrent_kv_effective_slots(
    uint32_t mode_tag,
    size_t max_loops,
    size_t* out_slots
);

/* 10. SubCubic-LLM (arXiv:2612.40290) Dyadic Weight Input-Sum Eviction Order */
SynopStatus synop_subcubic_dyadic_eviction_order(
    size_t num_groups,
    size_t* out_order,
    size_t out_cap,
    size_t* out_len
);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_SERVE_H_ */
