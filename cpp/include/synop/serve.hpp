#ifndef SYNOP_SERVE_HPP_
#define SYNOP_SERVE_HPP_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_serve.h"
#include "synop/tensor.hpp"

namespace synop::serve {

// ============================================================================
// Strongly-Typed C++20 Tag Enums
// ============================================================================

enum class StopReason : uint32_t {
    NotStopped = SYNOP_SERVE_STOP_NOT_STOPPED,
    EosToken = SYNOP_SERVE_STOP_EOS_TOKEN,
    StopSequenceMatched = SYNOP_SERVE_STOP_SEQUENCE_MATCHED,
    MaxNewTokensReached = SYNOP_SERVE_STOP_MAX_NEW_TOKENS,
    GrammarAcceptedAndClosed = SYNOP_SERVE_STOP_GRAMMAR_CLOSED,
    Cancelled = SYNOP_SERVE_STOP_CANCELLED,
    PeerAborted = SYNOP_SERVE_STOP_PEER_ABORTED,
};

enum class PreemptionPolicy : uint32_t {
    Recompute = SYNOP_SERVE_PREEMPT_RECOMPUTE,
    SwapToHostPinned = SYNOP_SERVE_PREEMPT_SWAP,
    AdaptiveRecomputeOrSwap = SYNOP_SERVE_PREEMPT_ADAPTIVE,
};

enum class DisaggRole : uint32_t {
    Prefill = SYNOP_SERVE_DISAGG_PREFILL,
    Decode = SYNOP_SERVE_DISAGG_DECODE,
    Hybrid = SYNOP_SERVE_DISAGG_HYBRID,
};

enum class EncoderPoolingMode : uint32_t {
    MeanPool = SYNOP_SERVE_POOLING_MEAN,
    ClsFirstToken = SYNOP_SERVE_POOLING_CLS,
    LastToken = SYNOP_SERVE_POOLING_LAST,
};

enum class PipelineKind : uint32_t {
    Autoregressive = SYNOP_SERVE_PIPELINE_AUTOREGRESSIVE,
    Encoder = SYNOP_SERVE_PIPELINE_ENCODER,
    DenoisingFlow = SYNOP_SERVE_PIPELINE_DENOISING_FLOW,
    DiscreteDiffusion = SYNOP_SERVE_PIPELINE_DISCRETE_DIFFUSION,
    WorldRollout = SYNOP_SERVE_PIPELINE_WORLD_ROLLOUT,
    RealtimeControl = SYNOP_SERVE_PIPELINE_REALTIME_CONTROL,
    Custom = SYNOP_SERVE_PIPELINE_CUSTOM,
};

enum class RecurrentKvCacheMode : uint32_t {
    PerLoop = SYNOP_SERVE_RECURRENT_KV_PER_LOOP,
    LastLoop = SYNOP_SERVE_RECURRENT_KV_LAST_LOOP,
};

struct PoolBlockStats {
    uint32_t total{0};
    uint32_t free{0};
    uint32_t pinned{0};
};

struct KvCachePageStats {
    uint32_t free{0};
    uint32_t used{0};
    uint32_t pinned{0};
};

struct KvPageTensorPair {
    Tensor k;
    Tensor v;
};

struct PreemptionPlan {
    std::vector<SynopServePreemptionAction> actions;
    uint32_t reclaimed_pages{0};
};

struct HdrHistogramSummary {
    uint64_t count{0};
    double mean_us{0.0};
    SynopServeMinMaxUs min_max{};
};

struct TelemetryRingStats {
    uint64_t enqueued{0};
    uint64_t dropped{0};
    uint64_t last_drop_iter{0};
};

struct PipelineExecutionResult {
    SynopServeResponseInfo info{};
    std::vector<uint32_t> generated_tokens;
};

struct DecisionCandidateResult {
    std::vector<double> probs;
    SynopServeDecisionSummary summary{};
};

static_assert(
    sizeof(SynopServeCalibrationMetrics) == 56 && alignof(SynopServeCalibrationMetrics) == 8,
    "SynopServeCalibrationMetrics ABI layout mismatch"
);
static_assert(
    sizeof(SynopServeDecisionSummary) == 48 && alignof(SynopServeDecisionSummary) == 8,
    "SynopServeDecisionSummary ABI layout mismatch"
);
static_assert(
    sizeof(SynopServeEscalationResult) == 32 && alignof(SynopServeEscalationResult) == 8,
    "SynopServeEscalationResult ABI layout mismatch"
);

// ============================================================================
// 1. Monotonic Clock, SamplingParams & Free Functions
// ============================================================================

[[nodiscard]] inline uint64_t monotonic_now_ns() noexcept {
    return synop_serve_monotonic_now_ns();
}

[[nodiscard]] inline Expected<SynopServeSamplingParams> sampling_params_greedy(
    uint32_t max_new_tokens
) noexcept {
    SynopServeSamplingParams out{};
    const SynopStatus st = synop_serve_sampling_params_greedy(max_new_tokens, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopServeSamplingParams> sampling_params_stochastic(
    uint64_t seed = 42,
    float temperature = 1.0f,
    uint32_t top_k = 0,
    float top_p = 1.0f,
    uint32_t max_new_tokens = 64,
    float min_p = 0.0f,
    float repetition_penalty = 1.0f
) noexcept {
    SynopServeSamplingParams out{};
    const SynopStatus st = synop_serve_sampling_params_stochastic(
        seed, temperature, top_k, top_p, max_new_tokens, min_p, repetition_penalty, &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<bool> validate_sampling_params(
    const SynopServeSamplingParams& params
) noexcept {
    bool is_greedy = false;
    const SynopStatus st = synop_serve_sampling_params_validate(&params, &is_greedy);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return is_greedy;
}

[[nodiscard]] inline Expected<void> apply_no_repeat_ngram(
    std::span<float> logits,
    std::span<const uint32_t> history_tokens,
    uint32_t ngram_size
) noexcept {
    const SynopStatus st = synop_serve_apply_no_repeat_ngram(
        logits.data(), logits.size(), history_tokens.data(), history_tokens.size(), ngram_size
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<SynopServeTokenBudgetPlanner> default_token_budget_planner() noexcept {
    SynopServeTokenBudgetPlanner out{};
    const SynopStatus st = synop_serve_token_budget_planner_default(&out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopServeDisaggConfig> default_disagg_config(
    DisaggRole role = DisaggRole::Hybrid,
    uint32_t local_peer_id = 1,
    bool enable_layerwise_pipeline = true
) noexcept {
    SynopServeDisaggConfig out{};
    const SynopStatus st = synop_serve_disagg_config_default(
        static_cast<uint32_t>(role), local_peer_id, enable_layerwise_pipeline, &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<SynopServeCoalescedPageRun>> coalesce_page_runs(
    std::span<const uint32_t> src_pages,
    std::span<const uint32_t> dst_pages,
    uint64_t page_bytes
) {
    if (src_pages.size() != dst_pages.size()) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG, "src_pages and dst_pages must have equal length"
        );
    }
    size_t needed = 0;
    SynopStatus st = synop_serve_disagg_coalesce_page_runs(
        src_pages.data(), dst_pages.data(), src_pages.size(), page_bytes, nullptr, 0, &needed
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<SynopServeCoalescedPageRun> runs(needed);
    if (needed > 0) {
        st = synop_serve_disagg_coalesce_page_runs(
            src_pages.data(),
            dst_pages.data(),
            src_pages.size(),
            page_bytes,
            runs.data(),
            runs.size(),
            &needed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        runs.resize(needed);
    }
    return runs;
}

[[nodiscard]] inline Expected<SynopServeCatalogInfo> catalog() noexcept {
    SynopServeCatalogInfo out{};
    const SynopStatus st = synop_serve_catalog(&out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

// ============================================================================
// 2. Decoding, Grammar FSM & Streaming Detokenizer RAII Handles
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopServeStopCriteriaHandle`.
class StopCriteriaEvaluator {
public:
    StopCriteriaEvaluator() noexcept : handle_(nullptr) {}
    explicit StopCriteriaEvaluator(SynopServeStopCriteriaHandle* raw) noexcept : handle_(raw) {}
    StopCriteriaEvaluator(StopCriteriaEvaluator&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    StopCriteriaEvaluator& operator=(StopCriteriaEvaluator&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    StopCriteriaEvaluator(const StopCriteriaEvaluator&) = delete;
    StopCriteriaEvaluator& operator=(const StopCriteriaEvaluator&) = delete;
    ~StopCriteriaEvaluator() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_stop_criteria_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeStopCriteriaHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeStopCriteriaHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<StopCriteriaEvaluator> create(
        std::span<const uint32_t> eos_token_ids,
        uint32_t max_new_tokens,
        uint32_t min_new_tokens = 0
    ) noexcept {
        SynopServeStopCriteriaHandle* raw = nullptr;
        const SynopStatus st = synop_serve_stop_criteria_new(
            eos_token_ids.data(), eos_token_ids.size(), max_new_tokens, min_new_tokens, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return StopCriteriaEvaluator(raw);
    }

    [[nodiscard]] Expected<void> add_stop_sequence(
        std::span<const uint32_t> seq_tokens
    ) noexcept {
        const SynopStatus st =
            synop_serve_stop_criteria_add_sequence(handle_, seq_tokens.data(), seq_tokens.size());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<StopReason> evaluate(
        std::span<const uint32_t> prev_generated,
        uint32_t new_token,
        uint32_t new_generated_len,
        bool grammar_accept = false
    ) const noexcept {
        uint32_t tag = 0;
        const SynopStatus st = synop_serve_stop_criteria_evaluate(
            handle_,
            prev_generated.data(),
            prev_generated.size(),
            new_token,
            new_generated_len,
            grammar_accept,
            &tag
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return static_cast<StopReason>(tag);
    }

private:
    SynopServeStopCriteriaHandle* handle_;
};
static_assert(sizeof(StopCriteriaEvaluator) == sizeof(void*), "StopCriteriaEvaluator must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServeGrammarFsmHandle`.
class GrammarBitmaskFsm {
public:
    GrammarBitmaskFsm() noexcept : handle_(nullptr) {}
    explicit GrammarBitmaskFsm(SynopServeGrammarFsmHandle* raw) noexcept : handle_(raw) {}
    GrammarBitmaskFsm(GrammarBitmaskFsm&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    GrammarBitmaskFsm& operator=(GrammarBitmaskFsm&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    GrammarBitmaskFsm(const GrammarBitmaskFsm&) = delete;
    GrammarBitmaskFsm& operator=(const GrammarBitmaskFsm&) = delete;
    ~GrammarBitmaskFsm() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_grammar_fsm_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeGrammarFsmHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeGrammarFsmHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GrammarBitmaskFsm> from_allowed_tokens(
        uint32_t vocab_size,
        std::span<const uint32_t> allowed_tokens
    ) noexcept {
        SynopServeGrammarFsmHandle* raw = nullptr;
        const SynopStatus st = synop_serve_grammar_fsm_from_allowed(
            vocab_size, allowed_tokens.data(), allowed_tokens.size(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GrammarBitmaskFsm(raw);
    }

    [[nodiscard]] Expected<uint32_t> apply_mask(
        std::span<float> logits,
        uint32_t state_id = 0,
        uint64_t seq_id = 1
    ) const noexcept {
        uint32_t allowed_count = 0;
        const SynopStatus st = synop_serve_grammar_fsm_apply_mask(
            handle_, seq_id, state_id, logits.data(), logits.size(), &allowed_count
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return allowed_count;
    }

private:
    SynopServeGrammarFsmHandle* handle_;
};
static_assert(sizeof(GrammarBitmaskFsm) == sizeof(void*), "GrammarBitmaskFsm must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServeLogitProcessorChainHandle`.
class LogitProcessorChain {
public:
    LogitProcessorChain() noexcept : handle_(nullptr) {}
    explicit LogitProcessorChain(SynopServeLogitProcessorChainHandle* raw) noexcept
        : handle_(raw) {}
    LogitProcessorChain(LogitProcessorChain&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    LogitProcessorChain& operator=(LogitProcessorChain&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    LogitProcessorChain(const LogitProcessorChain&) = delete;
    LogitProcessorChain& operator=(const LogitProcessorChain&) = delete;
    ~LogitProcessorChain() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_logit_chain_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeLogitProcessorChainHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeLogitProcessorChainHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<LogitProcessorChain> create() noexcept {
        SynopServeLogitProcessorChainHandle* raw = nullptr;
        const SynopStatus st = synop_serve_logit_chain_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return LogitProcessorChain(raw);
    }

    [[nodiscard]] Expected<void> add_no_repeat_ngram(uint32_t ngram_size) noexcept {
        const SynopStatus st = synop_serve_logit_chain_add_no_repeat_ngram(handle_, ngram_size);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> add_typical_warper(
        float mass = 0.9f,
        uint32_t min_tokens_to_keep = 1
    ) noexcept {
        const SynopStatus st =
            synop_serve_logit_chain_add_typical_warper(handle_, mass, min_tokens_to_keep);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> add_eta_warper(
        float epsilon = 3e-4f,
        uint32_t min_tokens_to_keep = 1
    ) noexcept {
        const SynopStatus st =
            synop_serve_logit_chain_add_eta_warper(handle_, epsilon, min_tokens_to_keep);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> add_epsilon_warper(
        float epsilon = 3e-4f,
        uint32_t min_tokens_to_keep = 1
    ) noexcept {
        const SynopStatus st =
            synop_serve_logit_chain_add_epsilon_warper(handle_, epsilon, min_tokens_to_keep);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<size_t> stage_count() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_serve_logit_chain_stage_count(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<void> process(
        std::span<float> logits,
        const SynopServeSamplingParams& params,
        std::span<const uint32_t> history_tokens = {},
        uint64_t seq_id = 1,
        const GrammarBitmaskFsm* grammar = nullptr,
        uint32_t grammar_state_id = 0
    ) const noexcept {
        const SynopStatus st = synop_serve_logit_chain_process(
            handle_,
            seq_id,
            history_tokens.data(),
            history_tokens.size(),
            &params,
            grammar != nullptr ? grammar->raw_handle() : nullptr,
            grammar_state_id,
            logits.data(),
            logits.size()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

private:
    SynopServeLogitProcessorChainHandle* handle_;
};
static_assert(sizeof(LogitProcessorChain) == sizeof(void*), "LogitProcessorChain must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServeTokenSamplerHandle`.
class StatelessTokenSampler {
public:
    StatelessTokenSampler() noexcept : handle_(nullptr) {}
    explicit StatelessTokenSampler(SynopServeTokenSamplerHandle* raw) noexcept : handle_(raw) {}
    StatelessTokenSampler(StatelessTokenSampler&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    StatelessTokenSampler& operator=(StatelessTokenSampler&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    StatelessTokenSampler(const StatelessTokenSampler&) = delete;
    StatelessTokenSampler& operator=(const StatelessTokenSampler&) = delete;
    ~StatelessTokenSampler() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_token_sampler_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeTokenSamplerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeTokenSamplerHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<StatelessTokenSampler> create(uint64_t seed = 42) noexcept {
        SynopServeTokenSamplerHandle* raw = nullptr;
        const SynopStatus st = synop_serve_token_sampler_new(seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return StatelessTokenSampler(raw);
    }

    [[nodiscard]] Expected<SynopServeSampledTokenInfo> sample_step(
        std::span<const float> logits,
        const SynopServeSamplingParams& params,
        uint64_t seq_id = 1,
        uint64_t step_index = 0,
        uint32_t generated_len = 0,
        float prev_cum_logprob = 0.0f,
        std::span<const uint32_t> history_tokens = {},
        std::span<const uint32_t> eos_token_ids = {},
        const GrammarBitmaskFsm* grammar = nullptr,
        uint32_t grammar_state_id = 0
    ) const noexcept {
        SynopServeSampledTokenInfo out{};
        const SynopStatus st = synop_serve_token_sampler_step(
            handle_,
            logits.data(),
            logits.size(),
            &params,
            seq_id,
            step_index,
            generated_len,
            prev_cum_logprob,
            history_tokens.data(),
            history_tokens.size(),
            eos_token_ids.data(),
            eos_token_ids.size(),
            grammar != nullptr ? grammar->raw_handle() : nullptr,
            grammar_state_id,
            &out
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopServeTokenSamplerHandle* handle_;
};
static_assert(sizeof(StatelessTokenSampler) == sizeof(void*), "StatelessTokenSampler must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServeDetokenizerHandle`.
class ByteVocabDetokenizer {
public:
    ByteVocabDetokenizer() noexcept : handle_(nullptr) {}
    explicit ByteVocabDetokenizer(SynopServeDetokenizerHandle* raw) noexcept : handle_(raw) {}
    ByteVocabDetokenizer(ByteVocabDetokenizer&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ByteVocabDetokenizer& operator=(ByteVocabDetokenizer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    ByteVocabDetokenizer(const ByteVocabDetokenizer&) = delete;
    ByteVocabDetokenizer& operator=(const ByteVocabDetokenizer&) = delete;
    ~ByteVocabDetokenizer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_detokenizer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeDetokenizerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeDetokenizerHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ByteVocabDetokenizer> create(
        std::span<const std::string_view> vocab_entries,
        std::span<const uint32_t> special_ids = {}
    ) {
        std::vector<const uint8_t*> ptrs;
        std::vector<size_t> lens;
        ptrs.reserve(vocab_entries.size());
        lens.reserve(vocab_entries.size());
        for (std::string_view sv : vocab_entries) {
            ptrs.push_back(reinterpret_cast<const uint8_t*>(sv.data()));
            lens.push_back(sv.size());
        }
        SynopServeDetokenizerHandle* raw = nullptr;
        const SynopStatus st = synop_serve_detokenizer_new(
            ptrs.data(), lens.data(), ptrs.size(), special_ids.data(), special_ids.size(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ByteVocabDetokenizer(raw);
    }

    [[nodiscard]] Expected<std::string> push_token(uint32_t token_id) {
        char stack_buf[256]{};
        size_t len = 0;
        const SynopStatus st = synop_serve_detokenizer_push_token(
            handle_, token_id, stack_buf, sizeof(stack_buf), &len
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return std::string(stack_buf, len);
    }

    [[nodiscard]] Expected<std::string> flush() {
        char stack_buf[256]{};
        size_t len = 0;
        const SynopStatus st =
            synop_serve_detokenizer_flush(handle_, stack_buf, sizeof(stack_buf), &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return std::string(stack_buf, len);
    }

private:
    SynopServeDetokenizerHandle* handle_;
};
static_assert(sizeof(ByteVocabDetokenizer) == sizeof(void*), "ByteVocabDetokenizer must be 8B");

// ============================================================================
// 3. Paged KV Pool, KvCacheManager & 4-Tuple PrefixRadixCache
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopServeKvQuantDescHandle`.
class KvBlockQuantDesc {
public:
    KvBlockQuantDesc() noexcept : handle_(nullptr) {}
    explicit KvBlockQuantDesc(SynopServeKvQuantDescHandle* raw) noexcept : handle_(raw) {}
    KvBlockQuantDesc(KvBlockQuantDesc&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    KvBlockQuantDesc& operator=(KvBlockQuantDesc&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    KvBlockQuantDesc(const KvBlockQuantDesc&) = delete;
    KvBlockQuantDesc& operator=(const KvBlockQuantDesc&) = delete;
    ~KvBlockQuantDesc() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_kv_quant_desc_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeKvQuantDescHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeKvQuantDescHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<KvBlockQuantDesc> dense_f32(
        uint32_t page_size_tokens,
        uint32_t num_kv_heads,
        uint32_t head_dim,
        uint32_t num_layers
    ) noexcept {
        SynopServeKvQuantDescHandle* raw = nullptr;
        const SynopStatus st = synop_serve_kv_quant_desc_dense_f32(
            page_size_tokens, num_kv_heads, head_dim, num_layers, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return KvBlockQuantDesc(raw);
    }

    [[nodiscard]] Expected<SynopServeKvQuantDescInfo> info() const noexcept {
        SynopServeKvQuantDescInfo out{};
        const SynopStatus st = synop_serve_kv_quant_desc_info(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopServeKvQuantDescHandle* handle_;
};
static_assert(sizeof(KvBlockQuantDesc) == sizeof(void*), "KvBlockQuantDesc must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServePagedKvPoolHandle`.
class PagedKvPool {
public:
    PagedKvPool() noexcept : handle_(nullptr) {}
    explicit PagedKvPool(SynopServePagedKvPoolHandle* raw) noexcept : handle_(raw) {}
    PagedKvPool(PagedKvPool&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    PagedKvPool& operator=(PagedKvPool&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    PagedKvPool(const PagedKvPool&) = delete;
    PagedKvPool& operator=(const PagedKvPool&) = delete;
    ~PagedKvPool() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_paged_kv_pool_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServePagedKvPoolHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServePagedKvPoolHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<PagedKvPool> create(
        const KvBlockQuantDesc& quant_desc,
        uint32_t total_blocks
    ) noexcept {
        SynopServePagedKvPoolHandle* raw = nullptr;
        const SynopStatus st =
            synop_serve_paged_kv_pool_new(quant_desc.raw_handle(), total_blocks, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PagedKvPool(raw);
    }

    [[nodiscard]] Expected<PoolBlockStats> stats() const noexcept {
        PoolBlockStats out{};
        const SynopStatus st =
            synop_serve_paged_kv_pool_stats(handle_, &out.total, &out.free, &out.pinned);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopServePagedKvPoolHandle* handle_;
};
static_assert(sizeof(PagedKvPool) == sizeof(void*), "PagedKvPool must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServePrefixRadixCacheHandle`.
class PrefixRadixCache {
public:
    PrefixRadixCache() noexcept : handle_(nullptr) {}
    explicit PrefixRadixCache(SynopServePrefixRadixCacheHandle* raw) noexcept : handle_(raw) {}
    PrefixRadixCache(PrefixRadixCache&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    PrefixRadixCache& operator=(PrefixRadixCache&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    PrefixRadixCache(const PrefixRadixCache&) = delete;
    PrefixRadixCache& operator=(const PrefixRadixCache&) = delete;
    ~PrefixRadixCache() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_prefix_radix_cache_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServePrefixRadixCacheHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServePrefixRadixCacheHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<PrefixRadixCache> create(
        const PagedKvPool& pool,
        const KvBlockQuantDesc& quant_desc,
        uint32_t max_cached_pages
    ) noexcept {
        SynopServePrefixRadixCacheHandle* raw = nullptr;
        const SynopStatus st = synop_serve_prefix_radix_cache_new(
            pool.raw_handle(), quant_desc.raw_handle(), max_cached_pages, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PrefixRadixCache(raw);
    }

    [[nodiscard]] Expected<uint64_t> insert_prompt_pages(
        std::span<const uint32_t> prompt_tokens,
        uint64_t adapter_slot_id = 0,
        std::span<const uint8_t> mm_hash = {}
    ) const noexcept {
        uint64_t inserted = 0;
        const SynopStatus st = synop_serve_prefix_radix_insert_pages(
            handle_,
            prompt_tokens.data(),
            prompt_tokens.size(),
            adapter_slot_id,
            mm_hash.empty() ? nullptr : mm_hash.data(),
            mm_hash.size(),
            &inserted
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return inserted;
    }

    [[nodiscard]] Expected<SynopServePrefixMatchInfo> match_prefix(
        std::span<const uint32_t> prompt_tokens,
        uint64_t adapter_slot_id = 0,
        std::span<const uint8_t> mm_hash = {}
    ) const noexcept {
        SynopServePrefixMatchInfo out{};
        const SynopStatus st = synop_serve_prefix_radix_match(
            handle_,
            prompt_tokens.data(),
            prompt_tokens.size(),
            adapter_slot_id,
            mm_hash.empty() ? nullptr : mm_hash.data(),
            mm_hash.size(),
            &out
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<SynopServePrefixCacheMetrics> metrics() const noexcept {
        SynopServePrefixCacheMetrics out{};
        const SynopStatus st = synop_serve_prefix_radix_metrics(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopServePrefixRadixCacheHandle* handle_;
};
static_assert(sizeof(PrefixRadixCache) == sizeof(void*), "PrefixRadixCache must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServeKvCacheManagerHandle`.
class KvCacheManager {
public:
    KvCacheManager() noexcept : handle_(nullptr) {}
    explicit KvCacheManager(SynopServeKvCacheManagerHandle* raw) noexcept : handle_(raw) {}
    KvCacheManager(KvCacheManager&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    KvCacheManager& operator=(KvCacheManager&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    KvCacheManager(const KvCacheManager&) = delete;
    KvCacheManager& operator=(const KvCacheManager&) = delete;
    ~KvCacheManager() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_kv_cache_manager_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeKvCacheManagerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeKvCacheManagerHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<KvCacheManager> create(
        const PagedKvPool& pool,
        const KvBlockQuantDesc& quant_desc
    ) noexcept {
        SynopServeKvCacheManagerHandle* raw = nullptr;
        const SynopStatus st =
            synop_serve_kv_cache_manager_new(pool.raw_handle(), quant_desc.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return KvCacheManager(raw);
    }

    [[nodiscard]] Expected<KvCachePageStats> stats() const noexcept {
        KvCachePageStats out{};
        const SynopStatus st =
            synop_serve_kv_cache_manager_stats(handle_, &out.free, &out.used, &out.pinned);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<void> allocate_sequence(
        uint64_t req_id,
        uint64_t seq_id,
        uint32_t initial_pages
    ) const noexcept {
        const SynopStatus st =
            synop_serve_kv_cache_allocate_sequence(handle_, req_id, seq_id, initial_pages);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> set_sequence_token_len(
        uint64_t seq_id,
        uint32_t token_len
    ) const noexcept {
        const SynopStatus st = synop_serve_kv_cache_set_token_len(handle_, seq_id, token_len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<uint32_t> write_page_tensors(
        uint64_t seq_id,
        uint32_t logical_page_idx,
        const Tensor& k_page,
        const Tensor& v_page
    ) const noexcept {
        uint32_t block_id = 0;
        const SynopStatus st = synop_serve_kv_cache_write_page_tensors(
            handle_, seq_id, logical_page_idx, k_page.raw_handle(), v_page.raw_handle(), &block_id
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return block_id;
    }

    [[nodiscard]] Expected<std::optional<KvPageTensorPair>> read_page_tensors(
        uint64_t seq_id,
        uint32_t logical_page_idx
    ) const noexcept {
        SynopTensorHandle* k_raw = nullptr;
        SynopTensorHandle* v_raw = nullptr;
        bool found = false;
        const SynopStatus st = synop_serve_kv_cache_read_page_tensors(
            handle_, seq_id, logical_page_idx, &k_raw, &v_raw, &found
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        if (!found) {
            return std::optional<KvPageTensorPair>{std::nullopt};
        }
        return std::optional<KvPageTensorPair>{KvPageTensorPair{Tensor(k_raw), Tensor(v_raw)}};
    }

    [[nodiscard]] Expected<SynopServeKvRewindInfo> rewind_sequence_pages(
        uint64_t seq_id,
        uint32_t new_token_len
    ) const noexcept {
        SynopServeKvRewindInfo out{};
        const SynopStatus st =
            synop_serve_kv_cache_rewind_sequence(handle_, seq_id, new_token_len, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<uint32_t> free_sequence(uint64_t seq_id) const noexcept {
        uint32_t freed = 0;
        const SynopStatus st = synop_serve_kv_cache_free_sequence(handle_, seq_id, &freed);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return freed;
    }

private:
    SynopServeKvCacheManagerHandle* handle_;
};
static_assert(sizeof(KvCacheManager) == sizeof(void*), "KvCacheManager must be 8B");

// ============================================================================
// 4. Continuous Batching, Decode Buckets, Governance, Offload, State Pool, Preemption
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopServeSchedulerHandle`.
class ContinuousBatchScheduler {
public:
    ContinuousBatchScheduler() noexcept : handle_(nullptr) {}
    explicit ContinuousBatchScheduler(SynopServeSchedulerHandle* raw) noexcept : handle_(raw) {}
    ContinuousBatchScheduler(ContinuousBatchScheduler&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ContinuousBatchScheduler& operator=(ContinuousBatchScheduler&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    ContinuousBatchScheduler(const ContinuousBatchScheduler&) = delete;
    ContinuousBatchScheduler& operator=(const ContinuousBatchScheduler&) = delete;
    ~ContinuousBatchScheduler() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_scheduler_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeSchedulerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeSchedulerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<ContinuousBatchScheduler> create(
        const SynopServeTokenBudgetPlanner* planner = nullptr,
        uint32_t max_queue_depth = 256,
        uint32_t default_tenant_quota = 64
    ) noexcept {
        SynopServeSchedulerHandle* raw = nullptr;
        const SynopStatus st =
            synop_serve_scheduler_new(planner, max_queue_depth, default_tenant_quota, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ContinuousBatchScheduler(raw);
    }

    [[nodiscard]] Expected<SynopServeSubmittedIds> submit_request(
        std::span<const uint32_t> prompt_tokens,
        uint32_t max_new_tokens = 16,
        uint32_t tenant_id = 1,
        uint8_t priority = 1
    ) const noexcept {
        SynopServeSubmittedIds ids{};
        const SynopStatus st = synop_serve_scheduler_submit_request(
            handle_, prompt_tokens.data(), prompt_tokens.size(), max_new_tokens, tenant_id,
            priority, &ids
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ids;
    }

    [[nodiscard]] Expected<SynopServeStepPlanInfo> plan_next_step(
        uint32_t available_kv_pages = 64,
        uint32_t available_host_swap_pages = 64,
        uint32_t available_state_slots = 64
    ) const noexcept {
        SynopServeStepPlanInfo out{};
        const SynopStatus st = synop_serve_scheduler_plan_next_step(
            handle_, available_kv_pages, available_host_swap_pages, available_state_slots, &out
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<void> commit_step_progress(
        uint64_t seq_id,
        uint32_t prompt_tokens_advanced,
        uint32_t decode_tokens_added,
        uint32_t allocated_kv_pages,
        bool finished
    ) const noexcept {
        const SynopStatus st = synop_serve_scheduler_commit_step_progress(
            handle_, seq_id, prompt_tokens_advanced, decode_tokens_added, allocated_kv_pages,
            finished
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<uint32_t> active_sequence_count() const noexcept {
        uint32_t count = 0;
        const SynopStatus st = synop_serve_scheduler_active_sequence_count(handle_, &count);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return count;
    }

private:
    SynopServeSchedulerHandle* handle_;
};
static_assert(
    sizeof(ContinuousBatchScheduler) == sizeof(void*),
    "ContinuousBatchScheduler must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServeDecodeBucketRunnerHandle`.
class DecodeGraphBucketRunner {
public:
    DecodeGraphBucketRunner() noexcept : handle_(nullptr) {}
    explicit DecodeGraphBucketRunner(SynopServeDecodeBucketRunnerHandle* raw) noexcept
        : handle_(raw) {}
    DecodeGraphBucketRunner(DecodeGraphBucketRunner&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    DecodeGraphBucketRunner& operator=(DecodeGraphBucketRunner&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    DecodeGraphBucketRunner(const DecodeGraphBucketRunner&) = delete;
    DecodeGraphBucketRunner& operator=(const DecodeGraphBucketRunner&) = delete;
    ~DecodeGraphBucketRunner() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_decode_bucket_runner_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeDecodeBucketRunnerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeDecodeBucketRunnerHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<DecodeGraphBucketRunner> create(
        std::span<const uint32_t> buckets = {}
    ) noexcept {
        SynopServeDecodeBucketRunnerHandle* raw = nullptr;
        const SynopStatus st = synop_serve_decode_bucket_runner_new(
            buckets.empty() ? nullptr : buckets.data(), buckets.size(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return DecodeGraphBucketRunner(raw);
    }

    [[nodiscard]] Expected<std::optional<uint32_t>> select_bucket(
        uint32_t actual_batch
    ) const noexcept {
        uint32_t bucket = 0;
        bool found = false;
        const SynopStatus st =
            synop_serve_decode_bucket_select(handle_, actual_batch, &bucket, &found);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        if (!found) {
            return std::optional<uint32_t>{std::nullopt};
        }
        return std::optional<uint32_t>{bucket};
    }

    [[nodiscard]] Expected<void> mark_captured(uint32_t bucket) const noexcept {
        const SynopStatus st = synop_serve_decode_bucket_mark_captured(handle_, bucket);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<std::vector<SynopServeDecodeBucketStats>> snapshot_stats() const {
        size_t needed = 0;
        SynopStatus st = synop_serve_decode_bucket_snapshot_stats(handle_, nullptr, 0, &needed);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<SynopServeDecodeBucketStats> out(needed);
        if (needed > 0) {
            st = synop_serve_decode_bucket_snapshot_stats(handle_, out.data(), out.size(), &needed);
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            out.resize(needed);
        }
        return out;
    }

private:
    SynopServeDecodeBucketRunnerHandle* handle_;
};
static_assert(
    sizeof(DecodeGraphBucketRunner) == sizeof(void*),
    "DecodeGraphBucketRunner must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServeGovernanceHandle`.
class AdmissionGovernanceController {
public:
    AdmissionGovernanceController() noexcept : handle_(nullptr) {}
    explicit AdmissionGovernanceController(SynopServeGovernanceHandle* raw) noexcept
        : handle_(raw) {}
    AdmissionGovernanceController(AdmissionGovernanceController&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    AdmissionGovernanceController& operator=(AdmissionGovernanceController&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    AdmissionGovernanceController(const AdmissionGovernanceController&) = delete;
    AdmissionGovernanceController& operator=(const AdmissionGovernanceController&) = delete;
    ~AdmissionGovernanceController() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_governance_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeGovernanceHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeGovernanceHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<AdmissionGovernanceController> create(
        uint32_t max_concurrent = 64,
        uint32_t max_queued = 256,
        float max_kv_util_reject = 0.95f
    ) noexcept {
        SynopServeGovernanceHandle* raw = nullptr;
        const SynopStatus st =
            synop_serve_governance_new(max_concurrent, max_queued, max_kv_util_reject, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return AdmissionGovernanceController(raw);
    }

    [[nodiscard]] Expected<void> set_tenant_policy(
        uint64_t tenant_id,
        uint32_t max_in_flight_reqs = 16,
        uint16_t fair_share_weight = 100,
        uint8_t priority_tier = 1
    ) const noexcept {
        const SynopStatus st = synop_serve_governance_set_tenant_policy(
            handle_, tenant_id, max_in_flight_reqs, fair_share_weight, priority_tier
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<uint32_t> check_and_reserve(
        uint64_t tenant_id,
        uint32_t est_kv_pages,
        float cur_kv_util,
        uint32_t cur_queued
    ) const noexcept {
        uint32_t max_in_flight = 0;
        const SynopStatus st = synop_serve_governance_check_and_reserve(
            handle_, tenant_id, est_kv_pages, cur_kv_util, cur_queued, &max_in_flight
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return max_in_flight;
    }

    [[nodiscard]] Expected<void> release(
        uint64_t tenant_id,
        uint32_t rel_kv_pages,
        uint64_t gen_tokens
    ) const noexcept {
        const SynopStatus st =
            synop_serve_governance_release(handle_, tenant_id, rel_kv_pages, gen_tokens);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<uint64_t> fairness_priority_score(
        uint64_t tenant_id,
        uint64_t wait_us
    ) const noexcept {
        uint64_t score = 0;
        const SynopStatus st =
            synop_serve_governance_fairness_score(handle_, tenant_id, wait_us, &score);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return score;
    }

private:
    SynopServeGovernanceHandle* handle_;
};
static_assert(
    sizeof(AdmissionGovernanceController) == sizeof(void*),
    "AdmissionGovernanceController must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServeOffloadPrefetcherHandle`.
class OffloadedSparseKvPrefetcher {
public:
    OffloadedSparseKvPrefetcher() noexcept : handle_(nullptr) {}
    explicit OffloadedSparseKvPrefetcher(SynopServeOffloadPrefetcherHandle* raw) noexcept
        : handle_(raw) {}
    OffloadedSparseKvPrefetcher(OffloadedSparseKvPrefetcher&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    OffloadedSparseKvPrefetcher& operator=(OffloadedSparseKvPrefetcher&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    OffloadedSparseKvPrefetcher(const OffloadedSparseKvPrefetcher&) = delete;
    OffloadedSparseKvPrefetcher& operator=(const OffloadedSparseKvPrefetcher&) = delete;
    ~OffloadedSparseKvPrefetcher() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_offload_prefetcher_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeOffloadPrefetcherHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeOffloadPrefetcherHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<OffloadedSparseKvPrefetcher> create(
        uint32_t block_tokens = 16,
        uint32_t head_dim = 64,
        uint32_t hbm_cache_capacity_pages = 16
    ) noexcept {
        SynopServeOffloadPrefetcherHandle* raw = nullptr;
        const SynopStatus st = synop_serve_offload_prefetcher_new(
            block_tokens, head_dim, hbm_cache_capacity_pages, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return OffloadedSparseKvPrefetcher(raw);
    }

    [[nodiscard]] Expected<uint32_t> offload_block(
        uint16_t layer_idx,
        uint32_t block_id,
        std::span<const float> values
    ) noexcept {
        uint32_t bytes = 0;
        const SynopStatus st = synop_serve_offload_prefetcher_offload_block(
            handle_, layer_idx, block_id, values.data(), values.size(), &bytes
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return bytes;
    }

    [[nodiscard]] Expected<uint32_t> schedule_lookahead_prefetch(
        uint16_t target_layer,
        std::span<const uint32_t> block_ids
    ) noexcept {
        uint32_t prefetched = 0;
        const SynopStatus st = synop_serve_offload_prefetcher_schedule_lookahead(
            handle_, target_layer, block_ids.data(), block_ids.size(), &prefetched
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return prefetched;
    }

    [[nodiscard]] Expected<SynopServeOffloadPrefetchStats> stats() const noexcept {
        SynopServeOffloadPrefetchStats out{};
        const SynopStatus st = synop_serve_offload_prefetcher_stats(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopServeOffloadPrefetcherHandle* handle_;
};
static_assert(
    sizeof(OffloadedSparseKvPrefetcher) == sizeof(void*),
    "OffloadedSparseKvPrefetcher must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServePagedStatePoolHandle`.
class PagedStatePool {
public:
    PagedStatePool() noexcept : handle_(nullptr) {}
    explicit PagedStatePool(SynopServePagedStatePoolHandle* raw) noexcept : handle_(raw) {}
    PagedStatePool(PagedStatePool&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    PagedStatePool& operator=(PagedStatePool&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    PagedStatePool(const PagedStatePool&) = delete;
    PagedStatePool& operator=(const PagedStatePool&) = delete;
    ~PagedStatePool() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_paged_state_pool_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServePagedStatePoolHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServePagedStatePoolHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<PagedStatePool> create(uint32_t max_slots) noexcept {
        SynopServePagedStatePoolHandle* raw = nullptr;
        const SynopStatus st = synop_serve_paged_state_pool_new(max_slots, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PagedStatePool(raw);
    }

    [[nodiscard]] Expected<uint32_t> available_slots() const noexcept {
        uint32_t avail = 0;
        const SynopStatus st = synop_serve_paged_state_pool_available(handle_, &avail);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return avail;
    }

    [[nodiscard]] Expected<SynopServeStateSlotHandle> allocate_ssm_slot(
        uint64_t seq_id,
        const Tensor& state_tensor,
        uint64_t seq_pos = 0
    ) const noexcept {
        SynopServeStateSlotHandle slot{};
        const SynopStatus st = synop_serve_paged_state_pool_alloc_ssm(
            handle_, seq_id, state_tensor.raw_handle(), seq_pos, &slot
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return slot;
    }

    [[nodiscard]] Expected<uint64_t> create_cow_snapshot(
        const SynopServeStateSlotHandle& slot,
        uint8_t reason_flags = 0
    ) const noexcept {
        uint64_t snap_id = 0;
        const SynopStatus st =
            synop_serve_paged_state_pool_cow_snapshot(handle_, &slot, reason_flags, &snap_id);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return snap_id;
    }

    [[nodiscard]] Expected<void> free_slot(const SynopServeStateSlotHandle& slot) const noexcept {
        const SynopStatus st = synop_serve_paged_state_pool_free_slot(handle_, &slot);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

private:
    SynopServePagedStatePoolHandle* handle_;
};
static_assert(sizeof(PagedStatePool) == sizeof(void*), "PagedStatePool must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServeOnlineStateTableHandle`.
class OnlineSequenceStateTable {
public:
    OnlineSequenceStateTable() noexcept : handle_(nullptr) {}
    explicit OnlineSequenceStateTable(SynopServeOnlineStateTableHandle* raw) noexcept
        : handle_(raw) {}
    OnlineSequenceStateTable(OnlineSequenceStateTable&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    OnlineSequenceStateTable& operator=(OnlineSequenceStateTable&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    OnlineSequenceStateTable(const OnlineSequenceStateTable&) = delete;
    OnlineSequenceStateTable& operator=(const OnlineSequenceStateTable&) = delete;
    ~OnlineSequenceStateTable() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_online_state_table_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeOnlineStateTableHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeOnlineStateTableHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<OnlineSequenceStateTable> create(
        const PagedStatePool& pool
    ) noexcept {
        SynopServeOnlineStateTableHandle* raw = nullptr;
        const SynopStatus st = synop_serve_online_state_table_new(pool.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return OnlineSequenceStateTable(raw);
    }

    [[nodiscard]] Expected<void> register_sequence(
        uint64_t req_id,
        uint64_t seq_id,
        const Tensor& state_tensor,
        uint64_t seq_pos = 0
    ) const noexcept {
        const SynopStatus st = synop_serve_online_state_table_register(
            handle_, req_id, seq_id, state_tensor.raw_handle(), seq_pos
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> remove_sequence(uint64_t seq_id) const noexcept {
        const SynopStatus st = synop_serve_online_state_table_remove(handle_, seq_id);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

private:
    SynopServeOnlineStateTableHandle* handle_;
};
static_assert(
    sizeof(OnlineSequenceStateTable) == sizeof(void*),
    "OnlineSequenceStateTable must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServePreemptionCoordHandle`.
class PreemptionCoordinator {
public:
    PreemptionCoordinator() noexcept : handle_(nullptr) {}
    explicit PreemptionCoordinator(SynopServePreemptionCoordHandle* raw) noexcept : handle_(raw) {}
    PreemptionCoordinator(PreemptionCoordinator&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    PreemptionCoordinator& operator=(PreemptionCoordinator&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    PreemptionCoordinator(const PreemptionCoordinator&) = delete;
    PreemptionCoordinator& operator=(const PreemptionCoordinator&) = delete;
    ~PreemptionCoordinator() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_preemption_coord_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServePreemptionCoordHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServePreemptionCoordHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<PreemptionCoordinator> create(
        PreemptionPolicy policy = PreemptionPolicy::AdaptiveRecomputeOrSwap,
        uint32_t swap_recompute_token_threshold = 512,
        uint32_t watermark_pages = 4
    ) noexcept {
        SynopServePreemptionCoordHandle* raw = nullptr;
        const SynopStatus st = synop_serve_preemption_coord_new(
            static_cast<uint32_t>(policy), swap_recompute_token_threshold, watermark_pages, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PreemptionCoordinator(raw);
    }

    [[nodiscard]] Expected<PreemptionPlan> plan_preemptions(
        std::span<const SynopServePreemptionCandidate> candidates,
        uint32_t deficit_pages,
        uint32_t host_swap_pages_avail
    ) const {
        size_t count = 0;
        uint32_t reclaimed = 0;
        SynopStatus st = synop_serve_preemption_plan(
            handle_,
            candidates.data(),
            candidates.size(),
            deficit_pages,
            host_swap_pages_avail,
            nullptr,
            0,
            &count,
            &reclaimed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        PreemptionPlan plan{};
        plan.reclaimed_pages = reclaimed;
        plan.actions.resize(count);
        if (count > 0) {
            st = synop_serve_preemption_plan(
                handle_,
                candidates.data(),
                candidates.size(),
                deficit_pages,
                host_swap_pages_avail,
                plan.actions.data(),
                plan.actions.size(),
                &count,
                &plan.reclaimed_pages
            );
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
            plan.actions.resize(count);
        }
        return plan;
    }

private:
    SynopServePreemptionCoordHandle* handle_;
};
static_assert(sizeof(PreemptionCoordinator) == sizeof(void*), "PreemptionCoordinator must be 8B");

// ============================================================================
// 5. Lock-Free Telemetry RAII Handles
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopServeHdrHistogramHandle`.
class LockFreeHdrHistogram {
public:
    LockFreeHdrHistogram() noexcept : handle_(nullptr) {}
    explicit LockFreeHdrHistogram(SynopServeHdrHistogramHandle* raw) noexcept : handle_(raw) {}
    LockFreeHdrHistogram(LockFreeHdrHistogram&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    LockFreeHdrHistogram& operator=(LockFreeHdrHistogram&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    LockFreeHdrHistogram(const LockFreeHdrHistogram&) = delete;
    LockFreeHdrHistogram& operator=(const LockFreeHdrHistogram&) = delete;
    ~LockFreeHdrHistogram() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_hdr_histogram_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeHdrHistogramHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeHdrHistogramHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<LockFreeHdrHistogram> create() noexcept {
        SynopServeHdrHistogramHandle* raw = nullptr;
        const SynopStatus st = synop_serve_hdr_histogram_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return LockFreeHdrHistogram(raw);
    }

    [[nodiscard]] Expected<void> record_us(uint64_t latency_us) const noexcept {
        const SynopStatus st = synop_serve_hdr_histogram_record_us(handle_, latency_us);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<HdrHistogramSummary> summary() const noexcept {
        HdrHistogramSummary out{};
        const SynopStatus st = synop_serve_hdr_histogram_summary(
            handle_, &out.count, &out.mean_us, &out.min_max
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<uint64_t> percentile_us(double quantile) const noexcept {
        uint64_t us = 0;
        const SynopStatus st = synop_serve_hdr_histogram_percentile_us(handle_, quantile, &us);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return us;
    }

private:
    SynopServeHdrHistogramHandle* handle_;
};
static_assert(sizeof(LockFreeHdrHistogram) == sizeof(void*), "LockFreeHdrHistogram must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServeTelemetrySidecarHandle`.
class LiveTelemetrySidecar {
public:
    LiveTelemetrySidecar() noexcept : handle_(nullptr) {}
    explicit LiveTelemetrySidecar(SynopServeTelemetrySidecarHandle* raw) noexcept : handle_(raw) {}
    LiveTelemetrySidecar(LiveTelemetrySidecar&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    LiveTelemetrySidecar& operator=(LiveTelemetrySidecar&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    LiveTelemetrySidecar(const LiveTelemetrySidecar&) = delete;
    LiveTelemetrySidecar& operator=(const LiveTelemetrySidecar&) = delete;
    ~LiveTelemetrySidecar() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_telemetry_sidecar_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeTelemetrySidecarHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeTelemetrySidecarHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<LiveTelemetrySidecar> create(
        uint64_t seed = 42,
        uint32_t sampling_rate_ppm = 1000000
    ) noexcept {
        SynopServeTelemetrySidecarHandle* raw = nullptr;
        const SynopStatus st =
            synop_serve_telemetry_sidecar_new(seed, sampling_rate_ppm, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return LiveTelemetrySidecar(raw);
    }

    [[nodiscard]] Expected<void> record_latencies(
        uint64_t ttft_us,
        uint64_t tpot_us,
        uint64_t queue_wait_us
    ) const noexcept {
        const SynopStatus st = synop_serve_telemetry_sidecar_record_latencies(
            handle_, ttft_us, tpot_us, queue_wait_us
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> record_counters(
        uint32_t kv_used,
        uint32_t kv_total,
        uint64_t prefix_hit,
        uint64_t prefix_total,
        uint64_t spec_accepted,
        uint64_t spec_proposed
    ) const noexcept {
        const SynopStatus st = synop_serve_telemetry_sidecar_record_counters(
            handle_, kv_used, kv_total, prefix_hit, prefix_total, spec_accepted, spec_proposed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<SynopServeSloSnapshot> snapshot() const noexcept {
        SynopServeSloSnapshot out{};
        const SynopStatus st = synop_serve_telemetry_sidecar_snapshot(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopServeTelemetrySidecarHandle* handle_;
};
static_assert(sizeof(LiveTelemetrySidecar) == sizeof(void*), "LiveTelemetrySidecar must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServeTelemetryRingHandle`.
class BoundedTelemetryRing {
public:
    BoundedTelemetryRing() noexcept : handle_(nullptr) {}
    explicit BoundedTelemetryRing(SynopServeTelemetryRingHandle* raw) noexcept : handle_(raw) {}
    BoundedTelemetryRing(BoundedTelemetryRing&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    BoundedTelemetryRing& operator=(BoundedTelemetryRing&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    BoundedTelemetryRing(const BoundedTelemetryRing&) = delete;
    BoundedTelemetryRing& operator=(const BoundedTelemetryRing&) = delete;
    ~BoundedTelemetryRing() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_telemetry_ring_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeTelemetryRingHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeTelemetryRingHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<BoundedTelemetryRing> create(
        uint32_t capacity_pow2 = 256
    ) noexcept {
        SynopServeTelemetryRingHandle* raw = nullptr;
        const SynopStatus st = synop_serve_telemetry_ring_new(capacity_pow2, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return BoundedTelemetryRing(raw);
    }

    [[nodiscard]] Expected<bool> try_push(
        const SynopServeKvLayerTelemetryRec& rec,
        uint64_t current_iter = 0
    ) const noexcept {
        bool pushed = false;
        const SynopStatus st =
            synop_serve_telemetry_ring_try_push(handle_, &rec, current_iter, &pushed);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return pushed;
    }

    [[nodiscard]] Expected<std::vector<SynopServeKvLayerTelemetryRec>> drain_batch(
        uint32_t max_batch
    ) const {
        std::vector<SynopServeKvLayerTelemetryRec> out(max_batch);
        size_t count = 0;
        const SynopStatus st = synop_serve_telemetry_ring_drain_batch(
            handle_, max_batch, out.data(), out.size(), &count
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(count);
        return out;
    }

    [[nodiscard]] Expected<TelemetryRingStats> stats() const noexcept {
        TelemetryRingStats out{};
        const SynopStatus st = synop_serve_telemetry_ring_stats(
            handle_, &out.enqueued, &out.dropped, &out.last_drop_iter
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopServeTelemetryRingHandle* handle_;
};
static_assert(sizeof(BoundedTelemetryRing) == sizeof(void*), "BoundedTelemetryRing must be 8B");

// ============================================================================
// 6. Disaggregated P/D KV Transfer, Frame Transport, RecSys Hook & Frontier Bridge
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopServeInProcessTransferBackendHandle`.
class InProcessKvTransferBackend {
public:
    InProcessKvTransferBackend() noexcept : handle_(nullptr) {}
    explicit InProcessKvTransferBackend(SynopServeInProcessTransferBackendHandle* raw) noexcept
        : handle_(raw) {}
    InProcessKvTransferBackend(InProcessKvTransferBackend&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    InProcessKvTransferBackend& operator=(InProcessKvTransferBackend&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    InProcessKvTransferBackend(const InProcessKvTransferBackend&) = delete;
    InProcessKvTransferBackend& operator=(const InProcessKvTransferBackend&) = delete;
    ~InProcessKvTransferBackend() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_inprocess_transfer_backend_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeInProcessTransferBackendHandle* raw_handle() noexcept {
        return handle_;
    }
    [[nodiscard]] const SynopServeInProcessTransferBackendHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<InProcessKvTransferBackend> create(
        const PagedKvPool& src_pool
    ) noexcept {
        SynopServeInProcessTransferBackendHandle* raw = nullptr;
        const SynopStatus st =
            synop_serve_inprocess_transfer_backend_new(src_pool.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return InProcessKvTransferBackend(raw);
    }

    [[nodiscard]] Expected<void> register_peer_pool(
        uint32_t peer_id,
        const PagedKvPool& peer_pool
    ) const noexcept {
        const SynopStatus st = synop_serve_inprocess_transfer_backend_register_peer(
            handle_, peer_id, peer_pool.raw_handle()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

private:
    SynopServeInProcessTransferBackendHandle* handle_;
};
static_assert(
    sizeof(InProcessKvTransferBackend) == sizeof(void*),
    "InProcessKvTransferBackend must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServeDisaggPortHandle`.
class DisaggregatedKvTransferPort {
public:
    DisaggregatedKvTransferPort() noexcept : handle_(nullptr) {}
    explicit DisaggregatedKvTransferPort(SynopServeDisaggPortHandle* raw) noexcept
        : handle_(raw) {}
    DisaggregatedKvTransferPort(DisaggregatedKvTransferPort&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    DisaggregatedKvTransferPort& operator=(DisaggregatedKvTransferPort&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    DisaggregatedKvTransferPort(const DisaggregatedKvTransferPort&) = delete;
    DisaggregatedKvTransferPort& operator=(const DisaggregatedKvTransferPort&) = delete;
    ~DisaggregatedKvTransferPort() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_disagg_port_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeDisaggPortHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeDisaggPortHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<DisaggregatedKvTransferPort> create(
        const SynopServeDisaggConfig& config,
        const KvCacheManager& kv_manager,
        const ContinuousBatchScheduler& scheduler,
        const InProcessKvTransferBackend& backend,
        const LiveTelemetrySidecar* telemetry = nullptr
    ) noexcept {
        SynopServeDisaggPortHandle* raw = nullptr;
        const SynopStatus st = synop_serve_disagg_port_new(
            &config,
            kv_manager.raw_handle(),
            scheduler.raw_handle(),
            backend.raw_handle(),
            telemetry != nullptr ? telemetry->raw_handle() : nullptr,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return DisaggregatedKvTransferPort(raw);
    }

    [[nodiscard]] Expected<DisaggRole> role() const noexcept {
        uint32_t tag = 0;
        const SynopStatus st = synop_serve_disagg_port_role(handle_, &tag);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return static_cast<DisaggRole>(tag);
    }

private:
    SynopServeDisaggPortHandle* handle_;
};
static_assert(
    sizeof(DisaggregatedKvTransferPort) == sizeof(void*),
    "DisaggregatedKvTransferPort must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServeFrameTransportHandle`.
class InMemoryFrameTransport {
public:
    InMemoryFrameTransport() noexcept : handle_(nullptr) {}
    explicit InMemoryFrameTransport(SynopServeFrameTransportHandle* raw) noexcept : handle_(raw) {}
    InMemoryFrameTransport(InMemoryFrameTransport&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    InMemoryFrameTransport& operator=(InMemoryFrameTransport&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    InMemoryFrameTransport(const InMemoryFrameTransport&) = delete;
    InMemoryFrameTransport& operator=(const InMemoryFrameTransport&) = delete;
    ~InMemoryFrameTransport() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_frame_transport_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeFrameTransportHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeFrameTransportHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<InMemoryFrameTransport> create() noexcept {
        SynopServeFrameTransportHandle* raw = nullptr;
        const SynopStatus st = synop_serve_frame_transport_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return InMemoryFrameTransport(raw);
    }

    [[nodiscard]] Expected<void> inject_token_frame(
        uint64_t req_id,
        uint32_t token_id,
        uint32_t seq_pos,
        std::optional<float> logprob = std::nullopt,
        bool is_final = false
    ) const noexcept {
        const SynopStatus st = synop_serve_frame_transport_inject_token(
            handle_, req_id, token_id, seq_pos, logprob.has_value(), logprob.value_or(0.0f),
            is_final
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> push_outbound_token_frame(
        uint64_t req_id,
        uint32_t token_id,
        uint32_t seq_pos,
        std::optional<float> logprob = std::nullopt,
        bool is_final = false
    ) const noexcept {
        const SynopStatus st = synop_serve_frame_transport_push_outbound(
            handle_, req_id, token_id, seq_pos, logprob.has_value(), logprob.value_or(0.0f),
            is_final
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<std::vector<SynopServeTokenStreamFrame>> drain_outbound(
        size_t max_frames = 64
    ) const {
        std::vector<SynopServeTokenStreamFrame> out(max_frames);
        size_t count = 0;
        const SynopStatus st = synop_serve_frame_transport_drain_outbound(
            handle_, out.data(), out.size(), &count
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(count < max_frames ? count : max_frames);
        return out;
    }

private:
    SynopServeFrameTransportHandle* handle_;
};
static_assert(
    sizeof(InMemoryFrameTransport) == sizeof(void*),
    "InMemoryFrameTransport must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServeRecSysHookHandle`.
class OnlineSubgraphRecSysHook {
public:
    OnlineSubgraphRecSysHook() noexcept : handle_(nullptr) {}
    explicit OnlineSubgraphRecSysHook(SynopServeRecSysHookHandle* raw) noexcept : handle_(raw) {}
    OnlineSubgraphRecSysHook(OnlineSubgraphRecSysHook&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    OnlineSubgraphRecSysHook& operator=(OnlineSubgraphRecSysHook&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    OnlineSubgraphRecSysHook(const OnlineSubgraphRecSysHook&) = delete;
    OnlineSubgraphRecSysHook& operator=(const OnlineSubgraphRecSysHook&) = delete;
    ~OnlineSubgraphRecSysHook() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_recsys_hook_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeRecSysHookHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeRecSysHookHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<OnlineSubgraphRecSysHook> create() noexcept {
        SynopServeRecSysHookHandle* raw = nullptr;
        const SynopStatus st = synop_serve_recsys_hook_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return OnlineSubgraphRecSysHook(raw);
    }

    [[nodiscard]] Expected<bool> is_cpu() const noexcept {
        bool v = false;
        const SynopStatus st = synop_serve_recsys_hook_is_cpu(handle_, &v);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return v;
    }

private:
    SynopServeRecSysHookHandle* handle_;
};
static_assert(
    sizeof(OnlineSubgraphRecSysHook) == sizeof(void*),
    "OnlineSubgraphRecSysHook must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServeFrontierBridgeHandle`.
class FrontierSpeculativeBridge {
public:
    FrontierSpeculativeBridge() noexcept : handle_(nullptr) {}
    explicit FrontierSpeculativeBridge(SynopServeFrontierBridgeHandle* raw) noexcept
        : handle_(raw) {}
    FrontierSpeculativeBridge(FrontierSpeculativeBridge&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    FrontierSpeculativeBridge& operator=(FrontierSpeculativeBridge&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    FrontierSpeculativeBridge(const FrontierSpeculativeBridge&) = delete;
    FrontierSpeculativeBridge& operator=(const FrontierSpeculativeBridge&) = delete;
    ~FrontierSpeculativeBridge() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_frontier_bridge_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeFrontierBridgeHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeFrontierBridgeHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<FrontierSpeculativeBridge> create_mtp(
        uint32_t d_model,
        uint32_t vocab_size,
        uint32_t num_depths = 2,
        uint32_t verify_len = 2,
        uint64_t seed = 42
    ) noexcept {
        SynopServeFrontierBridgeHandle* raw = nullptr;
        const SynopStatus st = synop_serve_frontier_bridge_new_mtp(
            d_model, vocab_size, num_depths, verify_len, seed, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return FrontierSpeculativeBridge(raw);
    }

    [[nodiscard]] Expected<std::string> strategy_descriptor() const {
        size_t len = 0;
        SynopStatus st = synop_serve_frontier_bridge_strategy(handle_, nullptr, 0, &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::string out(len + 1, '\0');
        st = synop_serve_frontier_bridge_strategy(handle_, out.data(), out.size(), &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(len);
        return out;
    }

private:
    SynopServeFrontierBridgeHandle* handle_;
};
static_assert(
    sizeof(FrontierSpeculativeBridge) == sizeof(void*),
    "FrontierSpeculativeBridge must be 8B"
);

// ============================================================================
// 7. Runtime Bundle, Hot-Swap, Multi-LoRA, Speculative, Pipelines & ServingEngine
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopServeRuntimeBundleHandle`.
class ServingRuntimeBundle {
public:
    ServingRuntimeBundle() noexcept : handle_(nullptr) {}
    explicit ServingRuntimeBundle(SynopServeRuntimeBundleHandle* raw) noexcept : handle_(raw) {}
    ServingRuntimeBundle(ServingRuntimeBundle&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ServingRuntimeBundle& operator=(ServingRuntimeBundle&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    ServingRuntimeBundle(const ServingRuntimeBundle&) = delete;
    ServingRuntimeBundle& operator=(const ServingRuntimeBundle&) = delete;
    ~ServingRuntimeBundle() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_runtime_bundle_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeRuntimeBundleHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeRuntimeBundleHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ServingRuntimeBundle> from_hf_json(
        std::string_view config_json,
        uint64_t seed = 42,
        uint32_t max_resident_adapters = 64
    ) {
        std::string j(config_json);
        SynopServeRuntimeBundleHandle* raw = nullptr;
        const SynopStatus st = synop_serve_runtime_bundle_from_json(
            j.c_str(), seed, max_resident_adapters, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ServingRuntimeBundle(raw);
    }

private:
    SynopServeRuntimeBundleHandle* handle_;
};
static_assert(sizeof(ServingRuntimeBundle) == sizeof(void*), "ServingRuntimeBundle must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServeWeightHotSwapHandle`.
class WeightHotSwapCoordinator {
public:
    WeightHotSwapCoordinator() noexcept : handle_(nullptr) {}
    explicit WeightHotSwapCoordinator(SynopServeWeightHotSwapHandle* raw) noexcept
        : handle_(raw) {}
    WeightHotSwapCoordinator(WeightHotSwapCoordinator&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    WeightHotSwapCoordinator& operator=(WeightHotSwapCoordinator&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    WeightHotSwapCoordinator(const WeightHotSwapCoordinator&) = delete;
    WeightHotSwapCoordinator& operator=(const WeightHotSwapCoordinator&) = delete;
    ~WeightHotSwapCoordinator() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_weight_hotswap_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeWeightHotSwapHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeWeightHotSwapHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<WeightHotSwapCoordinator> create(
        const ServingRuntimeBundle& bundle,
        const LiveTelemetrySidecar* telemetry = nullptr
    ) noexcept {
        SynopServeWeightHotSwapHandle* raw = nullptr;
        const SynopStatus st = synop_serve_weight_hotswap_new(
            bundle.raw_handle(), telemetry != nullptr ? telemetry->raw_handle() : nullptr, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return WeightHotSwapCoordinator(raw);
    }

    [[nodiscard]] Expected<uint64_t> current_weight_gen() const noexcept {
        uint64_t gen = 0;
        const SynopStatus st = synop_serve_weight_hotswap_current_gen(handle_, &gen);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return gen;
    }

    [[nodiscard]] Expected<SynopServeWeightSwapReceipt> push_cutover(
        const ServingRuntimeBundle& bundle,
        std::optional<uint64_t> expected_prev_gen = std::nullopt
    ) const noexcept {
        SynopServeWeightSwapReceipt rec{};
        const SynopStatus st = synop_serve_weight_hotswap_push_cutover(
            handle_,
            bundle.raw_handle(),
            expected_prev_gen.has_value(),
            expected_prev_gen.value_or(0),
            &rec
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return rec;
    }

    [[nodiscard]] Expected<void> commit_cutover(uint64_t expected_active_gen) const noexcept {
        const SynopStatus st = synop_serve_weight_hotswap_commit(handle_, expected_active_gen);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<SynopServeWeightSwapReceipt> rollback_cutover() const noexcept {
        SynopServeWeightSwapReceipt rec{};
        const SynopStatus st = synop_serve_weight_hotswap_rollback(handle_, &rec);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return rec;
    }

private:
    SynopServeWeightHotSwapHandle* handle_;
};
static_assert(
    sizeof(WeightHotSwapCoordinator) == sizeof(void*),
    "WeightHotSwapCoordinator must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServeMultiLoraDispatcherHandle`.
class MultiLoraBatchDispatcher {
public:
    MultiLoraBatchDispatcher() noexcept : handle_(nullptr) {}
    explicit MultiLoraBatchDispatcher(SynopServeMultiLoraDispatcherHandle* raw) noexcept
        : handle_(raw) {}
    MultiLoraBatchDispatcher(MultiLoraBatchDispatcher&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    MultiLoraBatchDispatcher& operator=(MultiLoraBatchDispatcher&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    MultiLoraBatchDispatcher(const MultiLoraBatchDispatcher&) = delete;
    MultiLoraBatchDispatcher& operator=(const MultiLoraBatchDispatcher&) = delete;
    ~MultiLoraBatchDispatcher() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_multi_lora_dispatcher_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeMultiLoraDispatcherHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeMultiLoraDispatcherHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<MultiLoraBatchDispatcher> create(
        const ServingRuntimeBundle& bundle,
        uint32_t max_active_adapters_per_batch = 16,
        const LiveTelemetrySidecar* telemetry = nullptr
    ) noexcept {
        SynopServeMultiLoraDispatcherHandle* raw = nullptr;
        const SynopStatus st = synop_serve_multi_lora_dispatcher_new(
            bundle.raw_handle(),
            max_active_adapters_per_batch,
            telemetry != nullptr ? telemetry->raw_handle() : nullptr,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return MultiLoraBatchDispatcher(raw);
    }

    [[nodiscard]] Expected<uint32_t> adapter_count() const noexcept {
        uint32_t count = 0;
        const SynopStatus st = synop_serve_multi_lora_adapter_count(handle_, &count);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return count;
    }

private:
    SynopServeMultiLoraDispatcherHandle* handle_;
};
static_assert(
    sizeof(MultiLoraBatchDispatcher) == sizeof(void*),
    "MultiLoraBatchDispatcher must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServeSpeculativeCoordHandle`.
class SpeculativeDecodeCoordinator {
public:
    SpeculativeDecodeCoordinator() noexcept : handle_(nullptr) {}
    explicit SpeculativeDecodeCoordinator(SynopServeSpeculativeCoordHandle* raw) noexcept
        : handle_(raw) {}
    SpeculativeDecodeCoordinator(SpeculativeDecodeCoordinator&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    SpeculativeDecodeCoordinator& operator=(SpeculativeDecodeCoordinator&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    SpeculativeDecodeCoordinator(const SpeculativeDecodeCoordinator&) = delete;
    SpeculativeDecodeCoordinator& operator=(const SpeculativeDecodeCoordinator&) = delete;
    ~SpeculativeDecodeCoordinator() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_speculative_coord_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeSpeculativeCoordHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeSpeculativeCoordHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<SpeculativeDecodeCoordinator> create(
        const ServingRuntimeBundle& bundle,
        const KvCacheManager& kv_manager,
        uint16_t max_draft_tokens = 4,
        uint32_t max_batch_candidates = 16,
        const PagedStatePool* state_pool = nullptr,
        const LiveTelemetrySidecar* telemetry = nullptr
    ) noexcept {
        SynopServeSpeculativeCoordHandle* raw = nullptr;
        const SynopStatus st = synop_serve_speculative_coord_new(
            bundle.raw_handle(),
            kv_manager.raw_handle(),
            max_draft_tokens,
            max_batch_candidates,
            state_pool != nullptr ? state_pool->raw_handle() : nullptr,
            telemetry != nullptr ? telemetry->raw_handle() : nullptr,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SpeculativeDecodeCoordinator(raw);
    }

    [[nodiscard]] Expected<bool> is_ready() const noexcept {
        bool ready = false;
        const SynopStatus st = synop_serve_speculative_coord_is_ready(handle_, &ready);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ready;
    }

private:
    SynopServeSpeculativeCoordHandle* handle_;
};
static_assert(
    sizeof(SpeculativeDecodeCoordinator) == sizeof(void*),
    "SpeculativeDecodeCoordinator must be 8B"
);

/// 8-byte move-only RAII wrapper around `SynopServePipelineRegistryHandle`.
class PipelineRegistry {
public:
    PipelineRegistry() noexcept : handle_(nullptr) {}
    explicit PipelineRegistry(SynopServePipelineRegistryHandle* raw) noexcept : handle_(raw) {}
    PipelineRegistry(PipelineRegistry&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    PipelineRegistry& operator=(PipelineRegistry&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    PipelineRegistry(const PipelineRegistry&) = delete;
    PipelineRegistry& operator=(const PipelineRegistry&) = delete;
    ~PipelineRegistry() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_pipeline_registry_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServePipelineRegistryHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServePipelineRegistryHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<PipelineRegistry> create() noexcept {
        SynopServePipelineRegistryHandle* raw = nullptr;
        const SynopStatus st = synop_serve_pipeline_registry_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PipelineRegistry(raw);
    }

    [[nodiscard]] Expected<uint32_t> route_count() const noexcept {
        uint32_t count = 0;
        const SynopStatus st = synop_serve_pipeline_registry_route_count(handle_, &count);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return count;
    }

    [[nodiscard]] Expected<std::optional<PipelineKind>> route_kind(std::string_view route) const {
        std::string r(route);
        bool found = false;
        uint32_t kind = 0;
        const SynopStatus st =
            synop_serve_pipeline_registry_route_kind(handle_, r.c_str(), &found, &kind);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        if (!found) {
            return std::optional<PipelineKind>{std::nullopt};
        }
        return std::optional<PipelineKind>{static_cast<PipelineKind>(kind)};
    }

    [[nodiscard]] Expected<void> register_autoregressive(
        std::string_view route,
        const ServingRuntimeBundle& bundle,
        const SynopServeSamplingParams& sampling,
        const StopCriteriaEvaluator& stop_eval,
        uint64_t seed = 42
    ) {
        std::string r(route);
        const SynopStatus st = synop_serve_pipeline_register_autoregressive(
            handle_, r.c_str(), bundle.raw_handle(), &sampling, stop_eval.raw_handle(), seed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> register_encoder(
        std::string_view route,
        const ServingRuntimeBundle& bundle,
        EncoderPoolingMode pooling = EncoderPoolingMode::MeanPool,
        bool l2_normalize = true
    ) {
        std::string r(route);
        const SynopStatus st = synop_serve_pipeline_register_encoder(
            handle_, r.c_str(), bundle.raw_handle(), static_cast<uint32_t>(pooling), l2_normalize
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> register_denoising_flow(
        std::string_view route,
        const ServingRuntimeBundle& bundle,
        int64_t dim0,
        int64_t dim1,
        int64_t dim2,
        uint32_t time_embed_dim = 16,
        float shift = 1.0f
    ) {
        std::string r(route);
        const SynopStatus st = synop_serve_pipeline_register_denoising_flow(
            handle_, r.c_str(), bundle.raw_handle(), dim0, dim1, dim2, time_embed_dim, shift
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> register_discrete_diffusion(
        std::string_view route,
        const ServingRuntimeBundle& bundle,
        uint32_t vocab_size,
        uint32_t d_model,
        uint32_t gen_len = 8,
        uint32_t tidar_block_len = 0,
        uint64_t seed = 42
    ) {
        std::string r(route);
        const SynopStatus st = synop_serve_pipeline_register_discrete_diffusion(
            handle_, r.c_str(), bundle.raw_handle(), vocab_size, d_model, gen_len, tidar_block_len,
            seed
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> register_world_rollout(
        std::string_view route,
        const ServingRuntimeBundle& bundle
    ) {
        std::string r(route);
        const SynopStatus st =
            synop_serve_pipeline_register_world_rollout(handle_, r.c_str(), bundle.raw_handle());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> register_realtime_control(
        std::string_view route,
        const ServingRuntimeBundle& bundle,
        std::span<const float> lower,
        std::span<const float> upper,
        float default_hz = 50.0f,
        uint32_t history_window = 4
    ) {
        if (lower.size() != upper.size()) {
            return ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG, "lower and upper action bounds must have equal length"
            );
        }
        std::string r(route);
        const SynopStatus st = synop_serve_pipeline_register_realtime_control(
            handle_,
            r.c_str(),
            bundle.raw_handle(),
            lower.data(),
            upper.data(),
            lower.size(),
            default_hz,
            history_window
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<PipelineExecutionResult> execute_tensor(
        std::string_view route,
        const Tensor& input_tensor,
        uint64_t req_id = 1,
        uint32_t max_steps = 2,
        size_t max_output_tokens = 64
    ) const {
        std::string r(route);
        PipelineExecutionResult res{};
        res.generated_tokens.resize(max_output_tokens);
        const SynopStatus st = synop_serve_pipeline_execute_tensor(
            handle_,
            r.c_str(),
            input_tensor.raw_handle(),
            req_id,
            max_steps,
            &res.info,
            res.generated_tokens.empty() ? nullptr : res.generated_tokens.data(),
            res.generated_tokens.size()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        const size_t n = res.info.generated_token_count < max_output_tokens
            ? static_cast<size_t>(res.info.generated_token_count)
            : max_output_tokens;
        res.generated_tokens.resize(n);
        return res;
    }

private:
    SynopServePipelineRegistryHandle* handle_;
};
static_assert(sizeof(PipelineRegistry) == sizeof(void*), "PipelineRegistry must be 8B");

/// 8-byte move-only RAII wrapper around `SynopServeEngineHandle`.
class ServingEngine {
public:
    ServingEngine() noexcept : handle_(nullptr) {}
    explicit ServingEngine(SynopServeEngineHandle* raw) noexcept : handle_(raw) {}
    ServingEngine(ServingEngine&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ServingEngine& operator=(ServingEngine&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    ServingEngine(const ServingEngine&) = delete;
    ServingEngine& operator=(const ServingEngine&) = delete;
    ~ServingEngine() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_serve_engine_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopServeEngineHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopServeEngineHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<ServingEngine> create(
        std::string_view model_id,
        const ServingRuntimeBundle& bundle,
        const KvCacheManager& kv_manager,
        const PrefixRadixCache& prefix_cache,
        const LiveTelemetrySidecar& telemetry,
        const AdmissionGovernanceController& governance,
        uint32_t max_queue_depth = 256
    ) {
        std::string id(model_id);
        SynopServeEngineHandle* raw = nullptr;
        const SynopStatus st = synop_serve_engine_new(
            id.c_str(),
            bundle.raw_handle(),
            kv_manager.raw_handle(),
            prefix_cache.raw_handle(),
            telemetry.raw_handle(),
            governance.raw_handle(),
            max_queue_depth,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ServingEngine(raw);
    }

    [[nodiscard]] Expected<std::string> model_id() const {
        size_t len = 0;
        SynopStatus st = synop_serve_engine_model_id(handle_, nullptr, 0, &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::string out(len + 1, '\0');
        st = synop_serve_engine_model_id(handle_, out.data(), out.size(), &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(len);
        return out;
    }

    [[nodiscard]] Expected<uint64_t> active_weight_generation() const noexcept {
        uint64_t gen = 0;
        const SynopStatus st = synop_serve_engine_active_weight_gen(handle_, &gen);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return gen;
    }

    [[nodiscard]] Expected<SynopServeSloSnapshot> slo_snapshot() const noexcept {
        SynopServeSloSnapshot out{};
        const SynopStatus st = synop_serve_engine_slo_snapshot(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<bool> graceful_drain(uint64_t timeout_ms = 500) const noexcept {
        bool drained = false;
        const SynopStatus st = synop_serve_engine_graceful_drain(handle_, timeout_ms, &drained);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return drained;
    }

private:
    SynopServeEngineHandle* handle_;
};
static_assert(sizeof(ServingEngine) == sizeof(void*), "ServingEngine must be 8B");

// ============================================================================
// 8. Calibrated Decision Scoring, Statistical Calibration & Escalation Gate
// ============================================================================

[[nodiscard]] inline Expected<DecisionCandidateResult> score_decision_candidates(
    std::span<const double> raw_log_scores,
    double temperature = 1.0,
    std::span<const double> ordinal_levels = {}
) {
    const double* levels_ptr = nullptr;
    if (!ordinal_levels.empty()) {
        if (ordinal_levels.size() != raw_log_scores.size()) {
            return ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "ordinal_levels length must match raw_log_scores length"
            );
        }
        levels_ptr = ordinal_levels.data();
    }
    DecisionCandidateResult res{};
    res.probs.resize(raw_log_scores.size(), 0.0);
    const SynopStatus st = synop_serve_score_decision_candidates(
        raw_log_scores.data(),
        raw_log_scores.size(),
        temperature,
        levels_ptr,
        res.probs.data(),
        &res.summary
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<SynopServeCalibrationMetrics> compute_calibration_metrics(
    std::span<const double> probs_flat,
    size_t num_samples,
    size_t num_classes,
    std::span<const size_t> targets,
    size_t num_bins = 10
) noexcept {
    if (targets.size() != num_samples) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "targets length must equal num_samples"
        );
    }
    if (num_classes == 0 || probs_flat.size() / num_classes != num_samples ||
        probs_flat.size() % num_classes != 0) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "probs_flat length must equal num_samples * num_classes"
        );
    }
    SynopServeCalibrationMetrics out{};
    const SynopStatus st = synop_serve_compute_calibration_metrics(
        probs_flat.data(),
        num_samples,
        num_classes,
        targets.data(),
        num_bins,
        &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<double> fit_temperature_newton(
    std::span<const double> logits_flat,
    size_t num_samples,
    size_t num_classes,
    std::span<const size_t> targets,
    size_t max_iters = 64
) noexcept {
    if (targets.size() != num_samples) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "targets length must equal num_samples"
        );
    }
    if (num_classes == 0 || logits_flat.size() / num_classes != num_samples ||
        logits_flat.size() % num_classes != 0) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "logits_flat length must equal num_samples * num_classes"
        );
    }
    double temperature = 1.0;
    const SynopStatus st = synop_serve_fit_temperature_newton(
        logits_flat.data(),
        num_samples,
        num_classes,
        targets.data(),
        max_iters,
        &temperature
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return temperature;
}

[[nodiscard]] inline Expected<SynopServeEscalationResult> evaluate_escalation_gate(
    std::span<const double> probs,
    double min_confidence = 0.70,
    double min_margin = 0.15,
    double max_normalized_entropy = 0.65
) noexcept {
    SynopServeEscalationResult out{};
    const SynopStatus st = synop_serve_evaluate_escalation_gate(
        probs.data(),
        probs.size(),
        min_confidence,
        min_margin,
        max_normalized_entropy,
        &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

// ============================================================================
// 9. Recurrent / Elastic-Depth KV-Cache Slot Policy
// ============================================================================

[[nodiscard]] inline Expected<size_t> recurrent_kv_effective_slots(
    RecurrentKvCacheMode mode,
    size_t max_loops
) noexcept {
    size_t slots = 0;
    const SynopStatus st = synop_serve_recurrent_kv_effective_slots(
        static_cast<uint32_t>(mode), max_loops, &slots
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return slots;
}

// ============================================================================
// 10. SubCubic-LLM (arXiv:2612.40290) Dyadic Weight Input-Sum Eviction Order
// ============================================================================

[[nodiscard]] inline Expected<std::vector<size_t>> subcubic_dyadic_eviction_order(
    size_t num_groups
) {
    std::vector<size_t> order(num_groups, 0u);
    size_t out_len = 0u;
    const SynopStatus st = synop_subcubic_dyadic_eviction_order(
        num_groups,
        order.empty() ? nullptr : order.data(),
        order.size(),
        &out_len
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    order.resize(out_len);
    return order;
}

} // namespace synop::serve

#endif // SYNOP_SERVE_HPP_
