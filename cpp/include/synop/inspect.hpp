#pragma once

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
#include "synop/synop_c_inspect.h"
#include "synop/tensor.hpp"

namespace synop::inspect {

namespace detail {

[[nodiscard]] inline std::string_view fixed_cstr_view(
    const char* buf,
    size_t cap
) noexcept {
    if (buf == nullptr || cap == 0) {
        return {};
    }
    const void* nul = std::memchr(buf, '\0', cap);
    const size_t len = nul != nullptr
        ? static_cast<size_t>(static_cast<const char*>(nul) - buf)
        : cap;
    return std::string_view(buf, len);
}

} // namespace detail

// ============================================================================
// Fixed-Buffer POD String-View Helpers
// ============================================================================

[[nodiscard]] inline std::string_view recommended_format_view(
    const SynopQuantPathRecInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.recommended_format, sizeof(info.recommended_format));
}

[[nodiscard]] inline std::string_view plugin_name_view(
    const SynopPluginSummaryInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.name, sizeof(info.name));
}

[[nodiscard]] inline std::string_view plugin_description_view(
    const SynopPluginSummaryInfo& info
) noexcept {
    return detail::fixed_cstr_view(info.description, sizeof(info.description));
}

// ============================================================================
// 1. Non-Finite Scanner & Parameter Geometry
// ============================================================================

[[nodiscard]] inline Expected<SynopNonFiniteCounts> scan_non_finite(const Tensor& tensor) noexcept {
    SynopNonFiniteCounts out{};
    const SynopStatus st = synop_inspect_scan_non_finite(tensor.raw_handle(), &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<SynopParamSpectralInfo> analyze_param_spectral(
    const Tensor& weight,
    uint32_t path_id = 0,
    uint64_t seed = 42
) noexcept {
    SynopParamSpectralInfo out{};
    const SynopStatus st =
        synop_inspect_analyze_param_spectral(weight.raw_handle(), path_id, seed, &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<SynopParamDistributionInfo> analyze_param_distribution(
    const Tensor& weight,
    uint32_t path_id = 0,
    uint64_t seed = 42
) noexcept {
    SynopParamDistributionInfo out{};
    const SynopStatus st =
        synop_inspect_analyze_param_distribution(weight.raw_handle(), path_id, seed, &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

struct ParamDeltaReport {
    SynopParamDeltaInfo info;
    std::vector<double> principal_angles_rad;
};

[[nodiscard]] inline Expected<ParamDeltaReport> analyze_param_delta(
    const Tensor& weight_a,
    const Tensor& weight_b,
    uint32_t path_id = 0,
    uint64_t step_a = 0,
    uint64_t step_b = 1,
    uint64_t seed = 42
) {
    SynopParamDeltaInfo info{};
    std::vector<double> angles(16, 0.0);
    SynopStatus st = synop_inspect_analyze_param_delta(
        weight_a.raw_handle(),
        weight_b.raw_handle(),
        path_id,
        step_a,
        step_b,
        seed,
        &info,
        angles.data(),
        angles.size()
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    if (info.angle_count > angles.size()) {
        angles.resize(info.angle_count, 0.0);
        st = synop_inspect_analyze_param_delta(
            weight_a.raw_handle(),
            weight_b.raw_handle(),
            path_id,
            step_a,
            step_b,
            seed,
            &info,
            angles.data(),
            angles.size()
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    }
    angles.resize(info.angle_count);
    return ParamDeltaReport{info, std::move(angles)};
}

// ============================================================================
// 2. Hessian Eigenspectrum & Representation Similarity
// ============================================================================

struct HessianSpectrumResult {
    SynopHessianSpectrumInfo info;
    std::vector<double> top_eigenvalues;
};

[[nodiscard]] inline Expected<HessianSpectrumResult> analyze_hessian_matrix(
    const Tensor& hessian_matrix,
    size_t top_k = 2,
    size_t trace_samples = 8,
    uint64_t seed = 42
) {
    SynopHessianSpectrumInfo info{};
    std::vector<double> eigs(top_k > 0 ? top_k : 1, 0.0);
    SynopStatus st = synop_inspect_analyze_hessian_matrix(
        hessian_matrix.raw_handle(), top_k, trace_samples, seed, &info, eigs.data(), eigs.size()
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    if (info.eigenvalue_count > eigs.size()) {
        eigs.resize(info.eigenvalue_count, 0.0);
        st = synop_inspect_analyze_hessian_matrix(
            hessian_matrix.raw_handle(), top_k, trace_samples, seed, &info, eigs.data(), eigs.size()
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    }
    eigs.resize(info.eigenvalue_count);
    return HessianSpectrumResult{info, std::move(eigs)};
}

[[nodiscard]] inline Expected<double> linear_cka(
    const Tensor& x,
    const Tensor& y,
    double eps_guard = 1e-12
) noexcept {
    double out = 0.0;
    const SynopStatus st =
        synop_inspect_linear_cka(x.raw_handle(), y.raw_handle(), eps_guard, &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<double> orthogonal_procrustes(
    const Tensor& x,
    const Tensor& y,
    double eps_guard = 1e-12
) noexcept {
    double out = 0.0;
    const SynopStatus st =
        synop_inspect_orthogonal_procrustes(x.raw_handle(), y.raw_handle(), eps_guard, &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

// ============================================================================
// 3. Activation Distribution Probe & SmoothQuant Channel Equalization
// ============================================================================

struct ChannelEqualizationResult {
    SynopChannelEqualizationInfo info;
    std::vector<float> channel_scales_f32;
};

/// 8-byte move-only RAII wrapper around `SynopActivationProbeHandle`.
class ActivationDistributionProbe {
public:
    ActivationDistributionProbe() noexcept : handle_(nullptr) {}
    explicit ActivationDistributionProbe(SynopActivationProbeHandle* raw) noexcept : handle_(raw) {}

    ActivationDistributionProbe(ActivationDistributionProbe&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ActivationDistributionProbe& operator=(ActivationDistributionProbe&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ActivationDistributionProbe(const ActivationDistributionProbe&) = delete;
    ActivationDistributionProbe& operator=(const ActivationDistributionProbe&) = delete;

    ~ActivationDistributionProbe() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_inspect_activation_probe_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopActivationProbeHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopActivationProbeHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<ActivationDistributionProbe> create(
        double outlier_sigma = 3.0,
        float migration_alpha = 0.5f,
        float eps_guard = 1e-5f
    ) noexcept {
        SynopActivationProbeHandle* raw = nullptr;
        const SynopStatus st = synop_inspect_activation_probe_new(
            outlier_sigma, migration_alpha, eps_guard, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ActivationDistributionProbe(raw);
    }

    [[nodiscard]] Expected<void> observe_activation(
        uint32_t path_id,
        const Tensor& activation
    ) const noexcept {
        const SynopStatus st =
            synop_inspect_activation_probe_observe(handle_, path_id, activation.raw_handle());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<SynopActivationStatsInfo> finalize_path(uint32_t path_id) const noexcept {
        SynopActivationStatsInfo out{};
        const SynopStatus st =
            synop_inspect_activation_probe_finalize_path(handle_, path_id, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<ChannelEqualizationResult> compute_channel_equalization(
        uint32_t path_id,
        const Tensor& weight
    ) const {
        SynopChannelEqualizationInfo info{};
        SynopStatus st = synop_inspect_activation_probe_channel_equalization(
            handle_, path_id, weight.raw_handle(), &info, nullptr, 0
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        std::vector<float> scales(info.scale_count, 0.0f);
        if (info.scale_count > 0) {
            st = synop_inspect_activation_probe_channel_equalization(
                handle_, path_id, weight.raw_handle(), &info, scales.data(), scales.size()
            );
            if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        }
        return ChannelEqualizationResult{info, std::move(scales)};
    }

private:
    SynopActivationProbeHandle* handle_;
};

static_assert(
    sizeof(ActivationDistributionProbe) == sizeof(void*),
    "synop::inspect::ActivationDistributionProbe must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 4. Gradient Conflict Barrier, Streaming SNR & GradTap
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopGradConflictAnalyzerHandle`.
class GradConflictAnalyzer {
public:
    GradConflictAnalyzer() noexcept : handle_(nullptr) {}
    explicit GradConflictAnalyzer(SynopGradConflictAnalyzerHandle* raw) noexcept : handle_(raw) {}

    GradConflictAnalyzer(GradConflictAnalyzer&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    GradConflictAnalyzer& operator=(GradConflictAnalyzer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GradConflictAnalyzer(const GradConflictAnalyzer&) = delete;
    GradConflictAnalyzer& operator=(const GradConflictAnalyzer&) = delete;

    ~GradConflictAnalyzer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_inspect_grad_conflict_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGradConflictAnalyzerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGradConflictAnalyzerHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<GradConflictAnalyzer> create(
        uint8_t stage_tag = SYNOP_GRAD_STAGE_POST_SYNC,
        double eps = 1e-12
    ) noexcept {
        SynopGradConflictAnalyzerHandle* raw = nullptr;
        const SynopStatus st = synop_inspect_grad_conflict_new(stage_tag, eps, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GradConflictAnalyzer(raw);
    }

    [[nodiscard]] Expected<void> submit_grad(
        uint64_t task_id,
        uint32_t path_id,
        const Tensor& grad,
        uint8_t stage_tag = SYNOP_GRAD_STAGE_POST_SYNC
    ) const noexcept {
        const SynopStatus st = synop_inspect_grad_conflict_submit(
            handle_, task_id, path_id, stage_tag, grad.raw_handle()
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<std::vector<SynopGradConflictInfo>> finalize_task(
        uint64_t task_id
    ) const {
        size_t count = 0;
        SynopStatus st = synop_inspect_grad_conflict_finalize_task(handle_, task_id, &count);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        std::vector<SynopGradConflictInfo> items(count);
        if (count > 0) {
            size_t actual = 0;
            st = synop_inspect_grad_conflict_copy_results(
                handle_, items.data(), items.size(), &actual
            );
            if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
            items.resize(actual);
        }
        return items;
    }

private:
    SynopGradConflictAnalyzerHandle* handle_;
};

static_assert(
    sizeof(GradConflictAnalyzer) == sizeof(void*),
    "synop::inspect::GradConflictAnalyzer must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopGradSnrAnalyzerHandle`.
class GradScaleAndSnrAnalyzer {
public:
    GradScaleAndSnrAnalyzer() noexcept : handle_(nullptr) {}
    explicit GradScaleAndSnrAnalyzer(SynopGradSnrAnalyzerHandle* raw) noexcept : handle_(raw) {}

    GradScaleAndSnrAnalyzer(GradScaleAndSnrAnalyzer&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    GradScaleAndSnrAnalyzer& operator=(GradScaleAndSnrAnalyzer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GradScaleAndSnrAnalyzer(const GradScaleAndSnrAnalyzer&) = delete;
    GradScaleAndSnrAnalyzer& operator=(const GradScaleAndSnrAnalyzer&) = delete;

    ~GradScaleAndSnrAnalyzer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_inspect_grad_snr_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGradSnrAnalyzerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGradSnrAnalyzerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GradScaleAndSnrAnalyzer> create(double eps = 1e-12) noexcept {
        SynopGradSnrAnalyzerHandle* raw = nullptr;
        const SynopStatus st = synop_inspect_grad_snr_new(eps, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GradScaleAndSnrAnalyzer(raw);
    }

    [[nodiscard]] Expected<void> observe_microbatch_grad(
        uint32_t path_id,
        const Tensor& grad
    ) const noexcept {
        const SynopStatus st =
            synop_inspect_grad_snr_observe(handle_, path_id, grad.raw_handle());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<SynopGradSnrInfo> finalize_path(
        uint32_t path_id,
        double param_l2_norm,
        double lr_hint
    ) const noexcept {
        SynopGradSnrInfo out{};
        const SynopStatus st = synop_inspect_grad_snr_finalize_path(
            handle_, path_id, param_l2_norm, lr_hint, &out
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

private:
    SynopGradSnrAnalyzerHandle* handle_;
};

static_assert(
    sizeof(GradScaleAndSnrAnalyzer) == sizeof(void*),
    "synop::inspect::GradScaleAndSnrAnalyzer must be an 8-byte zero-overhead RAII handle"
);

[[nodiscard]] inline Expected<SynopGradTapInfo> validate_grad_tap(
    const SynopGradTapInfo& tap
) noexcept {
    SynopGradTapInfo out{};
    const SynopStatus st = synop_inspect_grad_tap_validate(&tap, &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

// ============================================================================
// 5. N-Shadow Quantization Sensitivity Forensics
// ============================================================================

struct QuantRecommendationResult {
    SynopQuantRecommendationHeader header;
    std::vector<SynopQuantPathRecInfo> recommendations;
};

/// 8-byte move-only RAII wrapper around `SynopQuantForensicsHandle`.
class QuantSensitivityForensics {
public:
    QuantSensitivityForensics() noexcept : handle_(nullptr) {}
    explicit QuantSensitivityForensics(SynopQuantForensicsHandle* raw) noexcept : handle_(raw) {}

    QuantSensitivityForensics(QuantSensitivityForensics&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    QuantSensitivityForensics& operator=(QuantSensitivityForensics&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    QuantSensitivityForensics(const QuantSensitivityForensics&) = delete;
    QuantSensitivityForensics& operator=(const QuantSensitivityForensics&) = delete;

    ~QuantSensitivityForensics() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_inspect_quant_forensics_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopQuantForensicsHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopQuantForensicsHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<QuantSensitivityForensics> create(
        std::span<const std::string_view> candidate_schemes,
        std::string_view fallback_dtype = "bf16",
        float min_safe_sqnr_db = 20.0f
    ) {
        std::vector<std::string> owned;
        owned.reserve(candidate_schemes.size());
        std::vector<const char*> ptrs;
        ptrs.reserve(candidate_schemes.size());
        for (std::string_view s : candidate_schemes) {
            owned.emplace_back(s);
            ptrs.push_back(owned.back().c_str());
        }
        std::string fb(fallback_dtype);
        SynopQuantForensicsHandle* raw = nullptr;
        const SynopStatus st = synop_inspect_quant_forensics_new(
            ptrs.data(), ptrs.size(), fb.c_str(), min_safe_sqnr_db, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return QuantSensitivityForensics(raw);
    }

    [[nodiscard]] Expected<void> observe(
        uint32_t path_id,
        const Tensor& clean_tensor
    ) const noexcept {
        const SynopStatus st =
            synop_inspect_quant_forensics_observe(handle_, path_id, clean_tensor.raw_handle());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<std::optional<SynopLayerQuantMetricsInfo>> metrics_for(
        uint32_t path_id,
        std::string_view scheme
    ) const {
        std::string s(scheme);
        SynopLayerQuantMetricsInfo out{};
        bool found = false;
        const SynopStatus st = synop_inspect_quant_forensics_metrics_for(
            handle_, path_id, s.c_str(), &out, &found
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        if (!found) return std::optional<SynopLayerQuantMetricsInfo>{std::nullopt};
        return std::optional<SynopLayerQuantMetricsInfo>{out};
    }

    [[nodiscard]] Expected<QuantRecommendationResult> recommend_precision_map(
        std::optional<float> min_safe_sqnr_db = std::nullopt,
        uint64_t report_epoch = 1
    ) const {
        SynopQuantRecommendationHeader hdr{};
        SynopStatus st = synop_inspect_quant_forensics_recommend(
            handle_,
            min_safe_sqnr_db.has_value(),
            min_safe_sqnr_db.value_or(0.0f),
            report_epoch,
            &hdr,
            nullptr,
            0
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        std::vector<SynopQuantPathRecInfo> recs(hdr.recommendation_count);
        if (hdr.recommendation_count > 0) {
            st = synop_inspect_quant_forensics_recommend(
                handle_,
                min_safe_sqnr_db.has_value(),
                min_safe_sqnr_db.value_or(0.0f),
                report_epoch,
                &hdr,
                recs.data(),
                recs.size()
            );
            if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        }
        return QuantRecommendationResult{hdr, std::move(recs)};
    }

private:
    SynopQuantForensicsHandle* handle_;
};

static_assert(
    sizeof(QuantSensitivityForensics) == sizeof(void*),
    "synop::inspect::QuantSensitivityForensics must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 6. Domain Forensics (Attention / MoE / SNN)
// ============================================================================

[[nodiscard]] inline Expected<SynopAttentionForensicsInfo> analyze_attention_weights(
    const Tensor& attn_probs
) noexcept {
    SynopAttentionForensicsInfo out{};
    const SynopStatus st =
        synop_inspect_analyze_attention_weights(attn_probs.raw_handle(), &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<SynopMoeRoutingForensicsInfo> analyze_moe_routing(
    std::span<const uint64_t> expert_token_counts
) noexcept {
    SynopMoeRoutingForensicsInfo out{};
    const SynopStatus st = synop_inspect_analyze_moe_routing(
        expert_token_counts.data(), expert_token_counts.size(), &out
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<SynopSpikeForensicsInfo> analyze_spike_rates(
    const Tensor& spikes
) noexcept {
    SynopSpikeForensicsInfo out{};
    const SynopStatus st = synop_inspect_analyze_spike_rates(spikes.raw_handle(), &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<SynopLogitEntropyForensicsInfo> analyze_logit_entropy(
    const Tensor& logits,
    double overflow_logit_threshold = 80.0,
    double low_entropy_ratio_threshold = 0.02,
    double high_entropy_ratio_threshold = 0.98
) noexcept {
    SynopLogitEntropyForensicsInfo out{};
    const SynopStatus st = synop_inspect_analyze_logit_entropy(
        logits.raw_handle(),
        overflow_logit_threshold,
        low_entropy_ratio_threshold,
        high_entropy_ratio_threshold,
        &out
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

// ============================================================================
// 7. Online Welford, TelemetryCollector & InspectReport
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopOnlineWelfordHandle`.
class OnlineWelfordState {
public:
    OnlineWelfordState() noexcept : handle_(nullptr) {}
    explicit OnlineWelfordState(SynopOnlineWelfordHandle* raw) noexcept : handle_(raw) {}

    OnlineWelfordState(OnlineWelfordState&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    OnlineWelfordState& operator=(OnlineWelfordState&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    OnlineWelfordState(const OnlineWelfordState&) = delete;
    OnlineWelfordState& operator=(const OnlineWelfordState&) = delete;

    ~OnlineWelfordState() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_inspect_welford_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopOnlineWelfordHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopOnlineWelfordHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<OnlineWelfordState> create() noexcept {
        SynopOnlineWelfordHandle* raw = nullptr;
        const SynopStatus st = synop_inspect_welford_new(&raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return OnlineWelfordState(raw);
    }

    [[nodiscard]] Expected<void> update(std::span<const float> values) noexcept {
        const SynopStatus st =
            synop_inspect_welford_update_f32(handle_, values.data(), values.size());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<uint64_t> count() const noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_inspect_welford_count(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<double> mean() const noexcept {
        double out = 0.0;
        const SynopStatus st = synop_inspect_welford_mean(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<double> variance() const noexcept {
        double out = 0.0;
        const SynopStatus st = synop_inspect_welford_variance(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<double> std_dev() const noexcept {
        double out = 0.0;
        const SynopStatus st = synop_inspect_welford_std(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<double> l2_norm() const noexcept {
        double out = 0.0;
        const SynopStatus st = synop_inspect_welford_l2_norm(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<double> skewness() const noexcept {
        double out = 0.0;
        const SynopStatus st = synop_inspect_welford_skewness(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<double> excess_kurtosis() const noexcept {
        double out = 0.0;
        const SynopStatus st = synop_inspect_welford_excess_kurtosis(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

private:
    SynopOnlineWelfordHandle* handle_;
};

static_assert(
    sizeof(OnlineWelfordState) == sizeof(void*),
    "synop::inspect::OnlineWelfordState must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopTelemetryCollectorHandle`.
class TelemetryCollector {
public:
    TelemetryCollector() noexcept : handle_(nullptr) {}
    explicit TelemetryCollector(SynopTelemetryCollectorHandle* raw) noexcept : handle_(raw) {}

    TelemetryCollector(TelemetryCollector&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    TelemetryCollector& operator=(TelemetryCollector&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    TelemetryCollector(const TelemetryCollector&) = delete;
    TelemetryCollector& operator=(const TelemetryCollector&) = delete;

    ~TelemetryCollector() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_inspect_telemetry_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopTelemetryCollectorHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopTelemetryCollectorHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<TelemetryCollector> create(size_t max_samples = 256) noexcept {
        SynopTelemetryCollectorHandle* raw = nullptr;
        const SynopStatus st = synop_inspect_telemetry_new(max_samples, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TelemetryCollector(raw);
    }

    [[nodiscard]] Expected<void> record(
        uint64_t allocated_bytes,
        uint64_t peak_bytes,
        uint64_t kernel_launches,
        uint64_t elapsed_us
    ) const noexcept {
        const SynopStatus st = synop_inspect_telemetry_record(
            handle_, allocated_bytes, peak_bytes, kernel_launches, elapsed_us
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<uint64_t> max_peak_bytes() const noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_inspect_telemetry_max_peak_bytes(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<std::vector<SynopHwTelemetrySampleInfo>> snapshot() const {
        size_t count = 0;
        SynopStatus st = synop_inspect_telemetry_snapshot(handle_, nullptr, 0, &count);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        std::vector<SynopHwTelemetrySampleInfo> out(count);
        if (count > 0) {
            st = synop_inspect_telemetry_snapshot(handle_, out.data(), out.size(), &count);
            if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
            out.resize(count);
        }
        return out;
    }

private:
    SynopTelemetryCollectorHandle* handle_;
};

static_assert(
    sizeof(TelemetryCollector) == sizeof(void*),
    "synop::inspect::TelemetryCollector must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopInspectReportHandle`.
class InspectReport {
public:
    InspectReport() noexcept : handle_(nullptr) {}
    explicit InspectReport(SynopInspectReportHandle* raw) noexcept : handle_(raw) {}

    InspectReport(InspectReport&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    InspectReport& operator=(InspectReport&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    InspectReport(const InspectReport&) = delete;
    InspectReport& operator=(const InspectReport&) = delete;

    ~InspectReport() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_inspect_report_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopInspectReportHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopInspectReportHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<InspectReport> create(uint64_t step_index) noexcept {
        SynopInspectReportHandle* raw = nullptr;
        const SynopStatus st = synop_inspect_report_new(step_index, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return InspectReport(raw);
    }

    [[nodiscard]] Expected<void> push_finding(
        uint8_t severity_tag,
        uint32_t path_id,
        std::string_view message
    ) {
        std::string msg(message);
        const SynopStatus st =
            synop_inspect_report_push_finding(handle_, severity_tag, path_id, msg.c_str());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<bool> has_critical() const noexcept {
        bool out = false;
        const SynopStatus st = synop_inspect_report_has_critical(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<size_t> count_by_severity(uint8_t severity_tag) const noexcept {
        size_t out = 0;
        const SynopStatus st =
            synop_inspect_report_count_by_severity(handle_, severity_tag, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<std::string> format_warnings(uint8_t min_severity_tag = 1) const {
        size_t needed = 0;
        SynopStatus st =
            synop_inspect_report_format_warnings(handle_, min_severity_tag, nullptr, 0, &needed);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        if (needed == 0) return std::string{};
        std::string buf(needed + 1, '\0');
        st = synop_inspect_report_format_warnings(
            handle_, min_severity_tag, reinterpret_cast<uint8_t*>(buf.data()), buf.size(), &needed
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        buf.resize(needed);
        return buf;
    }

    [[nodiscard]] Expected<uint64_t> emit_warnings_stderr(uint8_t min_severity_tag = 1) const noexcept {
        uint64_t count = 0;
        const SynopStatus st =
            synop_inspect_report_emit_warnings_stderr(handle_, min_severity_tag, &count);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return count;
    }

private:
    SynopInspectReportHandle* handle_;
};

static_assert(
    sizeof(InspectReport) == sizeof(void*),
    "synop::inspect::InspectReport must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 8. ActiveSessionRegistry, ProbeSession, ProbeSessionStream & PluginRegistry
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopProbeSessionStreamHandle`.
class ProbeSessionStream {
public:
    ProbeSessionStream() noexcept : handle_(nullptr) {}
    explicit ProbeSessionStream(SynopProbeSessionStreamHandle* raw) noexcept : handle_(raw) {}

    ProbeSessionStream(ProbeSessionStream&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ProbeSessionStream& operator=(ProbeSessionStream&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ProbeSessionStream(const ProbeSessionStream&) = delete;
    ProbeSessionStream& operator=(const ProbeSessionStream&) = delete;

    ~ProbeSessionStream() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_inspect_stream_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopProbeSessionStreamHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopProbeSessionStreamHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] Expected<uint64_t> session_id() const noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_inspect_stream_session_id(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<bool> is_closed() const noexcept {
        bool out = false;
        const SynopStatus st = synop_inspect_stream_is_closed(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<uint64_t> active_signature_bits() const noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_inspect_stream_active_signature_bits(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<uint64_t> published_count() const noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_inspect_stream_published_count(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<uint64_t> dropped_count() const noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_inspect_stream_dropped_count(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<bool> publish_record(
        const SynopProbeStreamRecordInfo& rec
    ) const noexcept {
        bool accepted = false;
        const SynopStatus st = synop_inspect_stream_publish_record(handle_, &rec, &accepted);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return accepted;
    }

    [[nodiscard]] Expected<std::vector<SynopProbeStreamRecordInfo>> drain_records() const {
        size_t count = 0;
        SynopStatus st = synop_inspect_stream_drain_records(handle_, &count);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        std::vector<SynopProbeStreamRecordInfo> out(count);
        if (count > 0) {
            size_t actual = 0;
            st = synop_inspect_stream_copy_drained_records(
                handle_, out.data(), out.size(), &actual
            );
            if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
            out.resize(actual);
        }
        return out;
    }

private:
    SynopProbeSessionStreamHandle* handle_;
};

static_assert(
    sizeof(ProbeSessionStream) == sizeof(void*),
    "synop::inspect::ProbeSessionStream must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopProbeSessionHandle`.
class ProbeSession {
public:
    ProbeSession() noexcept : handle_(nullptr) {}
    explicit ProbeSession(SynopProbeSessionHandle* raw) noexcept : handle_(raw) {}

    ProbeSession(ProbeSession&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    ProbeSession& operator=(ProbeSession&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ProbeSession(const ProbeSession&) = delete;
    ProbeSession& operator=(const ProbeSession&) = delete;

    ~ProbeSession() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_inspect_session_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopProbeSessionHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopProbeSessionHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] Expected<uint64_t> session_id() const noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_inspect_session_id(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<uint64_t> active_signature_bits() const noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_inspect_session_active_signature_bits(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<ProbeSessionStream> stream() const noexcept {
        SynopProbeSessionStreamHandle* raw = nullptr;
        const SynopStatus st = synop_inspect_session_stream(handle_, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ProbeSessionStream(raw);
    }

    [[nodiscard]] Expected<uint64_t> detach() noexcept {
        uint64_t published = 0;
        const SynopStatus st = synop_inspect_session_detach(handle_, &published);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return published;
    }

private:
    SynopProbeSessionHandle* handle_;
};

static_assert(
    sizeof(ProbeSession) == sizeof(void*),
    "synop::inspect::ProbeSession must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopActiveSessionRegistryHandle`.
class ActiveSessionRegistry {
public:
    ActiveSessionRegistry() noexcept : handle_(nullptr) {}
    explicit ActiveSessionRegistry(SynopActiveSessionRegistryHandle* raw) noexcept : handle_(raw) {}

    ActiveSessionRegistry(ActiveSessionRegistry&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ActiveSessionRegistry& operator=(ActiveSessionRegistry&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ActiveSessionRegistry(const ActiveSessionRegistry&) = delete;
    ActiveSessionRegistry& operator=(const ActiveSessionRegistry&) = delete;

    ~ActiveSessionRegistry() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_inspect_registry_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopActiveSessionRegistryHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopActiveSessionRegistryHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ActiveSessionRegistry> create() noexcept {
        SynopActiveSessionRegistryHandle* raw = nullptr;
        const SynopStatus st = synop_inspect_registry_new(&raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ActiveSessionRegistry(raw);
    }

    [[nodiscard]] Expected<bool> is_detached() const noexcept {
        bool out = false;
        const SynopStatus st = synop_inspect_registry_is_detached(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<size_t> active_session_count() const noexcept {
        size_t out = 0;
        const SynopStatus st = synop_inspect_registry_active_session_count(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<ProbeSession> attach_global(
        uint64_t signature_bits = SYNOP_PROBE_SIG_FORWARD_TAP,
        std::span<const SynopProbeWeaveDirectiveInfo> directives = {},
        size_t max_records = 4096,
        size_t max_bytes = 67108864
    ) const noexcept {
        SynopProbeSessionHandle* raw = nullptr;
        const SynopStatus st = synop_inspect_registry_attach_global(
            handle_,
            signature_bits,
            directives.data(),
            directives.size(),
            max_records,
            max_bytes,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ProbeSession(raw);
    }

    [[nodiscard]] Expected<size_t> emit_tap(
        uint64_t required_sig_bits,
        const SynopProbeStreamRecordInfo& rec
    ) const noexcept {
        size_t delivered = 0;
        const SynopStatus st =
            synop_inspect_registry_emit_tap(handle_, required_sig_bits, &rec, &delivered);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return delivered;
    }

    [[nodiscard]] Expected<void> push_step_boundary(
        const SynopStepBoundaryMarkerInfo& marker
    ) const noexcept {
        const SynopStatus st = synop_inspect_registry_push_step_boundary(handle_, &marker);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<SynopStepBoundaryMarkerInfo> latest_step_boundary() const noexcept {
        SynopStepBoundaryMarkerInfo out{};
        const SynopStatus st = synop_inspect_registry_latest_step_boundary(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

private:
    SynopActiveSessionRegistryHandle* handle_;
};

static_assert(
    sizeof(ActiveSessionRegistry) == sizeof(void*),
    "synop::inspect::ActiveSessionRegistry must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopPluginRegistryHandle`.
class PluginRegistry {
public:
    PluginRegistry() noexcept : handle_(nullptr) {}
    explicit PluginRegistry(SynopPluginRegistryHandle* raw) noexcept : handle_(raw) {}

    PluginRegistry(PluginRegistry&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    PluginRegistry& operator=(PluginRegistry&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    PluginRegistry(const PluginRegistry&) = delete;
    PluginRegistry& operator=(const PluginRegistry&) = delete;

    ~PluginRegistry() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_inspect_plugin_registry_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopPluginRegistryHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopPluginRegistryHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<PluginRegistry> create() noexcept {
        SynopPluginRegistryHandle* raw = nullptr;
        const SynopStatus st = synop_inspect_plugin_registry_new(&raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return PluginRegistry(raw);
    }

    [[nodiscard]] Expected<std::vector<SynopPluginSummaryInfo>> summaries() const {
        size_t count = 0;
        SynopStatus st = synop_inspect_plugin_registry_summaries(handle_, nullptr, 0, &count);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        std::vector<SynopPluginSummaryInfo> out(count);
        if (count > 0) {
            st = synop_inspect_plugin_registry_summaries(handle_, out.data(), out.size(), &count);
            if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
            out.resize(count);
        }
        return out;
    }

private:
    SynopPluginRegistryHandle* handle_;
};

static_assert(
    sizeof(PluginRegistry) == sizeof(void*),
    "synop::inspect::PluginRegistry must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 9. Live 53-Symbol Runtime Capability Catalog
// ============================================================================

[[nodiscard]] inline Expected<SynopInspectRuntimeCatalog> runtime_catalog() noexcept {
    SynopInspectRuntimeCatalog out{};
    const SynopStatus st = synop_inspect_runtime_catalog(&out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

} // namespace synop::inspect
