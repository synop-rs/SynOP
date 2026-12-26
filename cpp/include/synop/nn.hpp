#ifndef SYNOP_NN_HPP_
#define SYNOP_NN_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_nn.h"
#include "synop/tensor.hpp"

namespace synop::nn {

// ============================================================================
// Strongly-Typed Dispatch Enums
// ============================================================================

enum class ActivationKind : uint32_t {
    Relu = SYNOP_NN_ACT_RELU,
    Gelu = SYNOP_NN_ACT_GELU,
    Silu = SYNOP_NN_ACT_SILU,
    Sigmoid = SYNOP_NN_ACT_SIGMOID,
    Tanh = SYNOP_NN_ACT_TANH,
};

enum class UpsampleMode : uint32_t {
    Nearest = SYNOP_NN_UPSAMPLE_NEAREST,
    Bilinear = SYNOP_NN_UPSAMPLE_BILINEAR,
};

enum class PadMode : uint32_t {
    Zero = SYNOP_NN_PAD_ZERO,
    Reflection = SYNOP_NN_PAD_REFLECTION,
    Replication = SYNOP_NN_PAD_REPLICATION,
};

enum class InputInjectionMode : uint32_t {
    None = SYNOP_NN_INJECT_NONE,
    Additive = SYNOP_NN_INJECT_ADDITIVE,
    Gated = SYNOP_NN_INJECT_GATED,
};

enum class AffinityKind : uint32_t {
    Softmax = SYNOP_NN_AFFINITY_SOFTMAX,
    Sigmoid = SYNOP_NN_AFFINITY_SIGMOID,
};

enum class PredictionType : uint32_t {
    Epsilon = SYNOP_NN_PRED_EPSILON,
    Sample = SYNOP_NN_PRED_SAMPLE,
    VPrediction = SYNOP_NN_PRED_V_PREDICTION,
};

enum class VarianceType : uint32_t {
    FixedSmall = SYNOP_NN_VAR_FIXED_SMALL,
    FixedLarge = SYNOP_NN_VAR_FIXED_LARGE,
};

enum class ScatterReduceOp : uint32_t {
    Sum = SYNOP_NN_SCATTER_SUM,
    Mean = SYNOP_NN_SCATTER_MEAN,
    Max = SYNOP_NN_SCATTER_MAX,
};

enum class SurrogateGradKind : uint32_t {
    FastSigmoid = SYNOP_NN_SURROGATE_FAST_SIGMOID,
    Atan = SYNOP_NN_SURROGATE_ATAN,
    SuperSpike = SYNOP_NN_SURROGATE_SUPER_SPIKE,
    Triangular = SYNOP_NN_SURROGATE_TRIANGULAR,
};

enum class SpikeResetMode : uint32_t {
    ZeroHard = SYNOP_NN_RESET_ZERO_HARD,
    SubtractSoft = SYNOP_NN_RESET_SUBTRACT_SOFT,
};

enum class AelifPreset : uint32_t {
    Adapting = SYNOP_NN_AELIF_ADAPTING,
    Bursting = SYNOP_NN_AELIF_BURSTING,
    Tonic = SYNOP_NN_AELIF_TONIC,
};

enum class IzhikevichPreset : uint32_t {
    RegularSpiking = SYNOP_NN_IZHIKEVICH_REGULAR_SPIKING,
    FastSpiking = SYNOP_NN_IZHIKEVICH_FAST_SPIKING,
    Chattering = SYNOP_NN_IZHIKEVICH_CHATTERING,
};

enum class ActionHeadMode : uint32_t {
    DirectRegression = SYNOP_NN_ACTION_DIRECT_REGRESSION,
    FlowVelocity = SYNOP_NN_ACTION_FLOW_VELOCITY,
};

enum class SamplerKind : uint32_t {
    Sequential = SYNOP_NN_SAMPLER_SEQUENTIAL,
    Random = SYNOP_NN_SAMPLER_RANDOM,
    Weighted = SYNOP_NN_SAMPLER_WEIGHTED,
};

enum class DLoopConfidenceMetric : uint32_t {
    SumLogProb = SYNOP_NN_DLOOP_SUM_LOG_PROB,
    MeanLogProb = SYNOP_NN_DLOOP_MEAN_LOG_PROB,
    ProductProb = SYNOP_NN_DLOOP_PRODUCT_PROB,
};

// ============================================================================
// Structured Multi-Value Outputs
// ============================================================================

struct LinearDims {
    size_t in_features{0};
    size_t out_features{0};
};

struct RunningNormTensors {
    Tensor running_mean{};
    Tensor running_var{};
};

struct RaonDetailedResult {
    std::vector<float> matrix{};
    SynopNnRaonProjectionMetrics metrics{};
};

struct AttnResidualResult {
    Tensor output{};
    std::vector<float> weights{};
};

struct LinearAttnOutput {
    Tensor output{};
    Tensor state{};
};

struct LoopedForwardResult {
    Tensor output{};
    size_t loops_executed{0};
};

struct MoeForwardResult {
    Tensor output{};
    SynopNnMoeTelemetry telemetry{};
    std::vector<uint32_t> expert_loads{};
};

struct MoeRouteResult {
    SynopNnMoeTelemetry telemetry{};
    std::vector<uint32_t> expert_loads{};
};

struct MoeLayerOutput {
    Tensor output{};
    Tensor probs{};
};

struct KvCacheInfo {
    size_t seq_len{0};
    size_t max_seq_len{0};
    size_t num_layers{0};
};

struct NgramHasherInfo {
    size_t total_heads{0};
    size_t total_entries{0};
};

struct HNetForwardResult {
    Tensor output{};
    std::vector<float> boundary_probs{};
};

struct ChunkRouteResult {
    std::vector<float> probs{};
    std::vector<uint8_t> boundaries{};
};

struct TttLinearOutput {
    Tensor output{};
    Tensor w_next{};
    Tensor b_next{};
};

struct VoxelRulebookStats {
    size_t n_active{0};
    size_t total_rules{0};
};

struct LstmUnrollOutput {
    Tensor hn{};
    Tensor cn{};
};

struct CorruptTokensResult {
    std::vector<uint32_t> corrupted_ids{};
    std::vector<uint8_t> mask_flags{};
};

struct DraftProposalResult {
    std::vector<uint32_t> tokens_flat{};
    std::vector<float> confidences_flat{};
    size_t drafter_forward_passes{0};
};

struct MtpTrainingLossResult {
    double total_loss{0.0};
    std::vector<float> depth_losses{};
};

struct GraphBatchCounts {
    size_t num_nodes{0};
    size_t num_edges{0};
};

struct LifStepOutput {
    Tensor spikes{};
    Tensor v_next{};
};

struct PlifStepOutput {
    Tensor spikes{};
    Tensor v_next{};
    Tensor v_pre{};
};

struct AlifStepOutput {
    Tensor spikes{};
    Tensor v_next{};
    Tensor a_next{};
    Tensor thresh{};
};

struct AelifStepOutput {
    Tensor spikes{};
    Tensor v_next{};
    Tensor w_next{};
    Tensor v_pre{};
};

struct IzhikevichState {
    std::vector<float> v{};
    std::vector<float> u{};
};

struct BitPackedOutput {
    Tensor output{};
    SynopNnBitPackedStats stats{};
};

struct ActionDynamicsStepOutput {
    Tensor next_latent{};
    std::optional<Tensor> reward{};
};

struct DatasetSample {
    std::vector<float> features{};
    std::vector<float> targets{};
};

struct DataLoaderBatch {
    size_t batch_size{0};
    std::vector<float> features{};
    std::vector<float> targets{};
};

// Internal boilerplate helper for move-only 8-byte RAII handles (undef'd at EOF).
#define SYNOP_NN_RAII_BOILERPLATE_(ClassName, HandleType, FreeFn)                             \
public:                                                                                       \
    ClassName() noexcept : handle_(nullptr) {}                                                \
    explicit ClassName(HandleType* raw) noexcept : handle_(raw) {}                            \
    ClassName(ClassName&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {} \
    ClassName& operator=(ClassName&& other) noexcept {                                        \
        if (this != &other) {                                                                 \
            reset();                                                                          \
            handle_ = std::exchange(other.handle_, nullptr);                                  \
        }                                                                                     \
        return *this;                                                                         \
    }                                                                                         \
    ClassName(const ClassName&) = delete;                                                     \
    ClassName& operator=(const ClassName&) = delete;                                          \
    ~ClassName() noexcept { reset(); }                                                        \
    void reset() noexcept {                                                                   \
        if (handle_ != nullptr) {                                                             \
            FreeFn(handle_);                                                                  \
            handle_ = nullptr;                                                                \
        }                                                                                     \
    }                                                                                         \
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }                  \
    [[nodiscard]] HandleType* raw_handle() noexcept { return handle_; }                       \
    [[nodiscard]] const HandleType* raw_handle() const noexcept { return handle_; }           \
    [[nodiscard]] HandleType* release() noexcept { return std::exchange(handle_, nullptr); }  \
private:                                                                                      \
    HandleType* handle_;

// ============================================================================
// Free Utilities & 188-Symbol Catalog
// ============================================================================

[[nodiscard]] inline Expected<std::vector<float>> build_helmert_basis(size_t n) {
    if (n < 2) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "build_helmert_basis requires n >= 2");
    }
    std::vector<float> buf(n * (n - 1), 0.0f);
    size_t out_len = 0;
    const SynopStatus st = synop_nn_build_helmert_basis(n, buf.data(), buf.size(), &out_len);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    buf.resize(out_len);
    return buf;
}

[[nodiscard]] inline Expected<std::string> join_param_path(
    std::string_view prefix,
    std::string_view name
) {
    std::string p(prefix);
    std::string n(name);
    const size_t cap = p.size() + n.size() + 2;
    std::string out(cap, '\0');
    size_t out_len = 0;
    const SynopStatus st = synop_nn_join_param_path(p.c_str(), n.c_str(), out.data(), out.size(), &out_len);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.resize(out_len);
    return out;
}

[[nodiscard]] inline Expected<SynopNnCatalog> catalog() noexcept {
    SynopNnCatalog cat{};
    const SynopStatus st = synop_nn_catalog(&cat);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cat;
}

// ============================================================================
// 1. Core Layers, UnaryModule, Sequential, RunningNormStats, PortCrossFusion
// ============================================================================

class Linear {
    SYNOP_NN_RAII_BOILERPLATE_(Linear, SynopNnLinearHandle, synop_nn_linear_free)
public:
    static Expected<Linear> create(
        size_t in_features,
        size_t out_features,
        bool bias = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnLinearHandle* raw = nullptr;
        const SynopStatus st = synop_nn_linear_new(in_features, out_features, bias, seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Linear(raw);
    }

    [[nodiscard]] Expected<LinearDims> dims() const noexcept {
        LinearDims d{};
        const SynopStatus st = synop_nn_linear_dims(handle_, &d.in_features, &d.out_features);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return d;
    }

    [[nodiscard]] Expected<Tensor> weight() const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_linear_weight(handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<std::optional<Tensor>> bias() const noexcept {
        SynopTensorHandle* raw = nullptr;
        bool has_bias = false;
        const SynopStatus st = synop_nn_linear_bias(handle_, &raw, &has_bias);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        if (!has_bias || raw == nullptr) {
            return std::optional<Tensor>{};
        }
        return std::optional<Tensor>(Tensor(raw));
    }

    [[nodiscard]] Expected<void> set_weight(const Tensor& w) noexcept {
        const SynopStatus st = synop_nn_linear_set_weight(handle_, w.raw_handle());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> set_bias(const Tensor* b) noexcept {
        const SynopStatus st =
            synop_nn_linear_set_bias(handle_, b != nullptr ? b->raw_handle() : nullptr);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_linear_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Linear> quantize_block(const char* scheme_cstr) const noexcept {
        SynopNnLinearHandle* raw = nullptr;
        const SynopStatus st = synop_nn_linear_quantize_block(handle_, scheme_cstr, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Linear(raw);
    }
};
static_assert(sizeof(Linear) == sizeof(void*), "synop::nn::Linear must be 8 bytes");

class Embedding {
    SYNOP_NN_RAII_BOILERPLATE_(Embedding, SynopNnEmbeddingHandle, synop_nn_embedding_free)
public:
    static Expected<Embedding> create(
        size_t vocab_size,
        size_t d_model,
        uint64_t seed = 42
    ) noexcept {
        SynopNnEmbeddingHandle* raw = nullptr;
        const SynopStatus st = synop_nn_embedding_new(vocab_size, d_model, seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Embedding(raw);
    }

    [[nodiscard]] Expected<Tensor> weight() const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_embedding_weight(handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(std::span<const uint32_t> ids) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_embedding_forward(handle_, ids.data(), ids.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }
};
static_assert(sizeof(Embedding) == sizeof(void*), "synop::nn::Embedding must be 8 bytes");

class RmsNorm {
    SYNOP_NN_RAII_BOILERPLATE_(RmsNorm, SynopNnRmsNormHandle, synop_nn_rmsnorm_free)
public:
    static Expected<RmsNorm> create(size_t d_model, float eps = 1e-5f) noexcept {
        SynopNnRmsNormHandle* raw = nullptr;
        const SynopStatus st = synop_nn_rmsnorm_new(d_model, eps, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return RmsNorm(raw);
    }

    [[nodiscard]] Expected<Tensor> weight() const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_rmsnorm_weight(handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<float> eps() const noexcept {
        float val = 0.0f;
        const SynopStatus st = synop_nn_rmsnorm_eps(handle_, &val);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return val;
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_rmsnorm_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }
};
static_assert(sizeof(RmsNorm) == sizeof(void*), "synop::nn::RmsNorm must be 8 bytes");

class UnaryModule {
    SYNOP_NN_RAII_BOILERPLATE_(UnaryModule, SynopNnUnaryModuleHandle, synop_nn_unary_free)
public:
    static Expected<UnaryModule> linear(
        size_t in_features,
        size_t out_features,
        bool bias = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_linear(in_features, out_features, bias, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> rmsnorm(size_t d_model, float eps = 1e-5f) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_rmsnorm(d_model, eps, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> layernorm(size_t normalized_shape, float eps = 1e-5f) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_layernorm(normalized_shape, eps, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> groupnorm(
        size_t num_groups,
        size_t num_channels,
        float eps = 1e-5f
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_groupnorm(num_groups, num_channels, eps, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> batchnorm1d(
        size_t num_features,
        float momentum = 0.1f,
        float eps = 1e-5f
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_batchnorm1d(num_features, momentum, eps, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> batchnorm2d(
        size_t num_features,
        float momentum = 0.1f,
        float eps = 1e-5f
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_batchnorm2d(num_features, momentum, eps, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> instancenorm2d(size_t num_features, float eps = 1e-5f) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_instancenorm2d(num_features, eps, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> conv1d(
        size_t in_channels,
        size_t out_channels,
        size_t kernel_size,
        size_t stride = 1,
        size_t padding = 0,
        size_t dilation = 1,
        size_t groups = 1,
        bool bias = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_conv1d(
            in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> conv2d(
        size_t in_channels,
        size_t out_channels,
        size_t k_h,
        size_t k_w,
        size_t s_h = 1,
        size_t s_w = 1,
        size_t p_h = 0,
        size_t p_w = 0,
        size_t d_h = 1,
        size_t d_w = 1,
        size_t groups = 1,
        bool bias = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_conv2d(
            in_channels, out_channels, k_h, k_w, s_h, s_w, p_h, p_w, d_h, d_w, groups, bias, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> conv3d(
        size_t in_channels,
        size_t out_channels,
        size_t k_d,
        size_t k_h,
        size_t k_w,
        size_t s_d = 1,
        size_t s_h = 1,
        size_t s_w = 1,
        size_t p_d = 0,
        size_t p_h = 0,
        size_t p_w = 0,
        bool bias = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_conv3d(
            in_channels, out_channels, k_d, k_h, k_w, s_d, s_h, s_w, p_d, p_h, p_w, bias, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> conv_transpose2d(
        size_t in_channels,
        size_t out_channels,
        size_t k_h,
        size_t k_w,
        size_t s_h = 1,
        size_t s_w = 1,
        size_t p_h = 0,
        size_t p_w = 0,
        bool bias = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_conv_transpose2d(
            in_channels, out_channels, k_h, k_w, s_h, s_w, p_h, p_w, bias, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> max_pool2d(
        size_t k_h, size_t k_w, size_t s_h, size_t s_w, size_t p_h = 0, size_t p_w = 0
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_max_pool2d(k_h, k_w, s_h, s_w, p_h, p_w, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> avg_pool2d(
        size_t k_h, size_t k_w, size_t s_h, size_t s_w, size_t p_h = 0, size_t p_w = 0
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_avg_pool2d(k_h, k_w, s_h, s_w, p_h, p_w, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> adaptive_avg_pool2d(size_t out_h, size_t out_w) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_adaptive_avg_pool2d(out_h, out_w, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> upsample2d(
        size_t out_h,
        size_t out_w,
        UpsampleMode mode = UpsampleMode::Bilinear,
        bool align_corners = false
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_upsample2d(
            out_h, out_w, static_cast<uint32_t>(mode), align_corners, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> pixel_shuffle(size_t upscale_factor) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_pixel_shuffle(upscale_factor, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> pixel_unshuffle(size_t downscale_factor) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_pixel_unshuffle(downscale_factor, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> pad2d(
        size_t left,
        size_t right,
        size_t top,
        size_t bottom,
        PadMode mode = PadMode::Zero
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_unary_pad2d(left, right, top, bottom, static_cast<uint32_t>(mode), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> dropout(float p = 0.5f) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_dropout(p, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> dropout2d(float p = 0.5f) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_dropout2d(p, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> drop_path(float drop_prob = 0.1f) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_drop_path(drop_prob, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> prelu(size_t num_parameters = 1, float init = 0.25f) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_prelu(num_parameters, init, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> flatten(size_t start_dim = 1) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_flatten(start_dim, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> activation(ActivationKind kind) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_activation(static_cast<uint32_t>(kind), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> residual_block(size_t dim, uint64_t seed = 42) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_residual_block(dim, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> ssm_block(
        size_t d_model,
        size_t d_state = 16,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_ssm_block(d_model, d_state, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> deform_conv2d(
        size_t in_channels,
        size_t out_channels,
        size_t k_h = 3,
        size_t k_w = 3,
        size_t s_h = 1,
        size_t s_w = 1,
        size_t p_h = 1,
        size_t p_w = 1,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_deform_conv2d(
            in_channels, out_channels, k_h, k_w, s_h, s_w, p_h, p_w, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    static Expected<UnaryModule> spectral_conv1d(
        size_t in_channels,
        size_t out_channels,
        size_t modes,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUnaryModuleHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_unary_spectral_conv1d(in_channels, out_channels, modes, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UnaryModule(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_unary_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<size_t> param_count() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_nn_unary_param_count(handle_, &n);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return n;
    }
};
static_assert(sizeof(UnaryModule) == sizeof(void*), "synop::nn::UnaryModule must be 8 bytes");

class Sequential {
    SYNOP_NN_RAII_BOILERPLATE_(Sequential, SynopNnSequentialHandle, synop_nn_sequential_free)
public:
    static Expected<Sequential> create() noexcept {
        SynopNnSequentialHandle* raw = nullptr;
        const SynopStatus st = synop_nn_sequential_new(&raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Sequential(raw);
    }

    [[nodiscard]] Expected<void> push(UnaryModule&& layer) noexcept {
        SynopNnUnaryModuleHandle* raw = layer.release();
        const SynopStatus st = synop_nn_sequential_push(handle_, &raw);
        if (st != SYNOP_OK) {
            if (raw != nullptr) {
                synop_nn_unary_free(raw);
            }
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<size_t> len() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_nn_sequential_len(handle_, &n);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return n;
    }

    [[nodiscard]] Expected<size_t> param_count() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_nn_sequential_param_count(handle_, &n);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return n;
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_sequential_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(Sequential) == sizeof(void*), "synop::nn::Sequential must be 8 bytes");

class RunningNormStats {
    SYNOP_NN_RAII_BOILERPLATE_(
        RunningNormStats,
        SynopNnRunningNormStatsHandle,
        synop_nn_running_norm_stats_free
    )
public:
    static Expected<RunningNormStats> create(size_t num_features) noexcept {
        SynopNnRunningNormStatsHandle* raw = nullptr;
        const SynopStatus st = synop_nn_running_norm_stats_new(num_features, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return RunningNormStats(raw);
    }

    [[nodiscard]] Expected<RunningNormTensors> tensors() const noexcept {
        SynopTensorHandle* mean_raw = nullptr;
        SynopTensorHandle* var_raw = nullptr;
        const SynopStatus st = synop_nn_running_norm_stats_tensors(handle_, &mean_raw, &var_raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return RunningNormTensors{Tensor(mean_raw), Tensor(var_raw)};
    }
};
static_assert(
    sizeof(RunningNormStats) == sizeof(void*),
    "synop::nn::RunningNormStats must be 8 bytes"
);

class PortCrossFusionBlock {
    SYNOP_NN_RAII_BOILERPLATE_(
        PortCrossFusionBlock,
        SynopNnPortFusionHandle,
        synop_nn_port_fusion_free
    )
public:
    static Expected<PortCrossFusionBlock> create(
        size_t d_hidden,
        size_t d_cond,
        size_t d_out,
        uint64_t seed = 42
    ) noexcept {
        SynopNnPortFusionHandle* raw = nullptr;
        const SynopStatus st = synop_nn_port_fusion_new(d_hidden, d_cond, d_out, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return PortCrossFusionBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& hidden, const Tensor& cond) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_port_fusion_forward(handle_, hidden.raw_handle(), cond.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(PortCrossFusionBlock) == sizeof(void*),
    "synop::nn::PortCrossFusionBlock must be 8 bytes"
);

[[nodiscard]] inline Expected<Tensor> unary_port_adapter_apply(
    size_t in_features,
    size_t out_features,
    const Tensor& x,
    uint64_t seed = 42
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_nn_unary_port_adapter_apply(in_features, out_features, seed, x.raw_handle(), &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return Tensor(raw);
}

// ============================================================================
// 2. Residual Highways & Birkhoff Polytope (mHC / Raon / Sinkhorn / AttnRes)
// ============================================================================

class RaonHelmertProjector {
    SYNOP_NN_RAII_BOILERPLATE_(
        RaonHelmertProjector,
        SynopNnRaonProjectorHandle,
        synop_nn_raon_projector_free
    )
public:
    static Expected<RaonHelmertProjector> create(size_t num_branches, float eta = 0.0f) noexcept {
        SynopNnRaonProjectorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_raon_projector_new(num_branches, eta, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return RaonHelmertProjector(raw);
    }

    [[nodiscard]] Expected<size_t> param_len() const noexcept {
        size_t len = 0;
        const SynopStatus st = synop_nn_raon_projector_param_len(handle_, &len);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return len;
    }

    [[nodiscard]] Expected<std::vector<float>> project(
        std::span<const float> z_params,
        size_t num_branches
    ) const {
        std::vector<float> mat(num_branches * num_branches, 0.0f);
        size_t out_len = 0;
        const SynopStatus st = synop_nn_raon_projector_project(
            handle_, z_params.data(), z_params.size(), mat.data(), mat.size(), &out_len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        mat.resize(out_len);
        return mat;
    }

    [[nodiscard]] Expected<RaonDetailedResult> project_detailed(
        std::span<const float> z_params,
        size_t num_branches,
        std::optional<float> eta_override = std::nullopt
    ) const {
        RaonDetailedResult res{};
        res.matrix.resize(num_branches * num_branches, 0.0f);
        size_t out_len = 0;
        const SynopStatus st = synop_nn_raon_projector_project_detailed(
            handle_,
            z_params.data(),
            z_params.size(),
            eta_override.value_or(0.0f),
            eta_override.has_value(),
            res.matrix.data(),
            res.matrix.size(),
            &out_len,
            &res.metrics
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        res.matrix.resize(out_len);
        return res;
    }
};
static_assert(
    sizeof(RaonHelmertProjector) == sizeof(void*),
    "synop::nn::RaonHelmertProjector must be 8 bytes"
);

class SinkhornProjector {
    SYNOP_NN_RAII_BOILERPLATE_(
        SinkhornProjector,
        SynopNnSinkhornProjectorHandle,
        synop_nn_sinkhorn_projector_free
    )
public:
    static Expected<SinkhornProjector> create(size_t num_branches, size_t iters = 20) noexcept {
        SynopNnSinkhornProjectorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_sinkhorn_projector_new(num_branches, iters, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SinkhornProjector(raw);
    }

    [[nodiscard]] Expected<std::vector<float>> project(
        std::span<const float> params,
        size_t num_branches
    ) const {
        std::vector<float> mat(num_branches * num_branches, 0.0f);
        size_t out_len = 0;
        const SynopStatus st = synop_nn_sinkhorn_projector_project(
            handle_, params.data(), params.size(), mat.data(), mat.size(), &out_len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        mat.resize(out_len);
        return mat;
    }
};
static_assert(
    sizeof(SinkhornProjector) == sizeof(void*),
    "synop::nn::SinkhornProjector must be 8 bytes"
);

class ResidualConnection {
    SYNOP_NN_RAII_BOILERPLATE_(
        ResidualConnection,
        SynopNnResidualConnHandle,
        synop_nn_residual_free
    )
public:
    static Expected<ResidualConnection> standard() noexcept {
        SynopNnResidualConnHandle* raw = nullptr;
        const SynopStatus st = synop_nn_residual_standard_new(&raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ResidualConnection(raw);
    }

    static Expected<ResidualConnection> hyper(size_t num_branches = 4, uint64_t seed = 42) noexcept {
        SynopNnResidualConnHandle* raw = nullptr;
        const SynopStatus st = synop_nn_residual_hyper_new(num_branches, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ResidualConnection(raw);
    }

    static Expected<ResidualConnection> gated(
        size_t d_model,
        size_t num_branches = 4,
        uint64_t seed = 42
    ) noexcept {
        SynopNnResidualConnHandle* raw = nullptr;
        const SynopStatus st = synop_nn_residual_gated_new(d_model, num_branches, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ResidualConnection(raw);
    }

    static Expected<ResidualConnection> mhc_raon(
        size_t num_branches = 4,
        float eta = 0.0f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnResidualConnHandle* raw = nullptr;
        const SynopStatus st = synop_nn_residual_mhc_raon_new(num_branches, eta, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ResidualConnection(raw);
    }

    static Expected<ResidualConnection> mhc_sinkhorn(
        size_t num_branches = 4,
        size_t iters = 20,
        uint64_t seed = 42
    ) noexcept {
        SynopNnResidualConnHandle* raw = nullptr;
        const SynopStatus st = synop_nn_residual_mhc_sinkhorn_new(num_branches, iters, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ResidualConnection(raw);
    }

    [[nodiscard]] Expected<std::string> name() const {
        char buf[128]{};
        size_t len = 0;
        const SynopStatus st = synop_nn_residual_name(handle_, buf, sizeof(buf), &len);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return std::string(buf, len);
    }

    [[nodiscard]] Expected<size_t> num_branches() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_nn_residual_num_branches(handle_, &n);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return n;
    }

    [[nodiscard]] Expected<Tensor> apply_step(
        const Tensor& x,
        const Tensor& sublayer_out
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_residual_apply_step(handle_, x.raw_handle(), sublayer_out.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<std::vector<float>> mixing_matrix() const {
        auto nb = num_branches();
        if (!nb) return nb.error();
        std::vector<float> mat(nb.value() * nb.value(), 0.0f);
        size_t out_len = 0;
        const SynopStatus st =
            synop_nn_residual_mhc_mixing_matrix(handle_, mat.data(), mat.size(), &out_len);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        mat.resize(out_len);
        return mat;
    }
};
static_assert(
    sizeof(ResidualConnection) == sizeof(void*),
    "synop::nn::ResidualConnection must be 8 bytes"
);

class AttentionResidual {
    SYNOP_NN_RAII_BOILERPLATE_(
        AttentionResidual,
        SynopNnAttnResidualHandle,
        synop_nn_attn_residual_free
    )
public:
    static Expected<AttentionResidual> full(size_t d_model, uint64_t seed = 42) noexcept {
        SynopNnAttnResidualHandle* raw = nullptr;
        const SynopStatus st = synop_nn_attn_residual_full_new(d_model, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AttentionResidual(raw);
    }

    static Expected<AttentionResidual> block(size_t d_model, uint64_t seed = 42) noexcept {
        SynopNnAttnResidualHandle* raw = nullptr;
        const SynopStatus st = synop_nn_attn_residual_block_new(d_model, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AttentionResidual(raw);
    }

    [[nodiscard]] Expected<AttnResidualResult> attend_over_depth(
        std::span<const Tensor* const> candidates
    ) const {
        std::vector<const SynopTensorHandle*> raw_cands;
        raw_cands.reserve(candidates.size());
        for (const Tensor* t : candidates) {
            raw_cands.push_back(t != nullptr ? t->raw_handle() : nullptr);
        }
        AttnResidualResult res{};
        res.weights.resize(candidates.size(), 0.0f);
        size_t wlen = 0;
        SynopTensorHandle* out_y = nullptr;
        const SynopStatus st = synop_nn_attn_residual_attend(
            handle_,
            raw_cands.data(),
            raw_cands.size(),
            &out_y,
            res.weights.data(),
            res.weights.size(),
            &wlen
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        res.output = Tensor(out_y);
        res.weights.resize(wlen);
        return res;
    }
};
static_assert(
    sizeof(AttentionResidual) == sizeof(void*),
    "synop::nn::AttentionResidual must be 8 bytes"
);

// ============================================================================
// 3. Frontier Attention, Sparse Attention, KV Compressors, Linear/Hybrid/Looped
// ============================================================================

class MultiHeadAttention {
    SYNOP_NN_RAII_BOILERPLATE_(MultiHeadAttention, SynopNnMhaHandle, synop_nn_mha_free)
public:
    static Expected<MultiHeadAttention> create(
        size_t d_model,
        size_t n_heads,
        uint64_t seed = 42
    ) noexcept {
        SynopNnMhaHandle* raw = nullptr;
        const SynopStatus st = synop_nn_mha_new(d_model, n_heads, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return MultiHeadAttention(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(
        const Tensor& q_in,
        const Tensor& kv_in,
        bool is_causal = false
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_mha_forward(handle_, q_in.raw_handle(), kv_in.raw_handle(), is_causal, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(MultiHeadAttention) == sizeof(void*),
    "synop::nn::MultiHeadAttention must be 8 bytes"
);

class UniversalAttention {
    SYNOP_NN_RAII_BOILERPLATE_(
        UniversalAttention,
        SynopNnUniversalAttnHandle,
        synop_nn_universal_attn_free
    )
public:
    static Expected<UniversalAttention> causal_gqa(
        size_t d_model,
        size_t n_heads,
        size_t n_kv_heads,
        float rope_theta = 10000.0f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUniversalAttnHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_universal_attn_causal_gqa(d_model, n_heads, n_kv_heads, rope_theta, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UniversalAttention(raw);
    }

    static Expected<UniversalAttention> bidirectional(
        size_t d_model,
        size_t n_heads,
        bool qk_norm = false,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUniversalAttnHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_universal_attn_bidirectional(d_model, n_heads, qk_norm, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UniversalAttention(raw);
    }

    static Expected<UniversalAttention> causal_mla(
        size_t d_model,
        size_t n_heads,
        size_t q_lora_rank,
        size_t kv_lora_rank,
        size_t qk_head_dim,
        size_t v_head_dim,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUniversalAttnHandle* raw = nullptr;
        const SynopStatus st = synop_nn_universal_attn_causal_mla(
            d_model, n_heads, q_lora_rank, kv_lora_rank, qk_head_dim, v_head_dim, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UniversalAttention(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& hidden) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_universal_attn_forward(handle_, hidden.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(UniversalAttention) == sizeof(void*),
    "synop::nn::UniversalAttention must be 8 bytes"
);

class SparseAttentionBlock {
    SYNOP_NN_RAII_BOILERPLATE_(
        SparseAttentionBlock,
        SynopNnSparseAttnHandle,
        synop_nn_sparse_attn_free
    )
public:
    static Expected<SparseAttentionBlock> gated_mla(
        size_t d_model,
        size_t num_q_heads,
        size_t head_dim,
        size_t rotary_dim,
        size_t block_tokens = 4,
        size_t top_k_blocks = 2,
        uint64_t seed = 42
    ) noexcept {
        SynopNnSparseAttnHandle* raw = nullptr;
        const SynopStatus st = synop_nn_sparse_attn_gated_mla(
            d_model, num_q_heads, head_dim, rotary_dim, block_tokens, top_k_blocks, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SparseAttentionBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_sparse_attn_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(SparseAttentionBlock) == sizeof(void*),
    "synop::nn::SparseAttentionBlock must be 8 bytes"
);

class KvCompressor {
    SYNOP_NN_RAII_BOILERPLATE_(
        KvCompressor,
        SynopNnKvCompressorHandle,
        synop_nn_kv_compressor_free
    )
public:
    static Expected<KvCompressor> avg_pool(size_t window) noexcept {
        SynopNnKvCompressorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_kv_compressor_avg_pool(window, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return KvCompressor(raw);
    }

    static Expected<KvCompressor> softmax_pool(
        size_t window,
        size_t d_idx,
        uint64_t seed = 42
    ) noexcept {
        SynopNnKvCompressorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_kv_compressor_softmax_pool(window, d_idx, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return KvCompressor(raw);
    }

    static Expected<KvCompressor> fps_kmeans(
        size_t block_tokens,
        size_t centroids_per_block,
        size_t iters = 3
    ) noexcept {
        SynopNnKvCompressorHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_kv_compressor_fps_kmeans(block_tokens, centroids_per_block, iters, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return KvCompressor(raw);
    }

    static Expected<KvCompressor> heavy(size_t window, float residual_blend = 0.5f) noexcept {
        SynopNnKvCompressorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_kv_compressor_heavy(window, residual_blend, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return KvCompressor(raw);
    }

    static Expected<KvCompressor> identity() noexcept {
        SynopNnKvCompressorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_kv_compressor_identity(&raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return KvCompressor(raw);
    }

    [[nodiscard]] Expected<size_t> compression_ratio() const noexcept {
        size_t r = 0;
        const SynopStatus st = synop_nn_kv_compressor_ratio(handle_, &r);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return r;
    }

    [[nodiscard]] Expected<Tensor> compress_keys(const Tensor& keys) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_kv_compressor_compress_keys(handle_, keys.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(KvCompressor) == sizeof(void*), "synop::nn::KvCompressor must be 8 bytes");

class LinearAttention {
    SYNOP_NN_RAII_BOILERPLATE_(LinearAttention, SynopNnLinearAttnHandle, synop_nn_linear_attn_free)
public:
    static Expected<LinearAttention> create(
        const char* variant_cstr,
        size_t d_model,
        size_t n_heads,
        uint64_t seed = 42
    ) noexcept {
        SynopNnLinearAttnHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_linear_attn_new(variant_cstr, d_model, n_heads, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LinearAttention(raw);
    }

    [[nodiscard]] Expected<LinearAttnOutput> forward(
        const Tensor& hidden,
        const Tensor* init_state = nullptr
    ) const noexcept {
        SynopTensorHandle* y_raw = nullptr;
        SynopTensorHandle* s_raw = nullptr;
        const SynopStatus st = synop_nn_linear_attn_forward(
            handle_,
            hidden.raw_handle(),
            init_state != nullptr ? init_state->raw_handle() : nullptr,
            &y_raw,
            &s_raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LinearAttnOutput{Tensor(y_raw), Tensor(s_raw)};
    }
};
static_assert(
    sizeof(LinearAttention) == sizeof(void*),
    "synop::nn::LinearAttention must be 8 bytes"
);

class HybridSequenceBlock {
    SYNOP_NN_RAII_BOILERPLATE_(
        HybridSequenceBlock,
        SynopNnHybridBlockHandle,
        synop_nn_hybrid_block_free
    )
public:
    static Expected<HybridSequenceBlock> create(
        size_t d_model,
        size_t n_heads = 2,
        size_t d_ff = 0,
        const char* variant_cstr = "gdn",
        float norm_eps = 1e-5f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnHybridBlockHandle* raw = nullptr;
        const size_t ff = d_ff == 0 ? d_model * 2 : d_ff;
        const SynopStatus st =
            synop_nn_hybrid_block_new(d_model, n_heads, ff, variant_cstr, norm_eps, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return HybridSequenceBlock(raw);
    }

    [[nodiscard]] Expected<std::string> mixer_kind() const {
        char buf[128]{};
        size_t len = 0;
        const SynopStatus st = synop_nn_hybrid_block_mixer_kind(handle_, buf, sizeof(buf), &len);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return std::string(buf, len);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_hybrid_block_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(HybridSequenceBlock) == sizeof(void*),
    "synop::nn::HybridSequenceBlock must be 8 bytes"
);

class LoopedTransformerBlock {
    SYNOP_NN_RAII_BOILERPLATE_(
        LoopedTransformerBlock,
        SynopNnLoopedBlockHandle,
        synop_nn_looped_block_free
    )
public:
    static Expected<LoopedTransformerBlock> create(
        size_t d_model,
        size_t d_ff,
        size_t num_heads = 2,
        size_t min_loops = 1,
        size_t max_loops = 4,
        std::optional<float> halting_threshold = std::nullopt,
        InputInjectionMode injection_mode = InputInjectionMode::Additive,
        uint64_t seed = 42
    ) noexcept {
        SynopNnLoopedBlockHandle* raw = nullptr;
        const SynopStatus st = synop_nn_looped_block_new(
            d_model,
            d_ff,
            num_heads,
            min_loops,
            max_loops,
            halting_threshold.value_or(0.0f),
            halting_threshold.has_value(),
            static_cast<uint32_t>(injection_mode),
            seed,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LoopedTransformerBlock(raw);
    }

    [[nodiscard]] Expected<LoopedForwardResult> forward(
        const Tensor& x,
        size_t override_max_loops = 0
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        size_t loops = 0;
        const SynopStatus st =
            synop_nn_looped_block_forward(handle_, x.raw_handle(), override_max_loops, &raw, &loops);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LoopedForwardResult{Tensor(raw), loops};
    }
};
static_assert(
    sizeof(LoopedTransformerBlock) == sizeof(void*),
    "synop::nn::LoopedTransformerBlock must be 8 bytes"
);

// ============================================================================
// 4. Universal MoE, Router, Experts, Latent Projector & Aux-Loss-Free Bias
// ============================================================================

class UniversalMoeBlock {
    SYNOP_NN_RAII_BOILERPLATE_(
        UniversalMoeBlock,
        SynopNnUniversalMoeHandle,
        synop_nn_universal_moe_free
    )
public:
    static Expected<UniversalMoeBlock> create(
        size_t d_model,
        size_t num_routed_experts,
        size_t top_k,
        size_t d_ffn_routed,
        size_t num_shared_experts = 0,
        size_t d_ffn_shared = 0,
        size_t latent_dim = 0,
        uint64_t seed = 42
    ) noexcept {
        SynopNnUniversalMoeHandle* raw = nullptr;
        const SynopStatus st = synop_nn_universal_moe_new(
            d_model,
            num_routed_experts,
            top_k,
            d_ffn_routed,
            num_shared_experts,
            d_ffn_shared,
            latent_dim,
            seed,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UniversalMoeBlock(raw);
    }

    [[nodiscard]] Expected<MoeForwardResult> forward(
        const Tensor& x,
        size_t num_experts_hint = 64
    ) const {
        MoeForwardResult res{};
        res.expert_loads.resize(num_experts_hint, 0);
        size_t loads_len = 0;
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_universal_moe_forward(
            handle_,
            x.raw_handle(),
            &raw,
            &res.telemetry,
            res.expert_loads.data(),
            res.expert_loads.size(),
            &loads_len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        res.output = Tensor(raw);
        res.expert_loads.resize(loads_len);
        return res;
    }
};
static_assert(
    sizeof(UniversalMoeBlock) == sizeof(void*),
    "synop::nn::UniversalMoeBlock must be 8 bytes"
);

class UniversalMoeRouter {
    SYNOP_NN_RAII_BOILERPLATE_(
        UniversalMoeRouter,
        SynopNnMoeRouterHandle,
        synop_nn_moe_router_free
    )
public:
    static Expected<UniversalMoeRouter> create(
        size_t d_model,
        size_t num_experts,
        size_t top_k = 2,
        AffinityKind affinity = AffinityKind::Softmax,
        bool norm_topk_prob = true,
        float routed_scaling_factor = 1.0f,
        float bias_gamma = 0.001f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnMoeRouterHandle* raw = nullptr;
        const SynopStatus st = synop_nn_moe_router_new(
            d_model,
            num_experts,
            top_k,
            static_cast<uint32_t>(affinity),
            norm_topk_prob,
            routed_scaling_factor,
            bias_gamma,
            seed,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return UniversalMoeRouter(raw);
    }

    [[nodiscard]] Expected<MoeRouteResult> route(
        const Tensor& x,
        size_t batch_size = 1,
        size_t num_experts_hint = 64
    ) const {
        MoeRouteResult res{};
        res.expert_loads.resize(num_experts_hint, 0);
        size_t loads_len = 0;
        const SynopStatus st = synop_nn_moe_router_route(
            handle_,
            x.raw_handle(),
            batch_size,
            &res.telemetry,
            res.expert_loads.data(),
            res.expert_loads.size(),
            &loads_len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        res.expert_loads.resize(loads_len);
        return res;
    }
};
static_assert(
    sizeof(UniversalMoeRouter) == sizeof(void*),
    "synop::nn::UniversalMoeRouter must be 8 bytes"
);

class MoeLayer {
    SYNOP_NN_RAII_BOILERPLATE_(MoeLayer, SynopNnMoeLayerHandle, synop_nn_moe_layer_free)
public:
    static Expected<MoeLayer> create(
        size_t d_model,
        size_t d_ff,
        size_t num_experts,
        uint64_t seed = 42
    ) noexcept {
        SynopNnMoeLayerHandle* raw = nullptr;
        const SynopStatus st = synop_nn_moe_layer_new(d_model, d_ff, num_experts, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return MoeLayer(raw);
    }

    [[nodiscard]] Expected<MoeLayerOutput> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* y_raw = nullptr;
        SynopTensorHandle* p_raw = nullptr;
        const SynopStatus st = synop_nn_moe_layer_forward(handle_, x.raw_handle(), &y_raw, &p_raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return MoeLayerOutput{Tensor(y_raw), Tensor(p_raw)};
    }
};
static_assert(sizeof(MoeLayer) == sizeof(void*), "synop::nn::MoeLayer must be 8 bytes");

class AuxLossFreeBiasState {
    SYNOP_NN_RAII_BOILERPLATE_(AuxLossFreeBiasState, SynopNnAuxBiasHandle, synop_nn_aux_bias_free)
public:
    static Expected<AuxLossFreeBiasState> create(
        size_t num_experts,
        float update_rate_gamma = 0.001f,
        std::optional<float> bias_clamp = std::nullopt
    ) noexcept {
        SynopNnAuxBiasHandle* raw = nullptr;
        const SynopStatus st = synop_nn_aux_bias_new(
            num_experts, update_rate_gamma, bias_clamp.value_or(0.0f), bias_clamp.has_value(), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AuxLossFreeBiasState(raw);
    }

    [[nodiscard]] Expected<void> update_from_loads(
        std::span<const uint32_t> expert_loads
    ) noexcept {
        const SynopStatus st =
            synop_nn_aux_bias_update(handle_, expert_loads.data(), expert_loads.size());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<std::vector<float>> biases(size_t num_experts) const {
        std::vector<float> buf(num_experts, 0.0f);
        size_t out_len = 0;
        const SynopStatus st = synop_nn_aux_bias_copy(handle_, buf.data(), buf.size(), &out_len);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        buf.resize(out_len);
        return buf;
    }
};
static_assert(
    sizeof(AuxLossFreeBiasState) == sizeof(void*),
    "synop::nn::AuxLossFreeBiasState must be 8 bytes"
);

class LatentBottleneckProjector {
    SYNOP_NN_RAII_BOILERPLATE_(
        LatentBottleneckProjector,
        SynopNnLatentProjectorHandle,
        synop_nn_latent_projector_free
    )
public:
    static Expected<LatentBottleneckProjector> create(
        size_t d_model,
        size_t d_latent,
        bool use_latent_norm = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnLatentProjectorHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_latent_projector_new(d_model, d_latent, use_latent_norm, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LatentBottleneckProjector(raw);
    }

    [[nodiscard]] Expected<float> compression_ratio() const noexcept {
        float r = 0.0f;
        const SynopStatus st = synop_nn_latent_projector_ratio(handle_, &r);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return r;
    }

    [[nodiscard]] Expected<Tensor> compress(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_latent_projector_compress(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> expand(const Tensor& z) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_latent_projector_expand(handle_, z.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(LatentBottleneckProjector) == sizeof(void*),
    "synop::nn::LatentBottleneckProjector must be 8 bytes"
);

class SwiGluExpert {
    SYNOP_NN_RAII_BOILERPLATE_(
        SwiGluExpert,
        SynopNnSwiGluExpertHandle,
        synop_nn_swiglu_expert_free
    )
public:
    static Expected<SwiGluExpert> create(size_t d_io, size_t d_ffn, uint64_t seed = 42) noexcept {
        SynopNnSwiGluExpertHandle* raw = nullptr;
        const SynopStatus st = synop_nn_swiglu_expert_new(d_io, d_ffn, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SwiGluExpert(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_swiglu_expert_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(SwiGluExpert) == sizeof(void*), "synop::nn::SwiGluExpert must be 8 bytes");

class SharedExpertBranch {
    SYNOP_NN_RAII_BOILERPLATE_(
        SharedExpertBranch,
        SynopNnSharedExpertHandle,
        synop_nn_shared_expert_free
    )
public:
    static Expected<SharedExpertBranch> create(
        size_t num_shared,
        size_t d_model,
        size_t d_ffn_shared,
        bool with_sigmoid_gate = false,
        uint64_t seed = 42
    ) noexcept {
        SynopNnSharedExpertHandle* raw = nullptr;
        const SynopStatus st = synop_nn_shared_expert_new(
            num_shared, d_model, d_ffn_shared, with_sigmoid_gate, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SharedExpertBranch(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_shared_expert_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(SharedExpertBranch) == sizeof(void*),
    "synop::nn::SharedExpertBranch must be 8 bytes"
);

// ============================================================================
// 5. LlamaForCausalLM, LlamaBlock, KvCache & Q4_0 Quantized Llama
// ============================================================================

class KvCache {
    SYNOP_NN_RAII_BOILERPLATE_(KvCache, SynopNnKvCacheHandle, synop_nn_kv_cache_free)
public:
    static Expected<KvCache> create(
        size_t n_layers,
        size_t batch_size,
        size_t n_kv_heads,
        size_t max_seq_len,
        size_t head_dim
    ) noexcept {
        SynopNnKvCacheHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_kv_cache_new(n_layers, batch_size, n_kv_heads, max_seq_len, head_dim, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return KvCache(raw);
    }

    [[nodiscard]] Expected<KvCacheInfo> info() const noexcept {
        KvCacheInfo out{};
        const SynopStatus st =
            synop_nn_kv_cache_info(handle_, &out.seq_len, &out.max_seq_len, &out.num_layers);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<void> reset_cache() noexcept {
        const SynopStatus st = synop_nn_kv_cache_reset(handle_);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }
};
static_assert(sizeof(KvCache) == sizeof(void*), "synop::nn::KvCache must be 8 bytes");

class LlamaBlock {
    SYNOP_NN_RAII_BOILERPLATE_(LlamaBlock, SynopNnLlamaBlockHandle, synop_nn_llama_block_free)
public:
    static Expected<LlamaBlock> create(const SynopNnLlamaConfig& cfg, uint64_t seed = 42) noexcept {
        SynopNnLlamaBlockHandle* raw = nullptr;
        const SynopStatus st = synop_nn_llama_block_new(&cfg, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LlamaBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_llama_block_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<size_t> num_params() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_nn_llama_block_num_params(handle_, &n);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return n;
    }
};
static_assert(sizeof(LlamaBlock) == sizeof(void*), "synop::nn::LlamaBlock must be 8 bytes");

class LlamaForCausalLM {
    SYNOP_NN_RAII_BOILERPLATE_(LlamaForCausalLM, SynopNnLlamaHandle, synop_nn_llama_free)
public:
    static Expected<LlamaForCausalLM> create(
        const SynopNnLlamaConfig& cfg,
        uint64_t seed = 42
    ) noexcept {
        SynopNnLlamaHandle* raw = nullptr;
        const SynopStatus st = synop_nn_llama_new(&cfg, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LlamaForCausalLM(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(
        std::span<const uint32_t> token_ids,
        size_t batch,
        size_t seq_len
    ) const noexcept {
        if (token_ids.size() != batch * seq_len) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "token_ids size != batch * seq_len");
        }
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_llama_forward(handle_, token_ids.data(), batch, seq_len, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> prefill(
        std::span<const uint32_t> token_ids,
        size_t batch,
        size_t seq_len,
        KvCache& cache
    ) const noexcept {
        if (token_ids.size() != batch * seq_len) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "token_ids size != batch * seq_len");
        }
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_llama_prefill(
            handle_, token_ids.data(), batch, seq_len, cache.raw_handle(), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> decode_step(
        std::span<const uint32_t> next_token_ids,
        size_t batch,
        KvCache& cache
    ) const noexcept {
        if (next_token_ids.size() != batch) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "next_token_ids size != batch");
        }
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_llama_decode_step(
            handle_, next_token_ids.data(), batch, cache.raw_handle(), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<double> forward_backward_loss(
        std::span<const uint32_t> token_ids,
        std::span<const uint32_t> targets,
        size_t batch,
        size_t seq_len
    ) const noexcept {
        if (token_ids.size() != batch * seq_len || targets.size() != batch * seq_len) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "token_ids/targets size mismatch");
        }
        double loss = 0.0;
        const SynopStatus st = synop_nn_llama_forward_backward_loss(
            handle_, token_ids.data(), targets.data(), batch, seq_len, &loss
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return loss;
    }

    [[nodiscard]] Expected<void> save_safetensors(const char* path_cstr) const noexcept {
        const SynopStatus st = synop_nn_llama_save_safetensors(handle_, path_cstr);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<void> load_safetensors(const char* path_cstr) noexcept {
        const SynopStatus st = synop_nn_llama_load_safetensors(handle_, path_cstr);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<void> export_gguf_q4_0(const char* path_cstr) const noexcept {
        const SynopStatus st = synop_nn_llama_export_gguf_q4_0(handle_, path_cstr);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }
};
static_assert(
    sizeof(LlamaForCausalLM) == sizeof(void*),
    "synop::nn::LlamaForCausalLM must be 8 bytes"
);

class QuantizedLinearQ40 {
    SYNOP_NN_RAII_BOILERPLATE_(
        QuantizedLinearQ40,
        SynopNnQuantizedLinearQ40Handle,
        synop_nn_quantized_linear_q4_0_free
    )
public:
    static Expected<QuantizedLinearQ40> from_f32(
        std::span<const float> weights,
        size_t out_features,
        size_t in_features
    ) noexcept {
        SynopNnQuantizedLinearQ40Handle* raw = nullptr;
        const SynopStatus st = synop_nn_quantized_linear_q4_0_from_f32(
            weights.data(), weights.size(), out_features, in_features, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return QuantizedLinearQ40(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_quantized_linear_q4_0_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(QuantizedLinearQ40) == sizeof(void*),
    "synop::nn::QuantizedLinearQ40 must be 8 bytes"
);

class QuantizedLlamaForCausalLM {
    SYNOP_NN_RAII_BOILERPLATE_(
        QuantizedLlamaForCausalLM,
        SynopNnQuantizedLlamaHandle,
        synop_nn_quantized_llama_free
    )
public:
    static Expected<QuantizedLlamaForCausalLM> load_gguf_mmap(const char* path_cstr) noexcept {
        SynopNnQuantizedLlamaHandle* raw = nullptr;
        const SynopStatus st = synop_nn_quantized_llama_load_gguf_mmap(path_cstr, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return QuantizedLlamaForCausalLM(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& tokens) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_quantized_llama_forward(handle_, tokens.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> prefill(const Tensor& prompt, KvCache& cache) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_quantized_llama_prefill(
            handle_, prompt.raw_handle(), cache.raw_handle(), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> decode_step(
        const Tensor& next_tokens,
        KvCache& cache
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_quantized_llama_decode_step(
            handle_, next_tokens.raw_handle(), cache.raw_handle(), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(QuantizedLlamaForCausalLM) == sizeof(void*),
    "synop::nn::QuantizedLlamaForCausalLM must be 8 bytes"
);

// ============================================================================
// 6. Engram Memory, H-Net, Scientific, Equivariant, Sparse 3D & RNNs
// ============================================================================

class EngramMemoryBlock {
    SYNOP_NN_RAII_BOILERPLATE_(EngramMemoryBlock, SynopNnEngramHandle, synop_nn_engram_free)
public:
    static Expected<EngramMemoryBlock> create(
        size_t d_model,
        size_t d_mem,
        size_t vocab_size,
        std::span<const uint32_t> ngram_orders = {},
        size_t heads_per_order = 2,
        size_t base_buckets_per_head = 128,
        uint64_t seed = 42
    ) noexcept {
        SynopNnEngramHandle* raw = nullptr;
        const SynopStatus st = synop_nn_engram_new(
            d_model,
            d_mem,
            vocab_size,
            ngram_orders.empty() ? nullptr : ngram_orders.data(),
            ngram_orders.size(),
            heads_per_order,
            base_buckets_per_head,
            seed,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return EngramMemoryBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(
        const Tensor& hidden,
        std::span<const uint32_t> token_ids
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_engram_forward(
            handle_, hidden.raw_handle(), token_ids.data(), token_ids.size(), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(EngramMemoryBlock) == sizeof(void*),
    "synop::nn::EngramMemoryBlock must be 8 bytes"
);

class LutTokenCanonicalizer {
    SYNOP_NN_RAII_BOILERPLATE_(
        LutTokenCanonicalizer,
        SynopNnTokenCanonHandle,
        synop_nn_token_canon_free
    )
public:
    static Expected<LutTokenCanonicalizer> identity(size_t vocab_size) noexcept {
        SynopNnTokenCanonHandle* raw = nullptr;
        const SynopStatus st = synop_nn_token_canon_identity(vocab_size, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LutTokenCanonicalizer(raw);
    }

    static Expected<LutTokenCanonicalizer> from_vocab_surfaces(
        std::span<const char* const> surfaces
    ) noexcept {
        SynopNnTokenCanonHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_token_canon_from_surfaces(surfaces.data(), surfaces.size(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LutTokenCanonicalizer(raw);
    }

    [[nodiscard]] Expected<size_t> unique_count() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_nn_token_canon_unique_count(handle_, &n);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return n;
    }

    [[nodiscard]] Expected<std::vector<uint32_t>> canonicalize(
        std::span<const uint32_t> raw_ids
    ) const {
        std::vector<uint32_t> out(raw_ids.size(), 0);
        size_t out_len = 0;
        const SynopStatus st = synop_nn_token_canon_canonicalize(
            handle_, raw_ids.data(), raw_ids.size(), out.data(), out.size(), &out_len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        out.resize(out_len);
        return out;
    }
};
static_assert(
    sizeof(LutTokenCanonicalizer) == sizeof(void*),
    "synop::nn::LutTokenCanonicalizer must be 8 bytes"
);

class MultiHeadNgramHasher {
    SYNOP_NN_RAII_BOILERPLATE_(
        MultiHeadNgramHasher,
        SynopNnNgramHasherHandle,
        synop_nn_ngram_hasher_free
    )
public:
    static Expected<MultiHeadNgramHasher> create(
        std::span<const uint32_t> ngram_orders = {},
        size_t heads_per_order = 2,
        size_t base_buckets = 128
    ) noexcept {
        SynopNnNgramHasherHandle* raw = nullptr;
        const SynopStatus st = synop_nn_ngram_hasher_new(
            ngram_orders.empty() ? nullptr : ngram_orders.data(),
            ngram_orders.size(),
            heads_per_order,
            base_buckets,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return MultiHeadNgramHasher(raw);
    }

    [[nodiscard]] Expected<NgramHasherInfo> info() const noexcept {
        NgramHasherInfo out{};
        const SynopStatus st =
            synop_nn_ngram_hasher_info(handle_, &out.total_heads, &out.total_entries);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<std::vector<int32_t>> hash_sequence(
        std::span<const uint32_t> canonical_ids
    ) const {
        auto inf = info();
        if (!inf) return inf.error();
        std::vector<int32_t> out(canonical_ids.size() * inf.value().total_heads, 0);
        size_t out_len = 0;
        const SynopStatus st = synop_nn_ngram_hasher_hash_sequence(
            handle_, canonical_ids.data(), canonical_ids.size(), out.data(), out.size(), &out_len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        out.resize(out_len);
        return out;
    }
};
static_assert(
    sizeof(MultiHeadNgramHasher) == sizeof(void*),
    "synop::nn::MultiHeadNgramHasher must be 8 bytes"
);

class HNetBlock {
    SYNOP_NN_RAII_BOILERPLATE_(HNetBlock, SynopNnHNetHandle, synop_nn_hnet_free)
public:
    static Expected<HNetBlock> create(
        size_t d_byte,
        size_t d_main,
        size_t n_main_heads,
        size_t n_main_kv_heads = 0,
        size_t d_ff_byte = 0,
        size_t d_ff_main = 0,
        float boundary_threshold = 0.5f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnHNetHandle* raw = nullptr;
        const SynopStatus st = synop_nn_hnet_new(
            d_byte,
            d_main,
            n_main_heads,
            n_main_kv_heads,
            d_ff_byte,
            d_ff_main,
            boundary_threshold,
            seed,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return HNetBlock(raw);
    }

    [[nodiscard]] Expected<HNetForwardResult> forward(
        const Tensor& hidden,
        size_t max_boundary_probs = 4096
    ) const {
        HNetForwardResult res{};
        res.boundary_probs.resize(max_boundary_probs, 0.0f);
        size_t plen = 0;
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_hnet_forward(
            handle_, hidden.raw_handle(), &raw, res.boundary_probs.data(), res.boundary_probs.size(), &plen
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        res.output = Tensor(raw);
        res.boundary_probs.resize(plen);
        return res;
    }
};
static_assert(sizeof(HNetBlock) == sizeof(void*), "synop::nn::HNetBlock must be 8 bytes");

class HNetRaggedBackbone {
    SYNOP_NN_RAII_BOILERPLATE_(
        HNetRaggedBackbone,
        SynopNnHNetRaggedHandle,
        synop_nn_hnet_ragged_free
    )
public:
    static Expected<HNetRaggedBackbone> create(
        size_t d_main,
        size_t n_heads = 2,
        size_t n_kv_heads = 0,
        size_t d_ff = 0,
        float norm_eps = 1e-5f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnHNetRaggedHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_hnet_ragged_new(d_main, n_heads, n_kv_heads, d_ff, norm_eps, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return HNetRaggedBackbone(raw);
    }

    [[nodiscard]] Expected<Tensor> forward_ragged(
        const Tensor& packed,
        std::span<const int32_t> cu_seqlens
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_hnet_ragged_forward(
            handle_, packed.raw_handle(), cu_seqlens.data(), cu_seqlens.size(), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(HNetRaggedBackbone) == sizeof(void*),
    "synop::nn::HNetRaggedBackbone must be 8 bytes"
);

class DynamicChunkRouter {
    SYNOP_NN_RAII_BOILERPLATE_(
        DynamicChunkRouter,
        SynopNnDynamicChunkRouterHandle,
        synop_nn_chunk_router_free
    )
public:
    static Expected<DynamicChunkRouter> create(
        size_t d_byte,
        float threshold = 0.5f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnDynamicChunkRouterHandle* raw = nullptr;
        const SynopStatus st = synop_nn_chunk_router_new(d_byte, threshold, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return DynamicChunkRouter(raw);
    }

    [[nodiscard]] Expected<ChunkRouteResult> route(
        const Tensor& hidden,
        size_t max_len = 4096
    ) const {
        ChunkRouteResult res{};
        res.probs.resize(max_len, 0.0f);
        res.boundaries.resize(max_len, 0);
        size_t out_len = 0;
        const SynopStatus st = synop_nn_chunk_router_route(
            handle_, hidden.raw_handle(), res.probs.data(), res.boundaries.data(), max_len, &out_len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        res.probs.resize(out_len);
        res.boundaries.resize(out_len);
        return res;
    }
};
static_assert(
    sizeof(DynamicChunkRouter) == sizeof(void*),
    "synop::nn::DynamicChunkRouter must be 8 bytes"
);

class Fno2dBlock {
    SYNOP_NN_RAII_BOILERPLATE_(Fno2dBlock, SynopNnFno2dHandle, synop_nn_fno2d_free)
public:
    static Expected<Fno2dBlock> create(
        size_t channels,
        size_t grid_h,
        size_t grid_w,
        size_t modes_h,
        size_t modes_w,
        uint64_t seed = 42
    ) noexcept {
        SynopNnFno2dHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_fno2d_new(channels, grid_h, grid_w, modes_h, modes_w, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Fno2dBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_fno2d_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(Fno2dBlock) == sizeof(void*), "synop::nn::Fno2dBlock must be 8 bytes");

class SpectralConv2d {
    SYNOP_NN_RAII_BOILERPLATE_(
        SpectralConv2d,
        SynopNnSpectralConv2dHandle,
        synop_nn_spectral_conv2d_free
    )
public:
    static Expected<SpectralConv2d> create(
        size_t c_in,
        size_t c_out,
        size_t modes_h,
        size_t modes_w,
        uint64_t seed = 42
    ) noexcept {
        SynopNnSpectralConv2dHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_spectral_conv2d_new(c_in, c_out, modes_h, modes_w, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SpectralConv2d(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_spectral_conv2d_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(SpectralConv2d) == sizeof(void*),
    "synop::nn::SpectralConv2d must be 8 bytes"
);

class TttLinearBlock {
    SYNOP_NN_RAII_BOILERPLATE_(TttLinearBlock, SynopNnTttLinearHandle, synop_nn_ttt_linear_free)
public:
    static Expected<TttLinearBlock> create(
        size_t hidden_size,
        size_t mini_batch_size = 4,
        float base_lr = 0.1f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnTttLinearHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_ttt_linear_new(hidden_size, mini_batch_size, base_lr, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TttLinearBlock(raw);
    }

    [[nodiscard]] Expected<TttLinearOutput> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* y_raw = nullptr;
        SynopTensorHandle* w_raw = nullptr;
        SynopTensorHandle* b_raw = nullptr;
        const SynopStatus st =
            synop_nn_ttt_linear_forward(handle_, x.raw_handle(), &y_raw, &w_raw, &b_raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TttLinearOutput{Tensor(y_raw), Tensor(w_raw), Tensor(b_raw)};
    }
};
static_assert(
    sizeof(TttLinearBlock) == sizeof(void*),
    "synop::nn::TttLinearBlock must be 8 bytes"
);

class EquivariantTpLayer {
    SYNOP_NN_RAII_BOILERPLATE_(
        EquivariantTpLayer,
        SynopNnEquivariantTpHandle,
        synop_nn_equivariant_tp_free
    )
public:
    static Expected<EquivariantTpLayer> create(
        size_t in_channels,
        size_t out_channels,
        uint64_t seed = 42
    ) noexcept {
        SynopNnEquivariantTpHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_equivariant_tp_new(in_channels, out_channels, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return EquivariantTpLayer(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x, const Tensor& coords) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_equivariant_tp_forward(
            handle_, x.raw_handle(), coords.raw_handle(), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(EquivariantTpLayer) == sizeof(void*),
    "synop::nn::EquivariantTpLayer must be 8 bytes"
);

class VoxelRulebook {
    SYNOP_NN_RAII_BOILERPLATE_(
        VoxelRulebook,
        SynopNnVoxelRulebookHandle,
        synop_nn_voxel_rulebook_free
    )
public:
    static Expected<VoxelRulebook> build(
        std::span<const int32_t> coords_flat_4,
        size_t k_d = 3,
        size_t k_h = 3,
        size_t k_w = 3
    ) noexcept {
        if (coords_flat_4.size() % 4 != 0) {
            return ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "coords_flat_4 length must be a multiple of 4 [b, x, y, z]"
            );
        }
        SynopNnVoxelRulebookHandle* raw = nullptr;
        const SynopStatus st = synop_nn_voxel_rulebook_build(
            coords_flat_4.data(), coords_flat_4.size() / 4, k_d, k_h, k_w, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return VoxelRulebook(raw);
    }

    [[nodiscard]] Expected<VoxelRulebookStats> stats() const noexcept {
        VoxelRulebookStats out{};
        const SynopStatus st =
            synop_nn_voxel_rulebook_stats(handle_, &out.n_active, &out.total_rules);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }
};
static_assert(sizeof(VoxelRulebook) == sizeof(void*), "synop::nn::VoxelRulebook must be 8 bytes");

class SubmanifoldSparseConv3d {
    SYNOP_NN_RAII_BOILERPLATE_(
        SubmanifoldSparseConv3d,
        SynopNnSparseConv3dHandle,
        synop_nn_sparse_conv3d_free
    )
public:
    static Expected<SubmanifoldSparseConv3d> create(
        size_t in_channels,
        size_t out_channels,
        size_t k_d = 3,
        size_t k_h = 3,
        size_t k_w = 3,
        bool with_bias = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnSparseConv3dHandle* raw = nullptr;
        const SynopStatus st = synop_nn_sparse_conv3d_new(
            in_channels, out_channels, k_d, k_h, k_w, with_bias, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SubmanifoldSparseConv3d(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(
        const Tensor& feats,
        const VoxelRulebook& rulebook
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_sparse_conv3d_forward(
            handle_, feats.raw_handle(), rulebook.raw_handle(), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(SubmanifoldSparseConv3d) == sizeof(void*),
    "synop::nn::SubmanifoldSparseConv3d must be 8 bytes"
);

class GruCell {
    SYNOP_NN_RAII_BOILERPLATE_(GruCell, SynopNnGruCellHandle, synop_nn_gru_cell_free)
public:
    static Expected<GruCell> create(
        size_t input_size,
        size_t hidden_size,
        uint64_t seed = 42
    ) noexcept {
        SynopNnGruCellHandle* raw = nullptr;
        const SynopStatus st = synop_nn_gru_cell_new(input_size, hidden_size, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GruCell(raw);
    }

    [[nodiscard]] Expected<Tensor> unroll(
        std::span<const Tensor* const> xs,
        const Tensor& h0
    ) const {
        std::vector<const SynopTensorHandle*> raw_xs;
        raw_xs.reserve(xs.size());
        for (const Tensor* t : xs) {
            raw_xs.push_back(t != nullptr ? t->raw_handle() : nullptr);
        }
        SynopTensorHandle* raw_hn = nullptr;
        const SynopStatus st = synop_nn_gru_cell_unroll(
            handle_, raw_xs.data(), raw_xs.size(), h0.raw_handle(), &raw_hn
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw_hn);
    }
};
static_assert(sizeof(GruCell) == sizeof(void*), "synop::nn::GruCell must be 8 bytes");

class LstmCell {
    SYNOP_NN_RAII_BOILERPLATE_(LstmCell, SynopNnLstmCellHandle, synop_nn_lstm_cell_free)
public:
    static Expected<LstmCell> create(
        size_t input_size,
        size_t hidden_size,
        uint64_t seed = 42
    ) noexcept {
        SynopNnLstmCellHandle* raw = nullptr;
        const SynopStatus st = synop_nn_lstm_cell_new(input_size, hidden_size, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LstmCell(raw);
    }

    [[nodiscard]] Expected<LstmUnrollOutput> unroll(
        std::span<const Tensor* const> xs,
        const Tensor& h0,
        const Tensor& c0
    ) const {
        std::vector<const SynopTensorHandle*> raw_xs;
        raw_xs.reserve(xs.size());
        for (const Tensor* t : xs) {
            raw_xs.push_back(t != nullptr ? t->raw_handle() : nullptr);
        }
        SynopTensorHandle* raw_hn = nullptr;
        SynopTensorHandle* raw_cn = nullptr;
        const SynopStatus st = synop_nn_lstm_cell_unroll(
            handle_, raw_xs.data(), raw_xs.size(), h0.raw_handle(), c0.raw_handle(), &raw_hn, &raw_cn
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LstmUnrollOutput{Tensor(raw_hn), Tensor(raw_cn)};
    }
};
static_assert(sizeof(LstmCell) == sizeof(void*), "synop::nn::LstmCell must be 8 bytes");

// ============================================================================
// 7. Diffusion / Flow / Discrete Diffusion & Speculative Drafters
// ============================================================================

class NoiseFlowScheduler {
    SYNOP_NN_RAII_BOILERPLATE_(NoiseFlowScheduler, SynopNnNoiseFlowHandle, synop_nn_noise_flow_free)
public:
    static Expected<NoiseFlowScheduler> rectified_flow(float shift = 1.0f) noexcept {
        SynopNnNoiseFlowHandle* raw = nullptr;
        const SynopStatus st = synop_nn_noise_flow_rectified_flow(shift, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return NoiseFlowScheduler(raw);
    }

    static Expected<NoiseFlowScheduler> ddim_default(
        size_t num_train_steps = 1000,
        float eta = 0.0f
    ) noexcept {
        SynopNnNoiseFlowHandle* raw = nullptr;
        const SynopStatus st = synop_nn_noise_flow_ddim_default(num_train_steps, eta, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return NoiseFlowScheduler(raw);
    }

    [[nodiscard]] Expected<std::vector<float>> timesteps(size_t num_inference_steps) const {
        std::vector<float> ts(num_inference_steps + 1, 0.0f);
        size_t out_len = 0;
        const SynopStatus st = synop_nn_noise_flow_timesteps(
            handle_, num_inference_steps, ts.data(), ts.size(), &out_len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        ts.resize(out_len);
        return ts;
    }

    [[nodiscard]] Expected<Tensor> add_noise(
        const Tensor& clean_x0,
        const Tensor& noise,
        float t_norm
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_noise_flow_add_noise(
            handle_, clean_x0.raw_handle(), noise.raw_handle(), t_norm, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> step(
        const Tensor& model_output,
        float t_curr,
        float t_next,
        const Tensor& x_t,
        const SynopNnDiffusionStepConfig* opt_cfg = nullptr,
        uint64_t seed = 42
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_noise_flow_step(
            handle_, model_output.raw_handle(), t_curr, t_next, x_t.raw_handle(), opt_cfg, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    static Expected<std::vector<float>> sample_logit_normal(
        size_t batch,
        float mean = 0.0f,
        float std_dev = 1.0f,
        uint64_t seed = 42,
        uint64_t step_idx = 0
    ) {
        std::vector<float> out(batch, 0.0f);
        const SynopStatus st = synop_nn_noise_flow_sample_logit_normal(
            batch, mean, std_dev, seed, step_idx, out.data(), out.size()
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    static Expected<Tensor> sinusoidal_embedding(
        std::span<const float> timesteps,
        size_t dim,
        float max_period = 10000.0f
    ) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_noise_flow_sinusoidal_embedding(
            timesteps.data(), timesteps.size(), dim, max_period, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(NoiseFlowScheduler) == sizeof(void*),
    "synop::nn::NoiseFlowScheduler must be 8 bytes"
);

class ConditionedDiTBlock {
    SYNOP_NN_RAII_BOILERPLATE_(ConditionedDiTBlock, SynopNnDiTBlockHandle, synop_nn_dit_block_free)
public:
    static Expected<ConditionedDiTBlock> create(
        size_t d_model,
        size_t d_cond,
        size_t n_heads,
        size_t d_ff = 0,
        uint64_t seed = 42
    ) noexcept {
        SynopNnDiTBlockHandle* raw = nullptr;
        const size_t ff = d_ff == 0 ? d_model * 4 : d_ff;
        const SynopStatus st = synop_nn_dit_block_new(d_model, d_cond, n_heads, ff, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ConditionedDiTBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& hidden, const Tensor& cond) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_dit_block_forward(handle_, hidden.raw_handle(), cond.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(ConditionedDiTBlock) == sizeof(void*),
    "synop::nn::ConditionedDiTBlock must be 8 bytes"
);

class DiscreteDiffusionScheduler {
    SYNOP_NN_RAII_BOILERPLATE_(
        DiscreteDiffusionScheduler,
        SynopNnDiscreteDiffusionHandle,
        synop_nn_discrete_diffusion_free
    )
public:
    static Expected<DiscreteDiffusionScheduler> llada_default(
        size_t vocab_size,
        uint32_t mask_token_id
    ) noexcept {
        SynopNnDiscreteDiffusionHandle* raw = nullptr;
        const SynopStatus st = synop_nn_discrete_diffusion_llada(vocab_size, mask_token_id, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return DiscreteDiffusionScheduler(raw);
    }

    static Expected<DiscreteDiffusionScheduler> diffusion_gemma_default(
        size_t vocab_size,
        uint32_t mask_token_id,
        size_t block_size
    ) noexcept {
        SynopNnDiscreteDiffusionHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_discrete_diffusion_gemma(vocab_size, mask_token_id, block_size, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return DiscreteDiffusionScheduler(raw);
    }

    static Expected<DiscreteDiffusionScheduler> tidar_default(
        size_t vocab_size,
        uint32_t mask_token_id
    ) noexcept {
        SynopNnDiscreteDiffusionHandle* raw = nullptr;
        const SynopStatus st = synop_nn_discrete_diffusion_tidar(vocab_size, mask_token_id, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return DiscreteDiffusionScheduler(raw);
    }

    [[nodiscard]] Expected<CorruptTokensResult> corrupt_tokens(
        std::span<const uint32_t> clean_ids,
        size_t prompt_len,
        float t,
        uint64_t seed = 42
    ) const {
        CorruptTokensResult res{};
        res.corrupted_ids.resize(clean_ids.size(), 0);
        res.mask_flags.resize(clean_ids.size(), 0);
        const SynopStatus st = synop_nn_discrete_diffusion_corrupt(
            handle_,
            clean_ids.data(),
            clean_ids.size(),
            prompt_len,
            t,
            seed,
            res.corrupted_ids.data(),
            res.mask_flags.data()
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return res;
    }

    [[nodiscard]] Expected<SynopNnMaskedDiffusionElbo> elbo_loss(
        const Tensor& logits,
        std::span<const uint32_t> clean_ids_flat,
        std::span<const uint8_t> mask_flags_flat,
        size_t batch,
        size_t seq_len,
        float t
    ) const noexcept {
        if (clean_ids_flat.size() != batch * seq_len || mask_flags_flat.size() != batch * seq_len) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "elbo_loss buffer length mismatch");
        }
        SynopNnMaskedDiffusionElbo out{};
        const SynopStatus st = synop_nn_discrete_diffusion_elbo_loss(
            handle_,
            logits.raw_handle(),
            clean_ids_flat.data(),
            mask_flags_flat.data(),
            batch,
            seq_len,
            t,
            &out
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }
};
static_assert(
    sizeof(DiscreteDiffusionScheduler) == sizeof(void*),
    "synop::nn::DiscreteDiffusionScheduler must be 8 bytes"
);

class SpeculativeDrafter {
    SYNOP_NN_RAII_BOILERPLATE_(SpeculativeDrafter, SynopNnDrafterHandle, synop_nn_drafter_free)
public:
    static Expected<SpeculativeDrafter> mtp_chain(
        size_t vocab_size,
        size_t d_model,
        size_t depth = 3,
        float loss_weight = 0.3f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnDrafterHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_drafter_mtp_chain_new(vocab_size, d_model, depth, loss_weight, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SpeculativeDrafter(raw);
    }

    static Expected<SpeculativeDrafter> dflash(
        size_t vocab_size,
        size_t d_model,
        size_t block_len = 4,
        size_t num_injected_layers = 2,
        uint64_t seed = 42
    ) noexcept {
        SynopNnDrafterHandle* raw = nullptr;
        const SynopStatus st = synop_nn_drafter_dflash_new(
            vocab_size, d_model, block_len, num_injected_layers, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SpeculativeDrafter(raw);
    }

    static Expected<SpeculativeDrafter> dspark(
        size_t vocab_size,
        size_t d_model,
        size_t low_rank = 16,
        size_t max_steps = 6,
        uint64_t seed = 42
    ) noexcept {
        SynopNnDrafterHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_drafter_dspark_new(vocab_size, d_model, low_rank, max_steps, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SpeculativeDrafter(raw);
    }

    [[nodiscard]] Expected<DraftProposalResult> propose(
        const Tensor& last_hidden,
        std::span<const uint32_t> anchor_tokens,
        size_t draft_len
    ) const {
        const size_t cap = anchor_tokens.size() * draft_len + 16;
        DraftProposalResult res{};
        res.tokens_flat.resize(cap, 0);
        res.confidences_flat.resize(cap, 0.0f);
        size_t total = 0;
        const SynopStatus st = synop_nn_drafter_propose(
            handle_,
            last_hidden.raw_handle(),
            anchor_tokens.data(),
            anchor_tokens.size(),
            draft_len,
            res.tokens_flat.data(),
            res.confidences_flat.data(),
            cap,
            &total,
            &res.drafter_forward_passes
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        res.tokens_flat.resize(total);
        res.confidences_flat.resize(total);
        return res;
    }

    [[nodiscard]] Expected<MtpTrainingLossResult> mtp_training_loss(
        const Tensor& h_seq,
        std::span<const uint32_t> token_ids_flat,
        size_t batch,
        size_t seq_len,
        size_t max_depth = 16
    ) const {
        MtpTrainingLossResult res{};
        res.depth_losses.resize(max_depth, 0.0f);
        size_t dlen = 0;
        const SynopStatus st = synop_nn_drafter_mtp_training_loss(
            handle_,
            h_seq.raw_handle(),
            token_ids_flat.data(),
            batch,
            seq_len,
            &res.total_loss,
            res.depth_losses.data(),
            res.depth_losses.size(),
            &dlen
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        res.depth_losses.resize(dlen);
        return res;
    }
};
static_assert(
    sizeof(SpeculativeDrafter) == sizeof(void*),
    "synop::nn::SpeculativeDrafter must be 8 bytes"
);

class MtpDepthHead {
    SYNOP_NN_RAII_BOILERPLATE_(
        MtpDepthHead,
        SynopNnMtpDepthHeadHandle,
        synop_nn_mtp_depth_head_free
    )
public:
    static Expected<MtpDepthHead> create(size_t d_model, uint64_t seed = 42) noexcept {
        SynopNnMtpDepthHeadHandle* raw = nullptr;
        const SynopStatus st = synop_nn_mtp_depth_head_new(d_model, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return MtpDepthHead(raw);
    }

    [[nodiscard]] Expected<Tensor> step(
        const Tensor& h_prev,
        const Tensor& tok_emb
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_mtp_depth_head_step(handle_, h_prev.raw_handle(), tok_emb.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(MtpDepthHead) == sizeof(void*), "synop::nn::MtpDepthHead must be 8 bytes");

class HardwareAwareConfidenceScheduler {
    SYNOP_NN_RAII_BOILERPLATE_(
        HardwareAwareConfidenceScheduler,
        SynopNnVerifySchedulerHandle,
        synop_nn_verify_scheduler_free
    )
public:
    static Expected<HardwareAwareConfidenceScheduler> create(
        size_t min_len = 1,
        size_t max_len = 16,
        float survival_stop_threshold = 0.25f
    ) noexcept {
        SynopNnVerifySchedulerHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_verify_scheduler_new(min_len, max_len, survival_stop_threshold, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return HardwareAwareConfidenceScheduler(raw);
    }

    [[nodiscard]] Expected<bool> should_stop_drafting(
        std::span<const float> step_confidences
    ) const noexcept {
        bool stop = false;
        const SynopStatus st = synop_nn_verify_scheduler_should_stop(
            handle_, step_confidences.data(), step_confidences.size(), &stop
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return stop;
    }

    [[nodiscard]] Expected<size_t> choose_verify_length(
        std::span<const float> step_confidences
    ) const noexcept {
        size_t len = 0;
        const SynopStatus st = synop_nn_verify_scheduler_choose_len(
            handle_, step_confidences.data(), step_confidences.size(), &len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return len;
    }
};
static_assert(
    sizeof(HardwareAwareConfidenceScheduler) == sizeof(void*),
    "synop::nn::HardwareAwareConfidenceScheduler must be 8 bytes"
);

// ============================================================================
// 8. Graph Neural Networks (GNN)
// ============================================================================

class GraphBatch {
    SYNOP_NN_RAII_BOILERPLATE_(GraphBatch, SynopNnGraphBatchHandle, synop_nn_graph_batch_free)
public:
    static Expected<GraphBatch> create(
        size_t num_nodes,
        std::span<const uint32_t> edge_src,
        std::span<const uint32_t> edge_dst,
        std::span<const uint32_t> node_graph_id = {},
        size_t num_graphs = 1
    ) noexcept {
        if (edge_src.size() != edge_dst.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "edge_src and edge_dst size mismatch");
        }
        SynopNnGraphBatchHandle* raw = nullptr;
        const SynopStatus st = synop_nn_graph_batch_new(
            num_nodes,
            edge_src.data(),
            edge_dst.data(),
            edge_src.size(),
            node_graph_id.empty() ? nullptr : node_graph_id.data(),
            num_graphs,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GraphBatch(raw);
    }

    [[nodiscard]] Expected<GraphBatchCounts> counts() const noexcept {
        GraphBatchCounts c{};
        const SynopStatus st = synop_nn_graph_batch_counts(handle_, &c.num_nodes, &c.num_edges);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return c;
    }

    [[nodiscard]] Expected<void> set_edge_attr(const Tensor& edge_attr) noexcept {
        const SynopStatus st = synop_nn_graph_batch_set_edge_attr(handle_, edge_attr.raw_handle());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<void> set_edge_type(std::span<const uint32_t> edge_type) noexcept {
        const SynopStatus st =
            synop_nn_graph_batch_set_edge_type(handle_, edge_type.data(), edge_type.size());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }
};
static_assert(sizeof(GraphBatch) == sizeof(void*), "synop::nn::GraphBatch must be 8 bytes");

class GcnConv {
    SYNOP_NN_RAII_BOILERPLATE_(GcnConv, SynopNnGcnConvHandle, synop_nn_gcn_conv_free)
public:
    static Expected<GcnConv> create(
        size_t in_features,
        size_t out_features,
        uint64_t seed = 42
    ) noexcept {
        SynopNnGcnConvHandle* raw = nullptr;
        const SynopStatus st = synop_nn_gcn_conv_new(in_features, out_features, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GcnConv(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(
        const Tensor& x,
        const Tensor& edge_src,
        const Tensor& edge_dst,
        const Tensor& edge_weight
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_gcn_conv_forward(
            handle_,
            x.raw_handle(),
            edge_src.raw_handle(),
            edge_dst.raw_handle(),
            edge_weight.raw_handle(),
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(GcnConv) == sizeof(void*), "synop::nn::GcnConv must be 8 bytes");

class GraphLayer {
    SYNOP_NN_RAII_BOILERPLATE_(GraphLayer, SynopNnGraphLayerHandle, synop_nn_graph_layer_free)
public:
    static Expected<GraphLayer> gatv2(
        size_t in_dim,
        size_t out_head_dim,
        size_t num_heads,
        float neg_slope = 0.2f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnGraphLayerHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_graph_gatv2_new(in_dim, out_head_dim, num_heads, neg_slope, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GraphLayer(raw);
    }

    static Expected<GraphLayer> graphsage(
        size_t in_dim,
        size_t out_dim,
        ScatterReduceOp agg = ScatterReduceOp::Mean,
        bool l2_normalize = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnGraphLayerHandle* raw = nullptr;
        const SynopStatus st = synop_nn_graph_sage_new(
            in_dim, out_dim, static_cast<uint32_t>(agg), l2_normalize, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GraphLayer(raw);
    }

    static Expected<GraphLayer> gin(
        size_t in_dim,
        size_t hidden_dim,
        size_t out_dim,
        float init_eps = 0.0f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnGraphLayerHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_graph_gin_new(in_dim, hidden_dim, out_dim, init_eps, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GraphLayer(raw);
    }

    static Expected<GraphLayer> mpnn_edge(
        size_t node_dim,
        size_t edge_dim,
        size_t out_dim,
        uint64_t seed = 42
    ) noexcept {
        SynopNnGraphLayerHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_graph_mpnn_edge_new(node_dim, edge_dim, out_dim, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GraphLayer(raw);
    }

    static Expected<GraphLayer> rgcn(
        size_t in_dim,
        size_t out_dim,
        size_t num_relations,
        size_t num_bases = 2,
        uint64_t seed = 42
    ) noexcept {
        SynopNnGraphLayerHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_graph_rgcn_new(in_dim, out_dim, num_relations, num_bases, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GraphLayer(raw);
    }

    static Expected<GraphLayer> global_pool(
        ScatterReduceOp op = ScatterReduceOp::Mean
    ) noexcept {
        SynopNnGraphLayerHandle* raw = nullptr;
        const SynopStatus st = synop_nn_graph_global_pool_new(static_cast<uint32_t>(op), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GraphLayer(raw);
    }

    static Expected<GraphLayer> gps_block(
        size_t hidden_size,
        size_t num_heads,
        size_t ffn_hidden = 0,
        uint64_t seed = 42
    ) noexcept {
        SynopNnGraphLayerHandle* raw = nullptr;
        const size_t ff = ffn_hidden == 0 ? hidden_size * 2 : ffn_hidden;
        const SynopStatus st =
            synop_nn_graph_gps_block_new(hidden_size, num_heads, ff, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GraphLayer(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x, const GraphBatch& graph) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_graph_layer_forward(handle_, x.raw_handle(), graph.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(GraphLayer) == sizeof(void*), "synop::nn::GraphLayer must be 8 bytes");

// ============================================================================
// 9. Neuromorphic SNN
// ============================================================================

class LifNeuron {
    SYNOP_NN_RAII_BOILERPLATE_(LifNeuron, SynopNnLifHandle, synop_nn_lif_free)
public:
    static Expected<LifNeuron> create(
        float beta = 0.9f,
        float threshold = 1.0f,
        float surrogate_alpha = 2.0f
    ) noexcept {
        SynopNnLifHandle* raw = nullptr;
        const SynopStatus st = synop_nn_lif_new(beta, threshold, surrogate_alpha, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LifNeuron(raw);
    }

    [[nodiscard]] Expected<LifStepOutput> step(
        const Tensor& x,
        const Tensor& v_prev
    ) const noexcept {
        SynopTensorHandle* sp = nullptr;
        SynopTensorHandle* vn = nullptr;
        const SynopStatus st =
            synop_nn_lif_step(handle_, x.raw_handle(), v_prev.raw_handle(), &sp, &vn);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return LifStepOutput{Tensor(sp), Tensor(vn)};
    }
};
static_assert(sizeof(LifNeuron) == sizeof(void*), "synop::nn::LifNeuron must be 8 bytes");

class PlifNeuron {
    SYNOP_NN_RAII_BOILERPLATE_(PlifNeuron, SynopNnPlifHandle, synop_nn_plif_free)
public:
    static Expected<PlifNeuron> create(
        size_t num_neurons,
        float init_beta = 0.9f,
        float threshold = 1.0f,
        SurrogateGradKind surrogate = SurrogateGradKind::FastSigmoid,
        float surrogate_alpha = 4.0f,
        SpikeResetMode reset_mode = SpikeResetMode::SubtractSoft
    ) noexcept {
        SynopNnPlifHandle* raw = nullptr;
        const SynopStatus st = synop_nn_plif_new(
            num_neurons,
            init_beta,
            threshold,
            static_cast<uint32_t>(surrogate),
            surrogate_alpha,
            static_cast<uint32_t>(reset_mode),
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return PlifNeuron(raw);
    }

    [[nodiscard]] Expected<PlifStepOutput> step(
        const Tensor& x,
        const Tensor& v_prev
    ) const noexcept {
        SynopTensorHandle* sp = nullptr;
        SynopTensorHandle* vn = nullptr;
        SynopTensorHandle* vp = nullptr;
        const SynopStatus st =
            synop_nn_plif_step(handle_, x.raw_handle(), v_prev.raw_handle(), &sp, &vn, &vp);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return PlifStepOutput{Tensor(sp), Tensor(vn), Tensor(vp)};
    }

    [[nodiscard]] Expected<std::vector<float>> effective_betas(size_t num_neurons) const {
        std::vector<float> buf(num_neurons, 0.0f);
        size_t out_len = 0;
        const SynopStatus st =
            synop_nn_plif_effective_betas(handle_, buf.data(), buf.size(), &out_len);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        buf.resize(out_len);
        return buf;
    }
};
static_assert(sizeof(PlifNeuron) == sizeof(void*), "synop::nn::PlifNeuron must be 8 bytes");

class AlifNeuron {
    SYNOP_NN_RAII_BOILERPLATE_(AlifNeuron, SynopNnAlifHandle, synop_nn_alif_free)
public:
    static Expected<AlifNeuron> create(
        float beta_mem = 0.9f,
        float rho_adapt = 0.95f,
        float base_threshold = 1.0f,
        float beta_adapt = 0.2f,
        SpikeResetMode reset_mode = SpikeResetMode::SubtractSoft
    ) noexcept {
        SynopNnAlifHandle* raw = nullptr;
        const SynopStatus st = synop_nn_alif_new(
            beta_mem, rho_adapt, base_threshold, beta_adapt, static_cast<uint32_t>(reset_mode), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AlifNeuron(raw);
    }

    [[nodiscard]] Expected<AlifStepOutput> step(
        const Tensor& x,
        const Tensor& v_prev,
        const Tensor& a_prev
    ) const noexcept {
        SynopTensorHandle* sp = nullptr;
        SynopTensorHandle* vn = nullptr;
        SynopTensorHandle* an = nullptr;
        SynopTensorHandle* th = nullptr;
        const SynopStatus st = synop_nn_alif_step(
            handle_, x.raw_handle(), v_prev.raw_handle(), a_prev.raw_handle(), &sp, &vn, &an, &th
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AlifStepOutput{Tensor(sp), Tensor(vn), Tensor(an), Tensor(th)};
    }
};
static_assert(sizeof(AlifNeuron) == sizeof(void*), "synop::nn::AlifNeuron must be 8 bytes");

class AelifNeuron {
    SYNOP_NN_RAII_BOILERPLATE_(AelifNeuron, SynopNnAelifHandle, synop_nn_aelif_free)
public:
    static Expected<AelifNeuron> create(
        size_t num_neurons,
        AelifPreset preset = AelifPreset::Adapting,
        SurrogateGradKind surrogate = SurrogateGradKind::FastSigmoid,
        float surrogate_alpha = 4.0f
    ) noexcept {
        SynopNnAelifHandle* raw = nullptr;
        const SynopStatus st = synop_nn_aelif_new(
            num_neurons,
            static_cast<uint32_t>(preset),
            static_cast<uint32_t>(surrogate),
            surrogate_alpha,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AelifNeuron(raw);
    }

    [[nodiscard]] Expected<AelifStepOutput> step(
        const Tensor& current,
        const Tensor& v_prev,
        const Tensor& w_prev
    ) const noexcept {
        SynopTensorHandle* sp = nullptr;
        SynopTensorHandle* vn = nullptr;
        SynopTensorHandle* wn = nullptr;
        SynopTensorHandle* vp = nullptr;
        const SynopStatus st = synop_nn_aelif_step(
            handle_,
            current.raw_handle(),
            v_prev.raw_handle(),
            w_prev.raw_handle(),
            &sp,
            &vn,
            &wn,
            &vp
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AelifStepOutput{Tensor(sp), Tensor(vn), Tensor(wn), Tensor(vp)};
    }
};
static_assert(sizeof(AelifNeuron) == sizeof(void*), "synop::nn::AelifNeuron must be 8 bytes");

class AelifSpikingBlock {
    SYNOP_NN_RAII_BOILERPLATE_(
        AelifSpikingBlock,
        SynopNnAelifBlockHandle,
        synop_nn_aelif_block_free
    )
public:
    static Expected<AelifSpikingBlock> create(
        size_t hidden_dim,
        size_t time_steps = 4,
        AelifPreset preset = AelifPreset::Adapting,
        uint64_t seed = 42
    ) noexcept {
        SynopNnAelifBlockHandle* raw = nullptr;
        const SynopStatus st = synop_nn_aelif_block_new(
            hidden_dim, time_steps, static_cast<uint32_t>(preset), seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AelifSpikingBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_aelif_block_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(AelifSpikingBlock) == sizeof(void*),
    "synop::nn::AelifSpikingBlock must be 8 bytes"
);

class IzhikevichNeuron {
    SYNOP_NN_RAII_BOILERPLATE_(IzhikevichNeuron, SynopNnIzhikevichHandle, synop_nn_izhikevich_free)
public:
    static Expected<IzhikevichNeuron> create(
        IzhikevichPreset preset = IzhikevichPreset::RegularSpiking
    ) noexcept {
        SynopNnIzhikevichHandle* raw = nullptr;
        const SynopStatus st = synop_nn_izhikevich_new(static_cast<uint32_t>(preset), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return IzhikevichNeuron(raw);
    }

    [[nodiscard]] Expected<IzhikevichState> init_state(size_t n) const {
        IzhikevichState s{};
        s.v.resize(n, 0.0f);
        s.u.resize(n, 0.0f);
        const SynopStatus st = synop_nn_izhikevich_init_state(handle_, n, s.v.data(), s.u.data());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return s;
    }

    [[nodiscard]] Expected<std::vector<float>> step(
        std::span<const float> i_ext,
        std::span<float> v_inout,
        std::span<float> u_inout
    ) const {
        if (i_ext.size() != v_inout.size() || i_ext.size() != u_inout.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "izhikevich step slice length mismatch");
        }
        std::vector<float> spikes(i_ext.size(), 0.0f);
        const SynopStatus st = synop_nn_izhikevich_step(
            handle_, i_ext.data(), i_ext.size(), v_inout.data(), u_inout.data(), spikes.data()
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return spikes;
    }
};
static_assert(
    sizeof(IzhikevichNeuron) == sizeof(void*),
    "synop::nn::IzhikevichNeuron must be 8 bytes"
);

class SpikformerBlock {
    SYNOP_NN_RAII_BOILERPLATE_(SpikformerBlock, SynopNnSpikformerHandle, synop_nn_spikformer_free)
public:
    static Expected<SpikformerBlock> create(
        size_t hidden_size,
        size_t num_heads,
        size_t ffn_hidden = 0,
        size_t num_timesteps = 4,
        float beta = 0.9f,
        float threshold = 1.0f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnSpikformerHandle* raw = nullptr;
        const size_t ff = ffn_hidden == 0 ? hidden_size * 2 : ffn_hidden;
        const SynopStatus st = synop_nn_spikformer_new(
            hidden_size, num_heads, ff, num_timesteps, beta, threshold, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SpikformerBlock(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_spikformer_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(SpikformerBlock) == sizeof(void*),
    "synop::nn::SpikformerBlock must be 8 bytes"
);

class BitPackedSpikeLinear {
    SYNOP_NN_RAII_BOILERPLATE_(
        BitPackedSpikeLinear,
        SynopNnBitPackedLinearHandle,
        synop_nn_bitpacked_linear_free
    )
public:
    static Expected<BitPackedSpikeLinear> create(
        size_t in_features,
        size_t out_features,
        bool bias = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnBitPackedLinearHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_bitpacked_linear_new(in_features, out_features, bias, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return BitPackedSpikeLinear(raw);
    }

    [[nodiscard]] Expected<BitPackedOutput> forward_events(const Tensor& spikes) const noexcept {
        SynopTensorHandle* raw = nullptr;
        SynopNnBitPackedStats stats{};
        const SynopStatus st =
            synop_nn_bitpacked_linear_forward(handle_, spikes.raw_handle(), &raw, &stats);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return BitPackedOutput{Tensor(raw), stats};
    }
};
static_assert(
    sizeof(BitPackedSpikeLinear) == sizeof(void*),
    "synop::nn::BitPackedSpikeLinear must be 8 bytes"
);

class EpropLinear {
    SYNOP_NN_RAII_BOILERPLATE_(EpropLinear, SynopNnEpropLinearHandle, synop_nn_eprop_linear_free)
public:
    static Expected<EpropLinear> create(
        size_t in_features,
        size_t out_features,
        float beta_mem = 0.9f,
        float threshold = 1.0f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnEpropLinearHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_eprop_linear_new(in_features, out_features, beta_mem, threshold, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return EpropLinear(raw);
    }

    [[nodiscard]] Expected<std::vector<float>> step_and_accumulate(
        std::span<const float> x_pre,
        size_t out_features,
        std::span<const float> learning_signal = {}
    ) {
        std::vector<float> spikes(out_features, 0.0f);
        size_t out_len = 0;
        const SynopStatus st = synop_nn_eprop_linear_step(
            handle_,
            x_pre.data(),
            x_pre.size(),
            learning_signal.empty() ? nullptr : learning_signal.data(),
            learning_signal.size(),
            spikes.data(),
            spikes.size(),
            &out_len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        spikes.resize(out_len);
        return spikes;
    }
};
static_assert(sizeof(EpropLinear) == sizeof(void*), "synop::nn::EpropLinear must be 8 bytes");

class StdpSynapse {
    SYNOP_NN_RAII_BOILERPLATE_(StdpSynapse, SynopNnStdpSynapseHandle, synop_nn_stdp_synapse_free)
public:
    static Expected<StdpSynapse> create(
        size_t in_features,
        size_t out_features,
        float init_weight = 0.5f,
        float decay_pre = 0.9f,
        float decay_post = 0.9f,
        float a_plus = 0.01f,
        float a_minus = 0.01f
    ) noexcept {
        SynopNnStdpSynapseHandle* raw = nullptr;
        const SynopStatus st = synop_nn_stdp_synapse_new(
            in_features, out_features, init_weight, decay_pre, decay_post, a_plus, a_minus, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return StdpSynapse(raw);
    }

    [[nodiscard]] Expected<void> update(
        std::span<const float> s_pre,
        std::span<const float> s_post
    ) noexcept {
        const SynopStatus st = synop_nn_stdp_synapse_update(
            handle_, s_pre.data(), s_pre.size(), s_post.data(), s_post.size()
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<std::vector<float>> weight(size_t total_weights) const {
        std::vector<float> buf(total_weights, 0.0f);
        size_t out_len = 0;
        const SynopStatus st =
            synop_nn_stdp_synapse_copy_weight(handle_, buf.data(), buf.size(), &out_len);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        buf.resize(out_len);
        return buf;
    }
};
static_assert(sizeof(StdpSynapse) == sizeof(void*), "synop::nn::StdpSynapse must be 8 bytes");

// ============================================================================
// 10. Embodied World Models & TensorDataset / DataLoader
// ============================================================================

class ActionConditionedDynamics {
    SYNOP_NN_RAII_BOILERPLATE_(
        ActionConditionedDynamics,
        SynopNnActionDynamicsHandle,
        synop_nn_action_dynamics_free
    )
public:
    static Expected<ActionConditionedDynamics> create(
        size_t d_latent,
        size_t d_action,
        size_t d_cond,
        size_t n_heads,
        size_t d_ff = 0,
        bool with_reward_head = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnActionDynamicsHandle* raw = nullptr;
        const size_t ff = d_ff == 0 ? d_latent * 2 : d_ff;
        const SynopStatus st = synop_nn_action_dynamics_new(
            d_latent, d_action, d_cond, n_heads, ff, with_reward_head, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ActionConditionedDynamics(raw);
    }

    [[nodiscard]] Expected<ActionDynamicsStepOutput> step_dynamics(
        const Tensor& latent,
        const Tensor& action
    ) const noexcept {
        SynopTensorHandle* next_z = nullptr;
        SynopTensorHandle* rew = nullptr;
        const SynopStatus st = synop_nn_action_dynamics_step(
            handle_, latent.raw_handle(), action.raw_handle(), &next_z, &rew
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        ActionDynamicsStepOutput out{};
        out.next_latent = Tensor(next_z);
        if (rew != nullptr) {
            out.reward = Tensor(rew);
        }
        return out;
    }
};
static_assert(
    sizeof(ActionConditionedDynamics) == sizeof(void*),
    "synop::nn::ActionConditionedDynamics must be 8 bytes"
);

class ContinuousActionHead {
    SYNOP_NN_RAII_BOILERPLATE_(
        ContinuousActionHead,
        SynopNnActionHeadHandle,
        synop_nn_action_head_free
    )
public:
    static Expected<ContinuousActionHead> create(
        size_t d_cond,
        size_t d_hidden,
        size_t horizon,
        size_t action_dim,
        ActionHeadMode mode = ActionHeadMode::DirectRegression,
        float limit = 1.0f,
        std::optional<float> max_delta = std::nullopt,
        uint64_t seed = 42
    ) noexcept {
        SynopNnActionHeadHandle* raw = nullptr;
        const SynopStatus st = synop_nn_action_head_new(
            d_cond,
            d_hidden,
            horizon,
            action_dim,
            static_cast<uint32_t>(mode),
            limit,
            max_delta.value_or(0.0f),
            max_delta.has_value(),
            seed,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ContinuousActionHead(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& cond) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_action_head_forward(handle_, cond.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(
    sizeof(ContinuousActionHead) == sizeof(void*),
    "synop::nn::ContinuousActionHead must be 8 bytes"
);

class TensorDataset {
    SYNOP_NN_RAII_BOILERPLATE_(
        TensorDataset,
        SynopNnTensorDatasetHandle,
        synop_nn_tensor_dataset_free
    )
public:
    static Expected<TensorDataset> create(
        std::span<const float> features,
        std::span<const float> targets,
        size_t feat_dim,
        size_t tgt_dim
    ) noexcept {
        SynopNnTensorDatasetHandle* raw = nullptr;
        const SynopStatus st = synop_nn_tensor_dataset_new(
            features.data(), features.size(), targets.data(), targets.size(), feat_dim, tgt_dim, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TensorDataset(raw);
    }

    [[nodiscard]] Expected<size_t> len() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_nn_tensor_dataset_len(handle_, &n);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return n;
    }

    [[nodiscard]] Expected<DatasetSample> get(
        size_t index,
        size_t feat_dim,
        size_t tgt_dim
    ) const {
        DatasetSample s{};
        s.features.resize(feat_dim, 0.0f);
        s.targets.resize(tgt_dim, 0.0f);
        size_t flen = 0;
        size_t tlen = 0;
        const SynopStatus st = synop_nn_tensor_dataset_get(
            handle_,
            index,
            s.features.data(),
            s.features.size(),
            &flen,
            s.targets.data(),
            s.targets.size(),
            &tlen
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        s.features.resize(flen);
        s.targets.resize(tlen);
        return s;
    }
};
static_assert(sizeof(TensorDataset) == sizeof(void*), "synop::nn::TensorDataset must be 8 bytes");

class DataLoader {
    SYNOP_NN_RAII_BOILERPLATE_(DataLoader, SynopNnDataLoaderHandle, synop_nn_data_loader_free)
public:
    static Expected<DataLoader> create(
        const TensorDataset& dataset,
        size_t batch_size,
        SamplerKind sampler = SamplerKind::Sequential,
        uint64_t seed = 42,
        std::span<const double> weights = {},
        size_t num_samples = 0,
        bool drop_last = false,
        size_t prefetch_factor = 2
    ) noexcept {
        SynopNnDataLoaderHandle* raw = nullptr;
        const SynopStatus st = synop_nn_data_loader_new(
            dataset.raw_handle(),
            batch_size,
            static_cast<uint32_t>(sampler),
            seed,
            weights.empty() ? nullptr : weights.data(),
            weights.size(),
            num_samples,
            drop_last,
            prefetch_factor,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return DataLoader(raw);
    }

    [[nodiscard]] Expected<size_t> count_batches(
        size_t epoch = 0,
        size_t start_batch_idx = 0
    ) const noexcept {
        size_t n = 0;
        const SynopStatus st =
            synop_nn_data_loader_count_batches(handle_, epoch, start_batch_idx, &n);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return n;
    }

    [[nodiscard]] Expected<DataLoaderBatch> collect_batch(
        size_t epoch,
        size_t batch_idx,
        size_t feat_cap,
        size_t tgt_cap
    ) const {
        DataLoaderBatch b{};
        b.features.resize(feat_cap, 0.0f);
        b.targets.resize(tgt_cap, 0.0f);
        size_t flen = 0;
        size_t tlen = 0;
        const SynopStatus st = synop_nn_data_loader_collect_batch(
            handle_,
            epoch,
            batch_idx,
            &b.batch_size,
            b.features.data(),
            b.features.size(),
            &flen,
            b.targets.data(),
            b.targets.size(),
            &tlen
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        b.features.resize(flen);
        b.targets.resize(tlen);
        return b;
    }
};
static_assert(sizeof(DataLoader) == sizeof(void*), "synop::nn::DataLoader must be 8 bytes");

// ============================================================================
// 12. Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
// ============================================================================

class SwinWindowAttention {
    SYNOP_NN_RAII_BOILERPLATE_(
        SwinWindowAttention,
        SynopNnSwinWindowAttnHandle,
        synop_nn_swin_window_attn_free
    )
public:
    static Expected<SwinWindowAttention> create(
        size_t d_model,
        size_t n_heads,
        size_t window_size,
        size_t shift_size = 0,
        uint64_t seed = 42
    ) noexcept {
        SynopNnSwinWindowAttnHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_swin_window_attn_new(d_model, n_heads, window_size, shift_size, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SwinWindowAttention(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_swin_window_attn_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(SwinWindowAttention) == sizeof(void*), "8-byte RAII handle");

class AxialAttention {
    SYNOP_NN_RAII_BOILERPLATE_(AxialAttention, SynopNnAxialAttnHandle, synop_nn_axial_attn_free)
public:
    static Expected<AxialAttention> create(
        size_t d_model,
        size_t n_heads,
        bool include_time_axis = false,
        bool causal_time = false,
        uint64_t seed = 42
    ) noexcept {
        SynopNnAxialAttnHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_axial_attn_new(d_model, n_heads, include_time_axis, causal_time, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AxialAttention(raw);
    }

    [[nodiscard]] Expected<Tensor> forward_2d(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_axial_attn_forward_2d(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> forward_3d(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_axial_attn_forward_3d(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(AxialAttention) == sizeof(void*), "8-byte RAII handle");

class MMDiTBlock {
    SYNOP_NN_RAII_BOILERPLATE_(MMDiTBlock, SynopNnMMDiTBlockHandle, synop_nn_mmdit_block_free)
public:
    static Expected<MMDiTBlock> create(
        size_t d_model,
        size_t d_cond,
        size_t n_heads,
        size_t d_ff,
        bool qk_norm = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnMMDiTBlockHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_mmdit_block_new(d_model, d_cond, n_heads, d_ff, qk_norm, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return MMDiTBlock(raw);
    }

    [[nodiscard]] Expected<std::pair<Tensor, Tensor>> forward(
        const Tensor& stream_a,
        const Tensor& stream_b,
        const Tensor& cond
    ) const noexcept {
        SynopTensorHandle* oa = nullptr;
        SynopTensorHandle* ob = nullptr;
        const SynopStatus st = synop_nn_mmdit_block_forward(
            handle_, stream_a.raw_handle(), stream_b.raw_handle(), cond.raw_handle(), &oa, &ob
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return std::pair<Tensor, Tensor>(Tensor(oa), Tensor(ob));
    }
};
static_assert(sizeof(MMDiTBlock) == sizeof(void*), "8-byte RAII handle");

class AudioVisualSyncBlock {
    SYNOP_NN_RAII_BOILERPLATE_(
        AudioVisualSyncBlock,
        SynopNnAudioVisualSyncHandle,
        synop_nn_audiovisual_sync_free
    )
public:
    static Expected<AudioVisualSyncBlock> create(
        size_t d_model,
        size_t n_heads,
        float temporal_sigma = 0.25f,
        uint64_t seed = 42
    ) noexcept {
        SynopNnAudioVisualSyncHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_audiovisual_sync_new(d_model, n_heads, temporal_sigma, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AudioVisualSyncBlock(raw);
    }

    [[nodiscard]] Expected<std::pair<Tensor, Tensor>> forward(
        const Tensor& video,
        const Tensor& audio
    ) const noexcept {
        SynopTensorHandle* ov = nullptr;
        SynopTensorHandle* oa = nullptr;
        const SynopStatus st = synop_nn_audiovisual_sync_forward(
            handle_, video.raw_handle(), audio.raw_handle(), &ov, &oa
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return std::pair<Tensor, Tensor>(Tensor(ov), Tensor(oa));
    }
};
static_assert(sizeof(AudioVisualSyncBlock) == sizeof(void*), "8-byte RAII handle");

class CausalConv3d {
    SYNOP_NN_RAII_BOILERPLATE_(CausalConv3d, SynopNnCausalConv3dHandle, synop_nn_causal_conv3d_free)
public:
    static Expected<CausalConv3d> create(
        size_t in_channels,
        size_t out_channels,
        size_t kt,
        size_t kh,
        size_t kw,
        size_t st_t = 1,
        size_t st_h = 1,
        size_t st_w = 1,
        size_t pad_h = 0,
        size_t pad_w = 0,
        bool with_bias = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnCausalConv3dHandle* raw = nullptr;
        const SynopStatus st = synop_nn_causal_conv3d_new(
            in_channels, out_channels, kt, kh, kw, st_t, st_h, st_w, pad_h, pad_w, with_bias, seed,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return CausalConv3d(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_causal_conv3d_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(CausalConv3d) == sizeof(void*), "8-byte RAII handle");

class ConvTranspose1d {
    SYNOP_NN_RAII_BOILERPLATE_(
        ConvTranspose1d,
        SynopNnConvTranspose1dHandle,
        synop_nn_conv_transpose1d_free
    )
public:
    static Expected<ConvTranspose1d> create(
        size_t in_channels,
        size_t out_channels,
        size_t kernel_size,
        size_t stride = 1,
        size_t padding = 0,
        size_t output_padding = 0,
        bool with_bias = true,
        uint64_t seed = 42
    ) noexcept {
        SynopNnConvTranspose1dHandle* raw = nullptr;
        const SynopStatus st = synop_nn_conv_transpose1d_new(
            in_channels, out_channels, kernel_size, stride, padding, output_padding, with_bias,
            seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ConvTranspose1d(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_conv_transpose1d_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(ConvTranspose1d) == sizeof(void*), "8-byte RAII handle");

class SnakeActivation {
    SYNOP_NN_RAII_BOILERPLATE_(
        SnakeActivation,
        SynopNnSnakeActivationHandle,
        synop_nn_snake_activation_free
    )
public:
    static Expected<SnakeActivation> create(size_t channels) noexcept {
        SynopNnSnakeActivationHandle* raw = nullptr;
        const SynopStatus st = synop_nn_snake_activation_new(channels, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SnakeActivation(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& x) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_snake_activation_forward(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(SnakeActivation) == sizeof(void*), "8-byte RAII handle");

class TriangleAttention {
    SYNOP_NN_RAII_BOILERPLATE_(
        TriangleAttention,
        SynopNnTriangleAttnHandle,
        synop_nn_triangle_attn_free
    )
public:
    static Expected<TriangleAttention> create(
        size_t c_z,
        size_t c_hidden,
        size_t n_heads,
        bool ending_node = false,
        uint64_t seed = 42
    ) noexcept {
        SynopNnTriangleAttnHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_triangle_attn_new(c_z, c_hidden, n_heads, ending_node, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TriangleAttention(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& z) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_triangle_attn_forward(handle_, z.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(TriangleAttention) == sizeof(void*), "8-byte RAII handle");

class TriangleMultiplicativeUpdate {
    SYNOP_NN_RAII_BOILERPLATE_(
        TriangleMultiplicativeUpdate,
        SynopNnTriangleMultHandle,
        synop_nn_triangle_mult_free
    )
public:
    static Expected<TriangleMultiplicativeUpdate> create(
        size_t c_z,
        size_t c_hidden,
        bool incoming = false,
        uint64_t seed = 42
    ) noexcept {
        SynopNnTriangleMultHandle* raw = nullptr;
        const SynopStatus st =
            synop_nn_triangle_mult_new(c_z, c_hidden, incoming, seed, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TriangleMultiplicativeUpdate(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(const Tensor& z) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_triangle_mult_forward(handle_, z.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(TriangleMultiplicativeUpdate) == sizeof(void*), "8-byte RAII handle");

class InvariantPointAttention {
    SYNOP_NN_RAII_BOILERPLATE_(InvariantPointAttention, SynopNnIpaHandle, synop_nn_ipa_free)
public:
    static Expected<InvariantPointAttention> create(
        size_t c_s,
        size_t c_z,
        size_t c_hidden,
        size_t n_heads,
        size_t n_qk_points = 4,
        size_t n_v_points = 4,
        uint64_t seed = 42
    ) noexcept {
        SynopNnIpaHandle* raw = nullptr;
        const SynopStatus st = synop_nn_ipa_new(
            c_s, c_z, c_hidden, n_heads, n_qk_points, n_v_points, seed, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return InvariantPointAttention(raw);
    }

    [[nodiscard]] Expected<Tensor> forward(
        const Tensor& s,
        const Tensor& z,
        const Tensor& quats,
        const Tensor& trans
    ) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_nn_ipa_forward(
            handle_, s.raw_handle(), z.raw_handle(), quats.raw_handle(), trans.raw_handle(), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }
};
static_assert(sizeof(InvariantPointAttention) == sizeof(void*), "8-byte RAII handle");

#undef SYNOP_NN_RAII_BOILERPLATE_

// ============================================================================
// 13. NAVER DLoop Confidence-Gated Speculative Drafting
// ============================================================================

[[nodiscard]] inline Expected<float> dloop_stage_confidence(
    std::span<const float> probs,
    DLoopConfidenceMetric metric = DLoopConfidenceMetric::SumLogProb
) noexcept {
    float score = 0.0f;
    const SynopStatus st = synop_nn_dloop_stage_confidence(
        probs.data(), probs.size(), static_cast<uint32_t>(metric), &score
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return score;
}

// ============================================================================
// 14. Looped Diffusion & Real-Time Chunking (RTC) Stitching
// ============================================================================

[[nodiscard]] inline Expected<std::vector<float>> rtc_blend_prefix_inpaint(
    std::span<const float> prev_chunk,
    std::span<const float> proposed_chunk,
    size_t horizon,
    size_t action_dim,
    size_t committed_prefix_len,
    size_t delay_steps,
    float soft_mask_decay = 2.0f
) {
    if (horizon == 0 || action_dim == 0) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "rtc_blend_prefix_inpaint requires horizon > 0 and action_dim > 0"
        );
    }
    if (horizon > static_cast<size_t>(-1) / action_dim) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "rtc_blend_prefix_inpaint: horizon * action_dim overflow"
        );
    }
    const size_t total = horizon * action_dim;
    if (prev_chunk.size() != total || proposed_chunk.size() != total) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "rtc_blend_prefix_inpaint: chunk lengths must equal horizon * action_dim"
        );
    }
    std::vector<float> out(total, 0.0f);
    const SynopStatus st = synop_rtc_blend_prefix_inpaint(
        prev_chunk.data(),
        proposed_chunk.data(),
        horizon,
        action_dim,
        committed_prefix_len,
        delay_steps,
        soft_mask_decay,
        out.data(),
        out.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<Tensor> latent_cycle_shift_frames(
    const Tensor& video_latent,
    size_t shift_offset,
    bool inverse = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_latent_cycle_shift_frames(
        video_latent.raw_handle(),
        shift_offset,
        static_cast<uint8_t>(inverse ? 1u : 0u),
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> latent_cycle_unshift_frames(
    const Tensor& shifted,
    size_t shift_offset
) noexcept {
    return latent_cycle_shift_frames(shifted, shift_offset, true);
}

} // namespace synop::nn

#endif // SYNOP_NN_HPP_
