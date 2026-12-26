#pragma once

#include <array>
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
#include "synop/synop_c_compute.h"
#include "synop/tensor.hpp"

namespace synop::compute {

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

template <size_t N>
[[nodiscard]] inline bool copy_sv_to_cstr(std::string_view sv, char (&dst)[N]) noexcept {
    if (sv.size() >= N) {
        return false;
    }
    if (!sv.empty()) {
        std::memcpy(dst, sv.data(), sv.size());
    }
    dst[sv.size()] = '\0';
    return true;
}

} // namespace detail

// ============================================================================
// Strongly-Typed Dispatch Enums
// ============================================================================

enum class BinaryOp : uint32_t {
    Add = SYNOP_BINARY_ADD,
    Sub = SYNOP_BINARY_SUB,
    Mul = SYNOP_BINARY_MUL,
    Div = SYNOP_BINARY_DIV,
    Max = SYNOP_BINARY_MAX,
    Min = SYNOP_BINARY_MIN,
};

enum class CmpOp : uint32_t {
    Eq = SYNOP_CMP_EQ,
    Ne = SYNOP_CMP_NE,
    Lt = SYNOP_CMP_LT,
    Le = SYNOP_CMP_LE,
    Gt = SYNOP_CMP_GT,
    Ge = SYNOP_CMP_GE,
};

enum class UnaryOp : uint32_t {
    Exp = SYNOP_UNARY_EXP,
    Log = SYNOP_UNARY_LOG,
    Sqrt = SYNOP_UNARY_SQRT,
    Rsqrt = SYNOP_UNARY_RSQRT,
    Abs = SYNOP_UNARY_ABS,
    Neg = SYNOP_UNARY_NEG,
    Sin = SYNOP_UNARY_SIN,
    Cos = SYNOP_UNARY_COS,
    PowScalar = SYNOP_UNARY_POW_SCALAR,
    Clamp = SYNOP_UNARY_CLAMP,
};

enum class ActivationOp : uint32_t {
    Relu = SYNOP_ACT_RELU,
    Gelu = SYNOP_ACT_GELU,
    Silu = SYNOP_ACT_SILU,
    Sigmoid = SYNOP_ACT_SIGMOID,
    Tanh = SYNOP_ACT_TANH,
    GeluExact = SYNOP_ACT_GELU_EXACT,
    LeakyRelu = SYNOP_ACT_LEAKY_RELU,
    Elu = SYNOP_ACT_ELU,
    Selu = SYNOP_ACT_SELU,
    Celu = SYNOP_ACT_CELU,
    Relu6 = SYNOP_ACT_RELU6,
    Hardswish = SYNOP_ACT_HARDSWISH,
    Hardsigmoid = SYNOP_ACT_HARDSIGMOID,
    Hardtanh = SYNOP_ACT_HARDTANH,
    Mish = SYNOP_ACT_MISH,
    Softplus = SYNOP_ACT_SOFTPLUS,
    Softsign = SYNOP_ACT_SOFTSIGN,
    LogSigmoid = SYNOP_ACT_LOG_SIGMOID,
};

enum class InterpolateMode : uint32_t {
    Nearest = SYNOP_INTERP_NEAREST,
    Bilinear = SYNOP_INTERP_BILINEAR,
};

enum class PadMode : uint32_t {
    Zero = SYNOP_PAD_ZERO,
    Reflection = SYNOP_PAD_REFLECTION,
    Replication = SYNOP_PAD_REPLICATION,
};

enum class LossReduction : uint32_t {
    Mean = SYNOP_LOSS_REDUCTION_MEAN,
    Sum = SYNOP_LOSS_REDUCTION_SUM,
    None = SYNOP_LOSS_REDUCTION_NONE,
};

enum class LinearAttnMode : uint32_t {
    Additive = SYNOP_LINEAR_ATTN_ADDITIVE,
    GatedDelta = SYNOP_LINEAR_ATTN_GATED_DELTA,
};

enum class KvCacheStorageMode : uint32_t {
    F32 = SYNOP_KV_CACHE_F32,
    Int8PerToken = SYNOP_KV_CACHE_INT8_PER_TOKEN,
    Fp8E4M3PerToken = SYNOP_KV_CACHE_FP8_E4M3_PER_TOKEN,
};

enum class GgufScheme : uint32_t {
    Q4_0 = SYNOP_GGUF_SCHEME_Q4_0,
    Q8_0 = SYNOP_GGUF_SCHEME_Q8_0,
    Q4_K = SYNOP_GGUF_SCHEME_Q4_K,
    Q6_K = SYNOP_GGUF_SCHEME_Q6_K,
};

enum class EvtActivationKind : uint32_t {
    None = SYNOP_EVT_ACT_NONE,
    Relu = SYNOP_EVT_ACT_RELU,
    Gelu = SYNOP_EVT_ACT_GELU,
    Silu = SYNOP_EVT_ACT_SILU,
    SwiGluInterleaved = SYNOP_EVT_ACT_SWIGLU_INTERLEAVED,
};

enum class SubCubicRecursionMode : int32_t {
    Auto = SYNOP_SUBCUBIC_RECURSION_AUTO,
    Cubic = SYNOP_SUBCUBIC_RECURSION_CUBIC,
    SwLevel1 = SYNOP_SUBCUBIC_RECURSION_SW1,
    SwLevel2 = SYNOP_SUBCUBIC_RECURSION_SW2,
};

enum class SubCubicPrecisionMode : uint32_t {
    Fp32 = SYNOP_SUBCUBIC_PRECISION_FP32,
    Bf16 = SYNOP_SUBCUBIC_PRECISION_BF16,
    Fp8E4m3Bf16Out = SYNOP_SUBCUBIC_PRECISION_FP8_E4M3_BF16_OUT,
    Fp4E2m1Bf16Out = SYNOP_SUBCUBIC_PRECISION_FP4_E2M1_BF16_OUT,
};

static_assert(
    sizeof(SynopSubCubicConfig) == 40 && alignof(SynopSubCubicConfig) == 8,
    "SynopSubCubicConfig ABI layout mismatch"
);
static_assert(
    sizeof(SynopSubCubicPlanResult) == 32 && alignof(SynopSubCubicPlanResult) == 8,
    "SynopSubCubicPlanResult ABI layout mismatch"
);

// ============================================================================
// Structured Multi-Tensor RAII Outputs & POD Views
// ============================================================================

struct LossGradOutput {
    float loss{0.0f};
    Tensor grad{};
};

struct FlashAttnOutput {
    Tensor output{};
    Tensor lse{};
    SynopFlashAttnReceipt receipt{};
};

struct RmsNormOutput {
    Tensor y{};
    Tensor rstd{};
};

struct LayerNormOutput {
    Tensor y{};
    Tensor mean{};
    Tensor rstd{};
};

struct GroupNormOutput {
    Tensor y{};
    Tensor mean{};
    Tensor rstd{};
};

struct BatchNorm2dOutput {
    Tensor y{};
    Tensor saved_mean{};
    Tensor saved_rstd{};
    Tensor new_running_mean{};
    Tensor new_running_var{};
};

struct TopkOutput {
    Tensor values{};
    Tensor indices{};
};

struct MaxPool2dOutput {
    Tensor y{};
    Tensor argmax{};
};

struct SdpaOutput {
    Tensor output{};
    Tensor lse{};
};

struct SsmScanOutput {
    Tensor y{};
    Tensor h{};
};

struct SparseAttnDensityOutput {
    Tensor output{};
    float active_density{0.0f};
};

struct TdtGreedyDecodeOutput {
    std::vector<uint32_t> tokens;
    std::vector<size_t> timestamps;
    size_t frames_skipped{0};
};

struct FastDctEncodeOutput {
    Tensor tokens_i32{};
    Tensor coeffs_f32{};
};

struct LifStepOutput {
    Tensor spikes{};
    Tensor v_next{};
    Tensor v_pre{};
};

struct AelifStepOutput {
    Tensor spikes{};
    Tensor v_next{};
    Tensor w_next{};
    Tensor v_pre{};
};

struct TttInnerStepOutput {
    Tensor y{};
    Tensor w_next{};
    Tensor b_next{};
};

struct LayerNormBwdOutput {
    Tensor dx{};
    Tensor dgamma{};
    Tensor dbeta{};
};

struct SdpaBwdOutput {
    Tensor dq{};
    Tensor dk{};
    Tensor dv{};
};

struct LossDualGradOutput {
    float loss{0.0f};
    Tensor dx1{};
    Tensor dx2{};
};

struct TripletLossGradOutput {
    float loss{0.0f};
    Tensor d_anchor{};
    Tensor d_positive{};
    Tensor d_negative{};
};

struct MaxMinOutput {
    Tensor values{};
    Tensor indices{};
};

struct LinearAttnOutput {
    Tensor y{};
    Tensor final_state{};
};

struct GumbelSampleOutput {
    uint32_t token{0};
    float prob{0.0f};
};

struct BinaryBwdOutput {
    Tensor da{};
    Tensor db{};
};

struct ConvBwdOutput {
    Tensor dx{};
    Tensor dw{};
    std::optional<Tensor> db{};
};

struct RmsNormBwdOutput {
    Tensor dx{};
    Tensor dweight{};
};

struct GroupNormBwdOutput {
    Tensor dx{};
    Tensor dgamma{};
    Tensor dbeta{};
};

struct GatedBwdOutput {
    Tensor dgate{};
    Tensor dup{};
};

struct SsmScanBwdOutput {
    Tensor dx{};
    Tensor da{};
    Tensor db{};
    Tensor dc{};
};

struct Fp8QuantizedWeight {
    Tensor w_fp8{};
    Tensor scale{};
};

struct FusedResidualRmsNormOutput {
    Tensor residual{};
    Tensor normed{};
};

struct GroupInt4PackedWeight {
    Tensor qweight{};
    Tensor scales{};
    std::optional<Tensor> qzeros{};
};

[[nodiscard]] inline std::string_view backend_name_view(
    const SynopFlashAttnReceipt& r
) noexcept {
    return detail::fixed_cstr_view(r.backend_name, sizeof(r.backend_name));
}

[[nodiscard]] inline std::string_view version_view(
    const SynopFlashAttnReceipt& r
) noexcept {
    return detail::fixed_cstr_view(r.version, sizeof(r.version));
}

[[nodiscard]] inline std::string_view arch_family_view(
    const SynopFlashAttnReceipt& r
) noexcept {
    return detail::fixed_cstr_view(r.arch_family, sizeof(r.arch_family));
}

// ============================================================================
// 1. Integer Tensor Ingress / Readback Helpers (`U32` & `I32`)
// ============================================================================

[[nodiscard]] inline Expected<Tensor> tensor_from_u32(
    std::span<const uint32_t> data,
    std::span<const int64_t> dims
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_tensor_from_u32(
        data.data(), data.size(), dims.data(), dims.size(), &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> tensor_from_i32(
    std::span<const int32_t> data,
    std::span<const int64_t> dims
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_tensor_from_i32(
        data.data(), data.size(), dims.data(), dims.size(), &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<std::vector<uint32_t>> tensor_to_vec_u32(const Tensor& t) {
    auto n = t.numel();
    if (!n) {
        return n.error();
    }
    std::vector<uint32_t> buf(n.value(), 0u);
    const SynopStatus st = synop_compute_tensor_copy_u32(t.raw_handle(), buf.data(), buf.size());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return buf;
}

[[nodiscard]] inline Expected<std::vector<int32_t>> tensor_to_vec_i32(const Tensor& t) {
    auto n = t.numel();
    if (!n) {
        return n.error();
    }
    std::vector<int32_t> buf(n.value(), 0);
    const SynopStatus st = synop_compute_tensor_copy_i32(t.raw_handle(), buf.data(), buf.size());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return buf;
}

// ============================================================================
// 2. 8-Byte Move-Only RAII Philox `Generator`
// ============================================================================

/// 8-byte move-only RAII wrapper around Rust's deterministic Philox `SynopGeneratorHandle`.
class Generator {
public:
    Generator() noexcept : handle_(nullptr) {}
    explicit Generator(SynopGeneratorHandle* raw) noexcept : handle_(raw) {}

    Generator(Generator&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    Generator& operator=(Generator&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;

    ~Generator() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_generator_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGeneratorHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGeneratorHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<Generator> create(uint64_t seed) noexcept {
        SynopGeneratorHandle* raw = nullptr;
        const SynopStatus st = synop_generator_new(seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Generator(raw);
    }

    [[nodiscard]] Expected<uint64_t> seed() const noexcept {
        uint64_t s = 0;
        const SynopStatus st = synop_generator_seed(handle_, &s);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return s;
    }

    [[nodiscard]] Expected<void> reseed(uint64_t new_seed) noexcept {
        const SynopStatus st = synop_generator_reseed(handle_, new_seed);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<Generator> fork(uint64_t tag) const noexcept {
        SynopGeneratorHandle* raw = nullptr;
        const SynopStatus st = synop_generator_fork(handle_, tag, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Generator(raw);
    }

    [[nodiscard]] Expected<Tensor> uniform_f32(std::span<const int64_t> dims) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_generator_uniform_f32(
            handle_, dims.data(), dims.size(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> randn_f32(std::span<const int64_t> dims) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_generator_randn_f32(
            handle_, dims.data(), dims.size(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> bernoulli_f32(const Tensor& probs) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_generator_bernoulli_f32(handle_, probs.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<std::vector<uint32_t>> multinomial_rows(
        std::span<const float> probs_2d,
        size_t rows,
        size_t cols,
        size_t num_samples,
        bool replacement = true
    ) {
        std::vector<uint32_t> out(rows * num_samples, 0u);
        const SynopStatus st = synop_generator_multinomial_rows(
            handle_,
            probs_2d.data(),
            probs_2d.size(),
            rows,
            cols,
            num_samples,
            replacement,
            out.data(),
            out.size()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopGeneratorHandle* handle_;
};

static_assert(
    sizeof(Generator) == sizeof(void*),
    "synop::compute::Generator must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 3. Dtype Promotion & FlashAttention Dispatch
// ============================================================================

[[nodiscard]] inline Expected<std::string> promote_dtypes(
    std::string_view dtype_a,
    std::string_view dtype_b
) {
    char a_buf[64]{};
    char b_buf[64]{};
    if (!detail::copy_sv_to_cstr(dtype_a, a_buf) || !detail::copy_sv_to_cstr(dtype_b, b_buf)) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dtype name exceeds 63 bytes");
    }
    char out_buf[64]{};
    size_t len = 0;
    const SynopStatus st =
        synop_compute_promote_dtypes(a_buf, b_buf, out_buf, sizeof(out_buf), &len);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return std::string(out_buf, len);
}

[[nodiscard]] inline Expected<std::string> resolve_flash_attn_version(
    uint32_t sm_major,
    uint32_t sm_minor,
    std::string_view requested = {}
) {
    char req_buf[64]{};
    const char* req_ptr = nullptr;
    if (!requested.empty()) {
        if (!detail::copy_sv_to_cstr(requested, req_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "requested FA version exceeds 63 bytes");
        }
        req_ptr = req_buf;
    }
    char out_buf[64]{};
    size_t len = 0;
    const SynopStatus st = synop_compute_resolve_flash_attn_version(
        sm_major, sm_minor, req_ptr, out_buf, sizeof(out_buf), &len
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return std::string(out_buf, len);
}

[[nodiscard]] inline Expected<FlashAttnOutput> dispatch_flash_attn(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    bool is_causal = false,
    float scale = 0.0f,
    size_t sliding_window = 0,
    std::optional<float> logit_softcap = std::nullopt,
    std::string_view requested_version = {}
) noexcept {
    char req_buf[64]{};
    const char* req_ptr = nullptr;
    if (!requested_version.empty()) {
        if (!detail::copy_sv_to_cstr(requested_version, req_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "requested FA version exceeds 63 bytes");
        }
        req_ptr = req_buf;
    }
    SynopTensorHandle* raw_o = nullptr;
    SynopTensorHandle* raw_lse = nullptr;
    SynopFlashAttnReceipt rcpt{};
    const SynopStatus st = synop_compute_dispatch_flash_attn(
        q.raw_handle(),
        k.raw_handle(),
        v.raw_handle(),
        is_causal,
        scale,
        sliding_window,
        logit_softcap.value_or(0.0f),
        logit_softcap.has_value(),
        req_ptr,
        &raw_o,
        &raw_lse,
        &rcpt
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return FlashAttnOutput{Tensor(raw_o), Tensor(raw_lse), rcpt};
}

// ============================================================================
// 4. Core Tensor Ops, Broadcast, Cmp, Activations, Unary Math & MaskSafe Ops
// ============================================================================

[[nodiscard]] inline Expected<Tensor> binary_broadcast(
    const Tensor& a,
    const Tensor& b,
    BinaryOp op
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_binary_broadcast(
        a.raw_handle(), b.raw_handle(), static_cast<uint32_t>(op), &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> cmp_broadcast(
    const Tensor& a,
    const Tensor& b,
    CmpOp op
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_cmp_broadcast(
        a.raw_handle(), b.raw_handle(), static_cast<uint32_t>(op), &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> masked_fill(
    const Tensor& x,
    const Tensor& mask,
    float value
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_masked_fill(x.raw_handle(), mask.raw_handle(), value, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> activation(
    const Tensor& x,
    ActivationOp op,
    float param1 = 0.0f,
    float param2 = 0.0f
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_activation(
        x.raw_handle(), static_cast<uint32_t>(op), param1, param2, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> unary_math(
    const Tensor& x,
    UnaryOp op,
    float param1 = 0.0f,
    float param2 = 0.0f
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_unary_math(
        x.raw_handle(), static_cast<uint32_t>(op), param1, param2, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> swiglu(const Tensor& gate, const Tensor& up) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_swiglu(gate.raw_handle(), up.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> geglu(const Tensor& gate, const Tensor& up) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_geglu(gate.raw_handle(), up.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> prelu(const Tensor& x, const Tensor& weight) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_prelu(x.raw_handle(), weight.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> embedding(const Tensor& table, const Tensor& ids) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_embedding(table.raw_handle(), ids.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> add_bias(
    const Tensor& x,
    const Tensor& bias,
    size_t axis
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_add_bias(x.raw_handle(), bias.raw_handle(), axis, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> dropout(
    const Tensor& x,
    float p,
    uint64_t seed
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_dropout(x.raw_handle(), p, seed, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> apply_additive_mask(
    const Tensor& scores,
    const Tensor& mask
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_compute_apply_additive_mask(scores.raw_handle(), mask.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> log_softmax_mask_safe(const Tensor& logits) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_log_softmax_mask_safe(logits.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

// ============================================================================
// 5. Normalization Ops
// ============================================================================

[[nodiscard]] inline Expected<RmsNormOutput> rmsnorm(
    const Tensor& x,
    const Tensor& weight,
    float eps = 1e-6f
) noexcept {
    SynopTensorHandle* raw_y = nullptr;
    SynopTensorHandle* raw_rstd = nullptr;
    const SynopStatus st =
        synop_compute_rmsnorm(x.raw_handle(), weight.raw_handle(), eps, &raw_y, &raw_rstd);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return RmsNormOutput{Tensor(raw_y), Tensor(raw_rstd)};
}

[[nodiscard]] inline Expected<LayerNormOutput> layernorm(
    const Tensor& x,
    const Tensor& gamma,
    const Tensor& beta,
    float eps = 1e-5f
) noexcept {
    SynopTensorHandle* raw_y = nullptr;
    SynopTensorHandle* raw_mean = nullptr;
    SynopTensorHandle* raw_rstd = nullptr;
    const SynopStatus st = synop_compute_layernorm(
        x.raw_handle(), gamma.raw_handle(), beta.raw_handle(), eps, &raw_y, &raw_mean, &raw_rstd
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LayerNormOutput{Tensor(raw_y), Tensor(raw_mean), Tensor(raw_rstd)};
}

[[nodiscard]] inline Expected<GroupNormOutput> groupnorm(
    const Tensor& x,
    const Tensor& gamma,
    const Tensor& beta,
    size_t num_groups,
    float eps = 1e-5f
) noexcept {
    SynopTensorHandle* raw_y = nullptr;
    SynopTensorHandle* raw_mean = nullptr;
    SynopTensorHandle* raw_rstd = nullptr;
    const SynopStatus st = synop_compute_groupnorm(
        x.raw_handle(),
        gamma.raw_handle(),
        beta.raw_handle(),
        num_groups,
        eps,
        &raw_y,
        &raw_mean,
        &raw_rstd
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return GroupNormOutput{Tensor(raw_y), Tensor(raw_mean), Tensor(raw_rstd)};
}

[[nodiscard]] inline Expected<BatchNorm2dOutput> batchnorm2d(
    const Tensor& x,
    const Tensor& gamma,
    const Tensor& beta,
    const Tensor& running_mean,
    const Tensor& running_var,
    bool is_train = true,
    float momentum = 0.1f,
    float eps = 1e-5f
) noexcept {
    SynopTensorHandle* raw_y = nullptr;
    SynopTensorHandle* raw_sm = nullptr;
    SynopTensorHandle* raw_sr = nullptr;
    SynopTensorHandle* raw_nrm = nullptr;
    SynopTensorHandle* raw_nrv = nullptr;
    const SynopStatus st = synop_compute_batchnorm2d(
        x.raw_handle(),
        gamma.raw_handle(),
        beta.raw_handle(),
        running_mean.raw_handle(),
        running_var.raw_handle(),
        is_train,
        momentum,
        eps,
        &raw_y,
        &raw_sm,
        &raw_sr,
        &raw_nrm,
        &raw_nrv
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return BatchNorm2dOutput{
        Tensor(raw_y), Tensor(raw_sm), Tensor(raw_sr), Tensor(raw_nrm), Tensor(raw_nrv)
    };
}

// ============================================================================
// 6. Reductions & Shape / Index Ops
// ============================================================================

[[nodiscard]] inline Expected<Tensor> sum_dim(
    const Tensor& x,
    size_t dim,
    bool keepdim = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_sum_dim(x.raw_handle(), dim, keepdim, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> mean_dim(
    const Tensor& x,
    size_t dim,
    bool keepdim = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_mean_dim(x.raw_handle(), dim, keepdim, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> var_dim(
    const Tensor& x,
    size_t dim,
    bool unbiased = true,
    bool keepdim = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_var_dim(x.raw_handle(), dim, unbiased, keepdim, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> logsumexp_dim(
    const Tensor& x,
    size_t dim,
    bool keepdim = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_logsumexp_dim(x.raw_handle(), dim, keepdim, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> argmax_dim(const Tensor& x, size_t dim) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_argmax_dim(x.raw_handle(), dim, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> cumsum_dim(
    const Tensor& x,
    size_t dim,
    bool reverse = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_cumsum_dim(x.raw_handle(), dim, reverse, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<TopkOutput> topk_dim(
    const Tensor& x,
    size_t k,
    size_t dim,
    bool largest = true
) noexcept {
    SynopTensorHandle* raw_v = nullptr;
    SynopTensorHandle* raw_i = nullptr;
    const SynopStatus st =
        synop_compute_topk_dim(x.raw_handle(), k, dim, largest, &raw_v, &raw_i);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return TopkOutput{Tensor(raw_v), Tensor(raw_i)};
}

[[nodiscard]] inline Expected<Tensor> cat_dim(
    std::span<const Tensor* const> tensors,
    size_t dim
) {
    std::vector<const SynopTensorHandle*> raw_ptrs;
    raw_ptrs.reserve(tensors.size());
    for (const Tensor* t : tensors) {
        raw_ptrs.push_back(t != nullptr ? t->raw_handle() : nullptr);
    }
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_cat_dim(raw_ptrs.data(), raw_ptrs.size(), dim, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> stack_dim(
    std::span<const Tensor* const> tensors,
    size_t dim
) {
    std::vector<const SynopTensorHandle*> raw_ptrs;
    raw_ptrs.reserve(tensors.size());
    for (const Tensor* t : tensors) {
        raw_ptrs.push_back(t != nullptr ? t->raw_handle() : nullptr);
    }
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_stack_dim(raw_ptrs.data(), raw_ptrs.size(), dim, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> slice_dim(
    const Tensor& x,
    size_t dim,
    size_t start,
    size_t end
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_slice_dim(x.raw_handle(), dim, start, end, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> permute_nd(
    const Tensor& x,
    std::span<const size_t> perm
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_compute_permute_nd(x.raw_handle(), perm.data(), perm.size(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> index_select(
    const Tensor& x,
    size_t dim,
    const Tensor& indices
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_compute_index_select(x.raw_handle(), dim, indices.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> where_select(
    const Tensor& mask,
    const Tensor& x,
    const Tensor& y
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_compute_where_select(mask.raw_handle(), x.raw_handle(), y.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> tril_triu(
    const Tensor& x,
    int32_t diagonal = 0,
    bool upper = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_tril_triu(x.raw_handle(), diagonal, upper, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

// ============================================================================
// 7. Conv / Pool / Vision Ops
// ============================================================================

[[nodiscard]] inline Expected<Tensor> conv1d(
    const Tensor& x,
    const Tensor& w,
    const Tensor* bias = nullptr,
    size_t stride = 1,
    size_t padding = 0,
    size_t dilation = 1,
    size_t groups = 1
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_conv1d(
        x.raw_handle(),
        w.raw_handle(),
        bias != nullptr ? bias->raw_handle() : nullptr,
        stride,
        padding,
        dilation,
        groups,
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> conv2d(
    const Tensor& x,
    const Tensor& w,
    const Tensor* bias = nullptr,
    std::array<size_t, 2> stride = {1, 1},
    std::array<size_t, 2> padding = {0, 0},
    std::array<size_t, 2> dilation = {1, 1},
    size_t groups = 1
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_conv2d(
        x.raw_handle(),
        w.raw_handle(),
        bias != nullptr ? bias->raw_handle() : nullptr,
        stride[0],
        stride[1],
        padding[0],
        padding[1],
        dilation[0],
        dilation[1],
        groups,
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<MaxPool2dOutput> max_pool2d(
    const Tensor& x,
    std::array<size_t, 2> kernel,
    std::array<size_t, 2> stride,
    std::array<size_t, 2> padding = {0, 0}
) noexcept {
    SynopTensorHandle* raw_y = nullptr;
    SynopTensorHandle* raw_arg = nullptr;
    const SynopStatus st = synop_compute_max_pool2d(
        x.raw_handle(),
        kernel[0],
        kernel[1],
        stride[0],
        stride[1],
        padding[0],
        padding[1],
        &raw_y,
        &raw_arg
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return MaxPool2dOutput{Tensor(raw_y), Tensor(raw_arg)};
}

[[nodiscard]] inline Expected<Tensor> avg_pool2d(
    const Tensor& x,
    std::array<size_t, 2> kernel,
    std::array<size_t, 2> stride,
    std::array<size_t, 2> padding = {0, 0}
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_avg_pool2d(
        x.raw_handle(),
        kernel[0],
        kernel[1],
        stride[0],
        stride[1],
        padding[0],
        padding[1],
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> adaptive_avg_pool2d(
    const Tensor& x,
    std::array<size_t, 2> out_hw
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_compute_adaptive_avg_pool2d(x.raw_handle(), out_hw[0], out_hw[1], &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> interpolate_2d(
    const Tensor& x,
    std::array<size_t, 2> out_hw,
    InterpolateMode mode = InterpolateMode::Bilinear,
    bool align_corners = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_interpolate_2d(
        x.raw_handle(), out_hw[0], out_hw[1], static_cast<uint32_t>(mode), align_corners, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> pad_2d(
    const Tensor& x,
    std::array<size_t, 4> pad_lrtb,
    PadMode mode = PadMode::Zero
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_pad_2d(
        x.raw_handle(),
        pad_lrtb[0],
        pad_lrtb[1],
        pad_lrtb[2],
        pad_lrtb[3],
        static_cast<uint32_t>(mode),
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

// ============================================================================
// 8. Attention / RoPE / SSM / Quant / MoE / SNN / Spectral
// ============================================================================

[[nodiscard]] inline Expected<SdpaOutput> sdpa(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    bool is_causal = false
) noexcept {
    SynopTensorHandle* raw_o = nullptr;
    SynopTensorHandle* raw_lse = nullptr;
    const SynopStatus st = synop_compute_sdpa(
        q.raw_handle(), k.raw_handle(), v.raw_handle(), is_causal, &raw_o, &raw_lse
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SdpaOutput{Tensor(raw_o), Tensor(raw_lse)};
}

[[nodiscard]] inline Expected<Tensor> rope(
    const Tensor& x,
    float theta = 10000.0f,
    size_t pos_offset = 0
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_rope(x.raw_handle(), theta, pos_offset, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<SsmScanOutput> ssm_scan(
    const Tensor& x,
    const Tensor& a,
    const Tensor& b_in,
    const Tensor& c_out
) noexcept {
    SynopTensorHandle* raw_y = nullptr;
    SynopTensorHandle* raw_h = nullptr;
    const SynopStatus st = synop_compute_ssm_scan(
        x.raw_handle(), a.raw_handle(), b_in.raw_handle(), c_out.raw_handle(), &raw_y, &raw_h
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SsmScanOutput{Tensor(raw_y), Tensor(raw_h)};
}

[[nodiscard]] inline Expected<Tensor> quantized_linear_q4_0(
    const Tensor& x,
    std::span<const float> weights_f32,
    size_t out_features,
    size_t in_features
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_quantized_linear_q4_0(
        x.raw_handle(), weights_f32.data(), weights_f32.size(), out_features, in_features, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<LifStepOutput> lif_step(
    const Tensor& x,
    const Tensor& v_prev,
    float beta,
    float threshold
) noexcept {
    SynopTensorHandle* raw_s = nullptr;
    SynopTensorHandle* raw_vn = nullptr;
    SynopTensorHandle* raw_vp = nullptr;
    const SynopStatus st = synop_compute_lif_step(
        x.raw_handle(), v_prev.raw_handle(), beta, threshold, &raw_s, &raw_vn, &raw_vp
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LifStepOutput{Tensor(raw_s), Tensor(raw_vn), Tensor(raw_vp)};
}

[[nodiscard]] inline Expected<SynopAelifParams> default_aelif_params() noexcept {
    SynopAelifParams params{};
    const SynopStatus st = synop_compute_aelif_params_default(&params);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return params;
}

[[nodiscard]] inline Expected<AelifStepOutput> aelif_step(
    const Tensor& current,
    const Tensor& v_prev,
    const Tensor& w_prev,
    const SynopAelifParams& params
) noexcept {
    SynopTensorHandle* raw_s = nullptr;
    SynopTensorHandle* raw_vn = nullptr;
    SynopTensorHandle* raw_wn = nullptr;
    SynopTensorHandle* raw_vp = nullptr;
    const SynopStatus st = synop_compute_aelif_step(
        current.raw_handle(),
        v_prev.raw_handle(),
        w_prev.raw_handle(),
        &params,
        &raw_s,
        &raw_vn,
        &raw_wn,
        &raw_vp
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return AelifStepOutput{Tensor(raw_s), Tensor(raw_vn), Tensor(raw_wn), Tensor(raw_vp)};
}

[[nodiscard]] inline Expected<Tensor> moe_topk_permute(
    const Tensor& x,
    const Tensor& src_tokens
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_compute_moe_topk_permute(x.raw_handle(), src_tokens.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> moe_unpermute_combine(
    const Tensor& expert_out,
    const Tensor& src_tokens,
    const Tensor& weights,
    size_t num_tokens
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_moe_unpermute_combine(
        expert_out.raw_handle(), src_tokens.raw_handle(), weights.raw_handle(), num_tokens, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<std::vector<SynopComplex64>> fft_1d(
    std::span<const SynopComplex64> input,
    bool inverse = false
) {
    std::vector<SynopComplex64> out(input.size());
    const SynopStatus st = synop_compute_fft_1d(
        input.data(), input.size(), inverse, out.data(), out.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<TttInnerStepOutput> ttt_linear_inner_step(
    const Tensor& xk,
    const Tensor& xv,
    const Tensor& xq,
    const Tensor& w_fast,
    const Tensor& b_fast,
    std::span<const float> eta,
    float eps = 1e-5f
) noexcept {
    SynopTensorHandle* raw_y = nullptr;
    SynopTensorHandle* raw_wn = nullptr;
    SynopTensorHandle* raw_bn = nullptr;
    const SynopStatus st = synop_compute_ttt_linear_inner_step(
        xk.raw_handle(),
        xv.raw_handle(),
        xq.raw_handle(),
        w_fast.raw_handle(),
        b_fast.raw_handle(),
        eta.data(),
        eta.size(),
        eps,
        &raw_y,
        &raw_wn,
        &raw_bn
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return TttInnerStepOutput{Tensor(raw_y), Tensor(raw_wn), Tensor(raw_bn)};
}

// ============================================================================
// 9. Loss Forward + Backward (`LossGradOutput { float loss; Tensor grad; }`)
// ============================================================================

[[nodiscard]] inline Expected<LossGradOutput> cross_entropy_fwd_bwd(
    const Tensor& logits,
    const Tensor& targets
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_grad = nullptr;
    const SynopStatus st = synop_compute_cross_entropy_fwd_bwd(
        logits.raw_handle(), targets.raw_handle(), &loss, &raw_grad
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LossGradOutput{loss, Tensor(raw_grad)};
}

[[nodiscard]] inline Expected<LossGradOutput> mse_loss_fwd_bwd(
    const Tensor& pred,
    const Tensor& target
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_grad = nullptr;
    const SynopStatus st =
        synop_compute_mse_loss_fwd_bwd(pred.raw_handle(), target.raw_handle(), &loss, &raw_grad);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LossGradOutput{loss, Tensor(raw_grad)};
}

[[nodiscard]] inline Expected<LossGradOutput> l1_loss_fwd_bwd(
    const Tensor& pred,
    const Tensor& target
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_grad = nullptr;
    const SynopStatus st =
        synop_compute_l1_loss_fwd_bwd(pred.raw_handle(), target.raw_handle(), &loss, &raw_grad);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LossGradOutput{loss, Tensor(raw_grad)};
}

[[nodiscard]] inline Expected<LossGradOutput> huber_loss_fwd_bwd(
    const Tensor& pred,
    const Tensor& target,
    float delta = 1.0f
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_grad = nullptr;
    const SynopStatus st = synop_compute_huber_loss_fwd_bwd(
        pred.raw_handle(), target.raw_handle(), delta, &loss, &raw_grad
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LossGradOutput{loss, Tensor(raw_grad)};
}

[[nodiscard]] inline Expected<LossGradOutput> bce_with_logits_fwd_bwd(
    const Tensor& logits,
    const Tensor& targets
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_grad = nullptr;
    const SynopStatus st = synop_compute_bce_with_logits_fwd_bwd(
        logits.raw_handle(), targets.raw_handle(), &loss, &raw_grad
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LossGradOutput{loss, Tensor(raw_grad)};
}

[[nodiscard]] inline Expected<LossGradOutput> kl_div_fwd_bwd(
    const Tensor& log_probs,
    const Tensor& target_probs
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_grad = nullptr;
    const SynopStatus st = synop_compute_kl_div_fwd_bwd(
        log_probs.raw_handle(), target_probs.raw_handle(), &loss, &raw_grad
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LossGradOutput{loss, Tensor(raw_grad)};
}

[[nodiscard]] inline Expected<LossGradOutput> smooth_l1_loss_fwd_bwd(
    const Tensor& pred,
    const Tensor& target,
    float beta = 1.0f,
    LossReduction reduction = LossReduction::Mean
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_grad = nullptr;
    const SynopStatus st = synop_compute_smooth_l1_loss_fwd_bwd(
        pred.raw_handle(),
        target.raw_handle(),
        beta,
        static_cast<uint32_t>(reduction),
        &loss,
        &raw_grad
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LossGradOutput{loss, Tensor(raw_grad)};
}

[[nodiscard]] inline Expected<LossGradOutput> nll_loss_fwd_bwd(
    const Tensor& log_probs,
    const Tensor& targets,
    int64_t ignore_index = -100,
    LossReduction reduction = LossReduction::Mean
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_grad = nullptr;
    const SynopStatus st = synop_compute_nll_loss_fwd_bwd(
        log_probs.raw_handle(),
        targets.raw_handle(),
        ignore_index,
        static_cast<uint32_t>(reduction),
        &loss,
        &raw_grad
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LossGradOutput{loss, Tensor(raw_grad)};
}

// ============================================================================
// 10. Standalone Backward & Fused Optimizers
// ============================================================================

[[nodiscard]] inline Expected<Tensor> unary_math_bwd(
    const Tensor& dy,
    const Tensor& x,
    UnaryOp op,
    float param1 = 0.0f,
    float param2 = 0.0f
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_unary_math_bwd(
        dy.raw_handle(), x.raw_handle(), static_cast<uint32_t>(op), param1, param2, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<LayerNormBwdOutput> layernorm_bwd(
    const Tensor& dy,
    const Tensor& x,
    const Tensor& gamma,
    const Tensor& mean,
    const Tensor& rstd
) noexcept {
    SynopTensorHandle* raw_dx = nullptr;
    SynopTensorHandle* raw_dg = nullptr;
    SynopTensorHandle* raw_db = nullptr;
    const SynopStatus st = synop_compute_layernorm_bwd(
        dy.raw_handle(),
        x.raw_handle(),
        gamma.raw_handle(),
        mean.raw_handle(),
        rstd.raw_handle(),
        &raw_dx,
        &raw_dg,
        &raw_db
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LayerNormBwdOutput{Tensor(raw_dx), Tensor(raw_dg), Tensor(raw_db)};
}

[[nodiscard]] inline Expected<SdpaBwdOutput> sdpa_bwd(
    const Tensor& do_t,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& o,
    const Tensor& lse,
    bool is_causal = false
) noexcept {
    SynopTensorHandle* raw_dq = nullptr;
    SynopTensorHandle* raw_dk = nullptr;
    SynopTensorHandle* raw_dv = nullptr;
    const SynopStatus st = synop_compute_sdpa_bwd(
        do_t.raw_handle(),
        q.raw_handle(),
        k.raw_handle(),
        v.raw_handle(),
        o.raw_handle(),
        lse.raw_handle(),
        is_causal,
        &raw_dq,
        &raw_dk,
        &raw_dv
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SdpaBwdOutput{Tensor(raw_dq), Tensor(raw_dk), Tensor(raw_dv)};
}

[[nodiscard]] inline Expected<void> adamw_step(
    Tensor& param,
    const Tensor& grad,
    Tensor& m,
    Tensor& v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    uint32_t step
) noexcept {
    const SynopStatus st = synop_compute_adamw_step(
        param.raw_handle(),
        grad.raw_handle(),
        m.raw_handle(),
        v.raw_handle(),
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        step
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<void> adam_fused_step(
    Tensor& param,
    const Tensor& grad,
    Tensor& m,
    Tensor& v,
    Tensor* v_max,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    bool decoupled_wd,
    uint32_t step
) noexcept {
    const SynopStatus st = synop_compute_adam_fused_step(
        param.raw_handle(),
        grad.raw_handle(),
        m.raw_handle(),
        v.raw_handle(),
        v_max != nullptr ? v_max->raw_handle() : nullptr,
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        decoupled_wd,
        step
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<void> sgd_fused_step(
    Tensor& param,
    const Tensor& grad,
    Tensor& vel,
    float lr,
    float momentum,
    float dampening,
    float weight_decay,
    bool nesterov,
    uint32_t step
) noexcept {
    const SynopStatus st = synop_compute_sgd_fused_step(
        param.raw_handle(),
        grad.raw_handle(),
        vel.raw_handle(),
        lr,
        momentum,
        dampening,
        weight_decay,
        nesterov,
        step
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<double> l2_norm_sq_f32(const Tensor& x) noexcept {
    double out = 0.0;
    const SynopStatus st = synop_compute_l2_norm_sq_f32(x.raw_handle(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<void> scale_inplace_f32(Tensor& dst, float scale) noexcept {
    const SynopStatus st = synop_compute_scale_inplace_f32(dst.raw_handle(), scale);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

// ============================================================================
// 10b. Additional Fused Optimizers (RMSProp, Adagrad, Adadelta, NAdam, RAdam, Lion, Adafactor)
// ============================================================================

[[nodiscard]] inline Expected<void> rmsprop_fused_step(
    Tensor& param,
    const Tensor& grad,
    Tensor& v,
    Tensor& buf,
    Tensor& g_avg,
    float lr,
    float alpha = 0.99f,
    float eps = 1e-8f,
    float weight_decay = 0.0f,
    float momentum = 0.0f,
    bool centered = false
) noexcept {
    const SynopStatus st = synop_compute_rmsprop_fused_step(
        param.raw_handle(),
        grad.raw_handle(),
        v.raw_handle(),
        buf.raw_handle(),
        g_avg.raw_handle(),
        lr,
        alpha,
        eps,
        weight_decay,
        momentum,
        centered
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<void> adagrad_fused_step(
    Tensor& param,
    const Tensor& grad,
    Tensor& sum_sq,
    float lr,
    float lr_decay,
    float weight_decay,
    float eps,
    uint32_t step
) noexcept {
    const SynopStatus st = synop_compute_adagrad_fused_step(
        param.raw_handle(),
        grad.raw_handle(),
        sum_sq.raw_handle(),
        lr,
        lr_decay,
        weight_decay,
        eps,
        step
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<void> adadelta_fused_step(
    Tensor& param,
    const Tensor& grad,
    Tensor& sq_avg,
    Tensor& acc_delta,
    float lr,
    float rho = 0.9f,
    float eps = 1e-6f,
    float weight_decay = 0.0f
) noexcept {
    const SynopStatus st = synop_compute_adadelta_fused_step(
        param.raw_handle(),
        grad.raw_handle(),
        sq_avg.raw_handle(),
        acc_delta.raw_handle(),
        lr,
        rho,
        eps,
        weight_decay
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<void> nadam_fused_step(
    Tensor& param,
    const Tensor& grad,
    Tensor& m,
    Tensor& v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float mu_t,
    float mu_next,
    float prod_mu_t,
    float prod_mu_next,
    uint32_t step
) noexcept {
    const SynopStatus st = synop_compute_nadam_fused_step(
        param.raw_handle(),
        grad.raw_handle(),
        m.raw_handle(),
        v.raw_handle(),
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        mu_t,
        mu_next,
        prod_mu_t,
        prod_mu_next,
        step
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<void> radam_fused_step(
    Tensor& param,
    const Tensor& grad,
    Tensor& m,
    Tensor& v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    uint32_t step
) noexcept {
    const SynopStatus st = synop_compute_radam_fused_step(
        param.raw_handle(),
        grad.raw_handle(),
        m.raw_handle(),
        v.raw_handle(),
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        step
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<void> lion_fused_step(
    Tensor& param,
    const Tensor& grad,
    Tensor& m,
    float lr,
    float beta1 = 0.9f,
    float beta2 = 0.99f,
    float weight_decay = 0.0f
) noexcept {
    const SynopStatus st = synop_compute_lion_fused_step(
        param.raw_handle(),
        grad.raw_handle(),
        m.raw_handle(),
        lr,
        beta1,
        beta2,
        weight_decay
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<void> adafactor_step(
    Tensor& param,
    const Tensor& grad,
    Tensor& v_row,
    Tensor* v_col,
    float lr,
    float beta2_t,
    float eps1 = 1e-30f,
    float clip_threshold = 1.0f,
    float weight_decay = 0.0f
) noexcept {
    const SynopStatus st = synop_compute_adafactor_step(
        param.raw_handle(),
        grad.raw_handle(),
        v_row.raw_handle(),
        v_col != nullptr ? v_col->raw_handle() : nullptr,
        lr,
        beta2_t,
        eps1,
        clip_threshold,
        weight_decay
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

// ============================================================================
// 10c. Additional Math / Shape / Reduction / Cast / FFT / Conv / Losses
// ============================================================================

[[nodiscard]] inline Expected<Tensor> gather_dim(
    const Tensor& x,
    size_t dim,
    const Tensor& indices
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_compute_gather_dim(x.raw_handle(), dim, indices.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> scatter_add_dim(
    std::span<const int64_t> out_dims,
    size_t dim,
    const Tensor& indices,
    const Tensor& src
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_scatter_add_dim(
        out_dims.data(), out_dims.size(), dim, indices.raw_handle(), src.raw_handle(), &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<MaxMinOutput> max_min_dim(
    const Tensor& x,
    size_t dim,
    bool is_max = true,
    bool keepdim = false
) noexcept {
    SynopTensorHandle* raw_v = nullptr;
    SynopTensorHandle* raw_i = nullptr;
    const SynopStatus st = synop_compute_max_min_dim(
        x.raw_handle(), dim, is_max, keepdim, &raw_v, &raw_i
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return MaxMinOutput{Tensor(raw_v), Tensor(raw_i)};
}

[[nodiscard]] inline Expected<Tensor> transpose_12(const Tensor& x) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_transpose_12(x.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<std::vector<SynopComplex64>> fft_2d(
    std::span<const SynopComplex64> input,
    size_t rows,
    size_t cols,
    bool inverse = false
) {
    std::vector<SynopComplex64> out(input.size());
    const SynopStatus st = synop_compute_fft_2d(
        input.data(), input.size(), rows, cols, inverse, out.data(), out.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<Tensor> cast_f32_to_bf16(const Tensor& x) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_cast_f32_to_bf16(x.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> cast_bf16_to_f32(const Tensor& x) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_cast_bf16_to_f32(x.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> log_softmax(const Tensor& x) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_log_softmax(x.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> conv3d(
    const Tensor& x,
    const Tensor& w,
    const Tensor* bias = nullptr,
    std::array<size_t, 3> stride = {1, 1, 1},
    std::array<size_t, 3> padding = {0, 0, 0}
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_conv3d(
        x.raw_handle(),
        w.raw_handle(),
        bias != nullptr ? bias->raw_handle() : nullptr,
        stride[0],
        stride[1],
        stride[2],
        padding[0],
        padding[1],
        padding[2],
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> conv_transpose2d(
    const Tensor& x,
    const Tensor& w,
    const Tensor* bias = nullptr,
    std::array<size_t, 2> stride = {1, 1},
    std::array<size_t, 2> padding = {0, 0}
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_conv_transpose2d(
        x.raw_handle(),
        w.raw_handle(),
        bias != nullptr ? bias->raw_handle() : nullptr,
        stride[0],
        stride[1],
        padding[0],
        padding[1],
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<LossGradOutput> ctc_loss_fwd_bwd(
    const Tensor& logits,
    std::span<const uint32_t> targets_flat,
    std::span<const size_t> target_lengths,
    uint32_t blank = 0
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_grad = nullptr;
    const SynopStatus st = synop_compute_ctc_loss_fwd_bwd(
        logits.raw_handle(),
        targets_flat.data(),
        targets_flat.size(),
        target_lengths.data(),
        target_lengths.size(),
        blank,
        &loss,
        &raw_grad
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LossGradOutput{loss, Tensor(raw_grad)};
}

[[nodiscard]] inline Expected<LossDualGradOutput> cosine_embedding_loss_fwd_bwd(
    const Tensor& x1,
    const Tensor& x2,
    const Tensor& y_sign,
    float margin = 0.0f,
    float eps = 1e-8f
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_dx1 = nullptr;
    SynopTensorHandle* raw_dx2 = nullptr;
    const SynopStatus st = synop_compute_cosine_embedding_loss_fwd_bwd(
        x1.raw_handle(),
        x2.raw_handle(),
        y_sign.raw_handle(),
        margin,
        eps,
        &loss,
        &raw_dx1,
        &raw_dx2
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LossDualGradOutput{loss, Tensor(raw_dx1), Tensor(raw_dx2)};
}

[[nodiscard]] inline Expected<LossDualGradOutput> margin_ranking_loss_fwd_bwd(
    const Tensor& x1,
    const Tensor& x2,
    const Tensor& y_sign,
    float margin = 0.0f
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_dx1 = nullptr;
    SynopTensorHandle* raw_dx2 = nullptr;
    const SynopStatus st = synop_compute_margin_ranking_loss_fwd_bwd(
        x1.raw_handle(),
        x2.raw_handle(),
        y_sign.raw_handle(),
        margin,
        &loss,
        &raw_dx1,
        &raw_dx2
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LossDualGradOutput{loss, Tensor(raw_dx1), Tensor(raw_dx2)};
}

[[nodiscard]] inline Expected<TripletLossGradOutput> triplet_margin_loss_fwd_bwd(
    const Tensor& anchor,
    const Tensor& positive,
    const Tensor& negative,
    float margin = 1.0f,
    float eps = 1e-6f
) noexcept {
    float loss = 0.0f;
    SynopTensorHandle* raw_da = nullptr;
    SynopTensorHandle* raw_dp = nullptr;
    SynopTensorHandle* raw_dn = nullptr;
    const SynopStatus st = synop_compute_triplet_margin_loss_fwd_bwd(
        anchor.raw_handle(),
        positive.raw_handle(),
        negative.raw_handle(),
        margin,
        eps,
        &loss,
        &raw_da,
        &raw_dp,
        &raw_dn
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return TripletLossGradOutput{loss, Tensor(raw_da), Tensor(raw_dp), Tensor(raw_dn)};
}

// ============================================================================
// 10d. Additional Attention / Sequence / RNG Kernels
// ============================================================================

[[nodiscard]] inline Expected<LinearAttnOutput> linear_attention_recurrence(
    const Tensor& q,
    const Tensor& k,
    const Tensor* k_erase,
    const Tensor& v,
    const Tensor& alpha,
    const Tensor& beta,
    const Tensor* init_state = nullptr,
    LinearAttnMode mode = LinearAttnMode::Additive
) noexcept {
    SynopTensorHandle* raw_y = nullptr;
    SynopTensorHandle* raw_state = nullptr;
    const SynopStatus st = synop_compute_linear_attention_recurrence(
        q.raw_handle(),
        k.raw_handle(),
        k_erase != nullptr ? k_erase->raw_handle() : nullptr,
        v.raw_handle(),
        alpha.raw_handle(),
        beta.raw_handle(),
        init_state != nullptr ? init_state->raw_handle() : nullptr,
        static_cast<uint32_t>(mode),
        &raw_y,
        &raw_state
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return LinearAttnOutput{Tensor(raw_y), Tensor(raw_state)};
}

[[nodiscard]] inline Expected<SdpaOutput> flash_attn_varlen(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& cu_seqlens_q,
    const Tensor& cu_seqlens_k,
    float scale = 0.0f,
    bool is_causal = false,
    size_t sliding_window = 0,
    std::optional<float> logit_softcap = std::nullopt
) noexcept {
    SynopTensorHandle* raw_o = nullptr;
    SynopTensorHandle* raw_lse = nullptr;
    const SynopStatus st = synop_compute_flash_attn_varlen(
        q.raw_handle(),
        k.raw_handle(),
        v.raw_handle(),
        cu_seqlens_q.raw_handle(),
        cu_seqlens_k.raw_handle(),
        scale,
        is_causal,
        sliding_window,
        logit_softcap.value_or(0.0f),
        logit_softcap.has_value(),
        &raw_o,
        &raw_lse
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SdpaOutput{Tensor(raw_o), Tensor(raw_lse)};
}

[[nodiscard]] inline Expected<SdpaOutput> paged_attention_splitk(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    const Tensor& block_tables,
    const Tensor& context_lens,
    const Tensor* k_scales = nullptr,
    const Tensor* v_scales = nullptr,
    float scale = 0.0f,
    size_t num_splits = 1,
    KvCacheStorageMode kv_mode = KvCacheStorageMode::F32,
    size_t sliding_window = 0,
    std::optional<float> logit_softcap = std::nullopt
) noexcept {
    SynopTensorHandle* raw_o = nullptr;
    SynopTensorHandle* raw_lse = nullptr;
    const SynopStatus st = synop_compute_paged_attention_splitk(
        q.raw_handle(),
        k_cache.raw_handle(),
        v_cache.raw_handle(),
        k_scales != nullptr ? k_scales->raw_handle() : nullptr,
        v_scales != nullptr ? v_scales->raw_handle() : nullptr,
        block_tables.raw_handle(),
        context_lens.raw_handle(),
        scale,
        num_splits,
        static_cast<uint32_t>(kv_mode),
        sliding_window,
        logit_softcap.value_or(0.0f),
        logit_softcap.has_value(),
        &raw_o,
        &raw_lse
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SdpaOutput{Tensor(raw_o), Tensor(raw_lse)};
}

[[nodiscard]] inline Expected<Tensor> parallel_associative_scan(
    const Tensor& a,
    const Tensor& b
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_compute_parallel_associative_scan(a.raw_handle(), b.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> rand_tensor(
    std::span<const int64_t> dims,
    Generator* gen = nullptr,
    uint64_t default_seed = 42
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_rand_tensor(
        gen != nullptr ? gen->raw_handle() : nullptr,
        default_seed,
        dims.data(),
        dims.size(),
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> randn_tensor(
    std::span<const int64_t> dims,
    Generator* gen = nullptr,
    uint64_t default_seed = 42
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_randn_tensor(
        gen != nullptr ? gen->raw_handle() : nullptr,
        default_seed,
        dims.data(),
        dims.size(),
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> bernoulli_tensor(
    const Tensor& probs,
    Generator* gen = nullptr,
    uint64_t default_seed = 42
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_bernoulli_tensor(
        gen != nullptr ? gen->raw_handle() : nullptr,
        default_seed,
        probs.raw_handle(),
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<std::vector<uint32_t>> multinomial_rows(
    std::span<const float> probs_2d,
    size_t rows,
    size_t cols,
    size_t num_samples,
    bool replacement = true,
    Generator* gen = nullptr,
    uint64_t default_seed = 42
) {
    std::vector<uint32_t> out(rows * num_samples, 0u);
    const SynopStatus st = synop_compute_multinomial_rows(
        gen != nullptr ? gen->raw_handle() : nullptr,
        default_seed,
        probs_2d.data(),
        probs_2d.size(),
        rows,
        cols,
        num_samples,
        replacement,
        out.data(),
        out.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<GumbelSampleOutput> sample_gumbel_max_logits(
    std::span<const float> logits,
    float temperature = 1.0f,
    std::optional<uint32_t> forbidden_token = std::nullopt,
    uint64_t seed = 42
) noexcept {
    uint32_t token = 0;
    float prob = 0.0f;
    const SynopStatus st = synop_compute_sample_gumbel_max_logits(
        logits.data(),
        logits.size(),
        temperature,
        forbidden_token.has_value(),
        forbidden_token.value_or(0u),
        seed,
        &token,
        &prob
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return GumbelSampleOutput{token, prob};
}

// ============================================================================
// 10e. Core Backward Kernels
// ============================================================================

[[nodiscard]] inline Expected<Tensor> activation_bwd(
    const Tensor& dy,
    const Tensor& x,
    ActivationOp op,
    float param1 = 0.0f,
    float param2 = 0.0f
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_activation_bwd(
        dy.raw_handle(), x.raw_handle(), static_cast<uint32_t>(op), param1, param2, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<BinaryBwdOutput> binary_broadcast_bwd(
    const Tensor& dy,
    const Tensor& a,
    const Tensor& b,
    BinaryOp op
) noexcept {
    SynopTensorHandle* raw_da = nullptr;
    SynopTensorHandle* raw_db = nullptr;
    const SynopStatus st = synop_compute_binary_broadcast_bwd(
        dy.raw_handle(),
        a.raw_handle(),
        b.raw_handle(),
        static_cast<uint32_t>(op),
        &raw_da,
        &raw_db
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return BinaryBwdOutput{Tensor(raw_da), Tensor(raw_db)};
}

[[nodiscard]] inline Expected<ConvBwdOutput> conv1d_bwd(
    const Tensor& dy,
    const Tensor& x,
    const Tensor& w,
    bool has_bias = false,
    size_t stride = 1,
    size_t padding = 0,
    size_t dilation = 1,
    size_t groups = 1
) noexcept {
    SynopTensorHandle* raw_dx = nullptr;
    SynopTensorHandle* raw_dw = nullptr;
    SynopTensorHandle* raw_db = nullptr;
    const SynopStatus st = synop_compute_conv1d_bwd(
        dy.raw_handle(),
        x.raw_handle(),
        w.raw_handle(),
        has_bias,
        stride,
        padding,
        dilation,
        groups,
        &raw_dx,
        &raw_dw,
        has_bias ? &raw_db : nullptr
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::optional<Tensor> db_opt{};
    if (raw_db != nullptr) {
        db_opt.emplace(raw_db);
    }
    return ConvBwdOutput{Tensor(raw_dx), Tensor(raw_dw), std::move(db_opt)};
}

[[nodiscard]] inline Expected<ConvBwdOutput> conv2d_bwd(
    const Tensor& dy,
    const Tensor& x,
    const Tensor& w,
    bool has_bias = false,
    std::array<size_t, 2> stride = {1, 1},
    std::array<size_t, 2> padding = {0, 0},
    std::array<size_t, 2> dilation = {1, 1},
    size_t groups = 1
) noexcept {
    SynopTensorHandle* raw_dx = nullptr;
    SynopTensorHandle* raw_dw = nullptr;
    SynopTensorHandle* raw_db = nullptr;
    const SynopStatus st = synop_compute_conv2d_bwd(
        dy.raw_handle(),
        x.raw_handle(),
        w.raw_handle(),
        has_bias,
        stride[0],
        stride[1],
        padding[0],
        padding[1],
        dilation[0],
        dilation[1],
        groups,
        &raw_dx,
        &raw_dw,
        has_bias ? &raw_db : nullptr
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::optional<Tensor> db_opt{};
    if (raw_db != nullptr) {
        db_opt.emplace(raw_db);
    }
    return ConvBwdOutput{Tensor(raw_dx), Tensor(raw_dw), std::move(db_opt)};
}

[[nodiscard]] inline Expected<Tensor> embedding_bwd(
    const Tensor& dout,
    const Tensor& ids,
    size_t vocab
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_compute_embedding_bwd(dout.raw_handle(), ids.raw_handle(), vocab, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<RmsNormBwdOutput> rmsnorm_bwd(
    const Tensor& dy,
    const Tensor& x,
    const Tensor& weight,
    const Tensor& rstd
) noexcept {
    SynopTensorHandle* raw_dx = nullptr;
    SynopTensorHandle* raw_dw = nullptr;
    const SynopStatus st = synop_compute_rmsnorm_bwd(
        dy.raw_handle(),
        x.raw_handle(),
        weight.raw_handle(),
        rstd.raw_handle(),
        &raw_dx,
        &raw_dw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return RmsNormBwdOutput{Tensor(raw_dx), Tensor(raw_dw)};
}

[[nodiscard]] inline Expected<GroupNormBwdOutput> groupnorm_bwd(
    const Tensor& dy,
    const Tensor& x,
    const Tensor& gamma,
    const Tensor& mean,
    const Tensor& rstd,
    size_t num_groups
) noexcept {
    SynopTensorHandle* raw_dx = nullptr;
    SynopTensorHandle* raw_dg = nullptr;
    SynopTensorHandle* raw_db = nullptr;
    const SynopStatus st = synop_compute_groupnorm_bwd(
        dy.raw_handle(),
        x.raw_handle(),
        gamma.raw_handle(),
        mean.raw_handle(),
        rstd.raw_handle(),
        num_groups,
        &raw_dx,
        &raw_dg,
        &raw_db
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return GroupNormBwdOutput{Tensor(raw_dx), Tensor(raw_dg), Tensor(raw_db)};
}

[[nodiscard]] inline Expected<Tensor> softmax_bwd(const Tensor& dy, const Tensor& y) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_softmax_bwd(dy.raw_handle(), y.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> log_softmax_bwd(const Tensor& dy, const Tensor& y) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_log_softmax_bwd(dy.raw_handle(), y.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> rope_bwd(
    const Tensor& dy,
    float theta = 10000.0f,
    size_t pos_offset = 0
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_rope_bwd(dy.raw_handle(), theta, pos_offset, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<GatedBwdOutput> swiglu_bwd(
    const Tensor& dy,
    const Tensor& gate,
    const Tensor& up
) noexcept {
    SynopTensorHandle* raw_dg = nullptr;
    SynopTensorHandle* raw_du = nullptr;
    const SynopStatus st = synop_compute_swiglu_bwd(
        dy.raw_handle(), gate.raw_handle(), up.raw_handle(), &raw_dg, &raw_du
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return GatedBwdOutput{Tensor(raw_dg), Tensor(raw_du)};
}

[[nodiscard]] inline Expected<GatedBwdOutput> geglu_bwd(
    const Tensor& dy,
    const Tensor& gate,
    const Tensor& up
) noexcept {
    SynopTensorHandle* raw_dg = nullptr;
    SynopTensorHandle* raw_du = nullptr;
    const SynopStatus st = synop_compute_geglu_bwd(
        dy.raw_handle(), gate.raw_handle(), up.raw_handle(), &raw_dg, &raw_du
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return GatedBwdOutput{Tensor(raw_dg), Tensor(raw_du)};
}

[[nodiscard]] inline Expected<SsmScanBwdOutput> ssm_scan_bwd(
    const Tensor& dy,
    const Tensor& x,
    const Tensor& a,
    const Tensor& b_in,
    const Tensor& c_out,
    const Tensor& h_states
) noexcept {
    SynopTensorHandle* raw_dx = nullptr;
    SynopTensorHandle* raw_da = nullptr;
    SynopTensorHandle* raw_db = nullptr;
    SynopTensorHandle* raw_dc = nullptr;
    const SynopStatus st = synop_compute_ssm_scan_bwd(
        dy.raw_handle(),
        x.raw_handle(),
        a.raw_handle(),
        b_in.raw_handle(),
        c_out.raw_handle(),
        h_states.raw_handle(),
        &raw_dx,
        &raw_da,
        &raw_db,
        &raw_dc
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SsmScanBwdOutput{Tensor(raw_dx), Tensor(raw_da), Tensor(raw_db), Tensor(raw_dc)};
}

// ============================================================================
// 10f. FP8 Quantization/Linear, Fused Decode Micro-Ops & GGUF / Group-INT4
// ============================================================================

[[nodiscard]] inline Expected<Fp8QuantizedWeight> quantize_fp8_e4m3(
    const Tensor& w,
    bool per_channel = true
) noexcept {
    SynopTensorHandle* raw_w = nullptr;
    SynopTensorHandle* raw_s = nullptr;
    const SynopStatus st =
        synop_compute_quantize_fp8_e4m3(w.raw_handle(), per_channel, &raw_w, &raw_s);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Fp8QuantizedWeight{Tensor(raw_w), Tensor(raw_s)};
}

[[nodiscard]] inline Expected<Tensor> fp8_scaled_linear(
    const Tensor& x,
    const Tensor& w_fp8,
    const Tensor& w_scale,
    bool is_e5m2 = false,
    const Tensor* bias = nullptr
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_fp8_scaled_linear(
        x.raw_handle(),
        w_fp8.raw_handle(),
        w_scale.raw_handle(),
        is_e5m2,
        bias != nullptr ? bias->raw_handle() : nullptr,
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<FusedResidualRmsNormOutput> fused_residual_rmsnorm(
    const Tensor& residual,
    const Tensor& delta,
    const Tensor& weight,
    float eps = 1e-6f
) noexcept {
    SynopTensorHandle* raw_r = nullptr;
    SynopTensorHandle* raw_n = nullptr;
    const SynopStatus st = synop_compute_fused_residual_rmsnorm(
        residual.raw_handle(), delta.raw_handle(), weight.raw_handle(), eps, &raw_r, &raw_n
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return FusedResidualRmsNormOutput{Tensor(raw_r), Tensor(raw_n)};
}

[[nodiscard]] inline Expected<Tensor> fused_silu_mul(
    const Tensor& gate,
    const Tensor& up
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st =
        synop_compute_fused_silu_mul(gate.raw_handle(), up.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> gguf_pack_q4_k(const Tensor& w) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_gguf_pack_q4_k(w.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> gguf_pack_q8_0(const Tensor& w) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_gguf_pack_q8_0(w.raw_handle(), &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> gguf_linear(
    const Tensor& x,
    const Tensor& raw_blocks,
    size_t out_features,
    size_t in_features,
    GgufScheme scheme,
    const Tensor* bias = nullptr
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_gguf_linear(
        x.raw_handle(),
        raw_blocks.raw_handle(),
        out_features,
        in_features,
        static_cast<uint32_t>(scheme),
        bias != nullptr ? bias->raw_handle() : nullptr,
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<GroupInt4PackedWeight> group_int4_pack(
    const Tensor& w,
    size_t group_size = 128,
    bool symmetric = false
) noexcept {
    SynopTensorHandle* raw_qw = nullptr;
    SynopTensorHandle* raw_sc = nullptr;
    SynopTensorHandle* raw_qz = nullptr;
    const SynopStatus st = synop_compute_group_int4_pack(
        w.raw_handle(),
        group_size,
        symmetric,
        &raw_qw,
        &raw_sc,
        symmetric ? nullptr : &raw_qz
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    GroupInt4PackedWeight out{};
    out.qweight = Tensor(raw_qw);
    out.scales = Tensor(raw_sc);
    if (raw_qz != nullptr) {
        out.qzeros.emplace(raw_qz);
    }
    return out;
}

[[nodiscard]] inline Expected<Tensor> group_int4_linear(
    const Tensor& x,
    const Tensor& qweight,
    const Tensor& scales,
    size_t group_size,
    const Tensor* qzeros = nullptr,
    const Tensor* bias = nullptr
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_group_int4_linear(
        x.raw_handle(),
        qweight.raw_handle(),
        scales.raw_handle(),
        qzeros != nullptr ? qzeros->raw_handle() : nullptr,
        group_size,
        bias != nullptr ? bias->raw_handle() : nullptr,
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> gguf_dequantize(
    const Tensor& raw_blocks,
    size_t out_features,
    size_t in_features,
    GgufScheme scheme
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_gguf_dequantize(
        raw_blocks.raw_handle(),
        out_features,
        in_features,
        static_cast<uint32_t>(scheme),
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

// ============================================================================
// 10g. Householder Gated DeltaProduct (GDP), AdaLN-RMSNorm & Adaptive-Delta
// ============================================================================

[[nodiscard]] inline Expected<Tensor> gated_deltaproduct_recurrence(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& a,
    const Tensor& b,
    const Tensor& a_log,
    const Tensor& dt_bias,
    bool allow_neg_eigval,
    Tensor& state_inout
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_gated_deltaproduct_recurrence(
        q.raw_handle(),
        k.raw_handle(),
        v.raw_handle(),
        a.raw_handle(),
        b.raw_handle(),
        a_log.raw_handle(),
        dt_bias.raw_handle(),
        static_cast<uint8_t>(allow_neg_eigval ? 1u : 0u),
        state_inout.raw_handle(),
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> adaln_rmsnorm(
    const Tensor& x,
    const Tensor& weight,
    const Tensor& scale,
    const Tensor& shift,
    float eps = 1e-6f
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_adaln_rmsnorm(
        x.raw_handle(),
        weight.raw_handle(),
        scale.raw_handle(),
        shift.raw_handle(),
        eps,
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> adaptive_delta_state_update(
    const Tensor& state,
    const Tensor& proposal,
    const Tensor& gate_logits,
    const Tensor& base_alpha_raw
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_compute_adaptive_delta_state_update(
        state.raw_handle(),
        proposal.raw_handle(),
        gate_logits.raw_handle(),
        base_alpha_raw.raw_handle(),
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

// ============================================================================
// 10h. Multimodal Frontier Ops: Radial Attention, SVG2, SageAttention,
//      TDT Transducer Loss/Decode & FAST DCT Action Codec
// ============================================================================

[[nodiscard]] inline Expected<SparseAttnDensityOutput> radial_spatiotemporal_attn(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    size_t frames,
    size_t spatial_tokens,
    size_t base_band_width,
    bool causal_temporal = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    float density = 0.0f;
    const SynopStatus st = synop_radial_spatiotemporal_attn(
        q.raw_handle(),
        k.raw_handle(),
        v.raw_handle(),
        frames,
        spatial_tokens,
        base_band_width,
        static_cast<uint8_t>(causal_temporal ? 1u : 0u),
        &raw,
        &density
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SparseAttnDensityOutput{Tensor(raw), density};
}

[[nodiscard]] inline Expected<SparseAttnDensityOutput> svg2_semantic_block_sparse_attn(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    size_t num_clusters,
    size_t top_k_clusters,
    size_t kmeans_iters = 4,
    bool causal = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    float density = 0.0f;
    const SynopStatus st = synop_svg2_semantic_block_sparse_attn(
        q.raw_handle(),
        k.raw_handle(),
        v.raw_handle(),
        num_clusters,
        top_k_clusters,
        kmeans_iters,
        static_cast<uint8_t>(causal ? 1u : 0u),
        &raw,
        &density
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SparseAttnDensityOutput{Tensor(raw), density};
}

[[nodiscard]] inline Expected<Tensor> sage_smooth_quant_attn(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    size_t block_size = 64,
    bool causal = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_sage_smooth_quant_attn(
        q.raw_handle(),
        k.raw_handle(),
        v.raw_handle(),
        block_size,
        static_cast<uint8_t>(causal ? 1u : 0u),
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<float> tdt_transducer_forward_loss(
    const Tensor& token_logits,
    const Tensor& duration_logits,
    std::span<const uint32_t> targets_flat,
    std::span<const size_t> target_lengths,
    std::span<const size_t> input_lengths,
    std::span<const size_t> durations,
    uint32_t blank_id = 0
) noexcept {
    if (target_lengths.size() != input_lengths.size()) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "tdt_transducer_forward_loss: target_lengths and input_lengths batch mismatch"
        );
    }
    float loss = 0.0f;
    const SynopStatus st = synop_tdt_transducer_forward_loss(
        token_logits.raw_handle(),
        duration_logits.raw_handle(),
        targets_flat.empty() ? nullptr : targets_flat.data(),
        targets_flat.size(),
        target_lengths.data(),
        input_lengths.data(),
        target_lengths.size(),
        durations.data(),
        durations.size(),
        blank_id,
        &loss
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

[[nodiscard]] inline Expected<TdtGreedyDecodeOutput> tdt_greedy_decode(
    const Tensor& token_logits,
    const Tensor& duration_logits,
    std::span<const size_t> durations,
    uint32_t blank_id = 0,
    size_t max_symbols_per_step = 4
) {
    auto shp = token_logits.shape();
    if (!shp) {
        return shp.error();
    }
    if (shp.value().size() != 2 || shp.value()[0] < 0) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "tdt_greedy_decode expects 2D [T, V] token_logits"
        );
    }
    const size_t t_len = static_cast<size_t>(shp.value()[0]);
    if (max_symbols_per_step == 0) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "tdt_greedy_decode requires max_symbols_per_step >= 1"
        );
    }
    if (t_len > static_cast<size_t>(-1) / max_symbols_per_step) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "tdt_greedy_decode capacity overflow"
        );
    }
    const size_t cap = t_len * max_symbols_per_step;
    TdtGreedyDecodeOutput out{};
    out.tokens.resize(cap, 0u);
    out.timestamps.resize(cap, 0u);
    size_t out_len = 0;
    size_t frames_skipped = 0;
    const SynopStatus st = synop_tdt_greedy_decode(
        token_logits.raw_handle(),
        duration_logits.raw_handle(),
        durations.data(),
        durations.size(),
        blank_id,
        max_symbols_per_step,
        cap == 0 ? nullptr : out.tokens.data(),
        cap == 0 ? nullptr : out.timestamps.data(),
        cap,
        &out_len,
        &frames_skipped
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out.tokens.resize(out_len);
    out.timestamps.resize(out_len);
    out.frames_skipped = frames_skipped;
    return out;
}

[[nodiscard]] inline Expected<FastDctEncodeOutput> fast_dct_action_encode(
    const Tensor& actions,
    float scale = 10.0f
) noexcept {
    SynopTensorHandle* raw_tok = nullptr;
    SynopTensorHandle* raw_coeff = nullptr;
    const SynopStatus st = synop_fast_dct_action_encode(
        actions.raw_handle(), scale, &raw_tok, &raw_coeff
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return FastDctEncodeOutput{Tensor(raw_tok), Tensor(raw_coeff)};
}

[[nodiscard]] inline Expected<Tensor> fast_dct_action_decode(
    const Tensor& tokens,
    float scale = 10.0f
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_fast_dct_action_decode(tokens.raw_handle(), scale, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

// ============================================================================
// 10i. CuTe Swizzle, Composable EVT Matmul & SubCubic-LLM (arXiv:2612.40290)
// ============================================================================

[[nodiscard]] inline SynopSubCubicConfig default_subcubic_config() noexcept {
    SynopSubCubicConfig cfg{};
    cfg.recursion_mode = SYNOP_SUBCUBIC_RECURSION_AUTO;
    cfg.precision_mode = SYNOP_SUBCUBIC_PRECISION_FP32;
    cfg.cubic_cutoff_min_dim = 256u;
    cfg.sw2_min_dim = 2048u;
    cfg.seed = 0x517CC1B727220A95ULL;
    cfg.enable_permutation = 0u;
    return cfg;
}

[[nodiscard]] inline Expected<size_t> cute_swizzle_offset(
    uint32_t b_bits,
    uint32_t m_base,
    uint32_t s_shift,
    size_t offset
) noexcept {
    size_t out = 0u;
    const SynopStatus st = synop_cute_swizzle_offset(b_bits, m_base, s_shift, offset, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<Tensor> evt_matmul(
    const Tensor& a,
    const Tensor& b,
    bool transpose_b = false,
    const Tensor* bias = nullptr,
    const Tensor* residual = nullptr,
    float alpha = 1.0f,
    float beta = 0.0f,
    EvtActivationKind activation = EvtActivationKind::None,
    bool round_bf16 = false
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopStatus st = synop_evt_matmul(
        a.raw_handle(),
        b.raw_handle(),
        static_cast<uint8_t>(transpose_b ? 1u : 0u),
        bias != nullptr ? bias->raw_handle() : nullptr,
        residual != nullptr ? residual->raw_handle() : nullptr,
        alpha,
        beta,
        static_cast<uint32_t>(activation),
        static_cast<uint8_t>(round_bf16 ? 1u : 0u),
        &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<SynopSubCubicPlanResult> subcubic_select_plan(
    size_t m,
    size_t n,
    size_t k,
    std::optional<SynopSubCubicConfig> cfg = std::nullopt
) noexcept {
    SynopSubCubicPlanResult out{};
    const SynopSubCubicConfig* cfg_ptr = cfg.has_value() ? &(*cfg) : nullptr;
    const SynopStatus st = synop_subcubic_select_plan(m, n, k, cfg_ptr, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<Tensor> subcubic_matmul(
    const Tensor& a,
    const Tensor& b,
    std::optional<SynopSubCubicConfig> cfg = std::nullopt
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopSubCubicConfig* cfg_ptr = cfg.has_value() ? &(*cfg) : nullptr;
    const SynopStatus st = synop_subcubic_matmul(a.raw_handle(), b.raw_handle(), cfg_ptr, &raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

[[nodiscard]] inline Expected<Tensor> subcubic_matmul_swiglu_fused(
    const Tensor& x,
    const Tensor& w_up,
    const Tensor& w_gate,
    std::optional<SynopSubCubicConfig> cfg = std::nullopt
) noexcept {
    SynopTensorHandle* raw = nullptr;
    const SynopSubCubicConfig* cfg_ptr = cfg.has_value() ? &(*cfg) : nullptr;
    const SynopStatus st = synop_subcubic_matmul_swiglu_fused(
        x.raw_handle(), w_up.raw_handle(), w_gate.raw_handle(), cfg_ptr, &raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(raw);
}

// ============================================================================
// 11. Kernel Catalog
// ============================================================================

[[nodiscard]] inline Expected<SynopComputeKernelCatalog> kernel_catalog() noexcept {
    SynopComputeKernelCatalog cat{};
    const SynopStatus st = synop_compute_kernel_catalog(&cat);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cat;
}

} // namespace synop::compute
