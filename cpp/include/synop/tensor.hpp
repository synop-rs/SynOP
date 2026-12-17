#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/safety.hpp"
#include "synop/synop_c.h"

namespace synop {

/// 8-byte move-only RAII wrapper around Rust's `SynopTensorHandle`.
/// Works under both standard C++20 and `-fno-exceptions -fno-rtti` with zero virtual overhead.
class Tensor {
public:
    Tensor() noexcept : handle_(nullptr) {}
    explicit Tensor(SynopTensorHandle* raw) noexcept : handle_(raw) {}

    Tensor(Tensor&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Tensor& operator=(Tensor&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    ~Tensor() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_tensor_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopTensorHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopTensorHandle* raw_handle() const noexcept { return handle_; }

    /// Unverified F32 ingress (may contain `-Inf` masks).
    static Expected<Tensor> from_f32(
        std::span<const float> data,
        std::span<const int64_t> dims
    ) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_tensor_from_f32(data.data(), data.size(), dims.data(), dims.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    /// Strict finite F32 ingress (mirrors Rust `TypedTensor<Finite>` — rejects `NaN` and `±Inf`).
    static Expected<Tensor> from_f32_finite(
        std::span<const float> data,
        std::span<const int64_t> dims
    ) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_tensor_from_f32_finite(data.data(), data.size(), dims.data(), dims.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    /// Mask-safe F32 ingress (mirrors Rust `TypedTensor<MaskSafe>` — rejects `NaN` & `+Inf`, allows `-Inf`).
    static Expected<Tensor> from_f32_mask_safe(
        std::span<const float> data,
        std::span<const int64_t> dims
    ) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_from_f32_mask_safe(
            data.data(), data.size(), dims.data(), dims.size(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    static Expected<Tensor> causal_mask_f32(size_t seq_len) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_causal_mask_f32(seq_len, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    static Expected<Tensor> from_f64(
        std::span<const double> data,
        std::span<const int64_t> dims
    ) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_tensor_from_f64(data.data(), data.size(), dims.data(), dims.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    static Expected<Tensor> from_i64(
        std::span<const int64_t> data,
        std::span<const int64_t> dims
    ) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_tensor_from_i64(data.data(), data.size(), dims.data(), dims.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    static Expected<Tensor> zeros(std::span<const int64_t> dims) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_zeros_f32(dims.data(), dims.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    static Expected<Tensor> ones(std::span<const int64_t> dims) noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_ones_f32(dims.data(), dims.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> clone() const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_clone(handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<size_t> rank() const noexcept {
        size_t r = 0;
        const SynopStatus st = synop_tensor_rank(handle_, &r);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return r;
    }

    [[nodiscard]] Expected<size_t> numel() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_tensor_numel(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<std::vector<int64_t>> shape() const {
        auto r = rank();
        if (!r) {
            return r.error();
        }
        std::vector<int64_t> dims(r.value(), 0);
        size_t out_r = 0;
        const SynopStatus st = synop_tensor_shape(handle_, dims.data(), dims.size(), &out_r);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return dims;
    }

    [[nodiscard]] Expected<std::vector<float>> to_vec_f32() const {
        auto n = numel();
        if (!n) {
            return n.error();
        }
        std::vector<float> buf(n.value(), 0.0f);
        const SynopStatus st = synop_tensor_copy_f32(handle_, buf.data(), buf.size());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return buf;
    }

    [[nodiscard]] Expected<std::vector<double>> to_vec_f64() const {
        auto n = numel();
        if (!n) {
            return n.error();
        }
        std::vector<double> buf(n.value(), 0.0);
        const SynopStatus st = synop_tensor_copy_f64(handle_, buf.data(), buf.size());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return buf;
    }

    [[nodiscard]] Expected<std::vector<int64_t>> to_vec_i64() const {
        auto n = numel();
        if (!n) {
            return n.error();
        }
        std::vector<int64_t> buf(n.value(), 0);
        const SynopStatus st = synop_tensor_copy_i64(handle_, buf.data(), buf.size());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return buf;
    }

    [[nodiscard]] Expected<uint32_t> dtype_tag() const noexcept {
        uint32_t tag = 0;
        const SynopStatus st = synop_tensor_dtype_tag(handle_, &tag);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return tag;
    }

    [[nodiscard]] Expected<void> assert_finite() const noexcept {
        const SynopStatus st = synop_tensor_assert_finite(handle_);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> assert_mask_safe() const noexcept {
        const SynopStatus st = synop_tensor_assert_mask_safe(handle_);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<Tensor> add(const Tensor& other) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_add(handle_, other.handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> add_finite(const Tensor& other) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_add_finite(handle_, other.handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> sub(const Tensor& other) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_sub(handle_, other.handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> mul(const Tensor& other) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_mul(handle_, other.handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> matmul(const Tensor& other, bool transpose_b = false) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_matmul(handle_, other.handle_, transpose_b, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> softmax() const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_softmax(handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> softmax_mask_safe() const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_softmax_mask_safe(handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> apply_additive_mask(const Tensor& mask) const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_apply_additive_mask(handle_, mask.handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    [[nodiscard]] Expected<Tensor> log_softmax_mask_safe() const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_tensor_log_softmax_mask_safe(handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

    /// Releases raw handle ownership (used internally by `TypedTensor<State>` zero-cost transitions).
    [[nodiscard]] SynopTensorHandle* release_raw_handle() noexcept {
        return std::exchange(handle_, nullptr);
    }

private:
    SynopTensorHandle* handle_;
};

static_assert(sizeof(Tensor) == sizeof(void*), "synop::Tensor must be an 8-byte zero-overhead RAII handle");

// ============================================================================
// Zero-Byte C++20 Phantom Typestate (`TypedTensor<Finite / MaskSafe / Unverified>`)
// Mirrors Rust Step 3 `synop_compute::TypedTensor<S>` with zero runtime overhead.
// ============================================================================

struct FiniteState {};
struct MaskSafeState {};
struct UnverifiedState {};

template <typename State>
class TypedTensor {
public:
    TypedTensor() noexcept : tensor_() {}

    TypedTensor(TypedTensor&&) noexcept = default;
    TypedTensor& operator=(TypedTensor&&) noexcept = default;
    TypedTensor(const TypedTensor&) = delete;
    TypedTensor& operator=(const TypedTensor&) = delete;
    ~TypedTensor() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return tensor_.valid(); }
    [[nodiscard]] const Tensor& as_tensor() const noexcept { return tensor_; }
    [[nodiscard]] Tensor into_untyped() && noexcept { return std::move(tensor_); }

    [[nodiscard]] static Expected<TypedTensor<FiniteState>> from_f32_finite(
        std::span<const float> data,
        std::span<const int64_t> dims
    ) noexcept {
        auto t = Tensor::from_f32_finite(data, dims);
        if (!t) return t.error();
        return TypedTensor<FiniteState>(std::move(t.value()));
    }

    [[nodiscard]] static Expected<TypedTensor<MaskSafeState>> from_f32_mask_safe(
        std::span<const float> data,
        std::span<const int64_t> dims
    ) noexcept {
        auto t = Tensor::from_f32_mask_safe(data, dims);
        if (!t) return t.error();
        return TypedTensor<MaskSafeState>(std::move(t.value()));
    }

    [[nodiscard]] static Expected<TypedTensor<MaskSafeState>> causal_mask_f32(
        size_t seq_len
    ) noexcept {
        auto t = Tensor::causal_mask_f32(seq_len);
        if (!t) return t.error();
        return TypedTensor<MaskSafeState>(std::move(t.value()));
    }

    [[nodiscard]] static TypedTensor<UnverifiedState> from_unverified(Tensor&& t) noexcept {
        return TypedTensor<UnverifiedState>(std::move(t));
    }

    [[nodiscard]] Expected<TypedTensor<FiniteState>> verify_finite() && noexcept {
        auto ok = tensor_.assert_finite();
        if (!ok) return ok.error();
        return TypedTensor<FiniteState>(std::move(tensor_));
    }

    [[nodiscard]] Expected<TypedTensor<MaskSafeState>> verify_mask_safe() && noexcept {
        auto ok = tensor_.assert_mask_safe();
        if (!ok) return ok.error();
        return TypedTensor<MaskSafeState>(std::move(tensor_));
    }

    /// `Finite + Finite -> Finite` (enforced at compile time via `requires`).
    [[nodiscard]] Expected<TypedTensor<FiniteState>> add_finite(
        const TypedTensor<FiniteState>& rhs
    ) const noexcept
        requires std::is_same_v<State, FiniteState>
    {
        auto out = tensor_.add_finite(rhs.as_tensor());
        if (!out) return out.error();
        return TypedTensor<FiniteState>(std::move(out.value()));
    }

    /// `Finite + MaskSafe -> MaskSafe` (additive attention mask transition).
    [[nodiscard]] Expected<TypedTensor<MaskSafeState>> apply_additive_mask(
        const TypedTensor<MaskSafeState>& mask
    ) const noexcept
        requires std::is_same_v<State, FiniteState>
    {
        auto out = tensor_.apply_additive_mask(mask.as_tensor());
        if (!out) return out.error();
        return TypedTensor<MaskSafeState>(std::move(out.value()));
    }

    /// `MaskSafe -> Finite` purifying softmax (`exp(-Inf) == 0.0`, guaranteed finite output).
    [[nodiscard]] Expected<TypedTensor<FiniteState>> softmax_mask_safe() const noexcept
        requires std::is_same_v<State, MaskSafeState>
    {
        auto out = tensor_.softmax_mask_safe();
        if (!out) return out.error();
        return TypedTensor<FiniteState>(std::move(out.value()));
    }

    /// `MaskSafe -> MaskSafe` log-softmax (masked `-Inf` positions remain `-Inf`; `NaN`/`+Inf` rejected).
    [[nodiscard]] Expected<TypedTensor<MaskSafeState>> log_softmax_mask_safe() const noexcept
        requires std::is_same_v<State, MaskSafeState>
    {
        auto out = tensor_.log_softmax_mask_safe();
        if (!out) return out.error();
        return TypedTensor<MaskSafeState>(std::move(out.value()));
    }

private:
    template <typename>
    friend class TypedTensor;
    explicit TypedTensor(Tensor&& t) noexcept : tensor_(std::move(t)) {}
    Tensor tensor_;
};

static_assert(sizeof(TypedTensor<FiniteState>) == sizeof(void*), "TypedTensor<FiniteState> must be 8 bytes (0B phantom tag)");
static_assert(sizeof(TypedTensor<MaskSafeState>) == sizeof(void*), "TypedTensor<MaskSafeState> must be 8 bytes (0B phantom tag)");
static_assert(sizeof(TypedTensor<UnverifiedState>) == sizeof(void*), "TypedTensor<UnverifiedState> must be 8 bytes (0B phantom tag)");

/// Zero-heap CRTP expression templates (`BinaryExpr` 24B leaf-pair) for composable tensor expressions.
namespace expr {

enum class BinaryOpKind : uint8_t { Add = 0, Sub = 1, Mul = 2 };

struct TensorRefExpr {
    const Tensor* tensor;
    [[nodiscard]] Expected<Tensor> eval() const noexcept {
        if (tensor == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_NULL_POINTER, "null TensorRefExpr");
        }
        return tensor->clone();
    }
};

template <typename Lhs, typename Rhs>
struct BinaryExpr {
    Lhs lhs;
    Rhs rhs;
    BinaryOpKind op;

    [[nodiscard]] Expected<Tensor> eval() const noexcept {
        auto lv = lhs.eval();
        if (!lv) {
            return lv.error();
        }
        auto rv = rhs.eval();
        if (!rv) {
            return rv.error();
        }
        switch (op) {
            case BinaryOpKind::Add:
                return lv.value().add(rv.value());
            case BinaryOpKind::Sub:
                return lv.value().sub(rv.value());
            case BinaryOpKind::Mul:
                return lv.value().mul(rv.value());
        }
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "unknown BinaryOpKind");
    }
};
static_assert(
    sizeof(BinaryExpr<TensorRefExpr, TensorRefExpr>) <= 24,
    "BinaryExpr leaf pair must fit within 24 bytes"
);

[[nodiscard]] inline TensorRefExpr ref(const Tensor& t) noexcept { return TensorRefExpr{&t}; }

template <typename L, typename R>
[[nodiscard]] inline BinaryExpr<L, R> add(L lhs, R rhs) noexcept {
    return BinaryExpr<L, R>{lhs, rhs, BinaryOpKind::Add};
}

template <typename L, typename R>
[[nodiscard]] inline BinaryExpr<L, R> mul(L lhs, R rhs) noexcept {
    return BinaryExpr<L, R>{lhs, rhs, BinaryOpKind::Mul};
}

} // namespace expr

/// Zero-extra-pass fused gradient L2 clipping + finite verification across the C99 boundary.
inline Expected<float> clip_and_verify_grads(
    std::span<Tensor*> grads,
    PositiveF32 max_norm
) {
    std::vector<SynopTensorHandle*> raw;
    raw.reserve(grads.size());
    for (Tensor* g : grads) {
        raw.push_back(g != nullptr ? g->raw_handle() : nullptr);
    }
    float total_norm = 0.0f;
    const SynopStatus st =
        synop_clip_and_verify_grads(raw.data(), raw.size(), max_norm.get(), &total_norm);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return total_norm;
}

} // namespace synop
