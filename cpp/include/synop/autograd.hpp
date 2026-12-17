#pragma once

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
#include "synop/synop_c_autograd.h"
#include "synop/tensor.hpp"

namespace synop::autograd {

// ============================================================================
// 1. Reverse-Mode Autograd (`TrackedTensor`, `GradStore`, `Tape`)
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopTrackedTensorHandle`.
class TrackedTensor {
public:
    TrackedTensor() noexcept : handle_(nullptr) {}
    explicit TrackedTensor(SynopTrackedTensorHandle* raw) noexcept : handle_(raw) {}

    TrackedTensor(TrackedTensor&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    TrackedTensor& operator=(TrackedTensor&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    TrackedTensor(const TrackedTensor&) = delete;
    TrackedTensor& operator=(const TrackedTensor&) = delete;

    ~TrackedTensor() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_tracked_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopTrackedTensorHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopTrackedTensorHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] Expected<uint32_t> id() const noexcept {
        uint32_t out = 0;
        const SynopStatus st = synop_autograd_tracked_id(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<bool> requires_grad() const noexcept {
        bool out = false;
        const SynopStatus st = synop_autograd_tracked_requires_grad(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<Tensor> tensor() const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tracked_tensor(handle_, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(raw);
    }

private:
    SynopTrackedTensorHandle* handle_;
};

static_assert(
    sizeof(TrackedTensor) == sizeof(void*),
    "synop::autograd::TrackedTensor must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopGradStoreHandle`.
class GradStore {
public:
    GradStore() noexcept : handle_(nullptr) {}
    explicit GradStore(SynopGradStoreHandle* raw) noexcept : handle_(raw) {}

    GradStore(GradStore&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    GradStore& operator=(GradStore&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GradStore(const GradStore&) = delete;
    GradStore& operator=(const GradStore&) = delete;

    ~GradStore() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_grad_store_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGradStoreHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGradStoreHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] Expected<std::optional<Tensor>> get(const TrackedTensor& tracked) const noexcept {
        SynopTensorHandle* raw = nullptr;
        bool found = false;
        const SynopStatus st =
            synop_autograd_grad_store_get(handle_, tracked.raw_handle(), &raw, &found);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        if (!found) {
            return std::optional<Tensor>{std::nullopt};
        }
        return std::optional<Tensor>{Tensor(raw)};
    }

    [[nodiscard]] Expected<std::optional<Tensor>> get_by_id(uint32_t node_id) const noexcept {
        SynopTensorHandle* raw = nullptr;
        bool found = false;
        const SynopStatus st =
            synop_autograd_grad_store_get_by_id(handle_, node_id, &raw, &found);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        if (!found) {
            return std::optional<Tensor>{std::nullopt};
        }
        return std::optional<Tensor>{Tensor(raw)};
    }

private:
    SynopGradStoreHandle* handle_;
};

static_assert(
    sizeof(GradStore) == sizeof(void*),
    "synop::autograd::GradStore must be an 8-byte zero-overhead RAII handle"
);

struct LifStepOutput {
    TrackedTensor spikes;
    TrackedTensor v_next;
};

/// 8-byte move-only RAII wrapper around `SynopTapeHandle`.
class Tape {
public:
    Tape() noexcept : handle_(nullptr) {}
    explicit Tape(SynopTapeHandle* raw) noexcept : handle_(raw) {}

    Tape(Tape&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Tape& operator=(Tape&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    Tape(const Tape&) = delete;
    Tape& operator=(const Tape&) = delete;

    ~Tape() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_tape_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopTapeHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopTapeHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<Tape> create() noexcept {
        SynopTapeHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tape(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> leaf(
        const Tensor& tensor,
        bool requires_grad = true
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_leaf(handle_, tensor.raw_handle(), requires_grad, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> add(
        const TrackedTensor& a,
        const TrackedTensor& b
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_add(handle_, a.raw_handle(), b.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> sub(
        const TrackedTensor& a,
        const TrackedTensor& b
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_sub(handle_, a.raw_handle(), b.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> mul(
        const TrackedTensor& a,
        const TrackedTensor& b
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_mul(handle_, a.raw_handle(), b.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> div(
        const TrackedTensor& a,
        const TrackedTensor& b
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_div(handle_, a.raw_handle(), b.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> scale(const TrackedTensor& x, float factor) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_scale(handle_, x.raw_handle(), factor, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> matmul(
        const TrackedTensor& a,
        const TrackedTensor& b,
        bool transpose_b = false
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_matmul(handle_, a.raw_handle(), b.raw_handle(), transpose_b, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> add_bias(
        const TrackedTensor& x,
        const TrackedTensor& bias,
        size_t axis
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_add_bias(handle_, x.raw_handle(), bias.raw_handle(), axis, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> reshape(
        const TrackedTensor& x,
        std::span<const int64_t> dims
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_reshape(handle_, x.raw_handle(), dims.data(), dims.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> permute(
        const TrackedTensor& x,
        std::span<const size_t> perm
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_permute(handle_, x.raw_handle(), perm.data(), perm.size(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> cat(
        std::span<const TrackedTensor* const> tensors,
        size_t dim
    ) {
        std::vector<const SynopTrackedTensorHandle*> raw_ptrs;
        raw_ptrs.reserve(tensors.size());
        for (const TrackedTensor* t : tensors) {
            raw_ptrs.push_back(t != nullptr ? t->raw_handle() : nullptr);
        }
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_cat(handle_, raw_ptrs.data(), raw_ptrs.size(), dim, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> stack(
        std::span<const TrackedTensor* const> tensors,
        size_t dim
    ) {
        std::vector<const SynopTrackedTensorHandle*> raw_ptrs;
        raw_ptrs.reserve(tensors.size());
        for (const TrackedTensor* t : tensors) {
            raw_ptrs.push_back(t != nullptr ? t->raw_handle() : nullptr);
        }
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_stack(handle_, raw_ptrs.data(), raw_ptrs.size(), dim, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> sum_dim(
        const TrackedTensor& x,
        size_t dim,
        bool keepdim = false
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_sum_dim(handle_, x.raw_handle(), dim, keepdim, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> mean_dim(
        const TrackedTensor& x,
        size_t dim,
        bool keepdim = false
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_mean_dim(handle_, x.raw_handle(), dim, keepdim, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> rmsnorm(
        const TrackedTensor& x,
        const TrackedTensor& w,
        float eps = 1e-5f
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_rmsnorm(handle_, x.raw_handle(), w.raw_handle(), eps, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> layernorm(
        const TrackedTensor& x,
        const TrackedTensor& gamma,
        const TrackedTensor& beta,
        float eps = 1e-5f
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_layernorm(
            handle_, x.raw_handle(), gamma.raw_handle(), beta.raw_handle(), eps, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> groupnorm(
        const TrackedTensor& x,
        const TrackedTensor& gamma,
        const TrackedTensor& beta,
        size_t num_groups,
        float eps = 1e-5f
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_groupnorm(
            handle_, x.raw_handle(), gamma.raw_handle(), beta.raw_handle(), num_groups, eps, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> softmax(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_softmax(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> log_softmax(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_log_softmax(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> swiglu(
        const TrackedTensor& gate,
        const TrackedTensor& up
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_swiglu(handle_, gate.raw_handle(), up.raw_handle(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> sdpa(
        const TrackedTensor& q,
        const TrackedTensor& k,
        const TrackedTensor& v,
        bool is_causal = false
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_sdpa(
            handle_, q.raw_handle(), k.raw_handle(), v.raw_handle(), is_causal, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> conv1d(
        const TrackedTensor& x,
        const TrackedTensor& w,
        const TrackedTensor* bias = nullptr,
        size_t stride = 1,
        size_t padding = 0,
        size_t dilation = 1,
        size_t groups = 1
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_conv1d(
            handle_,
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
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> conv2d(
        const TrackedTensor& x,
        const TrackedTensor& w,
        const TrackedTensor* bias = nullptr,
        size_t stride_h = 1,
        size_t stride_w = 1,
        size_t pad_h = 0,
        size_t pad_w = 0,
        size_t dil_h = 1,
        size_t dil_w = 1,
        size_t groups = 1
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_conv2d(
            handle_,
            x.raw_handle(),
            w.raw_handle(),
            bias != nullptr ? bias->raw_handle() : nullptr,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dil_h,
            dil_w,
            groups,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> max_pool2d(
        const TrackedTensor& x,
        size_t kernel_h,
        size_t kernel_w,
        size_t stride_h,
        size_t stride_w,
        size_t pad_h = 0,
        size_t pad_w = 0
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_max_pool2d(
            handle_, x.raw_handle(), kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> avg_pool2d(
        const TrackedTensor& x,
        size_t kernel_h,
        size_t kernel_w,
        size_t stride_h,
        size_t stride_w,
        size_t pad_h = 0,
        size_t pad_w = 0
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_avg_pool2d(
            handle_, x.raw_handle(), kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> adaptive_avg_pool2d(
        const TrackedTensor& x,
        size_t out_h,
        size_t out_w
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_tape_adaptive_avg_pool2d(handle_, x.raw_handle(), out_h, out_w, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<LifStepOutput> lif_step(
        const TrackedTensor& x,
        const TrackedTensor& v_prev,
        float beta = 0.9f,
        float threshold = 1.0f,
        float surrogate_alpha = 2.0f
    ) noexcept {
        SynopTrackedTensorHandle* sp = nullptr;
        SynopTrackedTensorHandle* vn = nullptr;
        const SynopStatus st = synop_autograd_tape_lif_step(
            handle_, x.raw_handle(), v_prev.raw_handle(), beta, threshold, surrogate_alpha, &sp, &vn
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return LifStepOutput{TrackedTensor(sp), TrackedTensor(vn)};
    }

    [[nodiscard]] Expected<TrackedTensor> ssm_scan(
        const TrackedTensor& x,
        const TrackedTensor& a,
        const TrackedTensor& b_in,
        const TrackedTensor& c_out
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_ssm_scan(
            handle_, x.raw_handle(), a.raw_handle(), b_in.raw_handle(), c_out.raw_handle(), &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> dropout(
        const TrackedTensor& x,
        float p = 0.1f,
        uint64_t seed = 42
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_dropout(handle_, x.raw_handle(), p, seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> relu(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_relu(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> gelu(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_gelu(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> silu(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_silu(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> sigmoid(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_sigmoid(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> tanh(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_tanh(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> exp(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_exp(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> log(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_log(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> sqrt(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_sqrt(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> abs(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_abs(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> neg(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_neg(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> sin(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_sin(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> cos(const TrackedTensor& x) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_cos(handle_, x.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> pow_scalar(const TrackedTensor& x, float p) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_pow_scalar(handle_, x.raw_handle(), p, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<TrackedTensor> clamp(
        const TrackedTensor& x,
        float lo,
        float hi
    ) noexcept {
        SynopTrackedTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_clamp(handle_, x.raw_handle(), lo, hi, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return TrackedTensor(raw);
    }

    [[nodiscard]] Expected<SynopTapeLossNode> cross_entropy_loss(
        const TrackedTensor& logits,
        const Tensor& targets
    ) noexcept {
        SynopTapeLossNode out{};
        const SynopStatus st = synop_autograd_tape_cross_entropy_loss(
            handle_, logits.raw_handle(), targets.raw_handle(), &out
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<SynopTapeLossNode> nll_loss(
        const TrackedTensor& log_probs,
        const Tensor& targets,
        std::optional<uint32_t> ignore_index = std::nullopt,
        uint32_t reduction = SYNOP_REDUCTION_MEAN
    ) noexcept {
        SynopTapeLossNode out{};
        const SynopStatus st = synop_autograd_tape_nll_loss(
            handle_,
            log_probs.raw_handle(),
            targets.raw_handle(),
            ignore_index.has_value(),
            ignore_index.value_or(0),
            reduction,
            &out
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<SynopTapeLossNode> mse_loss(
        const TrackedTensor& pred,
        const Tensor& target
    ) noexcept {
        SynopTapeLossNode out{};
        const SynopStatus st =
            synop_autograd_tape_mse_loss(handle_, pred.raw_handle(), target.raw_handle(), &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<SynopTapeLossNode> l1_loss(
        const TrackedTensor& pred,
        const Tensor& target
    ) noexcept {
        SynopTapeLossNode out{};
        const SynopStatus st =
            synop_autograd_tape_l1_loss(handle_, pred.raw_handle(), target.raw_handle(), &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<SynopTapeLossNode> huber_loss(
        const TrackedTensor& pred,
        const Tensor& target,
        float delta = 1.0f
    ) noexcept {
        SynopTapeLossNode out{};
        const SynopStatus st = synop_autograd_tape_huber_loss(
            handle_, pred.raw_handle(), target.raw_handle(), delta, &out
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<SynopTapeLossNode> smooth_l1_loss(
        const TrackedTensor& pred,
        const Tensor& target,
        float beta = 1.0f,
        uint32_t reduction = SYNOP_REDUCTION_MEAN
    ) noexcept {
        SynopTapeLossNode out{};
        const SynopStatus st = synop_autograd_tape_smooth_l1_loss(
            handle_, pred.raw_handle(), target.raw_handle(), beta, reduction, &out
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<SynopTapeLossNode> bce_with_logits_loss(
        const TrackedTensor& logits,
        const Tensor& targets
    ) noexcept {
        SynopTapeLossNode out{};
        const SynopStatus st = synop_autograd_tape_bce_with_logits_loss(
            handle_, logits.raw_handle(), targets.raw_handle(), &out
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<SynopTapeLossNode> kl_div_loss(
        const TrackedTensor& log_probs,
        const Tensor& target_probs
    ) noexcept {
        SynopTapeLossNode out{};
        const SynopStatus st = synop_autograd_tape_kl_div_loss(
            handle_, log_probs.raw_handle(), target_probs.raw_handle(), &out
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<GradStore> backward(
        const TrackedTensor& root,
        const Tensor* grad_out = nullptr
    ) const noexcept {
        SynopGradStoreHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_backward(
            handle_, root.raw_handle(), grad_out != nullptr ? grad_out->raw_handle() : nullptr, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GradStore(raw);
    }

    [[nodiscard]] Expected<GradStore> backward_from_loss(uint32_t loss_id) const noexcept {
        SynopGradStoreHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_tape_backward_from_loss(handle_, loss_id, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GradStore(raw);
    }

private:
    SynopTapeHandle* handle_;
};

static_assert(
    sizeof(Tape) == sizeof(void*),
    "synop::autograd::Tape must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 2. ParamGroup & OptimizerStateDict
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopParamGroupHandle`.
class ParamGroup {
public:
    ParamGroup() noexcept : handle_(nullptr) {}
    explicit ParamGroup(SynopParamGroupHandle* raw) noexcept : handle_(raw) {}

    ParamGroup(ParamGroup&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    ParamGroup& operator=(ParamGroup&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ParamGroup(const ParamGroup&) = delete;
    ParamGroup& operator=(const ParamGroup&) = delete;

    ~ParamGroup() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_param_group_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopParamGroupHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopParamGroupHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<ParamGroup> create(
        std::span<const size_t> param_indices,
        float lr,
        float weight_decay = 0.0f
    ) noexcept {
        SynopParamGroupHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_param_group_new(
            param_indices.data(), param_indices.size(), lr, weight_decay, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ParamGroup(raw);
    }

    [[nodiscard]] Expected<float> lr() const noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_autograd_param_group_lr(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<float> weight_decay() const noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_autograd_param_group_weight_decay(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<std::vector<size_t>> indices() const {
        size_t n = 0;
        SynopStatus st = synop_autograd_param_group_indices(handle_, nullptr, 0, &n);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        std::vector<size_t> out(n, 0);
        if (n > 0) {
            st = synop_autograd_param_group_indices(handle_, out.data(), out.size(), &n);
            if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
            out.resize(n);
        }
        return out;
    }

private:
    SynopParamGroupHandle* handle_;
};

static_assert(
    sizeof(ParamGroup) == sizeof(void*),
    "synop::autograd::ParamGroup must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopOptimizerStateDictHandle`.
class OptimizerStateDict {
public:
    OptimizerStateDict() noexcept : handle_(nullptr) {}
    explicit OptimizerStateDict(SynopOptimizerStateDictHandle* raw) noexcept : handle_(raw) {}

    OptimizerStateDict(OptimizerStateDict&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    OptimizerStateDict& operator=(OptimizerStateDict&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    OptimizerStateDict(const OptimizerStateDict&) = delete;
    OptimizerStateDict& operator=(const OptimizerStateDict&) = delete;

    ~OptimizerStateDict() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_state_dict_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopOptimizerStateDictHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopOptimizerStateDictHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<OptimizerStateDict> create(
        std::string_view optimizer_type,
        uint32_t step_count = 0
    ) {
        std::string s(optimizer_type);
        SynopOptimizerStateDictHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_state_dict_new(s.c_str(), step_count, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return OptimizerStateDict(raw);
    }

    [[nodiscard]] Expected<std::string> optimizer_type() const {
        size_t len = 0;
        SynopStatus st = synop_autograd_state_dict_optimizer_type(handle_, nullptr, 0, &len);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        std::string out(len + 1, '\0');
        st = synop_autograd_state_dict_optimizer_type(handle_, out.data(), out.size(), &len);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        out.resize(len);
        return out;
    }

    [[nodiscard]] Expected<uint32_t> step_count() const noexcept {
        uint32_t out = 0;
        const SynopStatus st = synop_autograd_state_dict_step_count(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<size_t> tensor_count() const noexcept {
        size_t out = 0;
        const SynopStatus st = synop_autograd_state_dict_tensor_count(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<std::vector<std::string>> tensor_keys() const {
        auto n = tensor_count();
        if (!n) return n.error();
        std::vector<std::string> keys;
        keys.reserve(n.value());
        for (size_t i = 0; i < n.value(); ++i) {
            size_t len = 0;
            SynopStatus st = synop_autograd_state_dict_tensor_key_at(handle_, i, nullptr, 0, &len);
            if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
            std::string k(len + 1, '\0');
            st = synop_autograd_state_dict_tensor_key_at(handle_, i, k.data(), k.size(), &len);
            if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
            k.resize(len);
            keys.push_back(std::move(k));
        }
        return keys;
    }

    struct StateTensorEntry {
        std::vector<int64_t> dims;
        std::vector<float> values;
    };

    [[nodiscard]] Expected<StateTensorEntry> get_tensor(std::string_view key) const {
        std::string k(key);
        size_t rank = 0;
        size_t values_len = 0;
        SynopStatus st = synop_autograd_state_dict_get_tensor(
            handle_, k.c_str(), nullptr, 0, &rank, nullptr, 0, &values_len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        StateTensorEntry entry{};
        entry.dims.resize(rank, 0);
        entry.values.resize(values_len, 0.0f);
        st = synop_autograd_state_dict_get_tensor(
            handle_,
            k.c_str(),
            entry.dims.empty() ? nullptr : entry.dims.data(),
            entry.dims.size(),
            &rank,
            entry.values.empty() ? nullptr : entry.values.data(),
            entry.values.size(),
            &values_len
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        entry.dims.resize(rank);
        entry.values.resize(values_len);
        return entry;
    }

    [[nodiscard]] Expected<void> insert_tensor(
        std::string_view key,
        std::span<const int64_t> dims,
        std::span<const float> values
    ) {
        std::string k(key);
        const SynopStatus st = synop_autograd_state_dict_insert_tensor(
            handle_, k.c_str(), dims.data(), dims.size(), values.data(), values.size()
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

private:
    SynopOptimizerStateDictHandle* handle_;
};

static_assert(
    sizeof(OptimizerStateDict) == sizeof(void*),
    "synop::autograd::OptimizerStateDict must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 3. Complete 12-Optimizer Suite (`Optimizer`, `Muon`, `Lbfgs`)
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopOptimizerHandle` (all 10 fused `Optimizer` impls).
class Optimizer {
public:
    Optimizer() noexcept : handle_(nullptr) {}
    explicit Optimizer(SynopOptimizerHandle* raw) noexcept : handle_(raw) {}

    Optimizer(Optimizer&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Optimizer& operator=(Optimizer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    Optimizer(const Optimizer&) = delete;
    Optimizer& operator=(const Optimizer&) = delete;

    ~Optimizer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_optimizer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopOptimizerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopOptimizerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<Optimizer> adamw(
        std::span<const Tensor* const> params,
        SynopAdamWConfig cfg = {1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 0, {0, 0, 0}}
    ) {
        std::vector<const SynopTensorHandle*> raw_p = to_const_ptrs(params);
        SynopOptimizerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_adamw_new(raw_p.data(), raw_p.size(), &cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Optimizer(raw);
    }

    [[nodiscard]] static Expected<Optimizer> adamw_with_param_groups(
        std::span<const Tensor* const> params,
        std::span<const ParamGroup* const> groups,
        SynopAdamWConfig cfg = {1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 0, {0, 0, 0}}
    ) {
        std::vector<const SynopTensorHandle*> raw_p = to_const_ptrs(params);
        std::vector<const SynopParamGroupHandle*> raw_g;
        raw_g.reserve(groups.size());
        for (const ParamGroup* g : groups) {
            raw_g.push_back(g != nullptr ? g->raw_handle() : nullptr);
        }
        SynopOptimizerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_adamw_with_param_groups(
            raw_p.data(), raw_p.size(), raw_g.data(), raw_g.size(), &cfg, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Optimizer(raw);
    }

    [[nodiscard]] static Expected<Optimizer> adam(
        std::span<const Tensor* const> params,
        SynopAdamConfig cfg = {1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f, 0, {0, 0, 0}}
    ) {
        std::vector<const SynopTensorHandle*> raw_p = to_const_ptrs(params);
        SynopOptimizerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_adam_new(raw_p.data(), raw_p.size(), &cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Optimizer(raw);
    }

    [[nodiscard]] static Expected<Optimizer> sgd(
        std::span<const Tensor* const> params,
        SynopSgdConfig cfg = {1e-2f, 0.9f, 0.0f, 0, {0, 0, 0}}
    ) {
        std::vector<const SynopTensorHandle*> raw_p = to_const_ptrs(params);
        SynopOptimizerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_sgd_new(raw_p.data(), raw_p.size(), &cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Optimizer(raw);
    }

    [[nodiscard]] static Expected<Optimizer> rmsprop(
        std::span<const Tensor* const> params,
        SynopRmspropConfig cfg = {1e-2f, 0.99f, 1e-8f, 0.0f, 0.0f, 0, {0, 0, 0}}
    ) {
        std::vector<const SynopTensorHandle*> raw_p = to_const_ptrs(params);
        SynopOptimizerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_rmsprop_new(raw_p.data(), raw_p.size(), &cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Optimizer(raw);
    }

    [[nodiscard]] static Expected<Optimizer> adagrad(
        std::span<const Tensor* const> params,
        SynopAdagradConfig cfg = {1e-2f, 0.0f, 0.0f, 1e-10f}
    ) {
        std::vector<const SynopTensorHandle*> raw_p = to_const_ptrs(params);
        SynopOptimizerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_adagrad_new(raw_p.data(), raw_p.size(), &cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Optimizer(raw);
    }

    [[nodiscard]] static Expected<Optimizer> adadelta(
        std::span<const Tensor* const> params,
        SynopAdadeltaConfig cfg = {1.0f, 0.9f, 1e-6f, 0.0f}
    ) {
        std::vector<const SynopTensorHandle*> raw_p = to_const_ptrs(params);
        SynopOptimizerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_adadelta_new(raw_p.data(), raw_p.size(), &cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Optimizer(raw);
    }

    [[nodiscard]] static Expected<Optimizer> nadam(
        std::span<const Tensor* const> params,
        SynopNAdamConfig cfg = {2e-3f, 0.9f, 0.999f, 1e-8f, 0.0f, 4e-3f}
    ) {
        std::vector<const SynopTensorHandle*> raw_p = to_const_ptrs(params);
        SynopOptimizerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_nadam_new(raw_p.data(), raw_p.size(), &cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Optimizer(raw);
    }

    [[nodiscard]] static Expected<Optimizer> radam(
        std::span<const Tensor* const> params,
        SynopRAdamConfig cfg = {1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f}
    ) {
        std::vector<const SynopTensorHandle*> raw_p = to_const_ptrs(params);
        SynopOptimizerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_radam_new(raw_p.data(), raw_p.size(), &cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Optimizer(raw);
    }

    [[nodiscard]] static Expected<Optimizer> lion(
        std::span<const Tensor* const> params,
        SynopLionConfig cfg = {1e-4f, 0.9f, 0.99f, 0.0f}
    ) {
        std::vector<const SynopTensorHandle*> raw_p = to_const_ptrs(params);
        SynopOptimizerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_lion_new(raw_p.data(), raw_p.size(), &cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Optimizer(raw);
    }

    [[nodiscard]] static Expected<Optimizer> adafactor(
        std::span<const Tensor* const> params,
        SynopAdafactorConfig cfg = {1e-3f, -0.8f, 1e-30f, 1.0f, 0.0f}
    ) {
        std::vector<const SynopTensorHandle*> raw_p = to_const_ptrs(params);
        SynopOptimizerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_adafactor_new(raw_p.data(), raw_p.size(), &cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Optimizer(raw);
    }

    [[nodiscard]] Expected<float> lr() const noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_autograd_optimizer_lr(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<void> set_lr(float lr_val) noexcept {
        const SynopStatus st = synop_autograd_optimizer_set_lr(handle_, lr_val);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<void> set_group_lr(size_t group_idx, float lr_val) noexcept {
        const SynopStatus st = synop_autograd_optimizer_set_group_lr(handle_, group_idx, lr_val);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<uint32_t> step_count() const noexcept {
        uint32_t out = 0;
        const SynopStatus st = synop_autograd_optimizer_step_count(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<size_t> state_numel() const noexcept {
        size_t out = 0;
        const SynopStatus st = synop_autograd_optimizer_state_numel(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<void> step(
        std::span<Tensor* const> params,
        std::span<const Tensor* const> grads
    ) {
        if (params.size() != grads.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "params and grads length mismatch");
        }
        std::vector<SynopTensorHandle*> raw_p = to_mut_ptrs(params);
        std::vector<const SynopTensorHandle*> raw_g = to_const_ptrs(grads);
        const SynopStatus st =
            synop_autograd_optimizer_step(handle_, raw_p.data(), raw_g.data(), raw_p.size());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<float> step_verified(
        std::span<Tensor* const> params,
        std::span<Tensor* const> grads,
        float clip_max_norm = 0.0f
    ) {
        if (params.size() != grads.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "params and grads length mismatch");
        }
        std::vector<SynopTensorHandle*> raw_p = to_mut_ptrs(params);
        std::vector<SynopTensorHandle*> raw_g = to_mut_ptrs(grads);
        float norm = 0.0f;
        const SynopStatus st = synop_autograd_optimizer_step_verified(
            handle_, raw_p.data(), raw_g.data(), raw_p.size(), clip_max_norm, &norm
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return norm;
    }

    [[nodiscard]] Expected<OptimizerStateDict> state_dict() const noexcept {
        SynopOptimizerStateDictHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_optimizer_state_dict(handle_, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return OptimizerStateDict(raw);
    }

    [[nodiscard]] Expected<void> load_state_dict(const OptimizerStateDict& state) noexcept {
        const SynopStatus st =
            synop_autograd_optimizer_load_state_dict(handle_, state.raw_handle());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

private:
    static std::vector<const SynopTensorHandle*> to_const_ptrs(
        std::span<const Tensor* const> xs
    ) {
        std::vector<const SynopTensorHandle*> out;
        out.reserve(xs.size());
        for (const Tensor* t : xs) {
            out.push_back(t != nullptr ? t->raw_handle() : nullptr);
        }
        return out;
    }

    static std::vector<SynopTensorHandle*> to_mut_ptrs(std::span<Tensor* const> xs) {
        std::vector<SynopTensorHandle*> out;
        out.reserve(xs.size());
        for (Tensor* t : xs) {
            out.push_back(t != nullptr ? t->raw_handle() : nullptr);
        }
        return out;
    }

    SynopOptimizerHandle* handle_;
};

static_assert(
    sizeof(Optimizer) == sizeof(void*),
    "synop::autograd::Optimizer must be an 8-byte zero-overhead RAII handle"
);

[[nodiscard]] inline Expected<std::vector<float>> muon_newton_schulz_5(
    std::span<const float> g,
    size_t rows,
    size_t cols,
    size_t steps = 5,
    float eps = 1e-7f
) {
    if (g.size() != rows * cols) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "g size must equal rows * cols");
    }
    std::vector<float> out(g.size(), 0.0f);
    const SynopStatus st = synop_autograd_muon_newton_schulz_5(
        g.data(), rows, cols, steps, eps, out.data(), out.size()
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

/// 8-byte move-only RAII wrapper around `SynopMuonHandle`.
class Muon {
public:
    Muon() noexcept : handle_(nullptr) {}
    explicit Muon(SynopMuonHandle* raw) noexcept : handle_(raw) {}

    Muon(Muon&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Muon& operator=(Muon&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    Muon(const Muon&) = delete;
    Muon& operator=(const Muon&) = delete;

    ~Muon() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_muon_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopMuonHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopMuonHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<Muon> create(
        SynopMuonConfig cfg = {0.02f, 0.95f, 0.0f, 1e-7f, 5u, 1u, 1u, {0, 0}}
    ) noexcept {
        SynopMuonHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_muon_new(&cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Muon(raw);
    }

    [[nodiscard]] Expected<uint64_t> step_count() const noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_autograd_muon_step_count(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<void> step(
        std::span<Tensor* const> params,
        std::span<const Tensor* const> grads
    ) {
        if (params.size() != grads.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "params and grads length mismatch");
        }
        std::vector<SynopTensorHandle*> raw_p;
        raw_p.reserve(params.size());
        for (Tensor* t : params) raw_p.push_back(t != nullptr ? t->raw_handle() : nullptr);
        std::vector<const SynopTensorHandle*> raw_g;
        raw_g.reserve(grads.size());
        for (const Tensor* t : grads) raw_g.push_back(t != nullptr ? t->raw_handle() : nullptr);
        const SynopStatus st =
            synop_autograd_muon_step(handle_, raw_p.data(), raw_g.data(), raw_p.size());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

private:
    SynopMuonHandle* handle_;
};

static_assert(
    sizeof(Muon) == sizeof(void*),
    "synop::autograd::Muon must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopLbfgsHandle`.
class Lbfgs {
public:
    Lbfgs() noexcept : handle_(nullptr) {}
    explicit Lbfgs(SynopLbfgsHandle* raw) noexcept : handle_(raw) {}

    Lbfgs(Lbfgs&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Lbfgs& operator=(Lbfgs&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    Lbfgs(const Lbfgs&) = delete;
    Lbfgs& operator=(const Lbfgs&) = delete;

    ~Lbfgs() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_lbfgs_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopLbfgsHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopLbfgsHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<Lbfgs> create(
        SynopLbfgsConfig cfg = {1.0, 1e-4, 1e-6, 10u, 20u}
    ) noexcept {
        SynopLbfgsHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_lbfgs_new(&cfg, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Lbfgs(raw);
    }

    [[nodiscard]] Expected<void> clear_history() noexcept {
        const SynopStatus st = synop_autograd_lbfgs_reset(handle_);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    /// Runs one Armijo backtracking L-BFGS step in-place on `x`.
    /// `eval_fn` has signature `SynopStatus(std::span<const double> x, double& out_loss, std::span<double> out_grad)`.
    template <typename EvalFn>
    [[nodiscard]] Expected<SynopLbfgsStepResult> step_closure(
        std::span<double> x,
        EvalFn&& eval_fn
    ) noexcept {
        using Fn = std::remove_reference_t<EvalFn>;
        struct Thunk {
            static SynopStatus call(
                const double* px,
                size_t len,
                void* ud,
                double* out_loss,
                double* out_grad
            ) noexcept {
                auto* fn = static_cast<Fn*>(ud);
                double loss = 0.0;
                const SynopStatus st = (*fn)(
                    std::span<const double>(px, len),
                    loss,
                    std::span<double>(out_grad, len)
                );
                if (out_loss != nullptr) {
                    *out_loss = loss;
                }
                return st;
            }
        };
        SynopLbfgsStepResult res{};
        const SynopStatus st = synop_autograd_lbfgs_step_closure(
            handle_, x.data(), x.size(), &Thunk::call, static_cast<void*>(&eval_fn), &res
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return res;
    }

private:
    SynopLbfgsHandle* handle_;
};

static_assert(
    sizeof(Lbfgs) == sizeof(void*),
    "synop::autograd::Lbfgs must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 4. clip_grad_norm_, verify_grads, GradScaler & GradAccumulator
// ============================================================================

[[nodiscard]] inline Expected<float> clip_grad_norm(
    std::span<Tensor* const> grads,
    float max_norm
) {
    std::vector<SynopTensorHandle*> raw_g;
    raw_g.reserve(grads.size());
    for (Tensor* t : grads) raw_g.push_back(t != nullptr ? t->raw_handle() : nullptr);
    float total = 0.0f;
    const SynopStatus st =
        synop_autograd_clip_grad_norm(raw_g.data(), raw_g.size(), max_norm, &total);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return total;
}

[[nodiscard]] inline Expected<float> verify_grads(std::span<const Tensor* const> grads) {
    std::vector<const SynopTensorHandle*> raw_g;
    raw_g.reserve(grads.size());
    for (const Tensor* t : grads) raw_g.push_back(t != nullptr ? t->raw_handle() : nullptr);
    float total = 0.0f;
    const SynopStatus st = synop_autograd_verify_grads(raw_g.data(), raw_g.size(), &total);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return total;
}

/// 8-byte move-only RAII wrapper around `SynopGradScalerHandle`.
class GradScaler {
public:
    GradScaler() noexcept : handle_(nullptr) {}
    explicit GradScaler(SynopGradScalerHandle* raw) noexcept : handle_(raw) {}

    GradScaler(GradScaler&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    GradScaler& operator=(GradScaler&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GradScaler(const GradScaler&) = delete;
    GradScaler& operator=(const GradScaler&) = delete;

    ~GradScaler() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_grad_scaler_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGradScalerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGradScalerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GradScaler> create(
        float init_scale = 65536.0f,
        float growth_factor = 2.0f,
        float backoff_factor = 0.5f,
        size_t growth_interval = 2000
    ) noexcept {
        SynopGradScalerHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_grad_scaler_new(
            init_scale, growth_factor, backoff_factor, growth_interval, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GradScaler(raw);
    }

    [[nodiscard]] Expected<float> scale() const noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_autograd_grad_scaler_scale(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<size_t> skipped_steps() const noexcept {
        size_t out = 0;
        const SynopStatus st = synop_autograd_grad_scaler_skipped_steps(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<void> scale_grads_inplace(std::span<Tensor* const> grads) const {
        std::vector<SynopTensorHandle*> raw_g;
        raw_g.reserve(grads.size());
        for (Tensor* t : grads) raw_g.push_back(t != nullptr ? t->raw_handle() : nullptr);
        const SynopStatus st =
            synop_autograd_grad_scaler_scale_grads_inplace(handle_, raw_g.data(), raw_g.size());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<bool> step_and_update(
        Optimizer& opt,
        std::span<Tensor* const> params,
        std::span<Tensor* const> grads
    ) {
        if (params.size() != grads.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "params and grads length mismatch");
        }
        std::vector<SynopTensorHandle*> raw_p;
        raw_p.reserve(params.size());
        for (Tensor* t : params) raw_p.push_back(t != nullptr ? t->raw_handle() : nullptr);
        std::vector<SynopTensorHandle*> raw_g;
        raw_g.reserve(grads.size());
        for (Tensor* t : grads) raw_g.push_back(t != nullptr ? t->raw_handle() : nullptr);
        bool applied = false;
        const SynopStatus st = synop_autograd_grad_scaler_step_and_update(
            handle_, opt.raw_handle(), raw_p.data(), raw_g.data(), raw_p.size(), &applied
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return applied;
    }

private:
    SynopGradScalerHandle* handle_;
};

static_assert(
    sizeof(GradScaler) == sizeof(void*),
    "synop::autograd::GradScaler must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopGradAccumulatorHandle`.
class GradAccumulator {
public:
    GradAccumulator() noexcept : handle_(nullptr) {}
    explicit GradAccumulator(SynopGradAccumulatorHandle* raw) noexcept : handle_(raw) {}

    GradAccumulator(GradAccumulator&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    GradAccumulator& operator=(GradAccumulator&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GradAccumulator(const GradAccumulator&) = delete;
    GradAccumulator& operator=(const GradAccumulator&) = delete;

    ~GradAccumulator() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_grad_accumulator_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGradAccumulatorHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGradAccumulatorHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GradAccumulator> create() noexcept {
        SynopGradAccumulatorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_grad_accumulator_new(&raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return GradAccumulator(raw);
    }

    [[nodiscard]] Expected<size_t> micro_steps() const noexcept {
        size_t out = 0;
        const SynopStatus st = synop_autograd_grad_accumulator_micro_steps(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<void> add_micro_grads(std::span<const Tensor* const> grads) {
        std::vector<const SynopTensorHandle*> raw_g;
        raw_g.reserve(grads.size());
        for (const Tensor* t : grads) raw_g.push_back(t != nullptr ? t->raw_handle() : nullptr);
        const SynopStatus st =
            synop_autograd_grad_accumulator_add_micro_grads(handle_, raw_g.data(), raw_g.size());
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return {};
    }

    [[nodiscard]] Expected<std::vector<Tensor>> finish_mean() {
        size_t count = 0;
        SynopStatus st = synop_autograd_grad_accumulator_tensor_count(handle_, &count);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        std::vector<SynopTensorHandle*> raw_out(count, nullptr);
        size_t actual = 0;
        st = synop_autograd_grad_accumulator_finish_mean(
            handle_, raw_out.data(), raw_out.size(), &actual
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        std::vector<Tensor> out;
        out.reserve(actual);
        for (size_t i = 0; i < actual; ++i) {
            out.emplace_back(raw_out[i]);
        }
        return out;
    }

private:
    SynopGradAccumulatorHandle* handle_;
};

static_assert(
    sizeof(GradAccumulator) == sizeof(void*),
    "synop::autograd::GradAccumulator must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 5. Complete 9-Scheduler Suite
// ============================================================================

[[nodiscard]] inline Expected<float> cosine_warmup_lr(
    float base_lr,
    float min_lr,
    size_t warmup_steps,
    size_t total_steps,
    size_t step
) noexcept {
    float out = 0.0f;
    const SynopStatus st =
        synop_autograd_cosine_warmup_lr(base_lr, min_lr, warmup_steps, total_steps, step, &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<float> step_lr(
    float base_lr,
    size_t step_size,
    float gamma,
    size_t step
) noexcept {
    float out = 0.0f;
    const SynopStatus st = synop_autograd_step_lr(base_lr, step_size, gamma, step, &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<float> multi_step_lr(
    float base_lr,
    std::span<const size_t> milestones,
    float gamma,
    size_t step
) noexcept {
    float out = 0.0f;
    const SynopStatus st = synop_autograd_multi_step_lr(
        base_lr, milestones.data(), milestones.size(), gamma, step, &out
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<float> exponential_lr(
    float base_lr,
    float gamma,
    size_t step
) noexcept {
    float out = 0.0f;
    const SynopStatus st = synop_autograd_exponential_lr(base_lr, gamma, step, &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<float> linear_lr(
    float base_lr,
    float start_factor,
    float end_factor,
    size_t total_iters,
    size_t step
) noexcept {
    float out = 0.0f;
    const SynopStatus st =
        synop_autograd_linear_lr(base_lr, start_factor, end_factor, total_iters, step, &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<float> polynomial_lr(
    float base_lr,
    float end_lr,
    size_t total_iters,
    float power,
    size_t step
) noexcept {
    float out = 0.0f;
    const SynopStatus st =
        synop_autograd_polynomial_lr(base_lr, end_lr, total_iters, power, step, &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<float> one_cycle_lr(
    float max_lr,
    size_t total_steps,
    size_t step,
    float pct_start = 0.3f,
    float div_factor = 25.0f,
    float final_div_factor = 1e4f
) noexcept {
    float out = 0.0f;
    const SynopStatus st = synop_autograd_one_cycle_lr(
        max_lr, total_steps, pct_start, div_factor, final_div_factor, step, &out
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

[[nodiscard]] inline Expected<float> cosine_warm_restarts_lr(
    float base_lr,
    size_t t_0,
    size_t step,
    size_t t_mult = 1,
    float eta_min = 0.0f
) noexcept {
    float out = 0.0f;
    const SynopStatus st =
        synop_autograd_cosine_warm_restarts_lr(base_lr, t_0, t_mult, eta_min, step, &out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

/// 8-byte move-only RAII wrapper around `SynopReduceLrOnPlateauHandle`.
class ReduceLROnPlateau {
public:
    ReduceLROnPlateau() noexcept : handle_(nullptr) {}
    explicit ReduceLROnPlateau(SynopReduceLrOnPlateauHandle* raw) noexcept : handle_(raw) {}

    ReduceLROnPlateau(ReduceLROnPlateau&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ReduceLROnPlateau& operator=(ReduceLROnPlateau&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ReduceLROnPlateau(const ReduceLROnPlateau&) = delete;
    ReduceLROnPlateau& operator=(const ReduceLROnPlateau&) = delete;

    ~ReduceLROnPlateau() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_reduce_lr_on_plateau_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopReduceLrOnPlateauHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopReduceLrOnPlateauHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ReduceLROnPlateau> create(
        float initial_lr,
        float factor = 0.1f,
        size_t patience = 10,
        float min_lr = 0.0f
    ) noexcept {
        SynopReduceLrOnPlateauHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_reduce_lr_on_plateau_new(initial_lr, factor, patience, min_lr, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ReduceLROnPlateau(raw);
    }

    [[nodiscard]] Expected<float> lr() const noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_autograd_reduce_lr_on_plateau_lr(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<float> step_metric(float metric) noexcept {
        float out = 0.0f;
        const SynopStatus st =
            synop_autograd_reduce_lr_on_plateau_step_metric(handle_, metric, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

private:
    SynopReduceLrOnPlateauHandle* handle_;
};

static_assert(
    sizeof(ReduceLROnPlateau) == sizeof(void*),
    "synop::autograd::ReduceLROnPlateau must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 6. Forward-Mode AD (`DualTensor`, `DualTensorRef`, `ForwardDualGuard`, `jvp`, `kth`, `pinn`, `hvp`)
// ============================================================================

class DualTensor;

/// Non-owning 8-byte borrowed view of a `SynopDualTensorHandle` (used inside C++ JVP/HVP/PINN lambdas).
class DualTensorRef {
public:
    explicit DualTensorRef(const SynopDualTensorHandle* raw) noexcept : handle_(raw) {}

    [[nodiscard]] const SynopDualTensorHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] Expected<uint32_t> nesting_order() const noexcept {
        uint32_t out = 0;
        const SynopStatus st = synop_autograd_dual_nesting_order(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<Tensor> primal() const noexcept {
        SynopTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_dual_primal(handle_, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(raw);
    }

    [[nodiscard]] Expected<std::optional<Tensor>> tangent(uint32_t level = 1) const noexcept {
        SynopTensorHandle* raw = nullptr;
        bool found = false;
        const SynopStatus st = synop_autograd_dual_tangent(handle_, level, &raw, &found);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        if (!found) return std::optional<Tensor>{std::nullopt};
        return std::optional<Tensor>{Tensor(raw)};
    }

    [[nodiscard]] Expected<DualTensor> add(DualTensorRef rhs) const noexcept;
    [[nodiscard]] Expected<DualTensor> sub(DualTensorRef rhs) const noexcept;
    [[nodiscard]] Expected<DualTensor> mul(DualTensorRef rhs) const noexcept;
    [[nodiscard]] Expected<DualTensor> div(DualTensorRef rhs) const noexcept;
    [[nodiscard]] Expected<DualTensor> matmul(DualTensorRef rhs) const noexcept;
    [[nodiscard]] Expected<DualTensor> scale(float s) const noexcept;
    [[nodiscard]] Expected<DualTensor> add_scalar(float c) const noexcept;
    [[nodiscard]] Expected<DualTensor> recip() const noexcept;
    [[nodiscard]] Expected<DualTensor> sin() const noexcept;
    [[nodiscard]] Expected<DualTensor> cos() const noexcept;
    [[nodiscard]] Expected<DualTensor> exp() const noexcept;
    [[nodiscard]] Expected<DualTensor> log() const noexcept;
    [[nodiscard]] Expected<DualTensor> sqrt() const noexcept;
    [[nodiscard]] Expected<DualTensor> tanh() const noexcept;
    [[nodiscard]] Expected<DualTensor> sigmoid() const noexcept;
    [[nodiscard]] Expected<DualTensor> silu() const noexcept;
    [[nodiscard]] Expected<DualTensor> gelu() const noexcept;
    [[nodiscard]] Expected<DualTensor> relu() const noexcept;
    [[nodiscard]] Expected<DualTensor> softmax_last() const noexcept;
    [[nodiscard]] Expected<DualTensor> sum_axis(size_t dim, bool keepdim = false) const noexcept;
    [[nodiscard]] Expected<DualTensor> reshape(std::span<const int64_t> dims) const noexcept;
    [[nodiscard]] Expected<DualTensor> transpose(size_t dim0, size_t dim1) const noexcept;
    [[nodiscard]] Expected<DualTensor> pow_u32(uint32_t exp_val) const noexcept;
    [[nodiscard]] Expected<DualTensor> sum_all() const noexcept;

private:
    const SynopDualTensorHandle* handle_;
};

static_assert(
    sizeof(DualTensorRef) == sizeof(void*),
    "synop::autograd::DualTensorRef must be an 8-byte zero-overhead non-owning view"
);

/// 8-byte move-only RAII wrapper around `SynopDualTensorHandle`.
class DualTensor {
public:
    DualTensor() noexcept : handle_(nullptr) {}
    explicit DualTensor(SynopDualTensorHandle* raw) noexcept : handle_(raw) {}

    DualTensor(DualTensor&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    DualTensor& operator=(DualTensor&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    DualTensor(const DualTensor&) = delete;
    DualTensor& operator=(const DualTensor&) = delete;

    ~DualTensor() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_dual_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] SynopDualTensorHandle* release() noexcept {
        return std::exchange(handle_, nullptr);
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopDualTensorHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopDualTensorHandle* raw_handle() const noexcept { return handle_; }
    [[nodiscard]] operator DualTensorRef() const noexcept { return DualTensorRef(handle_); }
    [[nodiscard]] DualTensorRef view() const noexcept { return DualTensorRef(handle_); }

    [[nodiscard]] static Expected<DualTensor> constant(const Tensor& primal) noexcept {
        SynopDualTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_dual_constant(primal.raw_handle(), &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return DualTensor(raw);
    }

    [[nodiscard]] static Expected<DualTensor> create(
        const Tensor& primal,
        const Tensor& tangent,
        uint32_t level = 1
    ) noexcept {
        SynopDualTensorHandle* raw = nullptr;
        const SynopStatus st =
            synop_autograd_dual_new(primal.raw_handle(), tangent.raw_handle(), level, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return DualTensor(raw);
    }

    [[nodiscard]] Expected<uint32_t> nesting_order() const noexcept { return view().nesting_order(); }
    [[nodiscard]] Expected<Tensor> primal() const noexcept { return view().primal(); }
    [[nodiscard]] Expected<std::optional<Tensor>> tangent(uint32_t level = 1) const noexcept {
        return view().tangent(level);
    }

    [[nodiscard]] Expected<DualTensor> add(DualTensorRef rhs) const noexcept { return view().add(rhs); }
    [[nodiscard]] Expected<DualTensor> sub(DualTensorRef rhs) const noexcept { return view().sub(rhs); }
    [[nodiscard]] Expected<DualTensor> mul(DualTensorRef rhs) const noexcept { return view().mul(rhs); }
    [[nodiscard]] Expected<DualTensor> div(DualTensorRef rhs) const noexcept { return view().div(rhs); }
    [[nodiscard]] Expected<DualTensor> matmul(DualTensorRef rhs) const noexcept { return view().matmul(rhs); }
    [[nodiscard]] Expected<DualTensor> scale(float s) const noexcept { return view().scale(s); }
    [[nodiscard]] Expected<DualTensor> add_scalar(float c) const noexcept { return view().add_scalar(c); }
    [[nodiscard]] Expected<DualTensor> recip() const noexcept { return view().recip(); }
    [[nodiscard]] Expected<DualTensor> sin() const noexcept { return view().sin(); }
    [[nodiscard]] Expected<DualTensor> cos() const noexcept { return view().cos(); }
    [[nodiscard]] Expected<DualTensor> exp() const noexcept { return view().exp(); }
    [[nodiscard]] Expected<DualTensor> log() const noexcept { return view().log(); }
    [[nodiscard]] Expected<DualTensor> sqrt() const noexcept { return view().sqrt(); }
    [[nodiscard]] Expected<DualTensor> tanh() const noexcept { return view().tanh(); }
    [[nodiscard]] Expected<DualTensor> sigmoid() const noexcept { return view().sigmoid(); }
    [[nodiscard]] Expected<DualTensor> silu() const noexcept { return view().silu(); }
    [[nodiscard]] Expected<DualTensor> gelu() const noexcept { return view().gelu(); }
    [[nodiscard]] Expected<DualTensor> relu() const noexcept { return view().relu(); }
    [[nodiscard]] Expected<DualTensor> softmax_last() const noexcept { return view().softmax_last(); }
    [[nodiscard]] Expected<DualTensor> sum_axis(size_t dim, bool keepdim = false) const noexcept {
        return view().sum_axis(dim, keepdim);
    }
    [[nodiscard]] Expected<DualTensor> reshape(std::span<const int64_t> dims) const noexcept {
        return view().reshape(dims);
    }
    [[nodiscard]] Expected<DualTensor> transpose(size_t dim0, size_t dim1) const noexcept {
        return view().transpose(dim0, dim1);
    }
    [[nodiscard]] Expected<DualTensor> pow_u32(uint32_t exp_val) const noexcept {
        return view().pow_u32(exp_val);
    }
    [[nodiscard]] Expected<DualTensor> sum_all() const noexcept { return view().sum_all(); }

private:
    SynopDualTensorHandle* handle_;
};

static_assert(
    sizeof(DualTensor) == sizeof(void*),
    "synop::autograd::DualTensor must be an 8-byte zero-overhead RAII handle"
);

inline Expected<DualTensor> DualTensorRef::add(DualTensorRef rhs) const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_add(handle_, rhs.handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::sub(DualTensorRef rhs) const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_sub(handle_, rhs.handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::mul(DualTensorRef rhs) const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_mul(handle_, rhs.handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::div(DualTensorRef rhs) const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_div(handle_, rhs.handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::matmul(DualTensorRef rhs) const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_matmul(handle_, rhs.handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::scale(float s) const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_scale(handle_, s, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::add_scalar(float c) const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_add_scalar(handle_, c, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::recip() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_recip(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::sin() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_sin(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::cos() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_cos(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::exp() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_exp(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::log() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_log(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::sqrt() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_sqrt(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::tanh() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_tanh(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::sigmoid() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_sigmoid(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::silu() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_silu(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::gelu() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_gelu(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::relu() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_relu(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::softmax_last() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_softmax_last(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::sum_axis(size_t dim, bool keepdim) const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_sum_axis(handle_, dim, keepdim, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::reshape(std::span<const int64_t> dims) const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_reshape(handle_, dims.data(), dims.size(), &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::transpose(size_t dim0, size_t dim1) const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_transpose(handle_, dim0, dim1, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::pow_u32(uint32_t exp_val) const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_pow_u32(handle_, exp_val, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}
inline Expected<DualTensor> DualTensorRef::sum_all() const noexcept {
    SynopDualTensorHandle* raw = nullptr;
    const SynopStatus st = synop_autograd_dual_sum_all(handle_, &raw);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return DualTensor(raw);
}

/// 8-byte move-only RAII wrapper around `SynopForwardDualGuardHandle`.
class ForwardDualGuard {
public:
    ForwardDualGuard() noexcept : handle_(nullptr) {}
    explicit ForwardDualGuard(SynopForwardDualGuardHandle* raw) noexcept : handle_(raw) {}

    ForwardDualGuard(ForwardDualGuard&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ForwardDualGuard& operator=(ForwardDualGuard&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ForwardDualGuard(const ForwardDualGuard&) = delete;
    ForwardDualGuard& operator=(const ForwardDualGuard&) = delete;

    ~ForwardDualGuard() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_forward_dual_guard_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopForwardDualGuardHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopForwardDualGuardHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static uint32_t max_nesting_depth() noexcept {
        return synop_autograd_forward_dual_guard_max_depth();
    }

    [[nodiscard]] static uint32_t current_level() noexcept {
        return synop_autograd_forward_dual_guard_current_level();
    }

    [[nodiscard]] static Expected<ForwardDualGuard> enter() noexcept {
        SynopForwardDualGuardHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_forward_dual_guard_enter(&raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ForwardDualGuard(raw);
    }

    [[nodiscard]] static Expected<uint32_t> verify_nested_enter(size_t depth) noexcept {
        uint32_t entered = 0;
        const SynopStatus st = synop_autograd_forward_dual_guard_verify_nested_enter(depth, &entered);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return entered;
    }

    [[nodiscard]] Expected<uint32_t> level() const noexcept {
        uint32_t out = 0;
        const SynopStatus st = synop_autograd_forward_dual_guard_level(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<uint32_t> parent_level() const noexcept {
        uint32_t out = 0;
        const SynopStatus st = synop_autograd_forward_dual_guard_parent_level(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<uint32_t> nesting_depth() const noexcept {
        uint32_t out = 0;
        const SynopStatus st = synop_autograd_forward_dual_guard_nesting_depth(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    [[nodiscard]] Expected<DualTensor> make_dual(
        const Tensor& primal,
        const Tensor& tangent
    ) const noexcept {
        SynopDualTensorHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_forward_dual_guard_make_dual(
            handle_, primal.raw_handle(), tangent.raw_handle(), &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return DualTensor(raw);
    }

    [[nodiscard]] Expected<std::optional<Tensor>> unpack_tangent(DualTensorRef dual) const noexcept {
        SynopTensorHandle* raw = nullptr;
        bool found = false;
        const SynopStatus st = synop_autograd_forward_dual_guard_unpack_tangent(
            handle_, dual.raw_handle(), &raw, &found
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        if (!found) return std::optional<Tensor>{std::nullopt};
        return std::optional<Tensor>{Tensor(raw)};
    }

private:
    SynopForwardDualGuardHandle* handle_;
};

static_assert(
    sizeof(ForwardDualGuard) == sizeof(void*),
    "synop::autograd::ForwardDualGuard must be an 8-byte zero-overhead RAII handle"
);

struct JvpOutput {
    Tensor primal;
    Tensor tangent;
};

struct PinnDerivatives {
    Tensor u;
    Tensor d1;
    Tensor d2;
};

namespace detail {

template <typename DualCallable>
SynopStatus dual_thunk(
    const SynopDualTensorHandle* dual_in,
    void* user_data,
    SynopDualTensorHandle** out_dual
) noexcept {
    auto* fn = static_cast<std::remove_reference_t<DualCallable>*>(user_data);
    Expected<DualTensor> res = (*fn)(DualTensorRef(dual_in));
    if (!res) {
        return res.error().code;
    }
    *out_dual = res.value().release();
    return SYNOP_OK;
}

} // namespace detail

template <typename DualCallable>
[[nodiscard]] Expected<JvpOutput> jvp(
    DualCallable&& func,
    const Tensor& primal,
    const Tensor& tangent
) noexcept {
    SynopTensorHandle* out_p = nullptr;
    SynopTensorHandle* out_t = nullptr;
    const SynopStatus st = synop_autograd_jvp(
        &detail::dual_thunk<DualCallable>,
        static_cast<void*>(&func),
        primal.raw_handle(),
        tangent.raw_handle(),
        &out_p,
        &out_t
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return JvpOutput{Tensor(out_p), Tensor(out_t)};
}

template <typename DualCallable>
[[nodiscard]] Expected<Tensor> kth_directional_derivative(
    DualCallable&& func,
    const Tensor& primal,
    const Tensor& direction,
    size_t order = 2
) noexcept {
    SynopTensorHandle* out_d = nullptr;
    const SynopStatus st = synop_autograd_kth_directional_derivative(
        &detail::dual_thunk<DualCallable>,
        static_cast<void*>(&func),
        primal.raw_handle(),
        direction.raw_handle(),
        order,
        &out_d
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return Tensor(out_d);
}

template <typename DualCallable>
[[nodiscard]] Expected<PinnDerivatives> pinn_pde_derivatives(
    DualCallable&& func,
    const Tensor& coords,
    const Tensor& direction
) noexcept {
    SynopTensorHandle* out_u = nullptr;
    SynopTensorHandle* out_d1 = nullptr;
    SynopTensorHandle* out_d2 = nullptr;
    const SynopStatus st = synop_autograd_pinn_pde_derivatives(
        &detail::dual_thunk<DualCallable>,
        static_cast<void*>(&func),
        coords.raw_handle(),
        direction.raw_handle(),
        &out_u,
        &out_d1,
        &out_d2
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return PinnDerivatives{Tensor(out_u), Tensor(out_d1), Tensor(out_d2)};
}

template <typename DualCallable>
[[nodiscard]] Expected<Tensor> hvp(
    DualCallable&& grad_fn,
    const Tensor& point,
    const Tensor& vector
) noexcept {
    SynopTensorHandle* out_hv = nullptr;
    const SynopStatus st = synop_autograd_hvp(
        &detail::dual_thunk<DualCallable>,
        static_cast<void*>(&grad_fn),
        point.raw_handle(),
        vector.raw_handle(),
        &out_hv
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return Tensor(out_hv);
}

[[nodiscard]] inline Expected<Tensor> hvp_quadratic(
    const Tensor& hessian_matrix,
    const Tensor& point,
    const Tensor& vector
) noexcept {
    SynopTensorHandle* out_hv = nullptr;
    const SynopStatus st = synop_autograd_hvp_quadratic(
        hessian_matrix.raw_handle(), point.raw_handle(), vector.raw_handle(), &out_hv
    );
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return Tensor(out_hv);
}

// ============================================================================
// 7. Implicit Function Theorem (`ImplicitIftSolver`) & Neural ODE (`NeuralOdeAdjoint`)
// ============================================================================

struct FixedPointResult {
    Tensor z_star;
    SynopFixedPointInfo info;
};

struct ImplicitVjpResult {
    Tensor grad_theta;
    SynopImplicitVjpInfo info;
};

/// 8-byte move-only RAII wrapper around `SynopImplicitIftSolverHandle`.
class ImplicitIftSolver {
public:
    ImplicitIftSolver() noexcept : handle_(nullptr) {}
    explicit ImplicitIftSolver(SynopImplicitIftSolverHandle* raw) noexcept : handle_(raw) {}

    ImplicitIftSolver(ImplicitIftSolver&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ImplicitIftSolver& operator=(ImplicitIftSolver&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ImplicitIftSolver(const ImplicitIftSolver&) = delete;
    ImplicitIftSolver& operator=(const ImplicitIftSolver&) = delete;

    ~ImplicitIftSolver() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_ift_solver_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopImplicitIftSolverHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopImplicitIftSolverHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<ImplicitIftSolver> create(
        size_t max_fwd_iters = 200,
        double fwd_tol = 1e-6
    ) noexcept {
        SynopImplicitIftSolverHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_ift_solver_new(max_fwd_iters, fwd_tol, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ImplicitIftSolver(raw);
    }

    /// Finds fixed point `z* = g(z*)` with `g_fn` signature `Expected<Tensor>(const Tensor&)`.
    template <typename GFn>
    [[nodiscard]] Expected<FixedPointResult> solve_fixed_point(
        const Tensor& z0,
        GFn&& g_fn
    ) const noexcept {
        using Fn = std::remove_reference_t<GFn>;
        struct Thunk {
            static SynopStatus call(
                const SynopTensorHandle* z_raw,
                void* ud,
                SynopTensorHandle** out_tensor
            ) noexcept {
                SynopTensorHandle* cloned = nullptr;
                const SynopStatus cst = synop_tensor_clone(z_raw, &cloned);
                if (cst != SYNOP_OK) return cst;
                Tensor tz(cloned);
                auto* fn = static_cast<Fn*>(ud);
                Expected<Tensor> res = (*fn)(tz);
                if (!res) return res.error().code;
                return synop_tensor_clone(res.value().raw_handle(), out_tensor);
            }
        };
        SynopTensorHandle* out_z = nullptr;
        SynopFixedPointInfo info{};
        const SynopStatus st = synop_autograd_ift_solve_fixed_point(
            handle_, z0.raw_handle(), &Thunk::call, static_cast<void*>(&g_fn), &out_z, &info
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return FixedPointResult{Tensor(out_z), info};
    }

    [[nodiscard]] Expected<ImplicitVjpResult> implicit_vjp_linear(
        const Tensor& z_star,
        const Tensor& dl_dz,
        const Tensor& jacobian_z_t,
        const Tensor& jacobian_theta_t
    ) const noexcept {
        SynopTensorHandle* out_gt = nullptr;
        SynopImplicitVjpInfo info{};
        const SynopStatus st = synop_autograd_ift_implicit_vjp_linear(
            handle_,
            z_star.raw_handle(),
            dl_dz.raw_handle(),
            jacobian_z_t.raw_handle(),
            jacobian_theta_t.raw_handle(),
            &out_gt,
            &info
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ImplicitVjpResult{Tensor(out_gt), info};
    }

private:
    SynopImplicitIftSolverHandle* handle_;
};

static_assert(
    sizeof(ImplicitIftSolver) == sizeof(void*),
    "synop::autograd::ImplicitIftSolver must be an 8-byte zero-overhead RAII handle"
);

struct OdeAdjointResult {
    Tensor z0_reconstructed;
    Tensor grad_z0;
    Tensor grad_theta;
};

/// 8-byte move-only RAII wrapper around `SynopNeuralOdeAdjointHandle`.
class NeuralOdeAdjoint {
public:
    NeuralOdeAdjoint() noexcept : handle_(nullptr) {}
    explicit NeuralOdeAdjoint(SynopNeuralOdeAdjointHandle* raw) noexcept : handle_(raw) {}

    NeuralOdeAdjoint(NeuralOdeAdjoint&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    NeuralOdeAdjoint& operator=(NeuralOdeAdjoint&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    NeuralOdeAdjoint(const NeuralOdeAdjoint&) = delete;
    NeuralOdeAdjoint& operator=(const NeuralOdeAdjoint&) = delete;

    ~NeuralOdeAdjoint() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_autograd_ode_adjoint_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopNeuralOdeAdjointHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopNeuralOdeAdjointHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<NeuralOdeAdjoint> create(size_t num_steps = 16) noexcept {
        SynopNeuralOdeAdjointHandle* raw = nullptr;
        const SynopStatus st = synop_autograd_ode_adjoint_new(num_steps, &raw);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return NeuralOdeAdjoint(raw);
    }

    [[nodiscard]] Expected<size_t> num_steps() const noexcept {
        size_t out = 0;
        const SynopStatus st = synop_autograd_ode_adjoint_num_steps(handle_, &out);
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return out;
    }

    /// Integrates `dz/dt = f(z, t)` with `f_fn` signature `Expected<Tensor>(const Tensor&, float)`.
    template <typename DynamicsFn>
    [[nodiscard]] Expected<Tensor> integrate_rk4(
        const Tensor& z0,
        float t0,
        float t1,
        DynamicsFn&& f_fn
    ) const noexcept {
        using Fn = std::remove_reference_t<DynamicsFn>;
        struct Thunk {
            static SynopStatus call(
                const SynopTensorHandle* z_raw,
                float t,
                void* ud,
                SynopTensorHandle** out_dz
            ) noexcept {
                SynopTensorHandle* cloned = nullptr;
                const SynopStatus cst = synop_tensor_clone(z_raw, &cloned);
                if (cst != SYNOP_OK) return cst;
                Tensor tz(cloned);
                auto* fn = static_cast<Fn*>(ud);
                Expected<Tensor> res = (*fn)(tz, t);
                if (!res) return res.error().code;
                return synop_tensor_clone(res.value().raw_handle(), out_dz);
            }
        };
        SynopTensorHandle* out_z1 = nullptr;
        const SynopStatus st = synop_autograd_ode_integrate_rk4(
            handle_, z0.raw_handle(), t0, t1, &Thunk::call, static_cast<void*>(&f_fn), &out_z1
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return Tensor(out_z1);
    }

    /// O(1)-memory backward augmented adjoint ODE (`t1 -> t0`).
    template <typename DynamicsFn, typename VjpZFn, typename VjpThetaFn>
    [[nodiscard]] Expected<OdeAdjointResult> backward_adjoint(
        const Tensor& z1,
        const Tensor& dl_dz1,
        std::span<const int64_t> theta_dims,
        float t0,
        float t1,
        DynamicsFn&& f_fn,
        VjpZFn&& vjp_z_fn,
        VjpThetaFn&& vjp_theta_fn
    ) const noexcept {
        struct Bundle {
            std::remove_reference_t<DynamicsFn>* f;
            std::remove_reference_t<VjpZFn>* vz;
            std::remove_reference_t<VjpThetaFn>* vt;
        };
        Bundle bundle{&f_fn, &vjp_z_fn, &vjp_theta_fn};
        struct Thunk {
            static SynopStatus call_f(
                const SynopTensorHandle* z_raw,
                float t,
                void* ud,
                SynopTensorHandle** out_dz
            ) noexcept {
                SynopTensorHandle* cz = nullptr;
                const SynopStatus cst = synop_tensor_clone(z_raw, &cz);
                if (cst != SYNOP_OK) return cst;
                Tensor tz(cz);
                auto* b = static_cast<Bundle*>(ud);
                Expected<Tensor> res = (*(b->f))(tz, t);
                if (!res) return res.error().code;
                return synop_tensor_clone(res.value().raw_handle(), out_dz);
            }
            static SynopStatus call_vz(
                const SynopTensorHandle* z_raw,
                const SynopTensorHandle* az_raw,
                float t,
                void* ud,
                SynopTensorHandle** out_vjp
            ) noexcept {
                SynopTensorHandle* cz = nullptr;
                SynopTensorHandle* caz = nullptr;
                SynopStatus cst = synop_tensor_clone(z_raw, &cz);
                if (cst != SYNOP_OK) return cst;
                cst = synop_tensor_clone(az_raw, &caz);
                if (cst != SYNOP_OK) {
                    synop_tensor_free(cz);
                    return cst;
                }
                Tensor tz(cz);
                Tensor taz(caz);
                auto* b = static_cast<Bundle*>(ud);
                Expected<Tensor> res = (*(b->vz))(tz, taz, t);
                if (!res) return res.error().code;
                return synop_tensor_clone(res.value().raw_handle(), out_vjp);
            }
            static SynopStatus call_vt(
                const SynopTensorHandle* z_raw,
                const SynopTensorHandle* az_raw,
                float t,
                void* ud,
                SynopTensorHandle** out_vjp
            ) noexcept {
                SynopTensorHandle* cz = nullptr;
                SynopTensorHandle* caz = nullptr;
                SynopStatus cst = synop_tensor_clone(z_raw, &cz);
                if (cst != SYNOP_OK) return cst;
                cst = synop_tensor_clone(az_raw, &caz);
                if (cst != SYNOP_OK) {
                    synop_tensor_free(cz);
                    return cst;
                }
                Tensor tz(cz);
                Tensor taz(caz);
                auto* b = static_cast<Bundle*>(ud);
                Expected<Tensor> res = (*(b->vt))(tz, taz, t);
                if (!res) return res.error().code;
                return synop_tensor_clone(res.value().raw_handle(), out_vjp);
            }
        };
        SynopTensorHandle* out_z0 = nullptr;
        SynopTensorHandle* out_gz0 = nullptr;
        SynopTensorHandle* out_gt = nullptr;
        const SynopStatus st = synop_autograd_ode_backward_adjoint(
            handle_,
            z1.raw_handle(),
            dl_dz1.raw_handle(),
            theta_dims.data(),
            theta_dims.size(),
            t0,
            t1,
            &Thunk::call_f,
            &Thunk::call_vz,
            &Thunk::call_vt,
            static_cast<void*>(&bundle),
            &out_z0,
            &out_gz0,
            &out_gt
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return OdeAdjointResult{Tensor(out_z0), Tensor(out_gz0), Tensor(out_gt)};
    }

private:
    SynopNeuralOdeAdjointHandle* handle_;
};

static_assert(
    sizeof(NeuralOdeAdjoint) == sizeof(void*),
    "synop::autograd::NeuralOdeAdjoint must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 8. Live 55-Symbol Runtime Capability Catalog
// ============================================================================

[[nodiscard]] inline Expected<SynopAutogradRuntimeCatalog> runtime_catalog() noexcept {
    SynopAutogradRuntimeCatalog out{};
    const SynopStatus st = synop_autograd_runtime_catalog(&out);
    if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
    return out;
}

} // namespace synop::autograd
