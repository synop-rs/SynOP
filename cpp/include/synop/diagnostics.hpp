#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_diagnostics.h"

namespace synop::diagnostics {

enum class FiniteDiffMethod : uint32_t {
    Forward1st = SYNOP_FD_FORWARD_1ST,
    Central2nd = SYNOP_FD_CENTRAL_2ND,
    Richardson4th = SYNOP_FD_RICHARDSON_4TH,
};

struct JacobianSpectrumResult {
    SynopJacobianSpectrumInfo info{};
    std::vector<double> singular_values{};
};

struct SensitivityResult {
    std::vector<double> input_sensitivities{};
    std::vector<double> output_sensitivities{};
};

struct GradCheckResult {
    SynopGradCheckInfo info{};
    std::vector<double> numeric_grad{};
};

namespace detail {

template <typename Fn>
struct ScalarTrampoline {
    Fn* fn;

    static SynopStatus invoke(
        const double* x,
        size_t len,
        void* user_data,
        double* out_val
    ) noexcept {
        if (user_data == nullptr || out_val == nullptr) {
            return SYNOP_ERR_NULL_POINTER;
        }
        auto* self = static_cast<ScalarTrampoline*>(user_data);
        const std::span<const double> x_span(x, len);
        using Ret = decltype((*self->fn)(x_span));
        if constexpr (std::is_same_v<Ret, SynopStatus>) {
            return (*self->fn)(x_span);
        } else if constexpr (std::is_same_v<Ret, Expected<double>>) {
            auto res = (*self->fn)(x_span);
            if (!res.has_value()) {
                return res.error().code;
            }
            *out_val = res.value();
            return SYNOP_OK;
        } else {
            *out_val = static_cast<double>((*self->fn)(x_span));
            return SYNOP_OK;
        }
    }
};

template <typename Fn>
struct SingleVecTrampoline {
    Fn* fn;

    static SynopStatus invoke(
        const double* v,
        size_t in_len,
        void* user_data,
        double* out_y,
        size_t out_len
    ) noexcept {
        if (user_data == nullptr) {
            return SYNOP_ERR_NULL_POINTER;
        }
        auto* self = static_cast<SingleVecTrampoline*>(user_data);
        const std::span<const double> in_span(v, in_len);
        const std::span<double> out_span(out_y, out_len);
        using Ret = decltype((*self->fn)(in_span, out_span));
        if constexpr (std::is_same_v<Ret, SynopStatus>) {
            return (*self->fn)(in_span, out_span);
        } else {
            (*self->fn)(in_span, out_span);
            return SYNOP_OK;
        }
    }
};

template <typename JvpFn, typename VjpFn>
struct PairVecTrampoline {
    JvpFn* jvp;
    VjpFn* vjp;

    static SynopStatus invoke_jvp(
        const double* v,
        size_t in_len,
        void* user_data,
        double* out_y,
        size_t out_len
    ) noexcept {
        if (user_data == nullptr) {
            return SYNOP_ERR_NULL_POINTER;
        }
        auto* self = static_cast<PairVecTrampoline*>(user_data);
        const std::span<const double> in_span(v, in_len);
        const std::span<double> out_span(out_y, out_len);
        using Ret = decltype((*self->jvp)(in_span, out_span));
        if constexpr (std::is_same_v<Ret, SynopStatus>) {
            return (*self->jvp)(in_span, out_span);
        } else {
            (*self->jvp)(in_span, out_span);
            return SYNOP_OK;
        }
    }

    static SynopStatus invoke_vjp(
        const double* v,
        size_t in_len,
        void* user_data,
        double* out_y,
        size_t out_len
    ) noexcept {
        if (user_data == nullptr) {
            return SYNOP_ERR_NULL_POINTER;
        }
        auto* self = static_cast<PairVecTrampoline*>(user_data);
        const std::span<const double> in_span(v, in_len);
        const std::span<double> out_span(out_y, out_len);
        using Ret = decltype((*self->vjp)(in_span, out_span));
        if constexpr (std::is_same_v<Ret, SynopStatus>) {
            return (*self->vjp)(in_span, out_span);
        } else {
            (*self->vjp)(in_span, out_span);
            return SYNOP_OK;
        }
    }
};

using ExportFn = SynopStatus (*)(const SynopDiagnosticsSuiteHandle*, char*, size_t, size_t*);

[[nodiscard]] inline Expected<std::string> export_two_pass(
    const SynopDiagnosticsSuiteHandle* handle,
    ExportFn fn
) {
    size_t req = 0;
    SynopStatus st = fn(handle, nullptr, 0, &req);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    if (req <= 1) {
        return std::string{};
    }
    std::vector<char> buf(req, '\0');
    size_t written = 0;
    st = fn(handle, buf.data(), buf.size(), &written);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    const size_t str_len = written > 0 ? (written - 1) : 0;
    return std::string(buf.data(), str_len);
}

} // namespace detail

// ============================================================================
// 1. Jacobian Lens Free Functions
// ============================================================================

[[nodiscard]] inline Expected<JacobianSpectrumResult> jacobian_exact_matrix(
    std::span<const double> jac_row_major,
    size_t out_dim,
    size_t in_dim
) {
    if (out_dim == 0 || in_dim == 0 || jac_row_major.size() != out_dim * in_dim) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "jac_row_major size must equal out_dim * in_dim (> 0)"
        );
    }
    const size_t sv_cap = out_dim < in_dim ? out_dim : in_dim;
    JacobianSpectrumResult res{};
    res.singular_values.assign(sv_cap, 0.0);
    size_t sv_len = 0;
    const SynopStatus st = synop_diag_jacobian_exact_matrix(
        jac_row_major.data(),
        out_dim,
        in_dim,
        &res.info,
        res.singular_values.data(),
        res.singular_values.size(),
        &sv_len
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    res.singular_values.resize(sv_len < sv_cap ? sv_len : sv_cap);
    return res;
}

template <typename JvpFn, typename VjpFn>
[[nodiscard]] inline Expected<JacobianSpectrumResult> jacobian_matrix_free(
    size_t in_dim,
    size_t out_dim,
    JvpFn&& jvp_fn,
    VjpFn&& vjp_fn,
    size_t power_iters = 32,
    size_t top_k = 8,
    size_t hutchinson_probes = 32,
    uint64_t seed = 0x51A07AC0ULL
) {
    using JvpDecay = std::remove_reference_t<JvpFn>;
    using VjpDecay = std::remove_reference_t<VjpFn>;
    detail::PairVecTrampoline<JvpDecay, VjpDecay> ctx{&jvp_fn, &vjp_fn};

    const size_t dim_bound = out_dim < in_dim ? out_dim : in_dim;
    const size_t sv_cap = top_k < dim_bound ? top_k : dim_bound;
    JacobianSpectrumResult res{};
    res.singular_values.assign(sv_cap > 0 ? sv_cap : 1, 0.0);
    size_t sv_len = 0;
    const SynopStatus st = synop_diag_jacobian_matrix_free(
        in_dim,
        out_dim,
        power_iters,
        top_k,
        hutchinson_probes,
        seed,
        &detail::PairVecTrampoline<JvpDecay, VjpDecay>::invoke_jvp,
        &detail::PairVecTrampoline<JvpDecay, VjpDecay>::invoke_vjp,
        &ctx,
        &res.info,
        res.singular_values.data(),
        res.singular_values.size(),
        &sv_len
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    const size_t final_len = sv_len < res.singular_values.size() ? sv_len : res.singular_values.size();
    res.singular_values.resize(final_len);
    return res;
}

[[nodiscard]] inline Expected<SensitivityResult> jacobian_sensitivity(
    std::span<const double> jac_row_major,
    size_t out_dim,
    size_t in_dim
) {
    if (out_dim == 0 || in_dim == 0 || jac_row_major.size() != out_dim * in_dim) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "jac_row_major size must equal out_dim * in_dim (> 0)"
        );
    }
    SensitivityResult res{};
    res.input_sensitivities.assign(in_dim, 0.0);
    res.output_sensitivities.assign(out_dim, 0.0);
    const SynopStatus st = synop_diag_jacobian_sensitivity(
        jac_row_major.data(),
        out_dim,
        in_dim,
        res.input_sensitivities.data(),
        res.output_sensitivities.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

// ============================================================================
// 2. Gradient Checker Free Functions
// ============================================================================

template <typename ScalarFn>
[[nodiscard]] inline Expected<GradCheckResult> grad_check_scalar(
    std::span<const double> x,
    std::span<const double> analytic_grad,
    ScalarFn&& f_fn,
    FiniteDiffMethod method = FiniteDiffMethod::Richardson4th,
    double eps = 1e-3,
    double rtol = 1e-4,
    double atol = 1e-5
) {
    if (x.size() != analytic_grad.size()) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "x and analytic_grad must have identical length"
        );
    }
    using FnDecay = std::remove_reference_t<ScalarFn>;
    detail::ScalarTrampoline<FnDecay> ctx{&f_fn};

    GradCheckResult res{};
    res.numeric_grad.assign(x.size(), 0.0);
    const SynopStatus st = synop_diag_grad_check_scalar(
        x.data(),
        x.size(),
        analytic_grad.data(),
        static_cast<uint32_t>(method),
        eps,
        rtol,
        atol,
        &detail::ScalarTrampoline<FnDecay>::invoke,
        &ctx,
        &res.info,
        res.numeric_grad.empty() ? nullptr : res.numeric_grad.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

template <typename JvpFn, typename VjpFn>
[[nodiscard]] inline Expected<SynopAdjointCheckInfo> grad_check_adjoint(
    size_t in_dim,
    size_t out_dim,
    JvpFn&& jvp_fn,
    VjpFn&& vjp_fn,
    size_t num_probes = 16,
    double rtol = 1e-4,
    double atol = 1e-5,
    uint64_t seed = 0x6AADC4ECULL
) {
    using JvpDecay = std::remove_reference_t<JvpFn>;
    using VjpDecay = std::remove_reference_t<VjpFn>;
    detail::PairVecTrampoline<JvpDecay, VjpDecay> ctx{&jvp_fn, &vjp_fn};

    SynopAdjointCheckInfo info{};
    const SynopStatus st = synop_diag_grad_check_adjoint(
        in_dim,
        out_dim,
        num_probes,
        rtol,
        atol,
        seed,
        &detail::PairVecTrampoline<JvpDecay, VjpDecay>::invoke_jvp,
        &detail::PairVecTrampoline<JvpDecay, VjpDecay>::invoke_vjp,
        &ctx,
        &info
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

template <typename HvpFn>
[[nodiscard]] inline Expected<SynopAdjointCheckInfo> grad_check_hessian_symmetry(
    size_t dim,
    HvpFn&& hvp_fn,
    size_t num_probes = 16,
    double rtol = 1e-4,
    double atol = 1e-5,
    uint64_t seed = 0x6AADC4ECULL
) {
    using HvpDecay = std::remove_reference_t<HvpFn>;
    detail::SingleVecTrampoline<HvpDecay> ctx{&hvp_fn};

    SynopAdjointCheckInfo info{};
    const SynopStatus st = synop_diag_grad_check_hessian_symmetry(
        dim,
        num_probes,
        rtol,
        atol,
        seed,
        &detail::SingleVecTrampoline<HvpDecay>::invoke,
        &ctx,
        &info
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

// ============================================================================
// 3. Tensor Norm Checker Free Function
// ============================================================================

[[nodiscard]] inline Expected<SynopTensorNormInfo> tensor_norms(
    std::span<const float> data,
    size_t rows = 0,
    size_t cols = 0,
    size_t power_iters = 20
) noexcept {
    SynopTensorNormInfo info{};
    const SynopStatus st = synop_diag_tensor_norms(
        data.data(),
        data.size(),
        rows,
        cols,
        power_iters,
        &info
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

// ============================================================================
// 4. Move-Only 8-Byte RAII `DiagnosticsSuite`
// ============================================================================

class DiagnosticsSuite {
public:
    [[nodiscard]] static Expected<DiagnosticsSuite> create(std::string_view model_name) {
        const std::string name_z(model_name);
        SynopDiagnosticsSuiteHandle* raw = nullptr;
        const SynopStatus st = synop_diag_suite_new(name_z.c_str(), &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return DiagnosticsSuite(raw);
    }

    DiagnosticsSuite(const DiagnosticsSuite&) = delete;
    DiagnosticsSuite& operator=(const DiagnosticsSuite&) = delete;

    DiagnosticsSuite(DiagnosticsSuite&& other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }

    DiagnosticsSuite& operator=(DiagnosticsSuite&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ~DiagnosticsSuite() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_diag_suite_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool is_valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopDiagnosticsSuiteHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopDiagnosticsSuiteHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] Expected<SynopLayerHealthInfo> observe_layer(
        uint64_t step,
        uint32_t path_id,
        std::string_view layer_name,
        std::span<const float> weights,
        size_t rows = 0,
        size_t cols = 0,
        std::span<const float> grads = {},
        std::span<const float> updates = {},
        double clip_threshold = 0.0
    ) {
        const std::string name_z(layer_name);
        SynopLayerHealthInfo health{};
        const SynopStatus st = synop_diag_suite_observe_layer(
            handle_,
            step,
            path_id,
            name_z.c_str(),
            weights.data(),
            weights.size(),
            rows,
            cols,
            grads.empty() ? nullptr : grads.data(),
            grads.size(),
            updates.empty() ? nullptr : updates.data(),
            updates.size(),
            clip_threshold,
            &health
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return health;
    }

    [[nodiscard]] Expected<void> record_jacobian(
        uint32_t path_id,
        std::string_view layer_name,
        const SynopJacobianSpectrumInfo& spec
    ) {
        const std::string name_z(layer_name);
        const SynopStatus st =
            synop_diag_suite_record_jacobian(handle_, path_id, name_z.c_str(), &spec);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> record_grad_check(
        uint32_t path_id,
        std::string_view name,
        const SynopGradCheckInfo& gc,
        double rtol = 1e-4,
        double atol = 1e-5
    ) {
        const std::string name_z(name);
        const SynopStatus st =
            synop_diag_suite_record_grad_check(handle_, path_id, name_z.c_str(), &gc, rtol, atol);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<std::string> export_json() const {
        return detail::export_two_pass(handle_, &synop_diag_suite_export_json);
    }

    [[nodiscard]] Expected<std::string> export_markdown() const {
        return detail::export_two_pass(handle_, &synop_diag_suite_export_markdown);
    }

    [[nodiscard]] Expected<std::string> export_html() const {
        return detail::export_two_pass(handle_, &synop_diag_suite_export_html);
    }

    [[nodiscard]] Expected<bool> has_critical() const noexcept {
        uint8_t flag = 0;
        const SynopStatus st = synop_diag_suite_has_critical(handle_, &flag);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return flag != 0;
    }

private:
    explicit DiagnosticsSuite(SynopDiagnosticsSuiteHandle* handle) noexcept : handle_(handle) {}

    SynopDiagnosticsSuiteHandle* handle_{nullptr};
};

static_assert(
    sizeof(DiagnosticsSuite) == sizeof(void*),
    "synop::diagnostics::DiagnosticsSuite must be an 8-byte RAII handle"
);

} // namespace synop::diagnostics
