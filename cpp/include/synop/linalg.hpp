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
#include "synop/synop_c_tensor.h"
#include "synop/tensor.hpp"

namespace synop {

namespace linalg_detail {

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

} // namespace linalg_detail

// ============================================================================
// Layer 2 Linear Algebra, Einsum, Meta & Randomized Spectral (`synop::linalg`)
// ============================================================================

namespace linalg {

[[nodiscard]] inline std::string_view storage_format_view(
    const SynopTensorMetaInfo& info
) noexcept {
    return linalg_detail::fixed_cstr_view(info.storage_format, sizeof(info.storage_format));
}

struct EinsumSpecSummary {
    std::string output_subscripts;
    size_t input_count{0};
};

struct LuResult {
    Tensor l;
    Tensor u;
    std::vector<uint32_t> p;
    double sign{1.0};
};

struct QrResult {
    Tensor q;
    Tensor r;
};

struct EighResult {
    Tensor eigenvalues;
    Tensor eigenvectors;
};

struct SvdResult {
    Tensor u;
    Tensor s;
    Tensor vt;
};

struct MatrixSqrtResult {
    Tensor sqrt;
    Tensor inv_sqrt;
};

struct KrylovResult {
    Tensor solution;
    uint32_t iterations{0};
    double rel_residual{0.0};
};

// ---- 1. Einsum & Meta ----

[[nodiscard]] inline Expected<Tensor> einsum(
    std::string_view equation,
    std::span<const Tensor* const> operands
) {
    std::string eq(equation);
    std::vector<const SynopTensorHandle*> raw;
    raw.reserve(operands.size());
    for (const Tensor* op : operands) {
        raw.push_back(op != nullptr ? op->raw_handle() : nullptr);
    }
    SynopTensorHandle* out = nullptr;
    const SynopStatus st = synop_tensor_einsum(eq.c_str(), raw.data(), raw.size(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

[[nodiscard]] inline Expected<EinsumSpecSummary> parse_einsum_spec(
    std::string_view equation,
    std::span<const uint32_t> operand_ranks
) {
    std::string eq(equation);
    size_t out_len = 0;
    size_t input_count = 0;
    SynopStatus st = synop_tensor_parse_einsum_spec(
        eq.c_str(),
        operand_ranks.data(),
        operand_ranks.size(),
        nullptr,
        0,
        &out_len,
        &input_count
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::string out_sub(out_len + 1, '\0');
    st = synop_tensor_parse_einsum_spec(
        eq.c_str(),
        operand_ranks.data(),
        operand_ranks.size(),
        out_sub.data(),
        out_sub.size(),
        &out_len,
        &input_count
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    out_sub.resize(out_len);
    return EinsumSpecSummary{std::move(out_sub), input_count};
}

[[nodiscard]] inline Expected<SynopTensorMetaInfo> meta_info(const Tensor& x) noexcept {
    SynopTensorMetaInfo info{};
    const SynopStatus st = synop_tensor_meta_info(x.raw_handle(), &info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

[[nodiscard]] inline Expected<SynopLinalgTelemetryInfo> telemetry_counters() noexcept {
    SynopLinalgTelemetryInfo info{};
    const SynopStatus st = synop_linalg_telemetry_counters(&info);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return info;
}

// ---- 2. Exact Linear Algebra ----

[[nodiscard]] inline Expected<Tensor> cholesky(const Tensor& a, bool upper = false) noexcept {
    SynopTensorHandle* out = nullptr;
    const SynopStatus st = synop_linalg_cholesky(a.raw_handle(), upper, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

[[nodiscard]] inline Expected<LuResult> lu(const Tensor& a) {
    auto shp = a.shape();
    if (!shp) {
        return shp.error();
    }
    const size_t p_cap = (!shp.value().empty() && shp.value()[0] > 0)
        ? static_cast<size_t>(shp.value()[0])
        : 0;
    std::vector<uint32_t> p(p_cap, 0);
    size_t p_len = 0;
    double sign = 1.0;
    SynopTensorHandle* l_raw = nullptr;
    SynopTensorHandle* u_raw = nullptr;
    const SynopStatus st = synop_linalg_lu(
        a.raw_handle(),
        &l_raw,
        &u_raw,
        p.empty() ? nullptr : p.data(),
        p.size(),
        &p_len,
        &sign
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    p.resize(p_len);
    return LuResult{Tensor(l_raw), Tensor(u_raw), std::move(p), sign};
}

[[nodiscard]] inline Expected<QrResult> qr(const Tensor& a, bool full_matrices = false) noexcept {
    SynopTensorHandle* q_raw = nullptr;
    SynopTensorHandle* r_raw = nullptr;
    const SynopStatus st = synop_linalg_qr(a.raw_handle(), full_matrices, &q_raw, &r_raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return QrResult{Tensor(q_raw), Tensor(r_raw)};
}

[[nodiscard]] inline Expected<EighResult> eigh(const Tensor& a) noexcept {
    SynopTensorHandle* val_raw = nullptr;
    SynopTensorHandle* vec_raw = nullptr;
    const SynopStatus st = synop_linalg_eigh(a.raw_handle(), &val_raw, &vec_raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return EighResult{Tensor(val_raw), Tensor(vec_raw)};
}

[[nodiscard]] inline Expected<SvdResult> svd(const Tensor& a, bool full_matrices = false) noexcept {
    SynopTensorHandle* u_raw = nullptr;
    SynopTensorHandle* s_raw = nullptr;
    SynopTensorHandle* vt_raw = nullptr;
    const SynopStatus st =
        synop_linalg_svd(a.raw_handle(), full_matrices, &u_raw, &s_raw, &vt_raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SvdResult{Tensor(u_raw), Tensor(s_raw), Tensor(vt_raw)};
}

[[nodiscard]] inline Expected<Tensor> solve(const Tensor& a, const Tensor& b) noexcept {
    SynopTensorHandle* out = nullptr;
    const SynopStatus st = synop_linalg_solve(a.raw_handle(), b.raw_handle(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

[[nodiscard]] inline Expected<Tensor> triangular_solve(
    const Tensor& a,
    const Tensor& b,
    bool upper = false,
    bool unit_diagonal = false
) noexcept {
    SynopTensorHandle* out = nullptr;
    const SynopStatus st = synop_linalg_triangular_solve(
        a.raw_handle(), b.raw_handle(), upper, unit_diagonal, &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

[[nodiscard]] inline Expected<Tensor> inv(const Tensor& a) noexcept {
    SynopTensorHandle* out = nullptr;
    const SynopStatus st = synop_linalg_inv(a.raw_handle(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

[[nodiscard]] inline Expected<Tensor> pinv(const Tensor& a, double rcond = 1e-6) noexcept {
    SynopTensorHandle* out = nullptr;
    const SynopStatus st = synop_linalg_pinv(a.raw_handle(), rcond, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

[[nodiscard]] inline Expected<double> det(const Tensor& a) noexcept {
    double out = 0.0;
    const SynopStatus st = synop_linalg_det(a.raw_handle(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopSlogdetResult> slogdet(const Tensor& a) noexcept {
    SynopSlogdetResult out{};
    const SynopStatus st = synop_linalg_slogdet(a.raw_handle(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<double> matrix_norm(
    const Tensor& a,
    std::optional<double> ord = std::nullopt
) noexcept {
    double out = 0.0;
    const SynopStatus st = synop_linalg_matrix_norm(
        a.raw_handle(), ord.has_value(), ord.value_or(0.0), &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<double> nuclear_norm(const Tensor& a) noexcept {
    double out = 0.0;
    const SynopStatus st = synop_linalg_nuclear_norm(a.raw_handle(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<double> cond(const Tensor& a) noexcept {
    double out = 0.0;
    const SynopStatus st = synop_linalg_cond(a.raw_handle(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<Tensor> matrix_exp(const Tensor& a) noexcept {
    SynopTensorHandle* out = nullptr;
    const SynopStatus st = synop_linalg_matrix_exp(a.raw_handle(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

[[nodiscard]] inline Expected<MatrixSqrtResult> matrix_sqrt_spd(
    const Tensor& a,
    double eps = 1e-12
) noexcept {
    SynopTensorHandle* s_raw = nullptr;
    SynopTensorHandle* is_raw = nullptr;
    const SynopStatus st = synop_linalg_matrix_sqrt_spd(a.raw_handle(), eps, &s_raw, &is_raw);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return MatrixSqrtResult{Tensor(s_raw), Tensor(is_raw)};
}

[[nodiscard]] inline Expected<Tensor> newton_schulz_orthogonalize(
    const Tensor& g,
    uint32_t steps = 5,
    double eps = 1e-7
) noexcept {
    SynopTensorHandle* out = nullptr;
    const SynopStatus st =
        synop_linalg_newton_schulz_orthogonalize(g.raw_handle(), steps, eps, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

// ---- 3. Krylov, Randomized Spectral & Scaled/Grouped GEMM ----

[[nodiscard]] inline Expected<KrylovResult> solve_cg(
    const Tensor& a,
    const Tensor& b,
    uint32_t max_iters = 200,
    double rtol = 1e-6,
    double atol = 1e-8
) noexcept {
    SynopTensorHandle* sol = nullptr;
    SynopKrylovStats stats{};
    const SynopStatus st =
        synop_linalg_solve_cg(a.raw_handle(), b.raw_handle(), max_iters, rtol, atol, &sol, &stats);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return KrylovResult{Tensor(sol), stats.iterations, stats.rel_residual};
}

[[nodiscard]] inline Expected<KrylovResult> solve_gmres(
    const Tensor& a,
    const Tensor& b,
    uint16_t restart_m = 32,
    uint32_t max_iters = 200,
    double rtol = 1e-6
) noexcept {
    SynopTensorHandle* sol = nullptr;
    SynopKrylovStats stats{};
    const SynopStatus st = synop_linalg_solve_gmres(
        a.raw_handle(), b.raw_handle(), restart_m, max_iters, rtol, &sol, &stats
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return KrylovResult{Tensor(sol), stats.iterations, stats.rel_residual};
}

[[nodiscard]] inline Expected<SvdResult> randomized_svd(
    const Tensor& a,
    uint32_t target_rank,
    uint32_t oversampling = 8,
    uint32_t power_iterations = 2,
    uint64_t seed = 42
) noexcept {
    SynopTensorHandle* u_raw = nullptr;
    SynopTensorHandle* s_raw = nullptr;
    SynopTensorHandle* vt_raw = nullptr;
    const SynopStatus st = synop_linalg_randomized_svd(
        a.raw_handle(), target_rank, oversampling, power_iterations, seed, &u_raw, &s_raw, &vt_raw
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return SvdResult{Tensor(u_raw), Tensor(s_raw), Tensor(vt_raw)};
}

[[nodiscard]] inline Expected<double> hutchinson_trace(
    const Tensor& a,
    uint32_t num_samples = 64,
    uint64_t seed = 42
) noexcept {
    double out = 0.0;
    const SynopStatus st = synop_linalg_hutchinson_trace(a.raw_handle(), num_samples, seed, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<Tensor> scaled_mm(
    const Tensor& a,
    const Tensor& b,
    float scale_a = 1.0f,
    float scale_b = 1.0f,
    std::string_view out_dtype = "f32"
) noexcept {
    char dt_buf[64]{};
    const char* dt_ptr = nullptr;
    if (!out_dtype.empty()) {
        if (!linalg_detail::copy_sv_to_cstr(out_dtype, dt_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "out_dtype exceeds 63 bytes");
        }
        dt_ptr = dt_buf;
    }
    SynopTensorHandle* out = nullptr;
    const SynopStatus st = synop_linalg_scaled_mm(
        a.raw_handle(), b.raw_handle(), scale_a, scale_b, dt_ptr, &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

[[nodiscard]] inline Expected<Tensor> grouped_mm(
    const Tensor& x_packed,
    std::span<const Tensor* const> expert_weights,
    std::span<const uint32_t> group_ends,
    bool transpose_w = false
) {
    std::vector<const SynopTensorHandle*> raw;
    raw.reserve(expert_weights.size());
    for (const Tensor* w : expert_weights) {
        raw.push_back(w != nullptr ? w->raw_handle() : nullptr);
    }
    SynopTensorHandle* out = nullptr;
    const SynopStatus st = synop_linalg_grouped_mm(
        x_packed.raw_handle(),
        raw.data(),
        raw.size(),
        group_ends.data(),
        group_ends.size(),
        transpose_w,
        &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

[[nodiscard]] inline Expected<SynopTensorBackendCatalog> backend_catalog() noexcept {
    SynopTensorBackendCatalog cat{};
    const SynopStatus st = synop_tensor_backend_catalog(&cat);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return cat;
}

} // namespace linalg

// ============================================================================
// Layer 2 Sparse Matrices (`synop::sparse`) — 8B Move-Only RAII Handles
// ============================================================================

namespace sparse {

class CsrMatrix;

/// 8-byte move-only RAII wrapper around `SynopCscMatrixHandle`.
class CscMatrix {
public:
    CscMatrix() noexcept : handle_(nullptr) {}
    explicit CscMatrix(SynopCscMatrixHandle* raw) noexcept : handle_(raw) {}

    CscMatrix(CscMatrix&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    CscMatrix& operator=(CscMatrix&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    CscMatrix(const CscMatrix&) = delete;
    CscMatrix& operator=(const CscMatrix&) = delete;

    ~CscMatrix() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_sparse_csc_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopCscMatrixHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopCscMatrixHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<CscMatrix> from_csr(const CsrMatrix& csr) noexcept;

    [[nodiscard]] Expected<std::pair<size_t, size_t>> shape() const noexcept {
        size_t rows = 0;
        size_t cols = 0;
        const SynopStatus st = synop_sparse_csc_shape(handle_, &rows, &cols);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return std::pair<size_t, size_t>{rows, cols};
    }

    [[nodiscard]] Expected<size_t> nnz() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_sparse_csc_nnz(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<Tensor> spmm(const Tensor& x) const noexcept {
        SynopTensorHandle* out = nullptr;
        const SynopStatus st = synop_sparse_csc_spmm(handle_, x.raw_handle(), &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(out);
    }

private:
    SynopCscMatrixHandle* handle_;
};

static_assert(
    sizeof(CscMatrix) == sizeof(void*),
    "synop::sparse::CscMatrix must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopCsrMatrixHandle`.
class CsrMatrix {
public:
    CsrMatrix() noexcept : handle_(nullptr) {}
    explicit CsrMatrix(SynopCsrMatrixHandle* raw) noexcept : handle_(raw) {}

    CsrMatrix(CsrMatrix&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    CsrMatrix& operator=(CsrMatrix&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    CsrMatrix(const CsrMatrix&) = delete;
    CsrMatrix& operator=(const CsrMatrix&) = delete;

    ~CsrMatrix() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_sparse_csr_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopCsrMatrixHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopCsrMatrixHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<CsrMatrix> from_dense(
        const Tensor& dense,
        float eps = 0.0f
    ) noexcept {
        SynopCsrMatrixHandle* raw = nullptr;
        const SynopStatus st = synop_sparse_csr_from_dense(dense.raw_handle(), eps, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return CsrMatrix(raw);
    }

    [[nodiscard]] Expected<std::pair<size_t, size_t>> shape() const noexcept {
        size_t rows = 0;
        size_t cols = 0;
        const SynopStatus st = synop_sparse_csr_shape(handle_, &rows, &cols);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return std::pair<size_t, size_t>{rows, cols};
    }

    [[nodiscard]] Expected<size_t> nnz() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_sparse_csr_nnz(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<CsrMatrix> transpose() const noexcept {
        SynopCsrMatrixHandle* out = nullptr;
        const SynopStatus st = synop_sparse_csr_transpose(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return CsrMatrix(out);
    }

    [[nodiscard]] Expected<CscMatrix> to_csc() const noexcept {
        SynopCscMatrixHandle* out = nullptr;
        const SynopStatus st = synop_sparse_csr_to_csc(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return CscMatrix(out);
    }

    [[nodiscard]] Expected<Tensor> spmm(const Tensor& rhs) const noexcept {
        SynopTensorHandle* out = nullptr;
        const SynopStatus st = synop_sparse_csr_spmm(handle_, rhs.raw_handle(), &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(out);
    }

    [[nodiscard]] Expected<Tensor> spmv(const Tensor& x) const noexcept {
        SynopTensorHandle* out = nullptr;
        const SynopStatus st = synop_sparse_csr_spmv(handle_, x.raw_handle(), &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(out);
    }

    [[nodiscard]] Expected<CsrMatrix> sddmm(const Tensor& lhs, const Tensor& rhs) const noexcept {
        SynopCsrMatrixHandle* out = nullptr;
        const SynopStatus st =
            synop_sparse_csr_sddmm(handle_, lhs.raw_handle(), rhs.raw_handle(), &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return CsrMatrix(out);
    }

private:
    SynopCsrMatrixHandle* handle_;
};

static_assert(
    sizeof(CsrMatrix) == sizeof(void*),
    "synop::sparse::CsrMatrix must be an 8-byte zero-overhead RAII handle"
);

inline Expected<CscMatrix> CscMatrix::from_csr(const CsrMatrix& csr) noexcept {
    SynopCscMatrixHandle* out = nullptr;
    const SynopStatus st = synop_sparse_csc_from_csr(csr.raw_handle(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return CscMatrix(out);
}

/// 8-byte move-only RAII wrapper around `SynopCooMatrixHandle`.
class CooMatrix {
public:
    CooMatrix() noexcept : handle_(nullptr) {}
    explicit CooMatrix(SynopCooMatrixHandle* raw) noexcept : handle_(raw) {}

    CooMatrix(CooMatrix&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    CooMatrix& operator=(CooMatrix&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    CooMatrix(const CooMatrix&) = delete;
    CooMatrix& operator=(const CooMatrix&) = delete;

    ~CooMatrix() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_sparse_coo_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopCooMatrixHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopCooMatrixHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<CooMatrix> create(
        size_t rows,
        size_t cols,
        std::span<const int32_t> row_indices,
        std::span<const int32_t> col_indices,
        std::span<const float> values
    ) noexcept {
        if (row_indices.size() != col_indices.size() || row_indices.size() != values.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "COO triplet slice length mismatch");
        }
        SynopCooMatrixHandle* raw = nullptr;
        const SynopStatus st = synop_sparse_coo_new(
            rows,
            cols,
            row_indices.data(),
            col_indices.data(),
            values.data(),
            values.size(),
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return CooMatrix(raw);
    }

    [[nodiscard]] Expected<std::pair<size_t, size_t>> shape() const noexcept {
        size_t rows = 0;
        size_t cols = 0;
        const SynopStatus st = synop_sparse_coo_shape(handle_, &rows, &cols);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return std::pair<size_t, size_t>{rows, cols};
    }

    [[nodiscard]] Expected<size_t> nnz() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_sparse_coo_nnz(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<CsrMatrix> to_csr() const noexcept {
        SynopCsrMatrixHandle* out = nullptr;
        const SynopStatus st = synop_sparse_coo_to_csr(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return CsrMatrix(out);
    }

private:
    SynopCooMatrixHandle* handle_;
};

static_assert(
    sizeof(CooMatrix) == sizeof(void*),
    "synop::sparse::CooMatrix must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopBsrMatrixHandle`.
class BsrMatrix {
public:
    BsrMatrix() noexcept : handle_(nullptr) {}
    explicit BsrMatrix(SynopBsrMatrixHandle* raw) noexcept : handle_(raw) {}

    BsrMatrix(BsrMatrix&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    BsrMatrix& operator=(BsrMatrix&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    BsrMatrix(const BsrMatrix&) = delete;
    BsrMatrix& operator=(const BsrMatrix&) = delete;

    ~BsrMatrix() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_sparse_bsr_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopBsrMatrixHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopBsrMatrixHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<BsrMatrix> create(
        size_t block_rows,
        size_t block_cols,
        size_t block_r,
        size_t block_c,
        std::span<const uint32_t> row_ptr,
        std::span<const uint32_t> col_idx,
        std::span<const float> blocks
    ) noexcept {
        SynopBsrMatrixHandle* raw = nullptr;
        const SynopStatus st = synop_sparse_bsr_new(
            block_rows,
            block_cols,
            block_r,
            block_c,
            row_ptr.data(),
            row_ptr.size(),
            col_idx.data(),
            col_idx.size(),
            blocks.data(),
            blocks.size(),
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return BsrMatrix(raw);
    }

    [[nodiscard]] Expected<std::pair<size_t, size_t>> shape() const noexcept {
        size_t rows = 0;
        size_t cols = 0;
        const SynopStatus st = synop_sparse_bsr_shape(handle_, &rows, &cols);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return std::pair<size_t, size_t>{rows, cols};
    }

    [[nodiscard]] Expected<size_t> nnz() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_sparse_bsr_nnz(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<Tensor> spmm(const Tensor& x) const noexcept {
        SynopTensorHandle* out = nullptr;
        const SynopStatus st = synop_sparse_bsr_spmm(handle_, x.raw_handle(), &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return Tensor(out);
    }

private:
    SynopBsrMatrixHandle* handle_;
};

static_assert(
    sizeof(BsrMatrix) == sizeof(void*),
    "synop::sparse::BsrMatrix must be an 8-byte zero-overhead RAII handle"
);

} // namespace sparse

// ============================================================================
// Layer 2 Spatial & Graph Primitives (`synop::spatial`)
// ============================================================================

namespace spatial {

struct KnnResult {
    std::vector<uint32_t> indices;
    std::vector<float> dists_sq;
    size_t num_queries{0};
    uint32_t k{0};
};

[[nodiscard]] inline Expected<KnnResult> knn_search(
    const Tensor& points,
    const Tensor& queries,
    uint32_t k
) {
    size_t total = 0;
    SynopStatus st = synop_spatial_knn_search(
        points.raw_handle(), queries.raw_handle(), k, nullptr, nullptr, 0, &total
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<uint32_t> indices(total, 0);
    std::vector<float> dists_sq(total, 0.0f);
    if (total > 0) {
        st = synop_spatial_knn_search(
            points.raw_handle(),
            queries.raw_handle(),
            k,
            indices.data(),
            dists_sq.data(),
            total,
            &total
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
    }
    const size_t num_q = k > 0 ? total / static_cast<size_t>(k) : 0;
    return KnnResult{std::move(indices), std::move(dists_sq), num_q, k};
}

[[nodiscard]] inline Expected<std::vector<SynopRadiusNeighbor>> radius_search(
    const Tensor& points,
    const Tensor& queries,
    float radius
) {
    size_t count = 0;
    SynopStatus st = synop_spatial_radius_search(
        points.raw_handle(), queries.raw_handle(), radius, nullptr, 0, &count
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<SynopRadiusNeighbor> out(count);
    if (count > 0) {
        st = synop_spatial_radius_search(
            points.raw_handle(), queries.raw_handle(), radius, out.data(), out.size(), &count
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(count);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<uint32_t>> ball_query(
    const Tensor& points,
    const Tensor& queries,
    float radius,
    uint32_t max_samples
) {
    size_t total = 0;
    SynopStatus st = synop_spatial_ball_query(
        points.raw_handle(), queries.raw_handle(), radius, max_samples, nullptr, 0, &total
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<uint32_t> out(total, 0);
    if (total > 0) {
        st = synop_spatial_ball_query(
            points.raw_handle(),
            queries.raw_handle(),
            radius,
            max_samples,
            out.data(),
            out.size(),
            &total
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(total);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<uint32_t>> farthest_point_sampling(
    const Tensor& points,
    uint32_t num_samples,
    uint32_t start_idx = 0
) {
    size_t count = 0;
    SynopStatus st = synop_spatial_farthest_point_sampling(
        points.raw_handle(), num_samples, start_idx, nullptr, 0, &count
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    std::vector<uint32_t> out(count, 0);
    if (count > 0) {
        st = synop_spatial_farthest_point_sampling(
            points.raw_handle(), num_samples, start_idx, out.data(), out.size(), &count
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.resize(count);
    }
    return out;
}

[[nodiscard]] inline Expected<Tensor> scatter_reduce(
    const Tensor& src,
    std::span<const uint32_t> dst_indices,
    uint32_t num_dst,
    std::string_view reduce = "sum"
) noexcept {
    char mode_buf[32]{};
    const char* mode_ptr = nullptr;
    if (!reduce.empty()) {
        if (!linalg_detail::copy_sv_to_cstr(reduce, mode_buf)) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "scatter_reduce mode exceeds 31 bytes");
        }
        mode_ptr = mode_buf;
    }
    SynopTensorHandle* out = nullptr;
    const SynopStatus st = synop_spatial_scatter_reduce(
        src.raw_handle(), dst_indices.data(), dst_indices.size(), num_dst, mode_ptr, &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

[[nodiscard]] inline Expected<Tensor> scatter_softmax(
    const Tensor& edge_logits,
    std::span<const uint32_t> dst_indices,
    uint32_t num_dst
) noexcept {
    SynopTensorHandle* out = nullptr;
    const SynopStatus st = synop_spatial_scatter_softmax(
        edge_logits.raw_handle(), dst_indices.data(), dst_indices.size(), num_dst, &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return Tensor(out);
}

} // namespace spatial

} // namespace synop
