#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_translate.h"

namespace synop::translate {

/// RAII owner for a heap-allocated NUL-terminated UTF-8 string returned by `libsynop_ffi`.
/// Releases the underlying Rust allocation via `synop_string_free` on destruction.
class OwnedCString {
public:
    OwnedCString() noexcept = default;
    explicit OwnedCString(char* raw) noexcept : ptr_(raw) {}

    OwnedCString(OwnedCString&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}

    OwnedCString& operator=(OwnedCString&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }

    OwnedCString(const OwnedCString&) = delete;
    OwnedCString& operator=(const OwnedCString&) = delete;

    ~OwnedCString() noexcept { reset(); }

    void reset(char* next = nullptr) noexcept {
        if (ptr_ != nullptr) {
            synop_string_free(ptr_);
        }
        ptr_ = next;
    }

    [[nodiscard]] char** out_slot() noexcept {
        reset();
        return &ptr_;
    }

    [[nodiscard]] const char* c_str() const noexcept { return ptr_ != nullptr ? ptr_ : ""; }
    [[nodiscard]] bool empty() const noexcept { return ptr_ == nullptr || ptr_[0] == '\0'; }
    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

    [[nodiscard]] std::string to_string() const {
        return ptr_ != nullptr ? std::string(ptr_) : std::string{};
    }

private:
    char* ptr_{nullptr};
};

struct WeightPlanResult {
    std::string plan_json{};
    std::string python_script{};
};

struct SplitQkvResult {
    std::vector<float> q{};
    std::vector<float> k{};
    std::vector<float> v{};
};

struct HubCertResult {
    SynopHubCertSummary summary{};
    std::string report_json{};
};

namespace detail {

[[nodiscard]] inline bool checked_mul2(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] inline bool checked_mul3(size_t a, size_t b, size_t c, size_t& out) noexcept {
    size_t ab = 0;
    return checked_mul2(a, b, ab) && checked_mul2(ab, c, out);
}

[[nodiscard]] inline bool checked_mul4(
    size_t a,
    size_t b,
    size_t c,
    size_t d,
    size_t& out
) noexcept {
    size_t abc = 0;
    return checked_mul3(a, b, c, abc) && checked_mul2(abc, d, out);
}

[[nodiscard]] inline bool checked_add3(size_t a, size_t b, size_t c, size_t& out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    const size_t ab = a + b;
    if (c > std::numeric_limits<size_t>::max() - ab) {
        return false;
    }
    out = ab + c;
    return true;
}

} // namespace detail

[[nodiscard]] inline Expected<std::string> supported_dialects_json() {
    OwnedCString out;
    const SynopStatus st = synop_translate_supported_dialects_json(out.out_slot());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out.to_string();
}

[[nodiscard]] inline Expected<std::string> supported_hf_families_json() {
    OwnedCString out;
    const SynopStatus st = synop_translate_supported_hf_families_json(out.out_slot());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out.to_string();
}

[[nodiscard]] inline Expected<std::string> ingest_hf_config(
    std::string_view config_json,
    std::optional<std::string_view> model_name = std::nullopt
) {
    const std::string cfg(config_json);
    std::string name_buf;
    const char* name_ptr = nullptr;
    if (model_name.has_value()) {
        name_buf.assign(model_name->data(), model_name->size());
        name_ptr = name_buf.c_str();
    }
    OwnedCString out;
    const SynopStatus st =
        synop_translate_ingest_hf_config(cfg.c_str(), name_ptr, out.out_slot());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out.to_string();
}

[[nodiscard]] inline Expected<std::string> purify_and_verify(std::string_view ir_json) {
    const std::string ir(ir_json);
    OwnedCString out;
    const SynopStatus st = synop_translate_purify_and_verify(ir.c_str(), out.out_slot());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out.to_string();
}

[[nodiscard]] inline Expected<std::string> transpile_ir(
    std::string_view ir_json,
    std::string_view target_dialect
) {
    const std::string ir(ir_json);
    const std::string target(target_dialect);
    OwnedCString out;
    const SynopStatus st =
        synop_translate_transpile_ir(ir.c_str(), target.c_str(), out.out_slot());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out.to_string();
}

[[nodiscard]] inline Expected<std::string> transpile_hf_config(
    std::string_view config_json,
    std::string_view target_dialect,
    std::optional<std::string_view> model_name = std::nullopt
) {
    const std::string cfg(config_json);
    const std::string target(target_dialect);
    std::string name_buf;
    const char* name_ptr = nullptr;
    if (model_name.has_value()) {
        name_buf.assign(model_name->data(), model_name->size());
        name_ptr = name_buf.c_str();
    }
    OwnedCString out;
    const SynopStatus st = synop_translate_transpile_hf_config(
        cfg.c_str(),
        target.c_str(),
        name_ptr,
        out.out_slot()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out.to_string();
}

[[nodiscard]] inline Expected<std::string> weave_all(std::string_view ir_json) {
    const std::string ir(ir_json);
    OwnedCString out;
    const SynopStatus st = synop_translate_weave_all(ir.c_str(), out.out_slot());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out.to_string();
}

[[nodiscard]] inline Expected<WeightPlanResult> build_weight_plan(
    std::string_view ir_json,
    std::string_view target_dialect
) {
    const std::string ir(ir_json);
    const std::string target(target_dialect);
    OwnedCString plan_cstr;
    OwnedCString script_cstr;
    const SynopStatus st = synop_translate_build_weight_plan(
        ir.c_str(),
        target.c_str(),
        plan_cstr.out_slot(),
        script_cstr.out_slot()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    WeightPlanResult res{};
    res.plan_json = plan_cstr.to_string();
    res.python_script = script_cstr.to_string();
    return res;
}

[[nodiscard]] inline Expected<std::vector<float>> transpose_2d_f32(
    std::span<const float> src,
    size_t rows,
    size_t cols
) {
    size_t total = 0;
    if (!detail::checked_mul2(rows, cols, total)) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "transpose_2d_f32 shape overflow");
    }
    if (src.size() != total) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "transpose_2d_f32 input length mismatch");
    }
    std::vector<float> dst(total, 0.0f);
    const SynopStatus st =
        synop_translate_transpose_2d_f32(src.data(), rows, cols, dst.data(), dst.size());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return dst;
}

[[nodiscard]] inline Expected<std::vector<float>> transpose_oihw_to_hwio_f32(
    std::span<const float> src,
    size_t o,
    size_t i,
    size_t kh,
    size_t kw
) {
    size_t total = 0;
    if (!detail::checked_mul4(o, i, kh, kw, total)) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "transpose_oihw_to_hwio_f32 shape overflow");
    }
    if (src.size() != total) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "transpose_oihw_to_hwio_f32 input length mismatch"
        );
    }
    std::vector<float> dst(total, 0.0f);
    const SynopStatus st = synop_translate_transpose_oihw_to_hwio_f32(
        src.data(),
        o,
        i,
        kh,
        kw,
        dst.data(),
        dst.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return dst;
}

[[nodiscard]] inline Expected<std::vector<float>> transpose_hwio_to_oihw_f32(
    std::span<const float> src,
    size_t kh,
    size_t kw,
    size_t i,
    size_t o
) {
    size_t total = 0;
    if (!detail::checked_mul4(kh, kw, i, o, total)) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "transpose_hwio_to_oihw_f32 shape overflow");
    }
    if (src.size() != total) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "transpose_hwio_to_oihw_f32 input length mismatch"
        );
    }
    std::vector<float> dst(total, 0.0f);
    const SynopStatus st = synop_translate_transpose_hwio_to_oihw_f32(
        src.data(),
        kh,
        kw,
        i,
        o,
        dst.data(),
        dst.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return dst;
}

[[nodiscard]] inline Expected<SplitQkvResult> split_fused_qkv_f32(
    std::span<const float> src,
    size_t q_dim,
    size_t k_dim,
    size_t v_dim,
    size_t in_dim
) {
    size_t q_len = 0;
    size_t k_len = 0;
    size_t v_len = 0;
    size_t total = 0;
    if (!detail::checked_mul2(q_dim, in_dim, q_len) ||
        !detail::checked_mul2(k_dim, in_dim, k_len) ||
        !detail::checked_mul2(v_dim, in_dim, v_len) ||
        !detail::checked_add3(q_len, k_len, v_len, total)) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "split_fused_qkv_f32 shape overflow");
    }
    if (src.size() != total) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "split_fused_qkv_f32 input length mismatch"
        );
    }
    SplitQkvResult res{};
    res.q.resize(q_len);
    res.k.resize(k_len);
    res.v.resize(v_len);
    const SynopStatus st = synop_translate_split_fused_qkv_f32(
        src.data(),
        q_dim,
        k_dim,
        v_dim,
        in_dim,
        res.q.data(),
        res.k.data(),
        res.v.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<std::vector<float>> fuse_qkv_f32(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    size_t q_dim,
    size_t k_dim,
    size_t v_dim,
    size_t in_dim
) {
    size_t q_len = 0;
    size_t k_len = 0;
    size_t v_len = 0;
    size_t total = 0;
    if (!detail::checked_mul2(q_dim, in_dim, q_len) ||
        !detail::checked_mul2(k_dim, in_dim, k_len) ||
        !detail::checked_mul2(v_dim, in_dim, v_len) ||
        !detail::checked_add3(q_len, k_len, v_len, total)) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "fuse_qkv_f32 shape overflow");
    }
    if (q.size() != q_len || k.size() != k_len || v.size() != v_len) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "fuse_qkv_f32 input length mismatch");
    }
    std::vector<float> dst(total, 0.0f);
    const SynopStatus st = synop_translate_fuse_qkv_f32(
        q.data(),
        k.data(),
        v.data(),
        q_dim,
        k_dim,
        v_dim,
        in_dim,
        dst.data(),
        dst.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return dst;
}

[[nodiscard]] inline Expected<std::vector<float>> rope_interleaved_to_half_f32(
    std::span<const float> src,
    size_t num_heads,
    size_t head_dim,
    size_t in_dim
) {
    size_t total = 0;
    if (!detail::checked_mul3(num_heads, head_dim, in_dim, total)) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "rope_interleaved_to_half_f32 shape overflow"
        );
    }
    if (src.size() != total) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "rope_interleaved_to_half_f32 input length mismatch"
        );
    }
    std::vector<float> dst(total, 0.0f);
    const SynopStatus st = synop_translate_rope_interleaved_to_half_f32(
        src.data(),
        num_heads,
        head_dim,
        in_dim,
        dst.data(),
        dst.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return dst;
}

[[nodiscard]] inline Expected<std::vector<float>> rope_half_to_interleaved_f32(
    std::span<const float> src,
    size_t num_heads,
    size_t head_dim,
    size_t in_dim
) {
    size_t total = 0;
    if (!detail::checked_mul3(num_heads, head_dim, in_dim, total)) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "rope_half_to_interleaved_f32 shape overflow"
        );
    }
    if (src.size() != total) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "rope_half_to_interleaved_f32 input length mismatch"
        );
    }
    std::vector<float> dst(total, 0.0f);
    const SynopStatus st = synop_translate_rope_half_to_interleaved_f32(
        src.data(),
        num_heads,
        head_dim,
        in_dim,
        dst.data(),
        dst.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return dst;
}

[[nodiscard]] inline Expected<SynopEquivalenceReport> verify_equivalence_f32(
    std::span<const float> source_out,
    std::span<const float> target_out,
    double rtol = 1e-4,
    double atol = 1e-5
) {
    if (source_out.size() != target_out.size()) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "verify_equivalence_f32 length mismatch between source_out and target_out"
        );
    }
    SynopEquivalenceReport report{};
    const SynopStatus st = synop_translate_verify_equivalence_f32(
        source_out.data(),
        target_out.data(),
        source_out.size(),
        rtol,
        atol,
        &report
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return report;
}

[[nodiscard]] inline Expected<HubCertResult> certify_model_hub(
    std::string_view ir_json,
    std::span<const size_t> batch_dims,
    uint64_t seed = 42,
    bool include_json = true
) {
    const std::string ir(ir_json);
    HubCertResult res{};
    OwnedCString json_cstr;
    char** json_slot = include_json ? json_cstr.out_slot() : nullptr;
    const SynopStatus st = synop_translate_certify_model_hub(
        ir.c_str(),
        batch_dims.data(),
        batch_dims.size(),
        seed,
        &res.summary,
        json_slot
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    if (include_json) {
        res.report_json = json_cstr.to_string();
    }
    return res;
}

[[nodiscard]] inline Expected<std::string> list_rewrite_ops_json() {
    OwnedCString out;
    const SynopStatus st = synop_translate_list_rewrite_ops_json(out.out_slot());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out.to_string();
}

[[nodiscard]] inline Expected<std::string> symbol_through_hub_json(
    std::string_view source_dialect,
    std::string_view symbol,
    std::string_view target_dialect
) {
    const std::string src(source_dialect);
    const std::string sym(symbol);
    const std::string tgt(target_dialect);
    OwnedCString out;
    const SynopStatus st = synop_translate_symbol_through_hub_json(
        src.c_str(),
        sym.c_str(),
        tgt.c_str(),
        out.out_slot()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out.to_string();
}

[[nodiscard]] inline Expected<std::string> kwarg_through_hub_json(
    std::string_view source_dialect,
    std::string_view canonical_op,
    std::string_view kwarg,
    std::string_view target_dialect
) {
    const std::string src(source_dialect);
    const std::string op(canonical_op);
    const std::string kw(kwarg);
    const std::string tgt(target_dialect);
    OwnedCString out;
    const SynopStatus st = synop_translate_kwarg_through_hub_json(
        src.c_str(),
        op.c_str(),
        kw.c_str(),
        tgt.c_str(),
        out.out_slot()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out.to_string();
}

} // namespace synop::translate
