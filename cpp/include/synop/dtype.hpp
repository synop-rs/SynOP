#pragma once

#include <array>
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
#include "synop/synop_c_foundation.h"

namespace synop::dtype {

struct QuantizedBlock {
    std::vector<uint8_t> data;
    std::vector<float> scales;
};

struct BitPackedResult {
    std::vector<uint64_t> words;
    uint64_t active_count{0};
};

[[nodiscard]] inline size_t count() noexcept { return synop_dtype_count(); }

[[nodiscard]] inline Expected<std::vector<std::string>> all_names() {
    const size_t n = synop_dtype_count();
    std::vector<std::string> out;
    out.reserve(n);
    char buf[64]{};
    for (size_t i = 0; i < n; ++i) {
        size_t len = 0;
        const SynopStatus st = synop_dtype_name_at(i, buf, sizeof(buf), &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.emplace_back(buf, len);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopDTypeInfo> info(std::string_view name) {
    const std::string name_z(name);
    SynopDTypeInfo out{};
    const SynopStatus st = synop_dtype_info(name_z.c_str(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::string> classify_cast(
    std::string_view src_dtype,
    std::string_view dst_dtype
) {
    const std::string src_z(src_dtype);
    const std::string dst_z(dst_dtype);
    char buf[64]{};
    size_t len = 0;
    const SynopStatus st =
        synop_dtype_classify_cast(src_z.c_str(), dst_z.c_str(), buf, sizeof(buf), &len);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return std::string(buf, len);
}

[[nodiscard]] inline Expected<std::string> category(std::string_view name) {
    const std::string name_z(name);
    char buf[64]{};
    size_t len = 0;
    const SynopStatus st = synop_dtype_category(name_z.c_str(), buf, sizeof(buf), &len);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return std::string(buf, len);
}

[[nodiscard]] inline Expected<SynopFloatSpecInfo> float_spec_info(std::string_view preset) {
    const std::string preset_z(preset);
    SynopFloatSpecInfo out{};
    const SynopStatus st = synop_dtype_float_spec_info(preset_z.c_str(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopFloatSpecLimitsInfo> float_spec_limits(std::string_view preset) {
    const std::string preset_z(preset);
    SynopFloatSpecLimitsInfo out{};
    const SynopStatus st = synop_dtype_float_spec_limits(preset_z.c_str(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<float> softfloat_roundtrip_f32(
    std::string_view preset,
    float value
) {
    const std::string preset_z(preset);
    float out = 0.0f;
    const SynopStatus st = synop_dtype_softfloat_roundtrip_f32(preset_z.c_str(), value, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> softfloat_roundtrip_f32_slice(
    std::string_view preset,
    std::span<const float> values,
    std::string_view rounding_mode = "rne"
) {
    const std::string preset_z(preset);
    const std::string rm_z(rounding_mode);
    std::vector<float> out(values.size(), 0.0f);
    const SynopStatus st = synop_dtype_softfloat_roundtrip_f32_slice(
        preset_z.c_str(),
        rm_z.c_str(),
        values.data(),
        values.size(),
        out.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline size_t quant_scheme_count() noexcept {
    return synop_dtype_quant_scheme_count();
}

[[nodiscard]] inline Expected<std::vector<std::string>> all_quant_schemes() {
    const size_t n = synop_dtype_quant_scheme_count();
    std::vector<std::string> out;
    out.reserve(n);
    char buf[64]{};
    for (size_t i = 0; i < n; ++i) {
        size_t len = 0;
        const SynopStatus st = synop_dtype_quant_scheme_name_at(i, buf, sizeof(buf), &len);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        out.emplace_back(buf, len);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopQuantBlockSpecInfo> quant_block_spec(std::string_view scheme) {
    const std::string scheme_z(scheme);
    SynopQuantBlockSpecInfo out{};
    const SynopStatus st = synop_dtype_quant_block_spec(scheme_z.c_str(), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<QuantizedBlock> quantize_block_f32(
    std::string_view scheme,
    std::span<const float> values
) {
    const std::string scheme_z(scheme);
    size_t req_data = 0;
    size_t req_scales = 0;
    SynopStatus st = synop_dtype_quant_required_sizes(
        scheme_z.c_str(),
        values.size(),
        &req_data,
        &req_scales
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    QuantizedBlock result{};
    result.data.resize(req_data, 0u);
    result.scales.resize(req_scales, 0.0f);
    size_t actual_data = 0;
    size_t actual_scales = 0;
    st = synop_dtype_quantize_block_f32(
        scheme_z.c_str(),
        values.data(),
        values.size(),
        result.data.data(),
        result.data.size(),
        &actual_data,
        result.scales.data(),
        result.scales.size(),
        &actual_scales
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    result.data.resize(actual_data);
    result.scales.resize(actual_scales);
    return result;
}

[[nodiscard]] inline Expected<std::vector<float>> dequantize_block_f32(
    std::string_view scheme,
    std::span<const uint8_t> data,
    std::span<const float> scales,
    size_t numel
) {
    const std::string scheme_z(scheme);
    std::vector<float> out(numel, 0.0f);
    const SynopStatus st = synop_dtype_dequantize_block_f32(
        scheme_z.c_str(),
        data.data(),
        data.size(),
        scales.data(),
        scales.size(),
        out.data(),
        out.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<double> quantized_dot_f32(
    std::string_view scheme,
    std::span<const uint8_t> data,
    std::span<const float> scales,
    std::span<const float> rhs
) {
    const std::string scheme_z(scheme);
    double dot = 0.0;
    const SynopStatus st = synop_dtype_quantized_dot_f32(
        scheme_z.c_str(),
        data.data(),
        data.size(),
        scales.data(),
        scales.size(),
        rhs.data(),
        rhs.size(),
        &dot
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return dot;
}

[[nodiscard]] inline Expected<void> validate_quant_inner_dim(
    std::string_view scheme,
    uint64_t inner_dim
) {
    const std::string scheme_z(scheme);
    const SynopStatus st = synop_dtype_validate_quant_inner_dim(scheme_z.c_str(), inner_dim);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return {};
}

[[nodiscard]] inline Expected<SynopQuantSliceVerdict> validate_quant_slice(
    std::string_view scheme,
    uint64_t inner_offset,
    uint64_t inner_len,
    bool allow_lazy_dequant = true
) {
    const std::string scheme_z(scheme);
    SynopQuantSliceVerdict verdict{};
    const SynopStatus st = synop_dtype_validate_quant_slice(
        scheme_z.c_str(),
        inner_offset,
        inner_len,
        allow_lazy_dequant,
        &verdict
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return verdict;
}

[[nodiscard]] inline bool custom_quant_exists(uint16_t id) noexcept {
    return synop_dtype_custom_quant_exists(id);
}

[[nodiscard]] inline Expected<BitPackedResult> pack_bitpacked1(
    std::span<const float> values,
    float threshold = 0.5f
) {
    const size_t req_words = (values.size() + 63u) / 64u;
    BitPackedResult res{};
    res.words.resize(req_words, 0u);
    size_t actual_words = 0;
    const SynopStatus st = synop_dtype_pack_bitpacked1(
        values.data(),
        values.size(),
        threshold,
        res.words.data(),
        res.words.size(),
        &actual_words,
        &res.active_count
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    res.words.resize(actual_words);
    return res;
}

[[nodiscard]] inline Expected<std::vector<float>> unpack_bitpacked1(
    std::span<const uint64_t> words,
    size_t num_bits
) {
    std::vector<float> out(num_bits, 0.0f);
    const SynopStatus st = synop_dtype_unpack_bitpacked1(
        words.data(),
        words.size(),
        num_bits,
        out.data(),
        out.size()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<uint32_t>> iter_active_bits(uint64_t word) {
    uint32_t tmp[64]{};
    size_t count_out = 0;
    const SynopStatus st = synop_dtype_iter_active_bits(word, tmp, 64u, &count_out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return std::vector<uint32_t>(tmp, tmp + count_out);
}

[[nodiscard]] inline Expected<float> surrogate_grad(
    std::string_view kind,
    float x,
    std::optional<float> alpha = std::nullopt,
    float threshold = 0.0f
) {
    const std::string kind_z(kind);
    float grad = 0.0f;
    const bool use_default_alpha = !alpha.has_value();
    const float alpha_val = alpha.has_value() ? *alpha : 0.0f;
    const SynopStatus st = synop_dtype_surrogate_grad(
        kind_z.c_str(),
        x,
        alpha_val,
        use_default_alpha,
        threshold,
        &grad
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return grad;
}

[[nodiscard]] inline Expected<float> compute_fp8_scale(
    float amax,
    std::string_view target_dtype,
    int32_t margin_exp2 = 0
) {
    const std::string dt_z(target_dtype);
    float scale = 0.0f;
    const SynopStatus st =
        synop_dtype_compute_fp8_scale(amax, dt_z.c_str(), margin_exp2, &scale);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return scale;
}

[[nodiscard]] inline Expected<SynopNvfp4TwoLevelScales> compute_nvfp4_two_level_scales(
    float tensor_amax,
    float block_amax
) noexcept {
    SynopNvfp4TwoLevelScales out{};
    const SynopStatus st =
        synop_dtype_compute_nvfp4_two_level_scales(tensor_amax, block_amax, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<float> reduce_amax_history(
    std::span<const float> history,
    std::string_view algo = "max",
    float ema_decay = 0.9f
) {
    const std::string algo_z(algo);
    float out_amax = 0.0f;
    const SynopStatus st = synop_dtype_reduce_amax_history(
        history.data(),
        history.size(),
        algo_z.c_str(),
        ema_decay,
        &out_amax
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out_amax;
}

[[nodiscard]] inline Expected<std::vector<uint8_t>> cast_dense_bytes(
    std::span<const uint8_t> src,
    std::string_view src_dtype,
    std::string_view dst_dtype
) {
    auto src_info = info(src_dtype);
    if (!src_info) {
        return src_info.error();
    }
    auto dst_info = info(dst_dtype);
    if (!dst_info) {
        return dst_info.error();
    }
    const size_t sb = static_cast<size_t>(src_info.value().byte_size);
    const size_t db = static_cast<size_t>(dst_info.value().byte_size);
    if (sb == 0 || (src.size() % sb) != 0) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "src byte length must be a multiple of src_dtype byte_size"
        );
    }
    const std::string src_z(src_dtype);
    const std::string dst_z(dst_dtype);
    std::vector<uint8_t> dst((src.size() / sb) * db, 0u);
    size_t actual_len = 0;
    const SynopStatus st = synop_dtype_cast_dense_bytes(
        src.data(),
        src.size(),
        src_z.c_str(),
        dst_z.c_str(),
        dst.data(),
        dst.size(),
        &actual_len
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    dst.resize(actual_len);
    return dst;
}

[[nodiscard]] inline Expected<std::vector<uint8_t>> encode_fp4_e2m1_x2(
    std::span<const float> src
) {
    if ((src.size() % 2u) != 0u) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "encode_fp4_e2m1_x2 requires even element count"
        );
    }
    std::vector<uint8_t> dst(src.size() / 2u, 0u);
    size_t actual = 0;
    const SynopStatus st =
        synop_dtype_encode_fp4_e2m1_x2(src.data(), src.size(), dst.data(), dst.size(), &actual);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    dst.resize(actual);
    return dst;
}

[[nodiscard]] inline Expected<std::vector<float>> decode_fp4_e2m1_x2(
    std::span<const uint8_t> src
) {
    std::vector<float> dst(src.size() * 2u, 0.0f);
    size_t actual = 0;
    const SynopStatus st =
        synop_dtype_decode_fp4_e2m1_x2(src.data(), src.size(), dst.data(), dst.size(), &actual);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    dst.resize(actual);
    return dst;
}

[[nodiscard]] inline Expected<SynopComplex128Pair> complex_mul_f64(
    double a_re,
    double a_im,
    double b_re,
    double b_im
) noexcept {
    SynopComplex128Pair out{};
    const SynopStatus st = synop_dtype_complex_mul_f64(a_re, a_im, b_re, b_im, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopComplex128Pair> read_dense_elem_c128(
    std::span<const uint8_t> buf,
    std::string_view dtype,
    size_t idx
) {
    const std::string dt_z(dtype);
    SynopComplex128Pair out{};
    const SynopStatus st =
        synop_dtype_read_dense_elem_c128(buf.data(), buf.size(), dt_z.c_str(), idx, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<uint8_t>> write_dense_elem_c128(
    std::string_view dtype,
    double re,
    double im
) {
    const std::string dt_z(dtype);
    uint8_t tmp[32]{};
    size_t written = 0;
    const SynopStatus st =
        synop_dtype_write_dense_elem_c128(dt_z.c_str(), re, im, tmp, sizeof(tmp), &written);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return std::vector<uint8_t>(tmp, tmp + written);
}

[[nodiscard]] inline Expected<float> finite_f32(float v) noexcept {
    float out = 0.0f;
    const SynopStatus st = synop_dtype_finite_f32(v, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<double> finite_f64(double v) noexcept {
    double out = 0.0;
    const SynopStatus st = synop_dtype_finite_f64(v, &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::array<uint32_t, 4>> philox4x32_block(
    uint32_t key0,
    uint32_t key1,
    uint32_t c0,
    uint32_t c1,
    uint32_t c2,
    uint32_t c3
) noexcept {
    std::array<uint32_t, 4> out{};
    const SynopStatus st =
        synop_dtype_philox4x32_block(key0, key1, c0, c1, c2, c3, out.data());
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

/// 8-byte move-only RAII wrapper around Rust's `SynopPhiloxRngHandle`.
/// Works identically under standard C++20 and `-fno-exceptions -fno-rtti`.
class PhiloxRng {
public:
    PhiloxRng() noexcept : handle_(nullptr) {}
    explicit PhiloxRng(SynopPhiloxRngHandle* raw) noexcept : handle_(raw) {}

    PhiloxRng(PhiloxRng&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    PhiloxRng& operator=(PhiloxRng&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    PhiloxRng(const PhiloxRng&) = delete;
    PhiloxRng& operator=(const PhiloxRng&) = delete;

    ~PhiloxRng() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_philox_rng_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopPhiloxRngHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopPhiloxRngHandle* raw_handle() const noexcept { return handle_; }

    static Expected<PhiloxRng> create(uint64_t seed, uint64_t domain) noexcept {
        SynopPhiloxRngHandle* raw = nullptr;
        const SynopStatus st = synop_philox_rng_new(seed, domain, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PhiloxRng(raw);
    }

    [[nodiscard]] Expected<PhiloxRng> fork(uint64_t sub_tag) const noexcept {
        SynopPhiloxRngHandle* raw = nullptr;
        const SynopStatus st = synop_philox_rng_fork(handle_, sub_tag, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PhiloxRng(raw);
    }

    [[nodiscard]] Expected<uint32_t> next_u32() noexcept {
        uint32_t out = 0;
        const SynopStatus st = synop_philox_rng_next_u32(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<uint64_t> next_u64() noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_philox_rng_next_u64(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<float> next_unit_f32() noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_philox_rng_next_unit_f32(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<float> next_open01_f32() noexcept {
        float out = 0.0f;
        const SynopStatus st = synop_philox_rng_next_open01_f32(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<double> next_unit_f64() noexcept {
        double out = 0.0;
        const SynopStatus st = synop_philox_rng_next_unit_f64(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<double> next_open01_f64() noexcept {
        double out = 0.0;
        const SynopStatus st = synop_philox_rng_next_open01_f64(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<double> next_rademacher_f64() noexcept {
        double out = 0.0;
        const SynopStatus st = synop_philox_rng_next_rademacher_f64(handle_, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<uint32_t> next_bounded_u32(uint32_t bound) noexcept {
        uint32_t out = 0;
        const SynopStatus st = synop_philox_rng_next_bounded_u32(handle_, bound, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<uint64_t> next_bounded_u64(uint64_t bound) noexcept {
        uint64_t out = 0;
        const SynopStatus st = synop_philox_rng_next_bounded_u64(handle_, bound, &out);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

    [[nodiscard]] Expected<void> next_uniform_f32_fill(std::span<float> dst) noexcept {
        const SynopStatus st =
            synop_philox_rng_next_uniform_f32_fill(handle_, dst.data(), dst.size());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<std::vector<float>> next_uniform_f32(size_t n) {
        std::vector<float> out(n, 0.0f);
        auto st = next_uniform_f32_fill(out);
        if (!st) {
            return st.error();
        }
        return out;
    }

    [[nodiscard]] Expected<void> next_normal_f32_fill(std::span<float> dst) noexcept {
        const SynopStatus st =
            synop_philox_rng_next_normal_f32_fill(handle_, dst.data(), dst.size());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<std::vector<float>> next_normal_f32(size_t n) {
        std::vector<float> out(n, 0.0f);
        auto st = next_normal_f32_fill(out);
        if (!st) {
            return st.error();
        }
        return out;
    }

    [[nodiscard]] Expected<std::vector<uint32_t>> shuffle_indices(size_t n) {
        std::vector<uint32_t> out(n, 0u);
        const SynopStatus st =
            synop_philox_rng_shuffle_indices(handle_, out.data(), out.size());
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopPhiloxRngHandle* handle_;
};

static_assert(
    sizeof(PhiloxRng) == sizeof(void*),
    "synop::dtype::PhiloxRng must be an 8-byte zero-overhead RAII handle"
);

[[nodiscard]] inline Expected<SynopRngDomains> rng_domains() noexcept {
    SynopRngDomains out{};
    const SynopStatus st = synop_dtype_rng_domains(&out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<SynopDTypeCodecCatalog> codec_catalog() noexcept {
    SynopDTypeCodecCatalog out{};
    const SynopStatus st = synop_dtype_codec_catalog(&out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

struct TurboQuantMseResult {
    std::vector<float> reconstructed;
    float vector_norm = 0.0f;
    size_t packed_bytes = 0;
};

struct TurboQuantProdResult {
    float inner_product = 0.0f;
    size_t packed_bytes = 0;
};

[[nodiscard]] inline Expected<TurboQuantMseResult> turboquant_mse_roundtrip(
    std::span<const float> input,
    uint8_t bits = 3,
    uint64_t seed = 42
) {
    TurboQuantMseResult res{};
    res.reconstructed.resize(input.size(), 0.0f);
    const SynopStatus st = synop_dtype_turboquant_mse_roundtrip_f32(
        input.data(),
        input.size(),
        bits,
        seed,
        res.reconstructed.data(),
        &res.vector_norm,
        &res.packed_bytes
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<TurboQuantProdResult> turboquant_prod_inner_product(
    std::span<const float> q,
    std::span<const float> k,
    uint8_t bits = 4,
    uint64_t seed = 42
) noexcept {
    if (q.size() != k.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "q and k must have identical length");
    }
    TurboQuantProdResult res{};
    const SynopStatus st = synop_dtype_turboquant_prod_inner_product_f32(
        q.data(),
        k.data(),
        q.size(),
        bits,
        seed,
        &res.inner_product,
        &res.packed_bytes
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

} // namespace synop::dtype
