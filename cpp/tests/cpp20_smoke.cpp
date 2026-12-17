#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "synop/synop.hpp"

int main() {
    // 1. Metadata & SSOT ABI parity
    assert(synop::abi_version() == SYNOP_SCHEMA_ABI_VERSION);
    assert(synop::core_op_count() == SYNOP_CORE_OP_COUNT);
    assert(!synop::version().empty());
    auto backends = synop::target_backends();
    assert(backends && backends.value().size() >= 4);

    // 2. Step 1 Domain scalars & DeviceAddr (NULL/NaN/Inf physically excluded)
    assert(synop::PositiveF32::try_new(1e-5f).has_value());
    assert(!synop::PositiveF32::try_new(0.0f).has_value());
    assert(!synop::PositiveF32::try_new(std::numeric_limits<float>::quiet_NaN()).has_value());
    assert(synop::UnitIntervalF32::try_new(0.25f).has_value());
    assert(!synop::UnitIntervalF32::try_new(1.25f).has_value());
    assert(synop::LogProbF32::try_new(-0.5f).has_value());
    assert(!synop::LogProbF32::try_new(0.1f).has_value());
    assert(!synop::DeviceAddr::try_new(0).has_value());
    assert(synop::DeviceAddr::try_new(4096).has_value());

    // 3. 8-byte move-only RAII Tensor + finite/mask-safe typestate pipeline
    assert(synop::numeric_status_clear().has_value());
    const float a_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b_data[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    const int64_t dims2x2[2] = {2, 2};

    auto a = synop::Tensor::from_f32_finite(a_data, dims2x2);
    auto b = synop::Tensor::from_f32_finite(b_data, dims2x2);
    assert(a && b);

    // Reject NaN at finite tensor construction
    const float nan_data[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
    const int64_t dims2[1] = {2};
    auto bad = synop::Tensor::from_f32_finite(nan_data, dims2);
    assert(!bad && bad.error().code == SYNOP_ERR_NON_FINITE);
    assert(synop::numeric_status_clear().has_value());

    // Zero-heap CRTP expression template: (a + b) * a
    auto expr_res = synop::expr::mul(
        synop::expr::add(synop::expr::ref(a.value()), synop::expr::ref(b.value())),
        synop::expr::ref(a.value())
    ).eval();
    assert(expr_res);
    auto ev = expr_res.value().to_vec_f32();
    assert(ev && ev.value().size() == 4);
    assert(std::fabs(ev.value()[0] - 6.0f) < 1e-5f);
    assert(std::fabs(ev.value()[1] - 16.0f) < 1e-5f);
    assert(std::fabs(ev.value()[2] - 30.0f) < 1e-5f);
    assert(std::fabs(ev.value()[3] - 48.0f) < 1e-5f);

    // Matmul
    auto mm = a.value().matmul(b.value());
    assert(mm);
    auto mmv = mm.value().to_vec_f32();
    assert(mmv && std::fabs(mmv.value()[0] - 19.0f) < 1e-4f);

    // Causal Mask (-Inf) -> softmax_mask_safe -> Finite probabilities
    auto cmask = synop::Tensor::causal_mask_f32(3);
    assert(cmask && cmask.value().assert_mask_safe().has_value());
    auto probs = cmask.value().softmax_mask_safe();
    assert(probs && probs.value().assert_finite().has_value());

    // 4. Zero-extra-pass VerifiedGrads clip & NaN rejection + 4B DeviceNumericStatus latch
    auto max_norm = synop::PositiveF32::try_new(1.0f);
    assert(max_norm);
    const float g_clean_data[2] = {3.0f, 4.0f};
    auto g_clean = synop::Tensor::from_f32_finite(g_clean_data, dims2);
    assert(g_clean);
    synop::Tensor* clean_ptrs[1] = {&g_clean.value()};
    auto clipped_norm = synop::clip_and_verify_grads(clean_ptrs, max_norm.value());
    assert(clipped_norm && std::fabs(clipped_norm.value() - 1.0f) < 1e-5f);

    auto g_nan = synop::Tensor::from_f32(nan_data, dims2);
    assert(g_nan);
    synop::Tensor* nan_ptrs[1] = {&g_nan.value()};
    auto rejected = synop::clip_and_verify_grads(nan_ptrs, max_norm.value());
    assert(!rejected && rejected.error().code == SYNOP_ERR_NON_FINITE);
    auto snap = synop::numeric_status_snapshot();
    assert(snap && snap.value().has_nan == 1);
    assert(synop::numeric_status_clear().has_value());

    // 5. Layer 6 universal RL (GRPO + OPD)
    const float pol[3] = {-0.5f, -0.4f, -0.6f};
    const float old[3] = {-0.55f, -0.42f, -0.58f};
    const float ref_lp[3] = {-0.52f, -0.41f, -0.59f};
    const float adv[3] = {1.0f, -0.5f, 0.25f};
    auto grpo = synop::rl::grpo_loss(pol, old, adv, ref_lp);
    assert(grpo && std::isfinite(grpo.value().total_loss));

    auto opd = synop::rl::opd_divergence_loss(pol, ref_lp);
    assert(opd && std::isfinite(opd.value()));

    // 6. Reinforced safety scalars, error APIs, F64/I64 tensors & 0B TypedTensor<State>
    auto f32_ok = synop::FiniteF32::try_new(-2.5f);
    assert(f32_ok && f32_ok.value().get() == -2.5f);
    assert(!synop::FiniteF32::try_new(std::numeric_limits<float>::quiet_NaN()));
    assert(synop::last_error_code() == SYNOP_ERR_NON_FINITE);
    synop::clear_last_error();
    assert(synop::last_error_code() == SYNOP_OK);

    auto f64_ok = synop::FiniteF64::try_new(3.141592653589793);
    assert(f64_ok && f64_ok.value().get() > 3.14);
    const double d_slice[2] = {1.0, -2.0};
    assert(synop::validate_f64_slice(d_slice).has_value());

    const int64_t vec2_dims[1] = {2};
    auto t_f64 = synop::Tensor::from_f64(d_slice, vec2_dims);
    assert(t_f64 && t_f64.value().dtype_tag().value() == 20u);
    auto v_f64 = t_f64.value().to_vec_f64();
    assert(v_f64 && v_f64.value().size() == 2 && v_f64.value()[1] == -2.0);

    const int64_t i_slice[2] = {11, -22};
    auto t_i64 = synop::Tensor::from_i64(i_slice, vec2_dims);
    assert(t_i64 && t_i64.value().dtype_tag().value() == 9u);
    auto v_i64 = t_i64.value().to_vec_i64();
    assert(v_i64 && v_i64.value().size() == 2 && v_i64.value()[1] == -22);

    // Zero-byte phantom typestate: Finite + MaskSafe -> MaskSafe -> softmax -> Finite
    const int64_t s2x2[2] = {2, 2};
    const float scores_raw[4] = {1.0f, 2.0f, 0.5f, 1.5f};
    auto t_fin = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores_raw, s2x2);
    auto t_cmask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    assert(t_fin && t_cmask);
    auto t_masked = t_fin.value().apply_additive_mask(t_cmask.value());
    assert(t_masked);
    auto t_probs = t_masked.value().softmax_mask_safe();
    auto t_lprobs = t_masked.value().log_softmax_mask_safe();
    assert(t_probs && t_lprobs);
    auto pv = t_probs.value().as_tensor().to_vec_f32();
    assert(pv && std::fabs(pv.value()[0] - 1.0f) < 1e-4f && std::fabs(pv.value()[1]) < 1e-4f);

#if defined(__EXCEPTIONS)
    const char* mode = "C++20 standard";
#else
    const char* mode = "C++20 -fno-exceptions -fno-rtti";
#endif
    std::printf("[%s smoke] PASS (sizeof(Tensor)=%zu, sizeof(ErrorInfo)=%zu)\n",
                mode, sizeof(synop::Tensor), sizeof(synop::ErrorInfo));
    return 0;
}
