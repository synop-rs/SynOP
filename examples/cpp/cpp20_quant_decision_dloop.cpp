/* SynOP Pure C++20 End-to-End Example (`-fno-exceptions -fno-rtti`, 8B RAII handles, `synop::Expected<T>`).
 * Zero external C/C++ libraries beyond C++20 STL + `libsynop_ffi`.
 *
 * Compile & run:
 *   CUDA_VISIBLE_DEVICES= g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti \
 *     -Icpp/include -Igenerated/include examples/cpp/cpp20_quant_decision_dloop.cpp \
 *     -Ltarget/release -Wl,-rpath,$PWD/target/release -lsynop_ffi \
 *     -o /tmp/synop_cpp20_quickstart && /tmp/synop_cpp20_quickstart
 */

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <vector>

#include "synop/synop.hpp"

namespace {

std::vector<float> fill_wave(size_t len, float seed, float bias = 0.0f, float scale = 0.5f) {
    std::vector<float> dst(len);
    for (size_t i = 0; i < len; ++i) {
        dst[i] = static_cast<float>(
            std::sin(static_cast<double>(i + 1u) * 0.37 + static_cast<double>(seed)) *
                static_cast<double>(scale) +
            static_cast<double>(bias)
        );
    }
    return dst;
}

int fail_err(const char* label, const synop::ErrorInfo& err) noexcept {
    const auto sv = err.message_view();
    std::fprintf(
        stderr,
        "ERROR [%s] status=%u: %.*s\n",
        label,
        static_cast<unsigned>(err.code),
        static_cast<int>(sv.size()),
        sv.data()
    );
    return 1;
}

#define TRY_OR_RETURN(var, label, expr)        \
    auto _res_##var = (expr);                  \
    if (!_res_##var) {                         \
        return fail_err((label), _res_##var.error()); \
    }                                          \
    auto var = std::move(_res_##var.value())

} // namespace

int main() {
    TRY_OR_RETURN(backends, "target_backends", synop::target_backends());
    const auto ver = synop::version();
    std::printf(
        "=== SynOP C++20 (-fno-exceptions -fno-rtti) Quickstart (version=%.*s, abi=0x%08x, coreOps=%u, backends=%zu) ===\n",
        static_cast<int>(ver.size()),
        ver.data(),
        static_cast<unsigned>(synop::abi_version()),
        static_cast<unsigned>(synop::core_op_count()),
        backends.size()
    );

    // 1. Zero-Cost Phantom Typestate: TypedTensor<FiniteState> + MaskSafeState Softmax
    {
        const std::array<float, 9> score_data{0.5f, 1.2f, -0.3f, 0.1f, 0.8f, 0.4f, -0.2f, 0.3f, 1.5f};
        const std::array<int64_t, 2> dims{3, 3};
        TRY_OR_RETURN(scores, "from_f32_finite", synop::TypedTensor<synop::FiniteState>::from_f32_finite(score_data, dims));
        TRY_OR_RETURN(mask, "causal_mask_f32", synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(3u));
        TRY_OR_RETURN(masked, "apply_additive_mask", scores.apply_additive_mask(mask));
        TRY_OR_RETURN(probs, "softmax_mask_safe", masked.softmax_mask_safe());
        TRY_OR_RETURN(p, "to_vec_f32(probs)", probs.as_tensor().to_vec_f32());
        std::printf(
            "1. TypedTensor<Finite>+MaskSafe causal softmax [3x3]: row0=[%.4f, %.4f, %.4f], row1=[%.4f, %.4f, %.4f]\n",
            p[0], p[1], p[2], p[3], p[4], p[5]
        );
    }

    // 2. Layer 1 FP8 E4M3 Quantization + Scaled Linear
    {
        std::array<float, 64> w_data{};
        std::array<float, 32> x_data{};
        for (size_t i = 0; i < w_data.size(); ++i) {
            w_data[i] = static_cast<float>(static_cast<int>(i % 11u) - 5) * 0.05f;
        }
        for (size_t i = 0; i < x_data.size(); ++i) {
            x_data[i] = static_cast<float>(static_cast<int>(i % 7u) - 3) * 0.1f;
        }
        const std::array<int64_t, 2> w_dims{2, 32};
        const std::array<int64_t, 2> x_dims{1, 32};
        TRY_OR_RETURN(w, "from_f32(w)", synop::Tensor::from_f32(w_data, w_dims));
        TRY_OR_RETURN(x, "from_f32(x)", synop::Tensor::from_f32(x_data, x_dims));
        TRY_OR_RETURN(q_fp8, "quantize_fp8_e4m3", synop::compute::quantize_fp8_e4m3(w, true));
        TRY_OR_RETURN(y_fp8, "fp8_scaled_linear", synop::compute::fp8_scaled_linear(x, q_fp8.w_fp8, q_fp8.scale, false, nullptr));
        TRY_OR_RETURN(y, "to_vec_f32(y_fp8)", y_fp8.to_vec_f32());
        std::printf("2. FP8 E4M3 ScaledLinear [1x32 -> 1x2]: [%.5f, %.5f]\n", y[0], y[1]);
    }

    // 3. Householder Gated DeltaProduct (n_h=3) + AdaLN-RMSNorm + Adaptive-Delta
    {
        const std::array<int64_t, 4> q_dims{1, 3, 2, 4};
        const std::array<int64_t, 5> k_dims{1, 3, 3, 2, 4};
        const std::array<int64_t, 5> v_dims{1, 3, 3, 4, 2};
        const std::array<int64_t, 3> a_dims{1, 3, 4};
        const std::array<int64_t, 4> b_dims{1, 3, 3, 4};
        const std::array<int64_t, 1> hv_dims{4};
        const std::array<int64_t, 4> st_dims{1, 4, 4, 2};
        const std::array<float, 4> alog_data{-2.0f, -1.5f, -2.2f, -1.8f};
        const std::array<float, 4> dt_data{-0.8f, -1.0f, -0.5f, -1.2f};

        TRY_OR_RETURN(q_t, "gdp_q", synop::Tensor::from_f32(fill_wave(24u, 1.1f), q_dims));
        TRY_OR_RETURN(k_t, "gdp_k", synop::Tensor::from_f32(fill_wave(72u, 2.3f), k_dims));
        TRY_OR_RETURN(v_t, "gdp_v", synop::Tensor::from_f32(fill_wave(72u, 3.7f), v_dims));
        TRY_OR_RETURN(a_t, "gdp_a", synop::Tensor::from_f32(fill_wave(12u, 4.9f, -2.5f, 0.25f), a_dims));
        TRY_OR_RETURN(b_t, "gdp_b", synop::Tensor::from_f32(fill_wave(36u, 5.5f, 1.0f, 0.4f), b_dims));
        TRY_OR_RETURN(alog_t, "gdp_alog", synop::Tensor::from_f32(alog_data, hv_dims));
        TRY_OR_RETURN(dt_t, "gdp_dt", synop::Tensor::from_f32(dt_data, hv_dims));
        TRY_OR_RETURN(gdp_state, "gdp_state", synop::Tensor::zeros(st_dims));
        TRY_OR_RETURN(
            gdp_out,
            "gated_deltaproduct_recurrence",
            synop::compute::gated_deltaproduct_recurrence(
                q_t, k_t, v_t, a_t, b_t, alog_t, dt_t, true, gdp_state
            )
        );
        TRY_OR_RETURN(gdp_vals, "to_vec_f32(gdp_out)", gdp_out.to_vec_f32());

        const std::array<float, 8> h_data{0.8f, -0.4f, 1.2f, 0.3f, -0.6f, 0.9f, 0.2f, -1.1f};
        const std::array<float, 4> nw_data{1.0f, 1.0f, 1.0f, 1.0f};
        const std::array<float, 4> sc_data{0.15f, -0.10f, 0.20f, 0.05f};
        const std::array<float, 4> sh_data{0.02f, -0.03f, 0.01f, 0.04f};
        const std::array<float, 2> gl_data{0.6f, -0.4f};
        const std::array<float, 4> al_data{0.2f, 0.4f, -0.1f, 0.3f};
        const std::array<int64_t, 2> d2x4{2, 4};
        const std::array<int64_t, 1> d4{4};
        const std::array<int64_t, 2> d2x1{2, 1};

        TRY_OR_RETURN(h_in, "h_in", synop::Tensor::from_f32(h_data, d2x4));
        TRY_OR_RETURN(norm_w, "norm_w", synop::Tensor::from_f32(nw_data, d4));
        TRY_OR_RETURN(scale_t, "scale_t", synop::Tensor::from_f32(sc_data, d4));
        TRY_OR_RETURN(shift_t, "shift_t", synop::Tensor::from_f32(sh_data, d4));
        TRY_OR_RETURN(normed, "adaln_rmsnorm", synop::compute::adaln_rmsnorm(h_in, norm_w, scale_t, shift_t, 1e-6f));
        TRY_OR_RETURN(gate_t, "gate_t", synop::Tensor::from_f32(gl_data, d2x1));
        TRY_OR_RETURN(alpha_t, "alpha_t", synop::Tensor::from_f32(al_data, d4));
        TRY_OR_RETURN(
            loop_state,
            "adaptive_delta_state_update",
            synop::compute::adaptive_delta_state_update(h_in, normed, gate_t, alpha_t)
        );
        TRY_OR_RETURN(loop_vals, "to_vec_f32(loop_state)", loop_state.to_vec_f32());
        std::printf(
            "3. GDP(n_h=3) out[0..2]=[%.4f, %.4f] | AdaLN+AdaptiveDelta[0..4]=[%.4f, %.4f, %.4f, %.4f]\n",
            gdp_vals[0], gdp_vals[1], loop_vals[0], loop_vals[1], loop_vals[2], loop_vals[3]
        );
    }

    // 4. NAVER DLoop Stage Confidence + Recurrent LastLoop KV Slots
    {
        const std::array<float, 3> dloop_probs{0.92f, 0.85f, 0.78f};
        TRY_OR_RETURN(
            c_sum,
            "dloop(sum)",
            synop::nn::dloop_stage_confidence(dloop_probs, synop::nn::DLoopConfidenceMetric::SumLogProb)
        );
        TRY_OR_RETURN(
            c_mean,
            "dloop(mean)",
            synop::nn::dloop_stage_confidence(dloop_probs, synop::nn::DLoopConfidenceMetric::MeanLogProb)
        );
        TRY_OR_RETURN(
            c_prod,
            "dloop(prod)",
            synop::nn::dloop_stage_confidence(dloop_probs, synop::nn::DLoopConfidenceMetric::ProductProb)
        );
        TRY_OR_RETURN(
            slots_per,
            "kv_slots(per_loop)",
            synop::serve::recurrent_kv_effective_slots(synop::serve::RecurrentKvCacheMode::PerLoop, 4u)
        );
        TRY_OR_RETURN(
            slots_last,
            "kv_slots(last_loop)",
            synop::serve::recurrent_kv_effective_slots(synop::serve::RecurrentKvCacheMode::LastLoop, 4u)
        );
        std::printf(
            "4. NAVER DLoop conf(sum=%.4f, mean=%.4f, prod=%.4f) | KV slots PerLoop=%zu -> LastLoop=%zu\n",
            c_sum, c_mean, c_prod, slots_per, slots_last
        );
    }

    // 5. Calibrated Decision Scoring & System-2 Escalation Gate
    {
        const std::array<double, 3> raw_scores{0.3, 2.4, -0.5};
        const std::array<double, 3> amb_probs{0.36, 0.34, 0.30};
        TRY_OR_RETURN(scored, "score_decision_candidates", synop::serve::score_decision_candidates(raw_scores, 1.0));
        TRY_OR_RETURN(gate_fast, "evaluate_escalation_gate(fast)", synop::serve::evaluate_escalation_gate(scored.probs, 0.75, 0.25, 0.60));
        TRY_OR_RETURN(gate_esc, "evaluate_escalation_gate(ambiguous)", synop::serve::evaluate_escalation_gate(amb_probs, 0.75, 0.25, 0.60));
        std::printf(
            "5. Calibrated Decision best=%llu conf=%.4f | fastAccept=%u, ambiguousFastAccept=%u\n",
            static_cast<unsigned long long>(scored.summary.best_index),
            scored.summary.confidence,
            static_cast<unsigned>(gate_fast.fast_accepted),
            static_cast<unsigned>(gate_esc.fast_accepted)
        );
    }

    // 6. Layer 6 RLCD Proper Scoring Loss + Elastic Depth Distillation (Ladder k <- k+1)
    {
        const std::array<double, 3> cand_logits{0.6, 1.4, -0.3};
        const std::array<double, 3> ref_logits{0.2, 0.5, 0.1};
        TRY_OR_RETURN(
            rlcd,
            "calibrated_decision_loss",
            synop::rl::calibrated_decision_loss(
                cand_logits, 1u, synop::rl::ProperScoringRule::Hybrid, ref_logits, 0.1, 1.0
            )
        );
        const std::array<double, 4> s_logits{0.6, 1.1, -0.2, 0.1};
        const std::array<double, 4> t_logits{0.4, 1.5, -0.3, 0.0};
        const std::array<double, 4> a_logits{0.2, 2.0, -0.4, -0.1};
        TRY_OR_RETURN(
            dd,
            "depth_distillation_step",
            synop::rl::depth_distillation_step(
                s_logits,
                t_logits,
                1u,
                2u,
                4u,
                1.25,
                synop::rl::DepthDistillationMode::Ladder,
                synop::rl::DepthDistillationDivergence::ForwardKl,
                1.0,
                0.25,
                0.05,
                a_logits,
                std::optional<size_t>{1u}
            )
        );
        std::printf(
            "6. RLCD loss=%.5f (kl=%.5f) | DepthDistill(1<-2) total=%.5f, selfSpecAccept=%.4f, top1Match=%u\n",
            rlcd.summary.total_loss,
            rlcd.summary.kl_anchor,
            dd.summary.total_loss,
            dd.summary.self_spec_accept_prob,
            static_cast<unsigned>(dd.summary.teacher_student_top1_match)
        );
    }

    // 7. SynOP Central Hub Transpiler
    {
        TRY_OR_RETURN(
            rule_json,
            "symbol_through_hub_json",
            synop::translate::symbol_through_hub_json("pytorch", "F.silu", "jax_flax_linen")
        );
        std::printf("7. Central Hub rewrite: %s\n", rule_json.c_str());
    }

    return 0;
}
