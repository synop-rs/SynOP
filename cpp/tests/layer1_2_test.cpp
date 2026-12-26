#include <cassert>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

#include "synop/synop.hpp"

int main() {
    // 1. Layer 1: synop-compute
    auto gen = synop::compute::Generator::create(42);
    assert(gen);
    const int64_t dims2x2[2] = {2, 2};
    auto r = gen.value().randn_f32(dims2x2);
    assert(r && r.value().assert_finite().has_value());

    const float a_d[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b_d[2] = {10.0f, 20.0f};
    const int64_t dims1x2[2] = {1, 2};
    auto a = synop::Tensor::from_f32_finite(a_d, dims2x2);
    auto b = synop::Tensor::from_f32_finite(b_d, dims1x2);
    assert(a && b);
    auto bcast = synop::compute::binary_broadcast(a.value(), b.value(), synop::compute::BinaryOp::Add);
    assert(bcast);
    auto bv = bcast.value().to_vec_f32();
    assert(bv && std::fabs(bv.value()[0] - 11.0f) < 1e-5f && std::fabs(bv.value()[3] - 24.0f) < 1e-5f);

    const float tgt_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto tgt = synop::Tensor::from_f32_finite(tgt_d, dims2x2);
    assert(tgt);
    auto mse = synop::compute::mse_loss_fwd_bwd(a.value(), tgt.value());
    assert(mse && std::isfinite(mse.value().loss) && mse.value().loss > 0.0f);

    auto ccat = synop::compute::kernel_catalog();
    assert(ccat && ccat.value().pub_use_symbol_count >= 331);

    // 1b. Newly promoted live compute ops (BF16 cast, gather, Lion fused step, randn, softmax_bwd)
    auto bf16_t = synop::compute::cast_f32_to_bf16(a.value());
    assert(bf16_t);
    auto back_f32 = synop::compute::cast_bf16_to_f32(bf16_t.value());
    assert(back_f32 && back_f32.value().to_vec_f32().value().size() == 4);

    const int64_t idx_dims[2] = {2, 1};
    const uint32_t idx_vals[2] = {1u, 0u};
    auto idx_t = synop::compute::tensor_from_u32(idx_vals, idx_dims);
    assert(idx_t);
    auto gath = synop::compute::gather_dim(a.value(), 1, idx_t.value());
    assert(gath && gath.value().numel().value() == 2);

    auto p_lion = a.value().clone();
    auto g_lion = synop::Tensor::ones(dims2x2);
    auto m_lion = synop::Tensor::zeros(dims2x2);
    assert(p_lion && g_lion && m_lion);
    assert(synop::compute::lion_fused_step(p_lion.value(), g_lion.value(), m_lion.value(), 0.01f).has_value());

    auto rnd = synop::compute::randn_tensor(dims2x2, nullptr, 123);
    assert(rnd && rnd.value().assert_finite().has_value());

    auto sm_y = a.value().softmax();
    assert(sm_y);
    auto sm_dx = synop::compute::softmax_bwd(g_lion.value(), sm_y.value());
    assert(sm_dx && sm_dx.value().assert_finite().has_value());

    // 1c. Newly added L1 FP8 / Fused Decode / GGUF / Group-INT4 C99 + C++20 ops (all 10)
    {
        // C99 physical NULL rejection across all 10 new compute symbols
        SynopTensorHandle* dummy_a = nullptr;
        SynopTensorHandle* dummy_b = nullptr;
        assert(synop_compute_quantize_fp8_e4m3(nullptr, true, &dummy_a, &dummy_b) == SYNOP_ERR_NULL_POINTER);
        assert(synop_compute_fp8_scaled_linear(nullptr, nullptr, nullptr, false, nullptr, &dummy_a) == SYNOP_ERR_NULL_POINTER);
        assert(synop_compute_fused_residual_rmsnorm(nullptr, nullptr, nullptr, 1e-6f, &dummy_a, &dummy_b) == SYNOP_ERR_NULL_POINTER);
        assert(synop_compute_fused_silu_mul(nullptr, nullptr, &dummy_a) == SYNOP_ERR_NULL_POINTER);
        assert(synop_compute_gguf_pack_q4_k(nullptr, &dummy_a) == SYNOP_ERR_NULL_POINTER);
        assert(synop_compute_gguf_pack_q8_0(nullptr, &dummy_a) == SYNOP_ERR_NULL_POINTER);
        assert(synop_compute_gguf_linear(nullptr, nullptr, 2, 256, SYNOP_GGUF_SCHEME_Q8_0, nullptr, &dummy_a) == SYNOP_ERR_NULL_POINTER);
        assert(synop_compute_group_int4_pack(nullptr, 64, false, &dummy_a, &dummy_b, nullptr) == SYNOP_ERR_NULL_POINTER);
        assert(synop_compute_group_int4_linear(nullptr, nullptr, nullptr, nullptr, 64, nullptr, &dummy_a) == SYNOP_ERR_NULL_POINTER);
        assert(synop_compute_gguf_dequantize(nullptr, 2, 256, SYNOP_GGUF_SCHEME_Q8_0, &dummy_a) == SYNOP_ERR_NULL_POINTER);

        constexpr size_t kM = 2;
        constexpr size_t kN = 4;
        constexpr size_t kK = 256;
        std::vector<float> x_vals(kM * kK);
        std::vector<float> w_vals(kN * kK);
        std::vector<float> bias_vals(kN);
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = 0.04f * static_cast<float>((static_cast<int>(i % 23)) - 11);
        }
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = 0.03f * static_cast<float>((static_cast<int>((i * 7) % 29)) - 14);
        }
        for (size_t j = 0; j < kN; ++j) {
            bias_vals[j] = 0.1f * static_cast<float>(j + 1);
        }

        const int64_t x_shape[2] = {static_cast<int64_t>(kM), static_cast<int64_t>(kK)};
        const int64_t w_shape[2] = {static_cast<int64_t>(kN), static_cast<int64_t>(kK)};
        const int64_t b_shape[1] = {static_cast<int64_t>(kN)};
        auto xt = synop::Tensor::from_f32_finite(x_vals, x_shape);
        auto wt = synop::Tensor::from_f32_finite(w_vals, w_shape);
        auto bt = synop::Tensor::from_f32_finite(bias_vals, b_shape);
        assert(xt && wt && bt);

        // Reference dense y_ref = x @ w^T + bias
        std::vector<float> y_ref(kM * kN, 0.0f);
        for (size_t m = 0; m < kM; ++m) {
            for (size_t n = 0; n < kN; ++n) {
                double acc = bias_vals[n];
                for (size_t k = 0; k < kK; ++k) {
                    acc += static_cast<double>(x_vals[m * kK + k]) *
                           static_cast<double>(w_vals[n * kK + k]);
                }
                y_ref[m * kN + n] = static_cast<float>(acc);
            }
        }

        // 1 & 2. FP8 E4M3 quantization + FP8 scaled linear (with bias & per-channel)
        auto qfp8 = synop::compute::quantize_fp8_e4m3(wt.value(), true);
        assert(qfp8);
        auto y_fp8 = synop::compute::fp8_scaled_linear(
            xt.value(), qfp8.value().w_fp8, qfp8.value().scale, false, &bt.value()
        );
        assert(y_fp8 && y_fp8.value().assert_finite().has_value());
        auto y_fp8_v = y_fp8.value().to_vec_f32();
        assert(y_fp8_v && y_fp8_v.value().size() == kM * kN);
        for (size_t i = 0; i < y_ref.size(); ++i) {
            assert(std::fabs(y_fp8_v.value()[i] - y_ref[i]) < 0.25f);
        }

        // 3. Fused Residual + RMSNorm exactness vs add + rmsnorm
        const int64_t g_shape[1] = {static_cast<int64_t>(kK)};
        std::vector<float> delta_vals(kM * kK, 0.05f);
        std::vector<float> gamma_vals(kK, 1.25f);
        auto delta_t = synop::Tensor::from_f32_finite(delta_vals, x_shape);
        auto gamma_t = synop::Tensor::from_f32_finite(gamma_vals, g_shape);
        assert(delta_t && gamma_t);
        auto fused_rn = synop::compute::fused_residual_rmsnorm(
            xt.value(), delta_t.value(), gamma_t.value(), 1e-6f
        );
        assert(fused_rn);
        auto ref_res = xt.value().add(delta_t.value());
        assert(ref_res);
        auto ref_rn = synop::compute::rmsnorm(ref_res.value(), gamma_t.value(), 1e-6f);
        assert(ref_rn);
        auto fr_v = fused_rn.value().residual.to_vec_f32();
        auto rr_v = ref_res.value().to_vec_f32();
        auto fn_v = fused_rn.value().normed.to_vec_f32();
        auto rn_v = ref_rn.value().y.to_vec_f32();
        assert(fr_v && rr_v && fn_v && rn_v);
        for (size_t i = 0; i < fr_v.value().size(); ++i) {
            assert(std::fabs(fr_v.value()[i] - rr_v.value()[i]) < 1e-5f);
            assert(std::fabs(fn_v.value()[i] - rn_v.value()[i]) < 1e-4f);
        }

        // 4. Fused SiLU-Mul exactness vs swiglu
        auto fused_sm = synop::compute::fused_silu_mul(xt.value(), delta_t.value());
        auto ref_sm = synop::compute::swiglu(xt.value(), delta_t.value());
        assert(fused_sm && ref_sm);
        auto fsm_v = fused_sm.value().to_vec_f32();
        auto rsm_v = ref_sm.value().to_vec_f32();
        assert(fsm_v && rsm_v && fsm_v.value().size() == rsm_v.value().size());
        for (size_t i = 0; i < fsm_v.value().size(); ++i) {
            assert(std::fabs(fsm_v.value()[i] - rsm_v.value()[i]) < 1e-5f);
        }

        // 5, 6, 7 & 10. GGUF Q4_K + Q8_0 pack, dequantize, and linear
        auto raw_q4k = synop::compute::gguf_pack_q4_k(wt.value());
        auto raw_q80 = synop::compute::gguf_pack_q8_0(wt.value());
        assert(raw_q4k && raw_q80);

        auto dq_q80 = synop::compute::gguf_dequantize(
            raw_q80.value(), kN, kK, synop::compute::GgufScheme::Q8_0
        );
        assert(dq_q80);
        auto dq_q80_v = dq_q80.value().to_vec_f32();
        assert(dq_q80_v && dq_q80_v.value().size() == w_vals.size());
        for (size_t i = 0; i < w_vals.size(); ++i) {
            assert(std::fabs(dq_q80_v.value()[i] - w_vals[i]) < 0.02f);
        }

        auto y_q80 = synop::compute::gguf_linear(
            xt.value(), raw_q80.value(), kN, kK, synop::compute::GgufScheme::Q8_0, &bt.value()
        );
        auto y_q4k = synop::compute::gguf_linear(
            xt.value(), raw_q4k.value(), kN, kK, synop::compute::GgufScheme::Q4_K, &bt.value()
        );
        assert(y_q80 && y_q4k);
        auto y_q80_v = y_q80.value().to_vec_f32();
        auto y_q4k_v = y_q4k.value().to_vec_f32();
        assert(y_q80_v && y_q4k_v);
        for (size_t i = 0; i < y_ref.size(); ++i) {
            assert(std::fabs(y_q80_v.value()[i] - y_ref[i]) < 0.05f);
            assert(std::fabs(y_q4k_v.value()[i] - y_ref[i]) < 0.30f);
        }

        // 8 & 9. Group-INT4 pack (asymmetric + symmetric) & fused linear
        auto gi4_asym = synop::compute::group_int4_pack(wt.value(), 64, false);
        assert(gi4_asym && gi4_asym.value().qzeros.has_value());
        auto y_gi4_asym = synop::compute::group_int4_linear(
            xt.value(),
            gi4_asym.value().qweight,
            gi4_asym.value().scales,
            64,
            &(*gi4_asym.value().qzeros),
            &bt.value()
        );
        assert(y_gi4_asym);
        auto y_gi4_asym_v = y_gi4_asym.value().to_vec_f32();
        assert(y_gi4_asym_v);
        for (size_t i = 0; i < y_ref.size(); ++i) {
            assert(std::fabs(y_gi4_asym_v.value()[i] - y_ref[i]) < 0.30f);
        }

        auto gi4_sym = synop::compute::group_int4_pack(wt.value(), 64, true);
        assert(gi4_sym && !gi4_sym.value().qzeros.has_value());
        auto y_gi4_sym = synop::compute::group_int4_linear(
            xt.value(),
            gi4_sym.value().qweight,
            gi4_sym.value().scales,
            64,
            nullptr,
            &bt.value()
        );
        assert(y_gi4_sym);
        auto y_gi4_sym_v = y_gi4_sym.value().to_vec_f32();
        assert(y_gi4_sym_v);
        for (size_t i = 0; i < y_ref.size(); ++i) {
            assert(std::fabs(y_gi4_sym_v.value()[i] - y_ref[i]) < 0.30f);
        }
    }

    // 1d. Householder Gated DeltaProduct (GDP n_h=3), AdaLN-RMSNorm & Adaptive-Delta State Update
    {
        SynopTensorHandle* dummy_out = nullptr;
        assert(
            synop_compute_gated_deltaproduct_recurrence(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, nullptr,
                &dummy_out
            ) == SYNOP_ERR_NULL_POINTER
        );
        assert(
            synop_compute_adaln_rmsnorm(nullptr, nullptr, nullptr, nullptr, 1e-6f, &dummy_out) ==
            SYNOP_ERR_NULL_POINTER
        );
        assert(
            synop_compute_adaptive_delta_state_update(
                nullptr, nullptr, nullptr, nullptr, &dummy_out
            ) == SYNOP_ERR_NULL_POINTER
        );

        // GDP recurrence with n_h=3 (B=1, S=2, n_h=3, H_k=1, H_v=2, D_k=2, D_v=2)
        constexpr int64_t kB = 1, kS = 2, kNh = 3, kHk = 1, kHv = 2, kDk = 2, kDv = 2;
        std::vector<float> q_d(static_cast<size_t>(kB * kS * kHk * kDk));
        std::vector<float> k_d(static_cast<size_t>(kB * kS * kNh * kHk * kDk));
        std::vector<float> v_d(static_cast<size_t>(kB * kS * kNh * kHv * kDv));
        std::vector<float> b_d(static_cast<size_t>(kB * kS * kNh * kHv));
        for (size_t i = 0; i < q_d.size(); ++i) q_d[i] = 0.25f * static_cast<float>(i + 1);
        for (size_t i = 0; i < k_d.size(); ++i) {
            k_d[i] = 0.15f * static_cast<float>(static_cast<int>(i % 7) - 3);
        }
        for (size_t i = 0; i < v_d.size(); ++i) {
            v_d[i] = 0.20f * static_cast<float>(static_cast<int>(i % 5) - 2);
        }
        for (size_t i = 0; i < b_d.size(); ++i) b_d[i] = -0.4f + 0.15f * static_cast<float>(i);
        const float a_gdp_d[4] = {0.1f, -0.2f, 0.3f, -0.1f};
        const float alog_d[2] = {-0.5f, -0.3f};
        const float dtb_d[2] = {0.05f, -0.05f};

        const int64_t q_dims[4] = {kB, kS, kHk, kDk};
        const int64_t k_dims[5] = {kB, kS, kNh, kHk, kDk};
        const int64_t v_dims[5] = {kB, kS, kNh, kHv, kDv};
        const int64_t a_dims[3] = {kB, kS, kHv};
        const int64_t b_dims[4] = {kB, kS, kNh, kHv};
        const int64_t hv_dims[1] = {kHv};
        const int64_t st_dims[4] = {kB, kHv, kDk, kDv};

        auto t_q = synop::Tensor::from_f32_finite(q_d, q_dims);
        auto t_k = synop::Tensor::from_f32_finite(k_d, k_dims);
        auto t_v = synop::Tensor::from_f32_finite(v_d, v_dims);
        auto t_a = synop::Tensor::from_f32_finite(a_gdp_d, a_dims);
        auto t_b = synop::Tensor::from_f32_finite(b_d, b_dims);
        auto t_alog = synop::Tensor::from_f32_finite(alog_d, hv_dims);
        auto t_dtb = synop::Tensor::from_f32_finite(dtb_d, hv_dims);
        auto st_pos = synop::Tensor::zeros(st_dims);
        auto st_neg = synop::Tensor::zeros(st_dims);
        assert(t_q && t_k && t_v && t_a && t_b && t_alog && t_dtb && st_pos && st_neg);

        auto gdp_pos = synop::compute::gated_deltaproduct_recurrence(
            t_q.value(), t_k.value(), t_v.value(), t_a.value(), t_b.value(), t_alog.value(),
            t_dtb.value(), false, st_pos.value()
        );
        auto gdp_neg = synop::compute::gated_deltaproduct_recurrence(
            t_q.value(), t_k.value(), t_v.value(), t_a.value(), t_b.value(), t_alog.value(),
            t_dtb.value(), true, st_neg.value()
        );
        assert(gdp_pos && gdp_neg);
        auto y_pos_v = gdp_pos.value().to_vec_f32();
        auto y_neg_v = gdp_neg.value().to_vec_f32();
        auto s_pos_v = st_pos.value().to_vec_f32();
        assert(y_pos_v && y_neg_v && s_pos_v);
        assert(y_pos_v.value().size() == static_cast<size_t>(kB * kS * kHv * kDv));
        bool state_changed = false;
        for (float sv : s_pos_v.value()) {
            assert(std::isfinite(sv));
            if (std::fabs(sv) > 1e-6f) state_changed = true;
        }
        assert(state_changed);
        bool eigval_diff = false;
        for (size_t i = 0; i < y_pos_v.value().size(); ++i) {
            assert(std::isfinite(y_pos_v.value()[i]) && std::isfinite(y_neg_v.value()[i]));
            if (std::fabs(y_pos_v.value()[i] - y_neg_v.value()[i]) > 1e-5f) eigval_diff = true;
        }
        assert(eigval_diff);

        // AdaLN-RMSNorm: identity (scale=0, shift=0) matches rmsnorm; nonzero matches formula
        const int64_t adaln_dims[2] = {2, 4};
        const int64_t d4_dims[1] = {4};
        const float ax_d[8] = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, 1.5f, -0.5f, 2.5f};
        const float aw_d[4] = {1.0f, 0.5f, 1.5f, 2.0f};
        const float az_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float asc_d[4] = {0.2f, -0.1f, 0.5f, 0.0f};
        const float ash_d[4] = {0.1f, -0.2f, 0.3f, -0.4f};
        auto t_ax = synop::Tensor::from_f32_finite(ax_d, adaln_dims);
        auto t_aw = synop::Tensor::from_f32_finite(aw_d, d4_dims);
        auto t_az = synop::Tensor::from_f32_finite(az_d, d4_dims);
        auto t_asc = synop::Tensor::from_f32_finite(asc_d, d4_dims);
        auto t_ash = synop::Tensor::from_f32_finite(ash_d, d4_dims);
        assert(t_ax && t_aw && t_az && t_asc && t_ash);

        auto y_rms = synop::compute::rmsnorm(t_ax.value(), t_aw.value(), 1e-6f);
        auto y_adaln_id = synop::compute::adaln_rmsnorm(
            t_ax.value(), t_aw.value(), t_az.value(), t_az.value(), 1e-6f
        );
        auto y_adaln_mod = synop::compute::adaln_rmsnorm(
            t_ax.value(), t_aw.value(), t_asc.value(), t_ash.value(), 1e-6f
        );
        assert(y_rms && y_adaln_id && y_adaln_mod);
        auto v_rms = y_rms.value().y.to_vec_f32();
        auto v_id = y_adaln_id.value().to_vec_f32();
        auto v_mod = y_adaln_mod.value().to_vec_f32();
        assert(v_rms && v_id && v_mod);
        for (size_t i = 0; i < 8; ++i) {
            assert(std::fabs(v_rms.value()[i] - v_id.value()[i]) < 1e-6f);
            const float expected = v_rms.value()[i] * (1.0f + asc_d[i % 4]) + ash_d[i % 4];
            assert(std::fabs(v_mod.value()[i] - expected) < 1e-5f);
        }

        // Adaptive-Delta state update exact formula check
        const int64_t ad_dims[2] = {2, 3};
        const int64_t gate_dims[2] = {2, 1};
        const int64_t alpha_dims[1] = {3};
        const float st_d[6] = {1.0f, -0.5f, 2.0f, 0.25f, -1.0f, 0.75f};
        const float prop_d[6] = {3.0f, 1.5f, -2.0f, 2.25f, 1.0f, -0.25f};
        const float gate_d[2] = {0.0f, 1.0f};
        const float alpha_d[3] = {0.5f, -0.25f, 1.2f};
        auto t_st = synop::Tensor::from_f32_finite(st_d, ad_dims);
        auto t_prop = synop::Tensor::from_f32_finite(prop_d, ad_dims);
        auto t_gate = synop::Tensor::from_f32_finite(gate_d, gate_dims);
        auto t_alpha = synop::Tensor::from_f32_finite(alpha_d, alpha_dims);
        assert(t_st && t_prop && t_gate && t_alpha);

        auto ad_out = synop::compute::adaptive_delta_state_update(
            t_st.value(), t_prop.value(), t_gate.value(), t_alpha.value()
        );
        assert(ad_out);
        auto ad_v = ad_out.value().to_vec_f32();
        assert(ad_v && ad_v.value().size() == 6);
        for (size_t row = 0; row < 2; ++row) {
            const float sig = 1.0f / (1.0f + std::exp(-gate_d[row]));
            for (size_t col = 0; col < 3; ++col) {
                const size_t idx = row * 3 + col;
                const float sp = std::log(1.0f + std::exp(alpha_d[col]));
                const float expected = st_d[idx] + sig * sp * (prop_d[idx] - st_d[idx]);
                assert(std::fabs(ad_v.value()[idx] - expected) < 1e-5f);
            }
        }
    }

    // 1c. Multimodal Frontier Ops (Radial, SVG2, SageAttention, TDT Loss/Decode, FAST DCT)
    {
        // Null-pointer & invalid-argument checks via raw C99 ABI
        SynopTensorHandle* null_out = nullptr;
        float dummy_dens = 0.0f;
        assert(
            synop_radial_spatiotemporal_attn(
                nullptr, nullptr, nullptr, 2, 4, 2, 0u, &null_out, &dummy_dens
            ) == SYNOP_ERR_NULL_POINTER
        );
        assert(
            synop_svg2_semantic_block_sparse_attn(
                nullptr, nullptr, nullptr, 2, 1, 2, 0u, &null_out, &dummy_dens
            ) == SYNOP_ERR_NULL_POINTER
        );
        assert(
            synop_sage_smooth_quant_attn(nullptr, nullptr, nullptr, 4, 0u, &null_out) ==
            SYNOP_ERR_NULL_POINTER
        );
        float dummy_loss = 0.0f;
        const size_t dummy_durs[3] = {0, 1, 2};
        assert(
            synop_tdt_transducer_forward_loss(
                nullptr, nullptr, nullptr, 0, nullptr, nullptr, 1, dummy_durs, 3, 0u, &dummy_loss
            ) == SYNOP_ERR_NULL_POINTER
        );
        size_t dummy_dec_len = 0;
        assert(
            synop_tdt_greedy_decode(
                nullptr, nullptr, dummy_durs, 3, 0u, 2, nullptr, nullptr, 4, &dummy_dec_len, nullptr
            ) == SYNOP_ERR_NULL_POINTER
        );
        assert(
            synop_fast_dct_action_encode(nullptr, 10.0f, &null_out, nullptr) ==
            SYNOP_ERR_NULL_POINTER
        );
        assert(synop_fast_dct_action_decode(nullptr, 10.0f, &null_out) == SYNOP_ERR_NULL_POINTER);

        // Attention suite: B=1, H_q=4, H_kv=2, N=16 (frames=4, sp=4), D=8
        const size_t b_sz = 1, h_q = 4, h_kv = 2, frames = 4, sp = 4, n_tok = frames * sp, hd = 8;
        std::vector<float> q_buf(b_sz * h_q * n_tok * hd);
        std::vector<float> k_buf(b_sz * h_kv * n_tok * hd);
        std::vector<float> v_buf(b_sz * h_kv * n_tok * hd);
        for (size_t i = 0; i < q_buf.size(); ++i) {
            q_buf[i] = std::sin(static_cast<float>(i + 1) * 0.37f);
        }
        for (size_t i = 0; i < k_buf.size(); ++i) {
            k_buf[i] = std::cos(static_cast<float>(i + 1) * 0.29f);
            v_buf[i] = std::sin(static_cast<float>(i + 3) * 0.19f);
        }
        const int64_t q_dims[4] = {1, 4, 16, 8};
        const int64_t kv_dims[4] = {1, 2, 16, 8};
        auto tq = synop::Tensor::from_f32_finite(q_buf, q_dims);
        auto tk = synop::Tensor::from_f32_finite(k_buf, kv_dims);
        auto tv = synop::Tensor::from_f32_finite(v_buf, kv_dims);
        assert(tq && tk && tv);

        auto sdpa_ref = synop::compute::sdpa(tq.value(), tk.value(), tv.value(), false);
        assert(sdpa_ref);
        auto sdpa_v = sdpa_ref.value().output.to_vec_f32();
        assert(sdpa_v);

        // 1) Radial spatiotemporal attention: exact single-frame dense match + multi-frame causal sparse
        auto rad_dense =
            synop::compute::radial_spatiotemporal_attn(tq.value(), tk.value(), tv.value(), 1, n_tok, n_tok, false);
        assert(rad_dense);
        assert(std::fabs(rad_dense.value().active_density - 1.0f) < 1e-6f);
        auto rad_dense_v = rad_dense.value().output.to_vec_f32();
        assert(rad_dense_v && rad_dense_v.value().size() == sdpa_v.value().size());
        for (size_t i = 0; i < sdpa_v.value().size(); ++i) {
            assert(std::fabs(rad_dense_v.value()[i] - sdpa_v.value()[i]) < 1e-5f);
        }

        auto rad_sparse =
            synop::compute::radial_spatiotemporal_attn(tq.value(), tk.value(), tv.value(), frames, sp, 2, true);
        assert(rad_sparse);
        assert(rad_sparse.value().active_density > 0.0f && rad_sparse.value().active_density < 1.0f);
        assert(rad_sparse.value().output.assert_finite().has_value());

        // 2) SVG2 semantic block-sparse attention: exact dense match when top_k == num_clusters
        auto svg_dense =
            synop::compute::svg2_semantic_block_sparse_attn(tq.value(), tk.value(), tv.value(), 4, 4, 3, false);
        assert(svg_dense);
        assert(std::fabs(svg_dense.value().active_density - 1.0f) < 1e-6f);
        auto svg_v = svg_dense.value().output.to_vec_f32();
        assert(svg_v);
        for (size_t i = 0; i < sdpa_v.value().size(); ++i) {
            assert(std::fabs(svg_v.value()[i] - sdpa_v.value()[i]) < 1e-5f);
        }
        auto svg_sparse =
            synop::compute::svg2_semantic_block_sparse_attn(tq.value(), tk.value(), tv.value(), 4, 2, 3, true);
        assert(svg_sparse && svg_sparse.value().output.assert_finite().has_value());

        // 3) SageAttention smooth-quant INT8 attention
        auto sage = synop::compute::sage_smooth_quant_attn(tq.value(), tk.value(), tv.value(), 4, false);
        assert(sage);
        auto sage_v = sage.value().to_vec_f32();
        assert(sage_v);
        for (size_t i = 0; i < sdpa_v.value().size(); ++i) {
            assert(std::fabs(sage_v.value()[i] - sdpa_v.value()[i]) < 0.05f);
        }

        // 4) TDT Transducer forward loss
        const int64_t tdt_tok_dims[4] = {1, 4, 3, 4};
        const int64_t tdt_dur_dims[4] = {1, 4, 3, 3};
        std::vector<float> tdt_tok_buf(4 * 3 * 4, 0.1f);
        std::vector<float> tdt_dur_buf(4 * 3 * 3, 0.2f);
        auto t_tdt_tok = synop::Tensor::from_f32_finite(tdt_tok_buf, tdt_tok_dims);
        auto t_tdt_dur = synop::Tensor::from_f32_finite(tdt_dur_buf, tdt_dur_dims);
        assert(t_tdt_tok && t_tdt_dur);
        const uint32_t tdt_targets[2] = {1u, 2u};
        const size_t tdt_tgt_lens[1] = {2};
        const size_t tdt_in_lens[1] = {4};
        auto tdt_loss = synop::compute::tdt_transducer_forward_loss(
            t_tdt_tok.value(), t_tdt_dur.value(), tdt_targets, tdt_tgt_lens, tdt_in_lens, dummy_durs, 0u
        );
        assert(tdt_loss && std::isfinite(tdt_loss.value()) && tdt_loss.value() > 0.0f);

        // 5) TDT greedy decode with multi-frame skipping
        const int64_t dec_tok_dims[2] = {4, 4};
        const int64_t dec_dur_dims[2] = {4, 3};
        std::vector<float> dec_tok_buf(16, -10.0f);
        std::vector<float> dec_dur_buf(12, -10.0f);
        dec_tok_buf[0 * 4 + 2] = 10.0f;
        dec_dur_buf[0 * 3 + 2] = 10.0f; // dur=2 -> skips frame 1
        dec_tok_buf[2 * 4 + 0] = 10.0f; // blank
        dec_dur_buf[2 * 3 + 2] = 10.0f; // dur=2 -> skips frame 3
        auto t_dec_tok = synop::Tensor::from_f32_finite(dec_tok_buf, dec_tok_dims);
        auto t_dec_dur = synop::Tensor::from_f32_finite(dec_dur_buf, dec_dur_dims);
        assert(t_dec_tok && t_dec_dur);
        auto dec = synop::compute::tdt_greedy_decode(t_dec_tok.value(), t_dec_dur.value(), dummy_durs, 0u, 4);
        assert(dec);
        assert(dec.value().tokens.size() == 1 && dec.value().tokens[0] == 2u);
        assert(dec.value().timestamps.size() == 1 && dec.value().timestamps[0] == 0);
        assert(dec.value().frames_skipped == 2);

        // 6-7) FAST DCT action encode & decode round-trip
        const int64_t act_dims[3] = {2, 8, 4};
        std::vector<float> act_buf(2 * 8 * 4);
        for (size_t i = 0; i < act_buf.size(); ++i) {
            act_buf[i] = std::sin(static_cast<float>(i) * 0.23f);
        }
        auto t_act = synop::Tensor::from_f32_finite(act_buf, act_dims);
        assert(t_act);
        auto enc = synop::compute::fast_dct_action_encode(t_act.value(), 100.0f);
        assert(enc);
        auto i32_toks = synop::compute::tensor_to_vec_i32(enc.value().tokens_i32);
        assert(i32_toks && i32_toks.value().size() == act_buf.size());

        auto dec_exact = synop::compute::fast_dct_action_decode(enc.value().coeffs_f32, 1.0f);
        auto dec_quant = synop::compute::fast_dct_action_decode(enc.value().tokens_i32, 100.0f);
        assert(dec_exact && dec_quant);
        auto rec_exact = dec_exact.value().to_vec_f32();
        auto rec_quant = dec_quant.value().to_vec_f32();
        assert(rec_exact && rec_quant);
        for (size_t i = 0; i < act_buf.size(); ++i) {
            assert(std::fabs(rec_exact.value()[i] - act_buf[i]) < 1e-5f);
            assert(std::fabs(rec_quant.value()[i] - act_buf[i]) < 0.02f);
        }
        // Invalid scale rejected
        auto bad_enc = synop::compute::fast_dct_action_encode(t_act.value(), 0.0f);
        assert(!bad_enc && bad_enc.error().code == SYNOP_ERR_INVALID_ARG);
    }

    // 1d. CuTe Swizzle, Composable EVT Matmul & SubCubic-LLM (arXiv:2612.40290)
    {
        // 1) CuTe SwizzleAtom exact involution & invalid-param guard
        auto bad_swz = synop::compute::cute_swizzle_offset(3u, 3u, 2u, 19u);
        assert(!bad_swz && bad_swz.error().code == SYNOP_ERR_INVALID_ARG);
        for (size_t off = 0; off < 128; ++off) {
            auto s1 = synop::compute::cute_swizzle_offset(3u, 3u, 3u, off);
            assert(s1);
            auto s2 = synop::compute::cute_swizzle_offset(3u, 3u, 3u, s1.value());
            assert(s2 && s2.value() == off);
        }

        // 2) SubCubic plan selection (Cubic, SW1, SW2 + FP8 BF16 preservation)
        auto p_cubic = synop::compute::subcubic_select_plan(64, 512, 512);
        assert(p_cubic && p_cubic.value().recursion_mode == 0u && p_cubic.value().sub_gemm_count == 1u);
        assert(std::fabs(p_cubic.value().theoretical_flop_ratio - 1.0) < 1e-12);

        auto p_sw1 = synop::compute::subcubic_select_plan(512, 1024, 512);
        assert(p_sw1 && p_sw1.value().recursion_mode == 1u && p_sw1.value().sub_gemm_count == 7u);
        assert(p_sw1.value().k1_kernel_count == 1u && p_sw1.value().k4_kernel_count == 6u);
        assert(std::fabs(p_sw1.value().theoretical_flop_ratio - 0.875) < 1e-12);

        auto fp8_cfg = synop::compute::default_subcubic_config();
        fp8_cfg.precision_mode = SYNOP_SUBCUBIC_PRECISION_FP8_E4M3_BF16_OUT;
        fp8_cfg.enable_permutation = 1u;
        auto p_sw2 = synop::compute::subcubic_select_plan(2048, 2048, 2048, fp8_cfg);
        assert(p_sw2 && p_sw2.value().recursion_mode == 2u && p_sw2.value().sub_gemm_count == 49u);
        assert(p_sw2.value().k1_kernel_count == 8u && p_sw2.value().k4_kernel_count == 48u);
        assert(std::fabs(p_sw2.value().theoretical_flop_ratio - 0.765625) < 1e-12);
        assert(p_sw2.value().preserves_bf16_output == 1u);

        auto bad_plan = synop::compute::subcubic_select_plan(0, 64, 64);
        assert(!bad_plan && bad_plan.error().code == SYNOP_ERR_INVALID_ARG);

        // 3) EVT Matmul: alpha * AB + beta * residual + bias -> SiLU, plus SwiGluInterleaved
        const size_t em = 15, ek = 13, en = 12;
        std::vector<float> ea(em * ek), eb(ek * en), ebias(en), eres(em * en);
        for (size_t i = 0; i < ea.size(); ++i) ea[i] = 0.25f * std::sin(static_cast<float>(i) * 0.31f);
        for (size_t i = 0; i < eb.size(); ++i) eb[i] = 0.25f * std::cos(static_cast<float>(i) * 0.19f);
        for (size_t i = 0; i < ebias.size(); ++i) ebias[i] = 0.1f * static_cast<float>(i) - 0.5f;
        for (size_t i = 0; i < eres.size(); ++i) eres[i] = 0.2f * std::sin(static_cast<float>(i) * 0.13f);

        const int64_t dims_ea[2] = {static_cast<int64_t>(em), static_cast<int64_t>(ek)};
        const int64_t dims_eb[2] = {static_cast<int64_t>(ek), static_cast<int64_t>(en)};
        const int64_t dims_ebias[1] = {static_cast<int64_t>(en)};
        const int64_t dims_eres[2] = {static_cast<int64_t>(em), static_cast<int64_t>(en)};

        auto tea = synop::Tensor::from_f32_finite(ea, dims_ea);
        auto teb = synop::Tensor::from_f32_finite(eb, dims_eb);
        auto tebias = synop::Tensor::from_f32_finite(ebias, dims_ebias);
        auto teres = synop::Tensor::from_f32_finite(eres, dims_eres);
        assert(tea && teb && tebias && teres);

        auto ref_mm = tea.value().matmul(teb.value(), false);
        assert(ref_mm);
        auto ref_mm_v = ref_mm.value().to_vec_f32();
        assert(ref_mm_v);

        auto evt_silu = synop::compute::evt_matmul(
            tea.value(), teb.value(), false, &tebias.value(), &teres.value(),
            0.75f, 1.25f, synop::compute::EvtActivationKind::Silu, false
        );
        assert(evt_silu);
        auto evt_silu_v = evt_silu.value().to_vec_f32();
        assert(evt_silu_v && evt_silu_v.value().size() == em * en);
        for (size_t i = 0; i < em; ++i) {
            for (size_t j = 0; j < en; ++j) {
                const size_t idx = i * en + j;
                const float x = 0.75f * ref_mm_v.value()[idx] + 1.25f * eres[idx] + ebias[j];
                const float want = x / (1.0f + std::exp(-x));
                assert(std::fabs(evt_silu_v.value()[idx] - want) < 1e-5f);
            }
        }

        auto evt_sw = synop::compute::evt_matmul(
            tea.value(), teb.value(), false, nullptr, nullptr,
            1.0f, 0.0f, synop::compute::EvtActivationKind::SwiGluInterleaved, false
        );
        assert(evt_sw);
        auto evt_sw_v = evt_sw.value().to_vec_f32();
        assert(evt_sw_v && evt_sw_v.value().size() == em * (en / 2));
        for (size_t i = 0; i < em; ++i) {
            for (size_t j = 0; j < en / 2; ++j) {
                const float up = ref_mm_v.value()[i * en + 2 * j];
                const float gate = ref_mm_v.value()[i * en + 2 * j + 1];
                const float want = (gate / (1.0f + std::exp(-gate))) * up;
                assert(std::fabs(evt_sw_v.value()[i * (en / 2) + j] - want) < 1e-5f);
            }
        }

        // 4) SubCubic Matmul (SW1 + SW2 with permutation) exact FP32 parity
        auto sw1_cfg = synop::compute::default_subcubic_config();
        sw1_cfg.recursion_mode = SYNOP_SUBCUBIC_RECURSION_SW1;
        sw1_cfg.enable_permutation = 1u;
        auto sc1 = synop::compute::subcubic_matmul(tea.value(), teb.value(), sw1_cfg);
        assert(sc1);
        auto sc1_v = sc1.value().to_vec_f32();
        assert(sc1_v);
        for (size_t i = 0; i < ref_mm_v.value().size(); ++i) {
            assert(std::fabs(sc1_v.value()[i] - ref_mm_v.value()[i]) < 1e-4f);
        }

        auto sw2_cfg = sw1_cfg;
        sw2_cfg.recursion_mode = SYNOP_SUBCUBIC_RECURSION_SW2;
        auto sc2 = synop::compute::subcubic_matmul(tea.value(), teb.value(), sw2_cfg);
        assert(sc2);
        auto sc2_v = sc2.value().to_vec_f32();
        assert(sc2_v);
        for (size_t i = 0; i < ref_mm_v.value().size(); ++i) {
            assert(std::fabs(sc2_v.value()[i] - ref_mm_v.value()[i]) < 1e-4f);
        }

        // 5) SubCubic Fused SwiGLU parity vs silu(x @ w_gate) * (x @ w_up)
        const size_t d_ff = 9;
        std::vector<float> wup(ek * d_ff), wgate(ek * d_ff);
        for (size_t i = 0; i < wup.size(); ++i) {
            wup[i] = 0.3f * std::sin(static_cast<float>(i) * 0.27f);
            wgate[i] = 0.3f * std::cos(static_cast<float>(i) * 0.37f);
        }
        const int64_t dims_w[2] = {static_cast<int64_t>(ek), static_cast<int64_t>(d_ff)};
        auto t_wup = synop::Tensor::from_f32_finite(wup, dims_w);
        auto t_wgate = synop::Tensor::from_f32_finite(wgate, dims_w);
        assert(t_wup && t_wgate);

        auto fused = synop::compute::subcubic_matmul_swiglu_fused(
            tea.value(), t_wup.value(), t_wgate.value(), sw1_cfg
        );
        assert(fused);
        auto fused_v = fused.value().to_vec_f32();
        assert(fused_v && fused_v.value().size() == em * d_ff);

        auto ref_up = tea.value().matmul(t_wup.value(), false);
        auto ref_gate = tea.value().matmul(t_wgate.value(), false);
        assert(ref_up && ref_gate);
        auto ref_up_v = ref_up.value().to_vec_f32();
        auto ref_gate_v = ref_gate.value().to_vec_f32();
        assert(ref_up_v && ref_gate_v);
        for (size_t i = 0; i < em * d_ff; ++i) {
            const float g = ref_gate_v.value()[i];
            const float want = (g / (1.0f + std::exp(-g))) * ref_up_v.value()[i];
            assert(std::fabs(fused_v.value()[i] - want) < 1e-4f);
        }
    }

    // 2. Layer 1.5: synop-dist
    const uint32_t mshape[1] = {2};
    const std::string_view mnames[1] = {"tp"};
    auto mesh = synop::dist::DeviceMesh::create(mshape, mnames);
    assert(mesh && mesh.value().world_size().value() == 2);
    auto p_shard = synop::dist::Placement::shard(0);
    assert(p_shard);
    const float f8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const int64_t dims4x2[2] = {4, 2};
    auto full = synop::Tensor::from_f32_finite(f8, dims4x2);
    assert(full);
    const synop::dist::Placement* pl_ptrs[1] = {&p_shard.value()};
    auto dt = synop::dist::DTensor::distribute(mesh.value(), full.value(), pl_ptrs);
    assert(dt && dt.value().shard_count().value() == 2);

    auto dcat = synop::dist::runtime_catalog();
    assert(dcat && dcat.value().pub_use_symbol_count >= 53);

    // 3. Layer 1/2: synop-graph
    auto tracer = synop::graph::GraphTracer::create();
    assert(tracer);
    const int64_t dims2x4[2] = {2, 4};
    auto gx = tracer.value().input(dims2x4);
    assert(gx);
    auto gy = tracer.value().add(gx.value(), gx.value());
    assert(gy);
    auto gz = tracer.value().relu(gy.value());
    assert(gz);
    const uint32_t outs[1] = {gz.value()};
    auto ir = tracer.value().finish(outs);
    assert(ir && ir.value().num_nodes().value() >= 2);
    auto opt = ir.value().optimize();
    assert(opt);
    auto jit = synop::graph::TieredJitEngine::create(ir.value());
    assert(jit);
    const float j_in[8] = {1, -2, 3, -4, 0.5f, 0.5f, -1, 2};
    const std::span<const float> j_inputs[1] = {j_in};
    auto j_out = jit.value().run_f32(j_inputs, 8);
    assert(j_out && j_out.value().size() == 8 && std::fabs(j_out.value()[0] - 2.0f) < 1e-5f);
    assert(std::fabs(j_out.value()[1]) < 1e-5f);

    auto gcat = synop::graph::compiler_catalog();
    assert(gcat && gcat.value().pub_use_symbol_count == 59);

    // 4. Layer 2: synop-tensor (linalg / sparse / spatial)
    const float spd_d[4] = {4.0f, 1.0f, 1.0f, 3.0f};
    auto spd = synop::Tensor::from_f32_finite(spd_d, dims2x2);
    assert(spd);
    auto chol = synop::linalg::cholesky(spd.value());
    assert(chol);
    auto det = synop::linalg::det(spd.value());
    assert(det && std::fabs(det.value() - 11.0f) < 1e-3f);

    auto csr = synop::sparse::CsrMatrix::from_dense(spd.value());
    assert(csr && csr.value().nnz().value() == 4);
    auto spmm = csr.value().spmm(a.value());
    assert(spmm && spmm.value().assert_finite().has_value());

    auto tcat = synop::linalg::backend_catalog();
    assert(tcat && tcat.value().pub_use_symbol_count == 45);

    // 5. Layer 2: synop-io (Safetensors + GGUF + DataLoader samplers)
    const std::string_view st_names[1] = {"w"};
    const synop::Tensor* st_ptrs[1] = {&spd.value()};
    auto st_bytes = synop::io::serialize_safetensors(st_names, st_ptrs);
    assert(st_bytes && !st_bytes.value().empty());
    auto bundle = synop::io::deserialize_safetensors(st_bytes.value());
    assert(bundle && bundle.value().len().value() == 1);
    auto loaded_w = bundle.value().get_tensor("w");
    assert(loaded_w && loaded_w.value().numel().value() == 4);

    auto gw = synop::io::GgufWriter::create();
    assert(gw);
    assert(gw.value().add_meta_str("general.architecture", "llama").has_value());
    assert(gw.value().add_dense_tensor("blk.0.w", spd.value()).has_value());
    auto gbytes = gw.value().finish_bytes();
    assert(gbytes && !gbytes.value().empty());
    auto gfile = synop::io::GgufFile::parse(gbytes.value());
    assert(gfile && gfile.value().version().value() == 3 && gfile.value().tensor_count().value() == 1);

    auto icat = synop::io::format_catalog();
    assert(icat && icat.value().pub_use_symbol_count == 29);

    std::printf(
        "[C++20 Stage 2 Layer 1 & 2 test] PASS (compute=%u, dist=%u, graph=%u, tensor=%u, io=%u)\n",
        ccat.value().pub_use_symbol_count,
        dcat.value().pub_use_symbol_count,
        gcat.value().pub_use_symbol_count,
        tcat.value().pub_use_symbol_count,
        icat.value().pub_use_symbol_count
    );
    return 0;
}
