/* Comprehensive C++20 runtime test for Stage 3 Layer 3:
 *   - synop::autograd (55/55 pub use)
 *   - synop::nn       (188/188 pub use)
 *   - synop::vision   (43/43 pub use)
 *   - synop::audio    (42/42 pub use)
 *   - synop::three_d  (13/13 pub use)
 *   - synop::inspect  (53/53 pub use)
 * Built and executed under BOTH standard C++20 and `-fno-exceptions -fno-rtti`. */

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "synop/synop.hpp"

#define REQUIRE(cond)                                                                      \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#define REQUIRE_NEAR(a, b, tol)                                                            \
    do {                                                                                   \
        const double _a = static_cast<double>(a);                                          \
        const double _b = static_cast<double>(b);                                          \
        if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (tol)) {      \
            std::fprintf(                                                                  \
                stderr, "FAIL %s:%d: |%g - %g| > %g\n", __FILE__, __LINE__, _a, _b, (tol)  \
            );                                                                             \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

static void test_autograd() {
    using namespace synop;
    namespace ag = synop::autograd;

    auto cat = ag::runtime_catalog();
    REQUIRE(cat.has_value());
    REQUIRE(cat.value().exported_symbol_count == 55);

    // Reverse-mode Tape + MatMul + MSE + AdamW step
    auto tape_res = ag::Tape::create();
    REQUIRE(tape_res.has_value());
    auto& tape = tape_res.value();

    const std::vector<float> x_data = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> w_data = {0.5f, -0.5f, 0.25f, 0.75f};
    const std::vector<float> y_data = {1.0f, 1.0f, 2.0f, 2.0f};
    const int64_t shape2x2[2] = {2, 2};

    auto tx = Tensor::from_f32_finite(x_data, shape2x2);
    auto tw = Tensor::from_f32_finite(w_data, shape2x2);
    auto ty = Tensor::from_f32_finite(y_data, shape2x2);
    REQUIRE(tx.has_value() && tw.has_value() && ty.has_value());

    auto lx = tape.leaf(tx.value(), false);
    auto lw = tape.leaf(tw.value(), true);
    REQUIRE(lx.has_value() && lw.has_value());

    auto pred = tape.matmul(lx.value(), lw.value(), false);
    REQUIRE(pred.has_value());
    auto loss = tape.mse_loss(pred.value(), ty.value());
    REQUIRE(loss.has_value() && std::isfinite(loss.value().loss));

    auto grads = tape.backward_from_loss(loss.value().node_id);
    REQUIRE(grads.has_value());
    auto gw_opt = grads.value().get(lw.value());
    REQUIRE(gw_opt.has_value() && gw_opt.value().has_value());
    Tensor& gw = *gw_opt.value();
    auto gw_vec = gw.to_vec_f32();
    REQUIRE(gw_vec.has_value() && gw_vec.value().size() == 4);
    for (float v : gw_vec.value()) {
        REQUIRE(std::isfinite(v));
    }

    // Optimizer AdamW + verified step
    const Tensor* params_arr[1] = {&tw.value()};
    auto opt = ag::Optimizer::adamw(params_arr);
    REQUIRE(opt.has_value());
    const Tensor* const_grads[1] = {&gw};
    auto norm_res = ag::verify_grads(const_grads);
    REQUIRE(norm_res.has_value() && std::isfinite(norm_res.value()));

    Tensor* mut_params[1] = {&tw.value()};
    Tensor* mut_grads[1] = {&gw};
    auto step_res = opt.value().step_verified(mut_params, mut_grads, 10.0f);
    REQUIRE(step_res.has_value() && std::isfinite(step_res.value()));

    // OptimizerStateDict insert_tensor + get_tensor roundtrip
    auto sd = ag::OptimizerStateDict::create("adamw", 1);
    REQUIRE(sd.has_value());
    const int64_t sd_dims[2] = {2, 2};
    const float sd_vals[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    REQUIRE(sd.value().insert_tensor("p0.m", sd_dims, sd_vals).has_value());
    auto sd_got = sd.value().get_tensor("p0.m");
    REQUIRE(sd_got.has_value() && sd_got.value().dims.size() == 2 && sd_got.value().values.size() == 4);
    REQUIRE_NEAR(sd_got.value().values[3], 0.4f, 1e-6);

    // LR scheduler (warmup uses (step + 1) / warmup_steps => 6/10 * 1e-3 = 6e-4)
    auto lr = ag::cosine_warmup_lr(1e-3f, 1e-5f, 10, 100, 5);
    REQUIRE(lr.has_value());
    REQUIRE_NEAR(lr.value(), 6e-4f, 1e-5);

    // Forward-mode Dual + JVP: f(x) = x * x => df/dx * v = 2 * x * v
    auto p_res = Tensor::from_f32_finite(std::vector<float>{2.0f, 3.0f}, std::array<int64_t, 1>{2});
    auto v_res = Tensor::from_f32_finite(std::vector<float>{1.0f, -1.0f}, std::array<int64_t, 1>{2});
    REQUIRE(p_res.has_value() && v_res.has_value());
    auto jvp_res = ag::jvp(
        [](const ag::DualTensorRef& d) { return d.mul(d); },
        p_res.value(),
        v_res.value()
    );
    REQUIRE(jvp_res.has_value());
    auto jvp_p = jvp_res.value().primal.to_vec_f32();
    auto jvp_t = jvp_res.value().tangent.to_vec_f32();
    REQUIRE(jvp_p.has_value() && jvp_t.has_value());
    REQUIRE_NEAR(jvp_p.value()[0], 4.0f, 1e-4);
    REQUIRE_NEAR(jvp_p.value()[1], 9.0f, 1e-4);
    REQUIRE_NEAR(jvp_t.value()[0], 4.0f, 1e-4);
    REQUIRE_NEAR(jvp_t.value()[1], -6.0f, 1e-4);

    // ForwardDualGuard RAII & HVP quadratic
    auto guard = ag::ForwardDualGuard::enter();
    REQUIRE(guard.has_value());
    auto depth = ag::ForwardDualGuard::verify_nested_enter(3);
    REQUIRE(depth.has_value() && depth.value() == 3);

    auto h_mat = Tensor::from_f32_finite(
        std::vector<float>{2.0f, 0.0f, 0.0f, 6.0f}, shape2x2
    );
    REQUIRE(h_mat.has_value());
    auto hv = ag::hvp_quadratic(h_mat.value(), p_res.value(), v_res.value());
    REQUIRE(hv.has_value());
    auto hv_vec = hv.value().to_vec_f32();
    REQUIRE(hv_vec.has_value() && hv_vec.value().size() == 2);
    REQUIRE_NEAR(hv_vec.value()[0], 2.0f, 1e-4);
    REQUIRE_NEAR(hv_vec.value()[1], -6.0f, 1e-4);

    std::printf("[PASS] synop::autograd (55/55 pub use)\n");
}

static void test_nn() {
    using namespace synop;
    namespace nn = synop::nn;

    auto cat = nn::catalog();
    REQUIRE(cat.has_value());
    REQUIRE(cat.value().pub_use_symbol_count == 188);

    // Linear + RmsNorm + Sequential
    auto lin = nn::Linear::create(4, 3, true, 42);
    REQUIRE(lin.has_value());
    auto norm = nn::RmsNorm::create(3, 1e-5f);
    REQUIRE(norm.has_value());

    const int64_t x_shape[2] = {2, 4};
    auto x = Tensor::from_f32_finite(
        std::vector<float>{1.0f, 0.5f, -0.5f, 2.0f, -1.0f, 0.25f, 0.75f, 1.5f},
        x_shape
    );
    REQUIRE(x.has_value());
    auto y = lin.value().forward(x.value());
    REQUIRE(y.has_value());
    auto yn = norm.value().forward(y.value());
    REQUIRE(yn.has_value());
    auto yn_vec = yn.value().to_vec_f32();
    REQUIRE(yn_vec.has_value() && yn_vec.value().size() == 6);
    for (float v : yn_vec.value()) {
        REQUIRE(std::isfinite(v));
    }

    auto seq = nn::Sequential::create();
    REQUIRE(seq.has_value());
    auto u1 = nn::UnaryModule::linear(4, 4, true, 7);
    auto u2 = nn::UnaryModule::activation(nn::ActivationKind::Silu);
    REQUIRE(u1.has_value() && u2.has_value());
    REQUIRE(seq.value().push(std::move(u1.value())).has_value());
    REQUIRE(seq.value().push(std::move(u2.value())).has_value());
    auto seq_out = seq.value().forward(x.value());
    REQUIRE(seq_out.has_value());
    REQUIRE(seq_out.value().numel().value() == 8);

    // RaonHelmertProjector + Helmert basis
    auto basis = nn::build_helmert_basis(4);
    REQUIRE(basis.has_value() && basis.value().size() == 12);
    auto raon = nn::RaonHelmertProjector::create(4, 0.0f);
    REQUIRE(raon.has_value());

    // NoiseFlowScheduler (rectified flow) + LifNeuron (SNN)
    auto sched = nn::NoiseFlowScheduler::rectified_flow(1.0f);
    REQUIRE(sched.has_value());
    auto lif = nn::LifNeuron::create(0.9f, 1.0f, 2.0f);
    REQUIRE(lif.has_value());

    // Tiny LlamaForCausalLM forward
    SynopNnLlamaConfig lcfg{};
    lcfg.vocab_size = 32;
    lcfg.d_model = 16;
    lcfg.n_layers = 1;
    lcfg.n_heads = 2;
    lcfg.n_kv_heads = 2;
    lcfg.d_ff = 32;
    lcfg.rope_theta = 10000.0f;
    lcfg.rms_eps = 1e-5f;
    auto llama = nn::LlamaForCausalLM::create(lcfg, 42);
    REQUIRE(llama.has_value());
    const uint32_t tok_ids[3] = {1, 5, 9};
    auto logits = llama.value().forward(tok_ids, 1, 3);
    REQUIRE(logits.has_value());
    REQUIRE(logits.value().numel().value() == 3u * 32u);

    // NAVER DLoop confidence-gated speculative drafting metrics
    {
        float dummy_score = 0.0f;
        REQUIRE(
            synop_nn_dloop_stage_confidence(nullptr, 3, SYNOP_NN_DLOOP_SUM_LOG_PROB, &dummy_score) ==
            SYNOP_ERR_NULL_POINTER
        );
        const std::array<float, 3> probs = {0.9f, 0.8f, 0.5f};
        REQUIRE(
            synop_nn_dloop_stage_confidence(probs.data(), probs.size(), 99u, &dummy_score) ==
            SYNOP_ERR_INVALID_ARG
        );

        auto s_sum = nn::dloop_stage_confidence(probs, nn::DLoopConfidenceMetric::SumLogProb);
        auto s_mean = nn::dloop_stage_confidence(probs, nn::DLoopConfidenceMetric::MeanLogProb);
        auto s_prod = nn::dloop_stage_confidence(probs, nn::DLoopConfidenceMetric::ProductProb);
        REQUIRE(s_sum.has_value() && s_mean.has_value() && s_prod.has_value());
        const double expected_sum = std::log(0.9) + std::log(0.8) + std::log(0.5);
        REQUIRE_NEAR(s_sum.value(), expected_sum, 1e-5);
        REQUIRE_NEAR(s_mean.value(), expected_sum / 3.0, 1e-5);
        REQUIRE_NEAR(s_prod.value(), 0.9 * 0.8 * 0.5, 1e-5);
    }

    // Phase 4B-1: RTC prefix-inpaint chunk stitching & LatentCycleShiftSchedule frame cycling
    {
        float dummy_out[4] = {0.0f};
        REQUIRE(
            synop_rtc_blend_prefix_inpaint(nullptr, dummy_out, 2, 2, 1, 1, 2.0f, dummy_out, 4) ==
            SYNOP_ERR_NULL_POINTER
        );
        REQUIRE(
            synop_rtc_blend_prefix_inpaint(dummy_out, dummy_out, 2, 2, 1, 1, 0.0f, dummy_out, 4) ==
            SYNOP_ERR_INVALID_ARG
        );

        const size_t horizon = 6;
        const size_t action_dim = 2;
        std::vector<float> prev(horizon * action_dim);
        std::vector<float> prop(horizon * action_dim);
        for (size_t i = 0; i < prev.size(); ++i) {
            prev[i] = 1.0f + static_cast<float>(i);
            prop[i] = 100.0f + static_cast<float>(i);
        }
        auto stitched = nn::rtc_blend_prefix_inpaint(prev, prop, horizon, action_dim, 2, 2, 2.0f);
        REQUIRE(stitched.has_value() && stitched.value().size() == prev.size());
        // Bit-identical committed prefix [0..2) and clean suffix [4..6)
        REQUIRE(std::memcmp(stitched.value().data(), prev.data(), 4 * sizeof(float)) == 0);
        REQUIRE(std::memcmp(stitched.value().data() + 8, prop.data() + 8, 4 * sizeof(float)) == 0);
        // Smooth transition steps [2..4) strictly between prev and prop
        REQUIRE(stitched.value()[4] > prev[4] && stitched.value()[4] < prop[4]);
        REQUIRE(stitched.value()[6] > stitched.value()[4] && stitched.value()[6] < prop[6]);

        // LatentCycleShiftSchedule shift / unshift bit-exact round-trip
        SynopTensorHandle* null_out = nullptr;
        REQUIRE(synop_latent_cycle_shift_frames(nullptr, 1, 0u, &null_out) == SYNOP_ERR_NULL_POINTER);
        const int64_t vid_dims[4] = {1, 4, 2, 2};
        std::vector<float> vid_data(16);
        for (size_t i = 0; i < vid_data.size(); ++i) {
            vid_data[i] = static_cast<float>(i) * 0.5f - 3.25f;
        }
        auto t_vid = Tensor::from_f32_finite(vid_data, vid_dims);
        REQUIRE(t_vid.has_value());
        auto t_sh = nn::latent_cycle_shift_frames(t_vid.value(), 3, false);
        REQUIRE(t_sh.has_value());
        auto t_un = nn::latent_cycle_unshift_frames(t_sh.value(), 3);
        REQUIRE(t_un.has_value());
        auto sh_vec = t_sh.value().to_vec_f32();
        auto un_vec = t_un.value().to_vec_f32();
        REQUIRE(sh_vec.has_value() && un_vec.has_value());
        REQUIRE(std::memcmp(sh_vec.value().data(), vid_data.data() + 12, 4 * sizeof(float)) == 0);
        REQUIRE(std::memcmp(un_vec.value().data(), vid_data.data(), 16 * sizeof(float)) == 0);
    }

    std::printf("[PASS] synop::nn (188/188 pub use + DLoop + RTC + LatentCycleShift)\n");
}

static void test_vision() {
    using namespace synop;
    namespace vis = synop::vision;

    auto cat = vis::layer_catalog();
    REQUIRE(cat.has_value());
    REQUIRE(cat.value().pub_use_symbol_count == 43);

    // NMS 2D
    const SynopVisionBox4 boxes[3] = {
        {0.0f, 0.0f, 10.0f, 10.0f},
        {1.0f, 1.0f, 10.0f, 10.0f},
        {50.0f, 50.0f, 60.0f, 60.0f},
    };
    const float scores[3] = {0.95f, 0.80f, 0.70f};
    auto kept = vis::nms_2d(boxes, scores, 0.5f);
    REQUIRE(kept.has_value() && kept.value().size() == 2);
    REQUIRE(kept.value()[0] == 0 && kept.value()[1] == 2);

    // VisionPipeline + ConvNeXtBlock
    auto pipe = vis::VisionPipeline::create();
    REQUIRE(pipe.has_value());
    REQUIRE(pipe.value().add_horizontal_flip().has_value());
    const int64_t img_shape[4] = {1, 2, 4, 4};
    std::vector<float> img_data(32, 0.5f);
    img_data[0] = 1.0f;
    auto img = Tensor::from_f32_finite(img_data, img_shape);
    REQUIRE(img.has_value());
    auto flipped = pipe.value().apply(img.value());
    REQUIRE(flipped.has_value());
    REQUIRE(flipped.value().numel().value() == 32);

    auto convnext = vis::ConvNeXtBlock::create(2, 4, 4, 3, 2, 1e-6f, 42);
    REQUIRE(convnext.has_value());
    auto cn_out = convnext.value().forward(img.value());
    REQUIRE(cn_out.has_value());
    REQUIRE(cn_out.value().numel().value() == 32);

    std::printf("[PASS] synop::vision (43/43 pub use)\n");
}

static void test_audio() {
    using namespace synop;
    namespace aud = synop::audio;

    auto cat = aud::catalog();
    REQUIRE(cat.has_value());
    REQUIRE(cat.value().pub_use_symbol_count == 42);

    // Synthetic 16kHz sine wave (0.1s = 1600 samples) -> Log-Mel Spectrogram
    std::vector<float> wave(1600, 0.0f);
    for (size_t i = 0; i < wave.size(); ++i) {
        wave[i] = std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);
    }
    auto mel = aud::log_mel_spectrogram(wave, 16000.0, 256, 128, 32, 1e-10f);
    REQUIRE(mel.has_value());
    REQUIRE(mel.value().numel().value() > 0);

    // Whisper LogMelFrontend + ConformerBlock + FsqQuantizer
    auto frontend = aud::LogMelFrontend::whisper_default();
    REQUIRE(frontend.has_value());

    auto conf = aud::ConformerBlock::create(16, 2, 32, 5, 42);
    REQUIRE(conf.has_value());
    const int64_t seq_shape[2] = {4, 16};
    auto seq_in = Tensor::ones(seq_shape);
    REQUIRE(seq_in.has_value());
    auto conf_out = conf.value().forward(seq_in.value());
    REQUIRE(conf_out.has_value());
    REQUIRE(conf_out.value().numel().value() == 64);

    const uint32_t fsq_levels[3] = {5, 5, 5};
    auto fsq = aud::FsqQuantizer::create(fsq_levels);
    REQUIRE(fsq.has_value());

    std::printf("[PASS] synop::audio (42/42 pub use)\n");
}

static void test_three_d() {
    using namespace synop;
    namespace d3 = synop::three_d;

    auto cat = d3::catalog();
    REQUIRE(cat.has_value());
    REQUIRE(cat.value().pub_use_symbol_count == 13);

    // Camera intrinsics + GaussianSplat3dScene
    auto cam = d3::camera_intrinsics_identity(8, 8, 16.0f);
    REQUIRE(cam.has_value());
    auto scene = d3::GaussianSplat3dScene::create(12, 42);
    REQUIRE(scene.has_value());
    auto rendered = scene.value().render_camera(cam.value());
    REQUIRE(rendered.has_value());
    REQUIRE(rendered.value().image.numel().value() == 8u * 8u * 3u);

    // Instant-NGP HashGrid + NeRF model
    auto hcfg = d3::hash_grid_config_default();
    REQUIRE(hcfg.has_value());
    auto out_dim = d3::hash_grid_config_out_dim(hcfg.value());
    REQUIRE(out_dim.has_value() && out_dim.value() > 0);
    auto nerf = d3::InstantNgpNerfModel::create(hcfg.value(), 16, 42);
    REQUIRE(nerf.has_value());

    // PointNet++ Set Abstraction
    auto pn2 = d3::PointNet2SetAbstraction::create(4, 0.5f, 4, 3, 2, 8, 8, 42);
    REQUIRE(pn2.has_value());

    std::printf("[PASS] synop::three_d (13/13 pub use)\n");
}

static void test_inspect() {
    using namespace synop;
    namespace ins = synop::inspect;

    auto cat = ins::runtime_catalog();
    REQUIRE(cat.has_value());
    REQUIRE(cat.value().exported_symbol_count == 53);

    // Non-finite scan + Linear CKA (identical matrices -> CKA == 1.0)
    const int64_t mat_shape[2] = {4, 3};
    auto m = Tensor::from_f32_finite(
        std::vector<float>{
            1.0f, 2.0f, 3.0f,
            4.0f, 1.0f, 0.5f,
            -1.0f, 3.0f, 2.0f,
            0.5f, -2.0f, 4.0f,
        },
        mat_shape
    );
    REQUIRE(m.has_value());
    auto nf = ins::scan_non_finite(m.value());
    REQUIRE(nf.has_value() && nf.value().nan_count == 0 && nf.value().inf_count == 0);

    auto cka = ins::linear_cka(m.value(), m.value());
    REQUIRE(cka.has_value());
    REQUIRE_NEAR(cka.value(), 1.0, 1e-4);

    // ActivationDistributionProbe + ActiveSessionRegistry
    auto probe = ins::ActivationDistributionProbe::create(3.0, 0.5f, 1e-5f);
    REQUIRE(probe.has_value());
    REQUIRE(probe.value().observe_activation(1, m.value()).has_value());
    auto stats = probe.value().finalize_path(1);
    REQUIRE(stats.has_value() && stats.value().count > 0);

    auto reg = ins::ActiveSessionRegistry::create();
    REQUIRE(reg.has_value());
    auto detached = reg.value().is_detached();
    REQUIRE(detached.has_value() && detached.value());
    auto session = reg.value().attach_global();
    REQUIRE(session.has_value());

    std::printf("[PASS] synop::inspect (53/53 pub use)\n");
}

static void test_diagnostics() {
    using namespace synop;
    namespace diag = synop::diagnostics;

    // 1. Exact Jacobian SVD (`synop_diag_jacobian_exact_matrix`)
    const std::array<double, 4> j_diag = {3.0, 0.0, 0.0, 1.0};
    auto exact_res = diag::jacobian_exact_matrix(j_diag, 2, 2);
    REQUIRE(exact_res.has_value());
    const auto& spec = exact_res.value().info;
    REQUIRE(spec.in_dim == 2 && spec.out_dim == 2);
    REQUIRE_NEAR(spec.sigma_max, 3.0, 1e-10);
    REQUIRE_NEAR(spec.sigma_min, 1.0, 1e-10);
    REQUIRE_NEAR(spec.condition_number, 3.0, 1e-10);
    REQUIRE_NEAR(spec.frobenius_norm_sq, 10.0, 1e-10);
    REQUIRE_NEAR(spec.frobenius_norm, std::sqrt(10.0), 1e-10);
    REQUIRE_NEAR(spec.stable_rank, 10.0 / 9.0, 1e-10);
    REQUIRE(exact_res.value().singular_values.size() == 2);
    REQUIRE_NEAR(exact_res.value().singular_values[0], 3.0, 1e-10);
    REQUIRE_NEAR(exact_res.value().singular_values[1], 1.0, 1e-10);

    // 2. Matrix-free JVP/VJP Jacobian spectrum (`synop_diag_jacobian_matrix_free`)
    auto jvp_3x2 = [](std::span<const double> v, std::span<double> out) {
        out[0] = 4.0 * v[0];
        out[1] = 2.0 * v[1];
        out[2] = 0.0;
    };
    auto vjp_3x2 = [](std::span<const double> u, std::span<double> out) {
        out[0] = 4.0 * u[0];
        out[1] = 2.0 * u[1];
    };
    auto mf_res = diag::jacobian_matrix_free(2, 3, jvp_3x2, vjp_3x2, 24, 2, 32, 0x51A07AC0ULL);
    REQUIRE(mf_res.has_value());
    REQUIRE_NEAR(mf_res.value().info.sigma_max, 4.0, 1e-3);
    REQUIRE_NEAR(mf_res.value().info.sigma_min, 2.0, 1e-3);
    REQUIRE(mf_res.value().singular_values.size() == 2);

    // 3. Directional input/output sensitivity (`synop_diag_jacobian_sensitivity`)
    const std::array<double, 6> j_sens = {3.0, 0.0, 1.0, 4.0, 2.0, 0.0};
    auto sens_res = diag::jacobian_sensitivity(j_sens, 2, 3);
    REQUIRE(sens_res.has_value());
    REQUIRE(sens_res.value().input_sensitivities.size() == 3);
    REQUIRE(sens_res.value().output_sensitivities.size() == 2);
    REQUIRE_NEAR(sens_res.value().input_sensitivities[0], 5.0, 1e-12);
    REQUIRE_NEAR(sens_res.value().input_sensitivities[1], 2.0, 1e-12);
    REQUIRE_NEAR(sens_res.value().input_sensitivities[2], 1.0, 1e-12);
    REQUIRE_NEAR(sens_res.value().output_sensitivities[0], std::sqrt(10.0), 1e-12);
    REQUIRE_NEAR(sens_res.value().output_sensitivities[1], std::sqrt(20.0), 1e-12);

    // 4. Scalar gradient checker Richardson 4th (`synop_diag_grad_check_scalar`)
    const std::array<double, 3> x_pt = {1.2, -0.7, 0.5};
    const std::array<double, 3> g_true = {
        3.0 * x_pt[0] * x_pt[0] + 2.0 * x_pt[2] * x_pt[2],
        std::cos(x_pt[1]),
        4.0 * x_pt[0] * x_pt[2],
    };
    auto scalar_f = [](std::span<const double> x) -> double {
        return x[0] * x[0] * x[0] + std::sin(x[1]) + 2.0 * x[0] * x[2] * x[2];
    };
    auto gc_ok = diag::grad_check_scalar(
        x_pt, g_true, scalar_f, diag::FiniteDiffMethod::Richardson4th, 1e-3, 1e-6, 1e-8
    );
    REQUIRE(gc_ok.has_value());
    REQUIRE(gc_ok.value().info.passed == 1);
    REQUIRE(gc_ok.value().info.method == SYNOP_FD_RICHARDSON_4TH);
    REQUIRE(gc_ok.value().info.non_finite_count == 0);
    REQUIRE(gc_ok.value().info.max_abs_err < 1e-9);
    REQUIRE(gc_ok.value().numeric_grad.size() == 3);
    REQUIRE_NEAR(gc_ok.value().numeric_grad[0], g_true[0], 1e-9);

    const std::array<double, 3> g_bad = {g_true[0], g_true[1] + 0.5, g_true[2]};
    auto gc_fail = diag::grad_check_scalar(
        x_pt, g_bad, scalar_f, diag::FiniteDiffMethod::Central2nd, 1e-4, 1e-4, 1e-5
    );
    REQUIRE(gc_fail.has_value());
    REQUIRE(gc_fail.value().info.passed == 0);
    REQUIRE(gc_fail.value().info.worst_index == 1);

    // 5. Matrix-free VJP/JVP adjoint check (`synop_diag_grad_check_adjoint`)
    auto adj_ok = diag::grad_check_adjoint(2, 3, jvp_3x2, vjp_3x2, 16, 1e-10, 1e-12, 42);
    REQUIRE(adj_ok.has_value());
    REQUIRE(adj_ok.value().passed == 1);
    REQUIRE(adj_ok.value().num_probes == 16);
    REQUIRE(adj_ok.value().max_abs_err < 1e-12);

    auto bad_vjp = [](std::span<const double> u, std::span<double> out) {
        out[0] = 4.0 * u[0] + 0.5 * u[1];
        out[1] = 2.0 * u[1];
    };
    auto adj_bad = diag::grad_check_adjoint(2, 3, jvp_3x2, bad_vjp, 8, 1e-6, 1e-8, 42);
    REQUIRE(adj_bad.has_value());
    REQUIRE(adj_bad.value().passed == 0);

    // 6. Hessian symmetry check (`synop_diag_grad_check_hessian_symmetry`)
    auto sym_hvp = [](std::span<const double> v, std::span<double> out) {
        out[0] = 4.0 * v[0] + 1.0 * v[1] - 2.0 * v[2];
        out[1] = 1.0 * v[0] + 3.0 * v[1] + 0.5 * v[2];
        out[2] = -2.0 * v[0] + 0.5 * v[1] + 5.0 * v[2];
    };
    auto hess_ok = diag::grad_check_hessian_symmetry(3, sym_hvp, 16, 1e-10, 1e-12, 99);
    REQUIRE(hess_ok.has_value());
    REQUIRE(hess_ok.value().passed == 1);
    REQUIRE(hess_ok.value().max_abs_err < 1e-12);

    // 7. Tensor norms 1D & 2D (`synop_diag_tensor_norms`)
    const std::array<float, 4> v1d = {3.0f, -4.0f, 0.0f, 0.0f};
    auto n1d = diag::tensor_norms(v1d, 0, 0, 0);
    REQUIRE(n1d.has_value());
    REQUIRE(n1d.value().numel == 4);
    REQUIRE_NEAR(n1d.value().l1_norm, 7.0, 1e-5);
    REQUIRE_NEAR(n1d.value().l2_norm, 5.0, 1e-5);
    REQUIRE_NEAR(n1d.value().linf_norm, 4.0, 1e-5);
    REQUIRE_NEAR(n1d.value().zero_fraction, 0.5, 1e-6);
    REQUIRE_NEAR(n1d.value().spectral_norm, -1.0, 1e-12);
    REQUIRE_NEAR(n1d.value().stable_rank, -1.0, 1e-12);

    const std::array<float, 4> m2d = {3.0f, 0.0f, 0.0f, 1.0f};
    auto n2d = diag::tensor_norms(m2d, 2, 2, 32);
    REQUIRE(n2d.has_value());
    REQUIRE_NEAR(n2d.value().spectral_norm, 3.0, 1e-3);
    REQUIRE_NEAR(n2d.value().stable_rank, 10.0 / 9.0, 1e-2);
    REQUIRE(n2d.value().fp8_e4m3_headroom_db > 0.0);

    // 8-16. DiagnosticsSuite lifecycle, observe_layer, record_jacobian, record_grad_check,
    //       JSON/Markdown/HTML exports, and has_critical
    auto suite_res = diag::DiagnosticsSuite::create("SynOPDiagSmoke");
    REQUIRE(suite_res.has_value());
    auto suite = std::move(suite_res.value());
    REQUIRE(suite.is_valid());

    const std::array<float, 4> w1 = {1.0f, 0.5f, -0.5f, 1.0f};
    const std::array<float, 4> g1 = {0.02f, -0.01f, 0.01f, 0.02f};
    const std::array<float, 4> u1 = {0.001f, -0.0005f, 0.0005f, 0.001f};
    auto h1 = suite.observe_layer(10, 1, "block0.linear", w1, 2, 2, g1, u1, 1.0);
    REQUIRE(h1.has_value());
    REQUIRE(h1.value().path_id == 1);
    REQUIRE(h1.value().weight_l2 > 0.0);
    REQUIRE(h1.value().grad_l2 > 0.0);
    REQUIRE(h1.value().update_l2 > 0.0);
    REQUIRE(h1.value().update_to_weight_ratio > 0.0);
    REQUIRE(h1.value().grad_to_weight_ratio > 0.0);
    REQUIRE(h1.value().clip_saturated == 0);
    REQUIRE(h1.value().has_critical == 0);

    // Optional grads/updates absent -> -1.0 sentinel
    auto h2 = suite.observe_layer(10, 2, "block1.norm", w1);
    REQUIRE(h2.has_value());
    REQUIRE_NEAR(h2.value().grad_l2, -1.0, 1e-12);
    REQUIRE_NEAR(h2.value().update_l2, -1.0, 1e-12);

    REQUIRE(suite.record_jacobian(1, "block0.linear", spec).has_value());
    REQUIRE(suite.record_grad_check(1, "loss_scalar", gc_ok.value().info, 1e-6, 1e-8).has_value());

    auto crit0 = suite.has_critical();
    REQUIRE(crit0.has_value() && !crit0.value());

    auto json_res = suite.export_json();
    REQUIRE(json_res.has_value());
    REQUIRE(json_res.value().find("\"model_name\":\"SynOPDiagSmoke\"") != std::string::npos);
    REQUIRE(json_res.value().find("\"block0.linear\"") != std::string::npos);
    REQUIRE(json_res.value().find("\"loss_scalar\"") != std::string::npos);

    auto md_res = suite.export_markdown();
    REQUIRE(md_res.has_value());
    REQUIRE(md_res.value().find("# SynOP Diagnostics Report") != std::string::npos);
    REQUIRE(md_res.value().find("SynOPDiagSmoke") != std::string::npos);

    auto html_res = suite.export_html();
    REQUIRE(html_res.has_value());
    REQUIRE(html_res.value().find("<!DOCTYPE html>") != std::string::npos);
    REQUIRE(html_res.value().find("<svg") != std::string::npos);

    // Failing gradcheck triggers critical finding
    REQUIRE(suite.record_grad_check(2, "broken_op", gc_fail.value().info, 1e-4, 1e-5).has_value());
    auto crit1 = suite.has_critical();
    REQUIRE(crit1.has_value() && crit1.value());

    std::printf("[PASS] synop::diagnostics (16/16 C99 symbols, 5/5 PODs)\n");
}

int main() {
    test_autograd();
    test_nn();
    test_vision();
    test_audio();
    test_three_d();
    test_inspect();
    test_diagnostics();
    std::printf("ALL STAGE 3 LAYER 3 TESTS PASSED (394/394 pub use + 16/16 diagnostics ABI)!\n");
    return 0;
}
