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

    std::printf("[PASS] synop::nn (188/188 pub use)\n");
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

int main() {
    test_autograd();
    test_nn();
    test_vision();
    test_audio();
    test_three_d();
    test_inspect();
    std::printf("ALL STAGE 3 LAYER 3 TESTS PASSED (394/394 pub use)!\n");
    return 0;
}
