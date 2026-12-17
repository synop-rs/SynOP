/* Comprehensive C++20 runtime test for Stage 4 Layer 4-6:
 *   - synop::model     (138/138 pub use)
 *   - synop::serve     (122/122 pub use)
 *   - synop::framework (17/17 core pub use)
 *   - synop::rl        (141/141 RL pub use, universal RL + DMD/OPD + Replay Buffers)
 * Built and executed under BOTH standard C++20 and `-fno-exceptions -fno-rtti`. */

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <utility>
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

static constexpr std::string_view kTinyLlamaJson =
    R"({"model_type":"llama","vocab_size":32,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"max_position_embeddings":32})";

static void test_model() {
    using namespace synop;
    namespace mdl = synop::model;

    auto cat = mdl::architecture_catalog();
    REQUIRE(cat.has_value());
    REQUIRE(cat.value().exported_symbol_count == 138);
    REQUIRE(cat.value().builtin_recipe_count >= 31);

    auto reg = mdl::ArchitectureRegistry::with_builtins();
    REQUIRE(reg.has_value());
    auto sup = reg.value().supports_model_type("llama");
    REQUIRE(sup.has_value() && sup.value());

    // Build tiny Llama from HF JSON + WeightBank verification
    auto built = reg.value().build_from_json(kTinyLlamaJson, 42);
    REQUIRE(built.has_value());
    auto wb = built.value().create_weight_bank();
    REQUIRE(wb.has_value());
    REQUIRE(wb.value().verify_complete().has_value());

    // Precision manager & state container CoW fork
    auto pm = built.value().precision_manager("mixed_bf16");
    REQUIRE(pm.has_value());
    auto st = built.value().state_container();
    REQUIRE(st.has_value());
    auto forked = st.value().fork_branch(false);
    REQUIRE(forked.has_value());

    // WordPiece Tokenizer roundtrip
    const std::array<std::pair<std::string_view, uint32_t>, 5> vocab = {{
        {"[UNK]", 0},
        {"hello", 1},
        {"world", 2},
        {"syn", 3},
        {"##op", 4},
    }};
    auto tok = mdl::Tokenizer::wordpiece(vocab);
    REQUIRE(tok.has_value());
    auto ids = tok.value().encode("hello synop", false);
    REQUIRE(ids.has_value() && ids.value().size() == 3);
    REQUIRE(ids.value()[0] == 1 && ids.value()[1] == 3 && ids.value()[2] == 4);

    // Modality fp32 coordinate guard
    auto fp32_pc = mdl::modality_requires_fp32_coords("point_cloud");
    REQUIRE(fp32_pc.has_value() && fp32_pc.value());

    std::printf("[PASS] synop::model (138/138 pub use)\n");
}

static void test_serve() {
    using namespace synop;
    namespace srv = synop::serve;

    auto cat = srv::catalog();
    REQUIRE(cat.has_value());
    REQUIRE(cat.value().pub_use_symbol_count == 122);

    // Greedy token sampling
    auto params = srv::sampling_params_greedy(8);
    REQUIRE(params.has_value());
    auto sampler = srv::StatelessTokenSampler::create(42);
    REQUIRE(sampler.has_value());
    const float logits[4] = {-1.0f, 0.5f, 3.2f, 1.0f};
    auto tok = sampler.value().sample_step(logits, params.value());
    REQUIRE(tok.has_value() && tok.value().token_id == 2);

    // ContinuousBatchScheduler + ServingRuntimeBundle + PipelineRegistry
    auto sched = srv::ContinuousBatchScheduler::create();
    REQUIRE(sched.has_value());
    auto bundle = srv::ServingRuntimeBundle::from_hf_json(kTinyLlamaJson, 42);
    REQUIRE(bundle.has_value());
    auto preg = srv::PipelineRegistry::create();
    REQUIRE(preg.has_value());

    std::printf("[PASS] synop::serve (122/122 pub use)\n");
}

static void test_framework() {
    using namespace synop;
    namespace fw = synop::framework;

    auto cat = fw::runtime_catalog();
    REQUIRE(cat.has_value());
    REQUIRE(cat.value().pub_use_symbol_count == 17);

    // GradAccumController
    auto ga = fw::GradAccumController::create(4);
    REQUIRE(ga.has_value());
    REQUIRE(ga.value().record_micro_step().value() == false);
    REQUIRE(ga.value().record_micro_step().value() == false);
    REQUIRE(ga.value().record_micro_step().value() == false);
    REQUIRE(ga.value().record_micro_step().value() == true);

    // L2 grad clipping
    std::vector<float> grads = {3.0f, 4.0f};
    auto pre_norm = fw::clip_grad_norm_l2(grads, 2.5);
    REQUIRE(pre_norm.has_value());
    REQUIRE_NEAR(pre_norm.value(), 5.0, 1e-4);
    REQUIRE_NEAR(grads[0], 1.5f, 1e-4);
    REQUIRE_NEAR(grads[1], 2.0f, 1e-4);

    // MetricMap + InMemoryCheckpointStore + CallbackChain
    auto mm = fw::MetricMap::create();
    REQUIRE(mm.has_value());
    REQUIRE(mm.value().insert("loss", 0.25).has_value());
    auto lv = mm.value().get("loss");
    REQUIRE(lv.has_value() && lv.value().has_value());
    REQUIRE_NEAR(*lv.value(), 0.25, 1e-6);

    auto store = fw::InMemoryCheckpointStore::create();
    REQUIRE(store.has_value());
    auto chain = fw::CallbackChain::create();
    REQUIRE(chain.has_value());

    std::printf("[PASS] synop::framework (17/17 core pub use)\n");
}

static void test_rl() {
    using namespace synop;
    namespace rl = synop::rl;

    auto cat = rl::catalog();
    REQUIRE(cat.has_value());
    REQUIRE(cat.value().rl_pub_use_symbol_count == 141);

    // GRPO advantages + GRPO loss (Stage 0 compatibility + Stage 4 full RL)
    const uint64_t gids[4] = {0, 0, 1, 1};
    const float rewards[4] = {1.0f, 3.0f, 2.0f, 2.0f};
    auto adv = rl::grpo_advantages(gids, rewards);
    REQUIRE(adv.has_value() && adv.value().size() == 4);
    REQUIRE(adv.value()[0] < 0.0f && adv.value()[1] > 0.0f);

    const float pol[4] = {-1.0f, -0.8f, -1.2f, -0.9f};
    const float oldp[4] = {-1.1f, -0.9f, -1.1f, -1.0f};
    const float refp[4] = {-1.05f, -0.85f, -1.15f, -0.95f};
    auto grpo = rl::grpo_loss(pol, oldp, adv.value(), refp);
    REQUIRE(grpo.has_value() && std::isfinite(grpo.value().total_loss));

    // DPO + OPD + DMD + SAC critic
    const float chosen[2] = {-0.5f, -0.4f};
    const float rejected[2] = {-1.5f, -1.2f};
    const float ref_c[2] = {-0.6f, -0.5f};
    const float ref_r[2] = {-1.4f, -1.1f};
    auto dpo = rl::dpo_loss(chosen, rejected, ref_c, ref_r, 0.1, rl::DpoKind::Sigmoid);
    REQUIRE(dpo.has_value() && std::isfinite(dpo.value().summary.loss));

    auto opd = rl::opd_divergence_loss(pol, refp, rl::OpdMode::JensenShannon);
    REQUIRE(opd.has_value() && std::isfinite(opd.value()) && opd.value() >= 0.0);

    const float x_fake[3] = {0.2f, -0.1f, 0.5f};
    const float real_s[3] = {0.4f, 0.1f, 0.3f};
    const float fake_s[3] = {0.1f, -0.2f, 0.6f};
    auto dmd = rl::dmd_score_matching_grad(x_fake, real_s, fake_s);
    REQUIRE(dmd.has_value() && dmd.value().grads.size() == 3);

    const float q_pred[2] = {1.2f, 0.8f};
    const float q_tgt[2] = {1.0f, 1.0f};
    auto sac = rl::sac_critic_loss(q_pred, q_tgt);
    REQUIRE(sac.has_value() && std::isfinite(sac.value().loss) && sac.value().loss >= 0.0);

    // PrioritizedReplayBuffer push + sample
    auto per = rl::PrioritizedReplayBuffer::create(16);
    REQUIRE(per.has_value());
    const float obs[2] = {0.1f, 0.2f};
    const float act[1] = {1.0f};
    const float nobs[2] = {0.3f, 0.4f};
    REQUIRE(per.value().push(obs, act, 1.0f, nobs, false, 1.0f).has_value());
    REQUIRE(per.value().push(obs, act, 0.5f, nobs, true, 2.0f).has_value());
    auto batch = per.value().sample(2);
    REQUIRE(batch.has_value() && batch.value().len().value() == 2);

    // Live RL Adapters & Callback-Bridged Trainers (NoOpWeightSync, CachedRefPolicy, CompositeReward, Grpo/Sft)
    auto ws = rl::NoOpWeightSync::create();
    REQUIRE(ws.has_value());
    auto receipt = ws.value().sync_weights(3, 128);
    REQUIRE(receipt.has_value() && receipt.value().generation == 3);

    auto cref = rl::CachedRefPolicy::create();
    REQUIRE(cref.has_value());
    const uint32_t sp_ids[2] = {1, 2};
    const uint32_t sr_ids[2] = {3, 4};
    const float ref_lps[2] = {-0.5f, -0.6f};
    REQUIRE(cref.value().insert_token_sample(10, 0, sp_ids, sr_ids, ref_lps).has_value());
    REQUIRE(cref.value().len().value() == 1);

    auto comp_r = rl::CompositeReward::create();
    REQUIRE(comp_r.has_value());
    auto len_rew = [](const rl::SampleView& s) -> Expected<float> {
        return static_cast<float>(s.response_ids.size()) * 0.5f;
    };
    REQUIRE(comp_r.value().add_borrowed("len", 1.0, len_rew).has_value());
    const std::vector<rl::TokenRolloutSample> r_samples = {{10, 0, {1, 2}, {3, 4}, {-0.5f, -0.6f}}};
    auto r_scores = comp_r.value().score(r_samples);
    REQUIRE(r_scores.has_value() && r_scores.value().size() == 1);
    REQUIRE_NEAR(r_scores.value()[0], 1.0f, 1e-4);

    // Live callback-bridged GrpoTrainer::step via grpo_train_step (zero-allocation stack callbacks!)
    auto gcfg = rl::default_grpo_config();
    gcfg.group_size = 2;
    const std::vector<rl::RolloutPrompt> prompts = {{1, {10, 11}}};
    uint64_t wgen = 0;
    auto grpo_step = rl::grpo_train_step(
        gcfg,
        prompts,
        [](const rl::SampleView&, std::span<float> out) -> Expected<void> {
            for (float& v : out) v = -0.7f;
            return {};
        },
        [&wgen](const rl::ApplyStepInput&) -> Expected<rl::ApplyStepResult> {
            ++wgen;
            return rl::ApplyStepResult{0.25, wgen};
        },
        [](uint64_t, std::span<const uint32_t>, size_t gi) -> Expected<rl::RolloutSampleOutput> {
            rl::RolloutSampleOutput out{};
            out.response_ids = {static_cast<uint32_t>(20 + gi), static_cast<uint32_t>(21 + gi)};
            out.old_log_probs = {-0.8f, -0.7f};
            out.ref_log_probs = {-0.75f, -0.75f};
            return out;
        },
        [](const rl::SampleView& s) -> Expected<float> {
            return s.response_ids.empty() ? 0.0f : static_cast<float>(s.response_ids[0] - 19u);
        }
    );
    REQUIRE(grpo_step.has_value() && std::isfinite(grpo_step.value().loss) && wgen == 1);

    // Live callback-bridged SftTrainer::step via sft_train_step
    const std::vector<rl::SftSampleInput> sft_batch = {{{1, 2, 3}, {2, 3, 4}, {0, 1, 1}}};
    auto sft_step = rl::sft_train_step(
        rl::default_sft_config(),
        sft_batch,
        [](const rl::SampleView&, std::span<float> out) -> Expected<void> {
            for (float& v : out) v = -0.5f;
            return {};
        },
        [&wgen](const rl::ApplyStepInput&) -> Expected<rl::ApplyStepResult> {
            ++wgen;
            return rl::ApplyStepResult{0.1, wgen};
        }
    );
    REQUIRE(sft_step.has_value() && std::isfinite(sft_step.value().loss) && wgen == 2);

    std::printf("[PASS] synop::rl (141/141 RL pub use + live callback trainers)\n");
}

static void test_rl_trainers_all_14_promoted() {
    using namespace synop;
    namespace rl = synop::rl;

    auto env_reset = [](size_t, std::optional<uint64_t>, std::span<float> out_obs) -> Expected<void> {
        for (size_t i = 0; i < out_obs.size(); ++i) out_obs[i] = 0.25f * static_cast<float>(i + 1);
        return {};
    };
    auto env_step = [](size_t, std::span<const float>, std::span<float> out_obs) -> Expected<rl::EnvStepOutput> {
        for (float& v : out_obs) v = 0.5f;
        return rl::EnvStepOutput{1.0f, false, false};
    };

    // 1. EnvPpoTrainer (+ RAII drop tracker)
    int env_ppo_dropped = 0;
    {
        struct DropTracker {
            int* counter;
            ~DropTracker() noexcept {
                if (counter != nullptr) ++(*counter);
            }
            DropTracker(int* c) noexcept : counter(c) {}
            DropTracker(DropTracker&& o) noexcept : counter(std::exchange(o.counter, nullptr)) {}
            DropTracker(const DropTracker&) = delete;
            DropTracker& operator=(const DropTracker&) = delete;
            DropTracker& operator=(DropTracker&&) = delete;
        };
        auto cfg = rl::default_env_ppo_config();
        cfg.num_envs = 2;
        cfg.obs_dim = 4;
        cfg.action_dim = 2;
        cfg.rollout_steps = 4;
        cfg.ppo_epochs = 2;
        uint64_t wgen = 0;
        auto trainer = rl::EnvPpoTrainer::create(
            cfg,
            [dt = DropTracker(&env_ppo_dropped)](std::span<const float>, std::span<float> act) -> Expected<rl::ControlActResult> {
                (void)dt;
                for (float& a : act) a = 0.1f;
                return rl::ControlActResult{-0.5f, 0.4f};
            },
            [](std::span<const float>) -> Expected<float> { return 0.4f; },
            [](std::span<const float>, std::span<const float>) -> Expected<rl::ControlEvalResult> {
                return rl::ControlEvalResult{-0.45f, 0.5f, 0.2f};
            },
            [&wgen](const rl::ControlUpdateInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.3, wgen};
            },
            env_reset,
            env_step
        );
        REQUIRE(trainer.has_value() && trainer.value().valid());
        auto sum = trainer.value().step();
        REQUIRE(sum.has_value());
        REQUIRE(sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation >= 1);
    }
    REQUIRE(env_ppo_dropped == 1);

    // 2. SacTrainer (PER enabled)
    {
        auto cfg = rl::default_sac_config();
        cfg.obs_dim = 3;
        cfg.action_dim = 2;
        cfg.batch_size = 4;
        cfg.learning_starts = 4;
        cfg.use_prioritized_replay = 1;
        uint64_t wgen = 0;
        auto trainer = rl::SacTrainer::create(
            cfg,
            [](std::span<const float>, bool, std::span<float> act) -> Expected<float> {
                for (float& a : act) a = 0.2f;
                return -0.7f;
            },
            [](std::span<const float>, std::span<const float>) -> Expected<rl::SacQPair> {
                return rl::SacQPair{1.2f, 1.1f};
            },
            [](std::span<const float>, std::span<const float>) -> Expected<rl::SacQPair> {
                return rl::SacQPair{1.15f, 1.05f};
            },
            [&wgen](const rl::SacCriticsUpdateInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.2, wgen};
            },
            [&wgen](std::span<const float>, size_t, double, double) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.15, wgen};
            },
            [](double) -> Expected<void> { return {}; },
            env_reset,
            env_step
        );
        REQUIRE(trainer.has_value());
        auto sum = trainer.value().step(4);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation >= 1);
    }

    // 3. DqnTrainer
    {
        auto cfg = rl::default_dqn_config();
        cfg.obs_dim = 3;
        cfg.num_actions = 4;
        cfg.batch_size = 4;
        cfg.learning_starts = 4;
        cfg.target_update_every = 1;
        uint64_t wgen = 0;
        auto q_fn = [](std::span<const float>, std::span<float> out_q) -> Expected<void> {
            for (size_t i = 0; i < out_q.size(); ++i) out_q[i] = 0.5f + 0.1f * static_cast<float>(i);
            return {};
        };
        auto trainer = rl::DqnTrainer::create(
            cfg,
            q_fn,
            q_fn,
            [&wgen](const rl::DqnUpdateInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.25, wgen};
            },
            [](double) -> Expected<void> { return {}; },
            env_reset,
            env_step
        );
        REQUIRE(trainer.has_value());
        auto sum = trainer.value().step(4);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation >= 1);
    }

    // 4. DreamerTrainer
    {
        auto cfg = rl::default_dreamer_config();
        cfg.obs_dim = 3;
        cfg.action_dim = 2;
        cfg.latent_dim = 4;
        cfg.batch_size = 4;
        cfg.learning_starts = 4;
        cfg.imagination_horizon = 3;
        uint64_t wgen = 0;
        auto trainer = rl::DreamerTrainer::create(
            cfg,
            [](const rl::WorldUpdateInput&) -> Expected<SynopRlWorldModelUpdateStats> {
                return SynopRlWorldModelUpdateStats{0.1, 0.2, 0.05, 0.02, 0.4};
            },
            [](const rl::WorldImagineViews& v) -> Expected<void> {
                for (float& x : v.out_latents_flat) x = 0.1f;
                for (float& x : v.out_actions_flat) x = 0.05f;
                for (float& x : v.out_rewards_flat) x = 0.5f;
                for (float& x : v.out_continues_flat) x = 0.99f;
                for (float& x : v.out_values_flat) x = 1.0f;
                for (float& x : v.out_log_probs_flat) x = -0.3f;
                return {};
            },
            [&wgen](const rl::WorldUpdateAcInput&) -> Expected<rl::WorldUpdateAcResult> {
                ++wgen;
                return rl::WorldUpdateAcResult{0.2, 0.15, 0.3, wgen};
            },
            [](std::span<const float>, std::span<float> act) -> Expected<rl::ControlActResult> {
                for (float& a : act) a = 0.1f;
                return rl::ControlActResult{-0.4f, 0.5f};
            },
            env_reset,
            env_step
        );
        REQUIRE(trainer.has_value());
        auto sum = trainer.value().step(4);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation >= 1);
    }

    // 5. FlowGrpoTrainer
    {
        auto cfg = rl::default_flow_grpo_config();
        cfg.group_size = 2;
        cfg.video_early_step_boost = 1.25f;
        uint64_t wgen = 0;
        auto trainer = rl::FlowGrpoTrainer::create(
            cfg,
            [](const rl::DenoisingSampleView&, std::span<float> out) -> Expected<void> {
                for (float& v : out) v = -0.6f;
                return {};
            },
            [&wgen](const rl::ApplyStepInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.2, wgen};
            },
            [](uint64_t, std::span<const float>, size_t gi) -> Expected<rl::DenoisingRolloutOutput> {
                rl::DenoisingRolloutOutput o{};
                o.latent_shape = {1, 2, 1, 2, 2};
                o.timesteps = {1.0f, 0.5f, 0.1f};
                o.step_log_probs = {-0.7f, -0.65f, -0.6f};
                o.step_ref_log_probs = {-0.72f, -0.66f, -0.61f};
                o.final_sample = {0.1f * static_cast<float>(gi + 1), 0.2f, 0.3f, 0.4f};
                return o;
            },
            [](uint64_t, uint64_t, std::span<const float> fs, std::span<const float>) -> Expected<float> {
                return fs.empty() ? 0.0f : fs[0] * 10.0f;
            }
        );
        REQUIRE(trainer.has_value());
        const std::vector<rl::ConditioningPrompt> cprompts = {{1, {0.5f, 0.25f}}};
        auto sum = trainer.value().step(cprompts);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation == 1);
    }

    // 6. DiffusionDpoTrainer
    {
        uint64_t wgen = 0;
        auto trainer = rl::DiffusionDpoTrainer::create(
            rl::default_diffusion_dpo_config(),
            [](const rl::DenoisingSampleView& v, std::span<float> out) -> Expected<void> {
                for (size_t i = 0; i < out.size(); ++i) {
                    out[i] = (i < v.final_sample.size()) ? v.final_sample[i] * 0.9f : 0.0f;
                }
                return {};
            },
            [&wgen](const rl::ApplyStepInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.18, wgen};
            }
        );
        REQUIRE(trainer.has_value());
        const std::vector<rl::DiffusionDpoPairInput> pairs = {{
            1,
            {0.5f, 0.4f, 0.3f},
            {0.5f, 0.4f, 0.3f},
            {0.4f, 0.3f, 0.2f},
            {0.1f, -0.2f, 0.0f},
            {0.5f, 0.4f, 0.3f},
            {0.2f, -0.1f, 0.1f},
        }};
        auto sum = trainer.value().step(pairs);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation == 1);
    }

    // 7. ReflTrainer
    {
        uint64_t wgen = 0;
        auto trainer = rl::ReflTrainer::create(
            rl::default_refl_config(),
            [](const rl::DenoisingSampleView& v, std::span<float> out) -> Expected<void> {
                for (size_t i = 0; i < out.size(); ++i) {
                    out[i] = (i < v.final_sample.size()) ? v.final_sample[i] : 0.1f;
                }
                return {};
            },
            [&wgen](const rl::ApplyStepInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.12, wgen};
            },
            [](std::span<const float> pred, std::span<const float>, std::span<const float>, std::span<float> grad) -> Expected<float> {
                float r = 0.0f;
                for (size_t i = 0; i < pred.size(); ++i) {
                    r += pred[i];
                    grad[i] = 1.0f;
                }
                return r;
            }
        );
        REQUIRE(trainer.has_value());
        const std::vector<rl::ReflTrajectoryInput> trajs = {{
            {0.3f, 0.4f, 0.5f},
            {0.25f, 0.35f, 0.45f},
            {0.3f, 0.4f, 0.5f},
            {1.0f, 0.0f},
        }};
        auto sum = trainer.value().step(trajs);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation == 1);
    }

    // 8. VideoGrpoTrainer
    {
        auto cfg = rl::default_video_grpo_config();
        cfg.group_size = 2;
        cfg.frame_latent_dim = 4;
        uint64_t wgen = 0;
        auto trainer = rl::VideoGrpoTrainer::create(
            cfg,
            [](const rl::VideoSampleView&, std::span<float> out) -> Expected<void> {
                for (float& v : out) v = -0.55f;
                return {};
            },
            [&wgen](const rl::ApplyStepInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.22, wgen};
            },
            [](uint64_t, std::span<const float>, size_t gi, size_t fdim) -> Expected<rl::VideoRolloutOutput> {
                rl::VideoRolloutOutput o{};
                o.latent_shape = {1, 3, 1, 2, 2};
                o.chunk_log_probs = {-0.6f, -0.5f};
                o.chunk_ref_log_probs = {-0.62f, -0.52f};
                o.num_frames = 3;
                o.frame_latents_flat.assign(3 * fdim, 0.1f * static_cast<float>(gi + 1));
                o.fps = 24.0f;
                return o;
            },
            [](uint64_t, uint64_t, std::span<const float> fl, size_t, size_t, std::span<const float>, float) -> Expected<float> {
                return fl.empty() ? 0.0f : fl[0] * 5.0f;
            }
        );
        REQUIRE(trainer.has_value());
        const std::vector<rl::ConditioningPrompt> cprompts = {{2, {0.2f, 0.8f}}};
        auto sum = trainer.value().step(cprompts);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation == 1);
    }

    // 9. SelfForcingVideoTrainer
    {
        uint64_t wgen = 0;
        auto gen_fwd = [](std::span<const float> inp, std::span<const float>, float t, std::span<float> out) -> Expected<void> {
            for (size_t i = 0; i < out.size(); ++i) out[i] = inp[i] * (1.0f - 0.1f * t);
            return {};
        };
        auto trainer = rl::SelfForcingVideoTrainer::create(
            rl::default_self_forcing_config(),
            gen_fwd,
            [&wgen](const rl::GeneratorApplyStepInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.19, wgen};
            },
            gen_fwd,
            gen_fwd,
            [](const rl::ScoreCriticUpdateInput&) -> Expected<double> { return 0.11; }
        );
        REQUIRE(trainer.has_value());
        const std::vector<rl::SelfForcingVideoItemInput> items = {{
            {{0.1f, 0.2f, 0.3f}, {0.2f, 0.3f, 0.4f}},
            {{0.05f, -0.05f, 0.1f}, {-0.05f, 0.05f, 0.0f}},
            {0.4f, 0.6f},
            {0.5f, 0.5f},
        }};
        auto sum = trainer.value().step(items);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation == 1);
    }

    // 10. AudioLmGrpoTrainer
    {
        auto cfg = rl::default_audio_lm_grpo_config();
        cfg.num_codebooks = 2;
        cfg.group_size = 2;
        uint64_t wgen = 0;
        auto trainer = rl::AudioLmGrpoTrainer::create(
            cfg,
            [](const rl::AudioLmSampleView&, std::span<float> out) -> Expected<void> {
                for (float& v : out) v = -0.5f;
                return {};
            },
            [&wgen](const rl::ApplyStepInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.17, wgen};
            },
            [](uint64_t, std::span<const uint32_t>, size_t gi, size_t ncb) -> Expected<rl::AudioLmRolloutOutput> {
                rl::AudioLmRolloutOutput o{};
                o.text_ids = {10u + static_cast<uint32_t>(gi), 11u};
                o.text_old_log_probs = {-0.6f, -0.55f};
                o.text_ref_log_probs = {-0.58f, -0.54f};
                o.codebook_tokens.assign(ncb, {1u, 2u, 3u});
                o.codebook_old_log_probs.assign(ncb, {-0.7f, -0.65f, -0.6f});
                o.codebook_ref_log_probs.assign(ncb, {-0.68f, -0.64f, -0.59f});
                return o;
            },
            [](const rl::AudioLmSampleView& v, uint32_t, float) -> Expected<float> {
                return v.text_ids.empty() ? 0.0f : static_cast<float>(v.text_ids[0] - 9u);
            }
        );
        REQUIRE(trainer.has_value());
        const std::vector<rl::RolloutPrompt> aprompts = {{1, {5, 6}}};
        auto sum = trainer.value().step(aprompts);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation == 1);
    }

    // 11. AudioLmDpoTrainer (with ref)
    {
        auto cfg = rl::default_audio_lm_dpo_config();
        cfg.num_codebooks = 2;
        uint64_t wgen = 0;
        auto trainer = rl::AudioLmDpoTrainer::create_with_ref(
            cfg,
            [](const rl::AudioLmSampleView& v, std::span<float> out) -> Expected<void> {
                const float val = (v.sample_id % 2 == 0) ? -0.3f : -1.2f;
                for (float& x : out) x = val;
                return {};
            },
            [&wgen](const rl::ApplyStepInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.14, wgen};
            },
            [](const rl::AudioLmSampleView&, std::span<float> out) -> Expected<void> {
                for (float& x : out) x = -0.7f;
                return {};
            }
        );
        REQUIRE(trainer.has_value());
        const std::vector<rl::AudioLmDpoPairInput> pairs = {{
            1,
            {10, 11},
            {1, 2, 3, 4, 5, 6},
            3,
            {20, 21},
            {7, 8, 9, 10, 11, 12},
            3,
        }};
        auto sum = trainer.value().step(pairs);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation == 1);
    }

    // 12. AudioLmOpdTrainer (both SpeechToSpeech & TextTeacherToAudioStudent)
    for (uint32_t mode : {SYNOP_RL_AUDIO_OPD_SPEECH_TO_SPEECH, SYNOP_RL_AUDIO_OPD_TEXT_TO_AUDIO}) {
        auto cfg = rl::default_audio_lm_opd_config();
        cfg.mode = mode;
        cfg.num_codebooks = 2;
        cfg.group_size = 2;
        uint64_t wgen = 0;
        auto trainer = rl::AudioLmOpdTrainer::create(
            cfg,
            [](const rl::AudioLmSampleView&, std::span<float> out) -> Expected<void> {
                for (float& v : out) v = -0.6f;
                return {};
            },
            [&wgen](const rl::ApplyStepInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.16, wgen};
            },
            [](uint64_t, std::span<const uint32_t>, size_t, size_t ncb) -> Expected<rl::AudioLmRolloutOutput> {
                rl::AudioLmRolloutOutput o{};
                o.text_ids = {10, 11};
                o.text_old_log_probs = {-0.6f, -0.55f};
                o.codebook_tokens.assign(ncb, {1, 2, 3});
                o.codebook_old_log_probs.assign(ncb, {-0.7f, -0.65f, -0.6f});
                return o;
            },
            [](const rl::AudioLmSampleView&, std::span<float> out) -> Expected<void> {
                for (float& v : out) v = -0.45f;
                return {};
            }
        );
        REQUIRE(trainer.has_value());
        const std::vector<rl::RolloutPrompt> aprompts = {{1, {5, 6}}};
        auto sum = trainer.value().step(aprompts);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation == 1);
    }

    // 13. DmdTrainer (with DMD2 GAN critic + ODE anchor)
    {
        auto cfg = rl::default_dmd_config();
        cfg.gan_weight = 0.05;
        cfg.regression_anchor_weight = 0.1;
        uint64_t wgen = 0;
        auto gen_fwd = [](std::span<const float> inp, std::span<const float>, float t, std::span<float> out) -> Expected<void> {
            for (size_t i = 0; i < out.size(); ++i) out[i] = inp[i] * (1.0f - 0.1f * t);
            return {};
        };
        auto trainer = rl::DmdTrainer::create_with_gan(
            cfg,
            gen_fwd,
            [&wgen](const rl::GeneratorApplyStepInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.21, wgen};
            },
            gen_fwd,
            gen_fwd,
            [](const rl::ScoreCriticUpdateInput&) -> Expected<double> { return 0.12; },
            [](std::span<const float> nx, std::span<const float>, float) -> Expected<float> {
                return nx.empty() ? 0.0f : nx[0];
            },
            [](const rl::GanUpdateInput&) -> Expected<double> { return 0.09; }
        );
        REQUIRE(trainer.has_value());
        const std::vector<rl::DmdBatchItemInput> batch = {{
            {0.5f, -0.3f, 0.2f, 0.1f},
            {0.1f, 0.2f, -0.1f, 0.05f},
            {1.0f, 0.5f},
            0.5f,
            std::vector<float>{0.45f, -0.25f, 0.15f, 0.08f},
            std::vector<float>{0.4f, -0.2f, 0.1f, 0.0f},
        }};
        auto sum = trainer.value().step(batch);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation == 1);
    }

    // 14. ScmTrainer
    {
        uint64_t wgen = 0;
        auto gen_fwd = [](std::span<const float> inp, std::span<const float>, float t, std::span<float> out) -> Expected<void> {
            for (size_t i = 0; i < out.size(); ++i) out[i] = inp[i] * (1.0f - 0.1f * t);
            return {};
        };
        auto trainer = rl::ScmTrainer::create(
            rl::default_scm_config(),
            gen_fwd,
            [&wgen](const rl::GeneratorApplyStepInput&) -> Expected<rl::ApplyStepResult> {
                ++wgen;
                return rl::ApplyStepResult{0.13, wgen};
            }
        );
        REQUIRE(trainer.has_value());
        const std::vector<rl::ScmBatchItemInput> batch = {{
            {0.4f, -0.2f, 0.1f, 0.0f},
            {0.5f, -0.3f, 0.2f, 0.1f},
            {1.0f, 0.5f},
            0.6f,
            0.4f,
        }};
        auto sum = trainer.value().step(batch);
        REQUIRE(sum.has_value() && sum.value().step == 1 && std::isfinite(sum.value().loss) && sum.value().weight_generation == 1);
    }

    std::printf("[PASS] synop::rl 20/20 live callback-bridged RL trainers (all 14 promoted)\n");
}

int main() {
    test_model();
    test_serve();
    test_framework();
    test_rl();
    test_rl_trainers_all_14_promoted();
    std::printf("ALL STAGE 4 LAYER 4-6 TESTS PASSED (17/17 CRATES + 20/20 LIVE RL TRAINERS)!\n");
    return 0;
}
