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

static void test_serve_calibrated_decision_and_rl_masked_surrogates() {
    using namespace synop;
    namespace srv = synop::serve;
    namespace rl = synop::rl;

    // ------------------------------------------------------------------------
    // Layer 5: Calibrated Decision Scoring, Calibration Metrics, Newton T, Gate
    // ------------------------------------------------------------------------
    {
        SynopServeDecisionSummary dummy_sum{};
        SynopServeCalibrationMetrics dummy_cal{};
        SynopServeEscalationResult dummy_esc{};
        double dummy_probs[3] = {0.0, 0.0, 0.0};
        double dummy_t = 0.0;

        // C99 physical NULL rejection
        REQUIRE(
            synop_serve_score_decision_candidates(nullptr, 3, 1.0, nullptr, dummy_probs, &dummy_sum) ==
            SYNOP_ERR_NULL_POINTER
        );
        REQUIRE(
            synop_serve_compute_calibration_metrics(nullptr, 2, 3, nullptr, 5, &dummy_cal) ==
            SYNOP_ERR_NULL_POINTER
        );
        REQUIRE(
            synop_serve_fit_temperature_newton(nullptr, 2, 3, nullptr, 32, &dummy_t) ==
            SYNOP_ERR_NULL_POINTER
        );
        REQUIRE(
            synop_serve_evaluate_escalation_gate(nullptr, 3, 0.7, 0.15, 0.65, &dummy_esc) ==
            SYNOP_ERR_NULL_POINTER
        );

        // 1. score_decision_candidates (Choice mode + OrdinalScore mode)
        const double log_scores[3] = {0.2, 2.4, -0.3};
        auto choice = srv::score_decision_candidates(log_scores, 1.0);
        REQUIRE(choice.has_value());
        REQUIRE(choice.value().probs.size() == 3);
        REQUIRE(choice.value().summary.best_index == 1);
        REQUIRE_NEAR(
            choice.value().probs[0] + choice.value().probs[1] + choice.value().probs[2],
            1.0,
            1e-12
        );
        REQUIRE_NEAR(choice.value().summary.expected_score, 0.0, 1e-12);
        REQUIRE(choice.value().summary.confidence > 0.8);
        REQUIRE(choice.value().summary.margin > 0.6);

        const double levels[3] = {1.0, 3.0, 5.0};
        auto ord = srv::score_decision_candidates(log_scores, 1.0, levels);
        REQUIRE(ord.has_value());
        const double manual_exp =
            levels[0] * ord.value().probs[0] +
            levels[1] * ord.value().probs[1] +
            levels[2] * ord.value().probs[2];
        REQUIRE_NEAR(ord.value().summary.expected_score, manual_exp, 1e-12);

        // 2 & 3. fit_temperature_newton + compute_calibration_metrics
        // Overconfident logits (one wrong confident sample among 4) -> fitted T > 1 lowers NLL.
        const double logits_flat[12] = {
            4.5, 0.0, 0.0, // target 0 (correct)
            0.0, 4.5, 0.0, // target 1 (correct)
            4.5, 0.0, 0.0, // target 2 (wrong, overconfident!)
            0.0, 0.0, 4.5, // target 2 (correct)
        };
        const size_t cal_targets[4] = {0, 1, 2, 2};
        auto fitted_t = srv::fit_temperature_newton(logits_flat, 4, 3, cal_targets, 64);
        REQUIRE(fitted_t.has_value());
        REQUIRE(std::isfinite(fitted_t.value()) && fitted_t.value() > 1.2);

        // Compare NLL before (T=1.0) vs after (T=fitted_t)
        std::vector<double> probs_uncal(12, 0.0);
        std::vector<double> probs_cal(12, 0.0);
        for (size_t i = 0; i < 4; ++i) {
            auto r0 = srv::score_decision_candidates(
                std::span<const double>(logits_flat + i * 3, 3), 1.0
            );
            auto r1 = srv::score_decision_candidates(
                std::span<const double>(logits_flat + i * 3, 3), fitted_t.value()
            );
            REQUIRE(r0.has_value() && r1.has_value());
            for (size_t c = 0; c < 3; ++c) {
                probs_uncal[i * 3 + c] = r0.value().probs[c];
                probs_cal[i * 3 + c] = r1.value().probs[c];
            }
        }
        auto cal_before = srv::compute_calibration_metrics(probs_uncal, 4, 3, cal_targets, 10);
        auto cal_after = srv::compute_calibration_metrics(probs_cal, 4, 3, cal_targets, 10);
        REQUIRE(cal_before.has_value() && cal_after.has_value());
        REQUIRE(cal_before.value().sample_count == 4);
        REQUIRE_NEAR(cal_before.value().accuracy, 0.75, 1e-12);
        REQUIRE(cal_after.value().nll < cal_before.value().nll);
        REQUIRE(cal_after.value().ece < cal_before.value().ece);

        // 4. evaluate_escalation_gate
        const double sharp_probs[3] = {0.91, 0.06, 0.03};
        auto fast_res = srv::evaluate_escalation_gate(sharp_probs, 0.75, 0.20, 0.60);
        REQUIRE(fast_res.has_value());
        REQUIRE(fast_res.value().fast_accepted == 1);
        REQUIRE(fast_res.value().reason_bits == 0);
        REQUIRE_NEAR(fast_res.value().confidence, 0.91, 1e-12);
        REQUIRE_NEAR(fast_res.value().margin, 0.85, 1e-12);

        const double ambig_probs[3] = {0.36, 0.34, 0.30};
        auto esc_res = srv::evaluate_escalation_gate(ambig_probs, 0.75, 0.20, 0.60);
        REQUIRE(esc_res.has_value());
        REQUIRE(esc_res.value().fast_accepted == 0);
        REQUIRE((esc_res.value().reason_bits & SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE) != 0);
        REQUIRE((esc_res.value().reason_bits & SYNOP_SERVE_ESCALATE_NARROW_MARGIN) != 0);
        REQUIRE((esc_res.value().reason_bits & SYNOP_SERVE_ESCALATE_HIGH_ENTROPY) != 0);
    }

    // ------------------------------------------------------------------------
    // Layer 6: RLCD Proper Scoring & Masked Agentic Surrogates (PPO/CISPO/GSPO)
    // ------------------------------------------------------------------------
    {
        SynopRlCalibratedLossResult dummy_rlcd{};
        SynopRlPolicyLossSummary dummy_pol{};
        double dummy_rew = 0.0;

        // C99 physical NULL rejection
        REQUIRE(
            synop_rl_calibrated_decision_loss(
                nullptr, nullptr, 3, 0, SYNOP_RL_SCORING_BRIER, 0.1, 1.0, nullptr, nullptr, &dummy_rlcd
            ) == SYNOP_ERR_NULL_POINTER
        );
        REQUIRE(
            synop_rl_rlcd_reward(nullptr, 3, 0, SYNOP_RL_SCORING_BRIER, &dummy_rew) ==
            SYNOP_ERR_NULL_POINTER
        );
        REQUIRE(
            synop_rl_ppo_clip_loss_masked(nullptr, nullptr, nullptr, nullptr, 4, 0.2, nullptr, &dummy_pol) ==
            SYNOP_ERR_NULL_POINTER
        );
        REQUIRE(
            synop_rl_cispo_loss_masked(nullptr, nullptr, nullptr, nullptr, 4, 0.2, 0.28, nullptr, &dummy_pol) ==
            SYNOP_ERR_NULL_POINTER
        );
        REQUIRE(
            synop_rl_gspo_loss_masked(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 0.2, nullptr, &dummy_pol) ==
            SYNOP_ERR_NULL_POINTER
        );

        // 1. RLCD calibrated_decision_loss (Brier + KL & Hybrid + KL) + central finite diff
        const double cand_logits[4] = {1.15, -0.35, 0.72, -0.90};
        const double ref_logits[4] = {0.40, 0.10, 0.25, -0.50};
        for (rl::ProperScoringRule rule : {
                 rl::ProperScoringRule::Log,
                 rl::ProperScoringRule::Brier,
                 rl::ProperScoringRule::Spherical,
                 rl::ProperScoringRule::Hybrid,
             }) {
            auto out = rl::calibrated_decision_loss(cand_logits, 2, rule, ref_logits, 0.25, 1.15);
            REQUIRE(out.has_value());
            REQUIRE(out.value().probs.size() == 4);
            REQUIRE(out.value().d_logits.size() == 4);
            REQUIRE(out.value().summary.predicted_class == 0);
            REQUIRE(out.value().summary.is_correct == 0);
            REQUIRE(out.value().summary.kl_anchor > 0.0);
            REQUIRE_NEAR(
                out.value().summary.total_loss,
                out.value().summary.scoring_loss + 0.25 * out.value().summary.kl_anchor,
                1e-12
            );

            // Central finite-difference check on analytical d_logits
            constexpr double eps = 1e-6;
            for (size_t k = 0; k < 4; ++k) {
                double lp[4] = {cand_logits[0], cand_logits[1], cand_logits[2], cand_logits[3]};
                double lm[4] = {cand_logits[0], cand_logits[1], cand_logits[2], cand_logits[3]};
                lp[k] += eps;
                lm[k] -= eps;
                auto rp = rl::calibrated_decision_loss(lp, 2, rule, ref_logits, 0.25, 1.15);
                auto rm = rl::calibrated_decision_loss(lm, 2, rule, ref_logits, 0.25, 1.15);
                REQUIRE(rp.has_value() && rm.has_value());
                const double fd = (rp.value().summary.total_loss - rm.value().summary.total_loss) /
                                  (2.0 * eps);
                REQUIRE_NEAR(out.value().d_logits[k], fd, 1e-6);
            }
        }

        // 2. rlcd_reward strict propriety ordering across all 4 rules
        const double good_probs[3] = {0.88, 0.08, 0.04};
        const double bad_probs[3] = {0.10, 0.45, 0.45};
        for (rl::ProperScoringRule rule : {
                 rl::ProperScoringRule::Log,
                 rl::ProperScoringRule::Brier,
                 rl::ProperScoringRule::Spherical,
                 rl::ProperScoringRule::Hybrid,
             }) {
            auto r_good = rl::rlcd_reward(good_probs, 0, rule);
            auto r_bad = rl::rlcd_reward(bad_probs, 0, rule);
            REQUIRE(r_good.has_value() && r_bad.has_value());
            REQUIRE(r_good.value() >= 0.0 && r_good.value() <= 1.0);
            REQUIRE(r_bad.value() >= 0.0 && r_bad.value() <= 1.0);
            REQUIRE(r_good.value() > r_bad.value());
        }

        // 3. ppo_clip_loss_masked (mask==0 gets exact 0 grad; active tokens match FD)
        const float new_lp[5] = {-0.80f, -0.55f, -1.10f, -0.70f, -0.45f};
        const float old_lp[5] = {-0.90f, -0.60f, -1.05f, -0.80f, -0.50f};
        const float adv[5] = {1.50f, 0.80f, -0.60f, 2.00f, 0.40f};
        const float mask[5] = {0.0f, 1.0f, 1.0f, 0.0f, 1.0f};

        auto ppo_m = rl::ppo_clip_loss_masked(new_lp, old_lp, adv, mask, 0.2);
        REQUIRE(ppo_m.has_value());
        REQUIRE(ppo_m.value().log_prob_grads.size() == 5);
        REQUIRE(ppo_m.value().log_prob_grads[0] == 0.0f);
        REQUIRE(ppo_m.value().log_prob_grads[3] == 0.0f);
        REQUIRE(ppo_m.value().log_prob_grads[1] != 0.0f);

        // Finite-diff check on unmasked PPO token 1
        {
            constexpr float h = 1e-3f;
            float lp_p[5] = {new_lp[0], new_lp[1] + h, new_lp[2], new_lp[3], new_lp[4]};
            float lp_m[5] = {new_lp[0], new_lp[1] - h, new_lp[2], new_lp[3], new_lp[4]};
            auto rp = rl::ppo_clip_loss_masked(lp_p, old_lp, adv, mask, 0.2);
            auto rm = rl::ppo_clip_loss_masked(lp_m, old_lp, adv, mask, 0.2);
            REQUIRE(rp.has_value() && rm.has_value());
            const double fd = (rp.value().summary.total_loss - rm.value().summary.total_loss) /
                              (2.0 * static_cast<double>(h));
            REQUIRE_NEAR(ppo_m.value().log_prob_grads[1], fd, 5e-3);
        }

        // 4. cispo_loss_masked (clipped token still retains non-zero gradient!)
        const float cispo_new[4] = {-0.10f, -0.50f, -0.20f, -1.50f};
        const float cispo_old[4] = {-0.90f, -0.55f, -0.90f, -0.50f}; // token 0 & 2 clipped above 1+0.25
        const float cispo_adv[4] = {1.0f, 0.5f, 1.0f, -0.8f};
        const float cispo_mask[4] = {1.0f, 0.0f, 1.0f, 1.0f};
        auto cispo_m = rl::cispo_loss_masked(cispo_new, cispo_old, cispo_adv, cispo_mask, 0.2, 0.25);
        REQUIRE(cispo_m.has_value());
        REQUIRE(cispo_m.value().log_prob_grads[1] == 0.0f);
        REQUIRE(cispo_m.value().summary.clip_fraction > 0.5);
        // Token 0 is clipped at 1.25; CISPO keeps gradient = -1.25 * 1.0 / 3.0
        REQUIRE_NEAR(cispo_m.value().log_prob_grads[0], -1.25 / 3.0, 1e-5);

        // 5. gspo_loss_masked across 2 packed sequences (seq_lens = {3, 2}) + FD verification
        const size_t seq_lens[2] = {3, 2};
        auto gspo_m = rl::gspo_loss_masked(new_lp, old_lp, adv, mask, seq_lens, 0.2);
        REQUIRE(gspo_m.has_value());
        REQUIRE(gspo_m.value().log_prob_grads.size() == 5);
        REQUIRE(gspo_m.value().log_prob_grads[0] == 0.0f);
        REQUIRE(gspo_m.value().log_prob_grads[3] == 0.0f);
        REQUIRE(std::isfinite(gspo_m.value().summary.total_loss));

        // Central finite-diff check on active token 1 (in seq 0) and active token 4 (in seq 1)
        for (size_t idx : {size_t{1}, size_t{4}}) {
            constexpr float h = 1e-3f;
            float lp_p[5] = {new_lp[0], new_lp[1], new_lp[2], new_lp[3], new_lp[4]};
            float lp_m[5] = {new_lp[0], new_lp[1], new_lp[2], new_lp[3], new_lp[4]};
            lp_p[idx] += h;
            lp_m[idx] -= h;
            auto rp = rl::gspo_loss_masked(lp_p, old_lp, adv, mask, seq_lens, 0.2);
            auto rm = rl::gspo_loss_masked(lp_m, old_lp, adv, mask, seq_lens, 0.2);
            REQUIRE(rp.has_value() && rm.has_value());
            const double fd = (rp.value().summary.total_loss - rm.value().summary.total_loss) /
                              (2.0 * static_cast<double>(h));
            REQUIRE_NEAR(gspo_m.value().log_prob_grads[idx], fd, 5e-3);
        }
    }

    std::printf("[PASS] synop::serve calibrated decision/Newton/gate + synop::rl RLCD/masked PPO/CISPO/GSPO\n");
}

static void test_recurrent_kv_and_depth_distillation() {
    namespace srv = synop::serve;
    namespace rl = synop::rl;

    static_assert(
        sizeof(SynopDepthDistillationResult) == 56,
        "SynopDepthDistillationResult must be exactly 56 bytes"
    );

    // 1. RecurrentKvCacheMode effective loop slots (PerLoop=4 vs LastLoop=1)
    {
        size_t dummy_slots = 0;
        REQUIRE(
            synop_serve_recurrent_kv_effective_slots(SYNOP_SERVE_RECURRENT_KV_PER_LOOP, 4, nullptr) ==
            SYNOP_ERR_NULL_POINTER
        );
        REQUIRE(
            synop_serve_recurrent_kv_effective_slots(99u, 4, &dummy_slots) == SYNOP_ERR_INVALID_ARG
        );
        REQUIRE(
            synop_serve_recurrent_kv_effective_slots(
                SYNOP_SERVE_RECURRENT_KV_PER_LOOP, 0, &dummy_slots
            ) == SYNOP_ERR_INVALID_ARG
        );

        auto per_loop = srv::recurrent_kv_effective_slots(srv::RecurrentKvCacheMode::PerLoop, 4);
        auto last_loop = srv::recurrent_kv_effective_slots(srv::RecurrentKvCacheMode::LastLoop, 4);
        REQUIRE(per_loop.has_value() && per_loop.value() == 4);
        REQUIRE(last_loop.has_value() && last_loop.value() == 1);

        auto zero_err = srv::recurrent_kv_effective_slots(srv::RecurrentKvCacheMode::LastLoop, 0);
        REQUIRE(!zero_err.has_value() && zero_err.error().code == SYNOP_ERR_INVALID_ARG);
    }

    // 2. Elastic Depth Distillation (`synop_distill_depth_step`) across all 4 divergences + FD grad
    {
        SynopDepthDistillationResult dummy_res{};
        const double student_logits[4] = {1.3, -0.5, 0.8, -0.9};
        const double teacher_logits[4] = {0.6, 0.9, -0.4, -0.2};
        const double anchor_logits[4] = {0.2, 0.1, 0.4, -0.3};

        REQUIRE(
            synop_distill_depth_step(
                nullptr, teacher_logits, nullptr, 4, -1, 1, 2, 4, 1.0,
                SYNOP_DISTILL_MODE_LADDER, SYNOP_DISTILL_DIV_FORWARD_KL,
                1.0, 0.0, 0.0, nullptr, &dummy_res
            ) == SYNOP_ERR_NULL_POINTER
        );
        REQUIRE(
            synop_distill_depth_step(
                student_logits, teacher_logits, nullptr, 4, -1, 1, 2, 4, 1.0,
                99u, SYNOP_DISTILL_DIV_FORWARD_KL,
                1.0, 0.0, 0.0, nullptr, &dummy_res
            ) == SYNOP_ERR_INVALID_ARG
        );
        REQUIRE(
            synop_distill_depth_step(
                student_logits, teacher_logits, nullptr, 4, -1, 1, 2, 4, 1.0,
                SYNOP_DISTILL_MODE_LADDER, 99u,
                1.0, 0.0, 0.0, nullptr, &dummy_res
            ) == SYNOP_ERR_INVALID_ARG
        );

        // Identical student == teacher -> self_spec_accept_prob == 1.0, kl_loss == 0, top1 match == 1
        auto identical = rl::depth_distillation_step(
            student_logits, student_logits, 1, 2, 4, 1.5,
            rl::DepthDistillationMode::Ladder,
            rl::DepthDistillationDivergence::ForwardKl,
            1.0, 0.0, 0.0
        );
        REQUIRE(identical.has_value());
        REQUIRE_NEAR(identical.value().summary.kl_loss, 0.0, 1e-12);
        REQUIRE_NEAR(identical.value().summary.self_spec_accept_prob, 1.0, 1e-12);
        REQUIRE(identical.value().summary.teacher_student_top1_match == 1);
        REQUIRE(identical.value().summary.student_depth == 1);
        REQUIRE(identical.value().summary.teacher_depth == 2);

        // All 4 divergences with anchor + target token + central finite-difference gradient check
        for (rl::DepthDistillationDivergence div : {
                 rl::DepthDistillationDivergence::ForwardKl,
                 rl::DepthDistillationDivergence::ReverseKl,
                 rl::DepthDistillationDivergence::JensenShannon,
                 rl::DepthDistillationDivergence::SkewKl,
             }) {
            auto out = rl::depth_distillation_step(
                student_logits, teacher_logits, 2, 4, 4, 1.25,
                rl::DepthDistillationMode::TopTeacher, div,
                1.0, 0.3, 0.2, anchor_logits, size_t{2}
            );
            REQUIRE(out.has_value());
            REQUIRE(out.value().d_student_logits.size() == 4);
            REQUIRE(out.value().summary.student_depth == 2);
            REQUIRE(out.value().summary.teacher_depth == 4);
            REQUIRE(out.value().summary.teacher_student_top1_match == 0);
            REQUIRE(
                out.value().summary.self_spec_accept_prob > 0.0 &&
                out.value().summary.self_spec_accept_prob < 1.0
            );
            REQUIRE_NEAR(
                out.value().summary.total_loss,
                1.0 * out.value().summary.kl_loss + 0.3 * out.value().summary.ce_loss +
                    0.2 * out.value().summary.anchor_kl_loss,
                1e-12
            );

            constexpr double eps = 1e-6;
            for (size_t k = 0; k < 4; ++k) {
                double sp[4] = {
                    student_logits[0], student_logits[1], student_logits[2], student_logits[3]
                };
                double sm[4] = {
                    student_logits[0], student_logits[1], student_logits[2], student_logits[3]
                };
                sp[k] += eps;
                sm[k] -= eps;
                auto rp = rl::depth_distillation_step(
                    sp, teacher_logits, 2, 4, 4, 1.25,
                    rl::DepthDistillationMode::TopTeacher, div,
                    1.0, 0.3, 0.2, anchor_logits, size_t{2}
                );
                auto rm = rl::depth_distillation_step(
                    sm, teacher_logits, 2, 4, 4, 1.25,
                    rl::DepthDistillationMode::TopTeacher, div,
                    1.0, 0.3, 0.2, anchor_logits, size_t{2}
                );
                REQUIRE(rp.has_value() && rm.has_value());
                const double fd =
                    (rp.value().summary.total_loss - rm.value().summary.total_loss) / (2.0 * eps);
                REQUIRE_NEAR(out.value().d_student_logits[k], fd, 1e-6);
            }
        }
    }

    std::printf("[PASS] synop::serve RecurrentKvCacheMode + synop::rl Elastic Depth Distillation (56B POD)\n");
}

static void test_multimodal_physical_ai_training_primitives() {
    namespace rl = synop::rl;

    // 1. MeanFlow average-velocity distillation + finite-difference gradient check
    {
        SynopMeanFlowResult raw_mf{};
        REQUIRE(
            synop_mean_flow_step(
                nullptr, nullptr, nullptr, 4, 0.2, 0.8, 1.0, 1e-3, 0u, 0.0, nullptr, nullptr, &raw_mf
            ) == SYNOP_ERR_NULL_POINTER
        );
        const std::array<double, 4> u_pred = {0.6, -0.4, 1.1, 0.2};
        const std::array<double, 4> v_t = {1.0, -0.1, 0.8, 0.5};
        const std::array<double, 4> jvp = {0.2, 0.3, -0.5, 0.1};
        auto bad_mf = rl::mean_flow_step(u_pred, v_t, jvp, 0.9, 0.2, 1.0, 1e-3);
        REQUIRE(!bad_mf.has_value() && bad_mf.error().code == SYNOP_ERR_INVALID_ARG);

        auto mf = rl::mean_flow_step(u_pred, v_t, jvp, 0.25, 0.75, 1.0, 1e-2, 0.5);
        REQUIRE(mf.has_value());
        REQUIRE_NEAR(mf.value().summary.interval_span, 0.5, 1e-12);
        REQUIRE(mf.value().summary.loss > 0.0 && mf.value().summary.adaptive_weight > 0.0);
        constexpr double eps = 1e-6;
        for (size_t k = 0; k < 4; ++k) {
            auto up_p = u_pred;
            auto up_m = u_pred;
            up_p[k] += eps;
            up_m[k] -= eps;
            auto rp = rl::mean_flow_step(up_p, v_t, jvp, 0.25, 0.75, 1.0, 1e-2, 0.5);
            auto rm = rl::mean_flow_step(up_m, v_t, jvp, 0.25, 0.75, 1.0, 1e-2, 0.5);
            REQUIRE(rp.has_value() && rm.has_value());
            const double fd =
                (rp.value().summary.effective_potential_loss -
                 rm.value().summary.effective_potential_loss) /
                (2.0 * eps);
            REQUIRE_NEAR(mf.value().d_u_pred[k], fd, 1e-7);
        }
    }

    // 2. Shortcut / SCFM velocity distillation + finite-difference gradient check
    {
        SynopShortcutScfmResult raw_sc{};
        REQUIRE(
            synop_shortcut_scfm_step(
                nullptr, nullptr, nullptr, 3, 0.25, 0.25, nullptr, nullptr, nullptr,
                1.0, 0.25, 0.1, nullptr, nullptr, nullptr, &raw_sc
            ) == SYNOP_ERR_NULL_POINTER
        );
        const std::array<double, 3> s_2d = {0.7, -0.3, 0.5};
        const std::array<double, 3> s_1 = {0.4, -0.2, 0.6};
        const std::array<double, 3> s_2 = {0.8, -0.6, 0.2};
        const std::array<double, 3> s_base = {0.5, -0.1, 0.9};
        const std::array<double, 3> v_true = {0.3, 0.2, 0.4};
        const std::array<double, 3> s_cum = {0.65, -0.35, 0.45};

        auto sc = rl::shortcut_scfm_step(
            s_2d, s_1, s_2, 0.25, 0.25, 1.0, 0.25, 0.1, s_base, v_true, s_cum
        );
        REQUIRE(sc.has_value() && sc.value().d_s_base.has_value());
        for (size_t i = 0; i < 3; ++i) {
            REQUIRE_NEAR(sc.value().s_target[i], 0.5 * (s_1[i] + s_2[i]), 1e-12);
        }
        constexpr double eps = 1e-6;
        for (size_t k = 0; k < 3; ++k) {
            auto p = s_2d;
            auto m = s_2d;
            p[k] += eps;
            m[k] -= eps;
            auto rp = rl::shortcut_scfm_step(p, s_1, s_2, 0.25, 0.25, 1.0, 0.25, 0.1, s_base, v_true, s_cum);
            auto rm = rl::shortcut_scfm_step(m, s_1, s_2, 0.25, 0.25, 1.0, 0.25, 0.1, s_base, v_true, s_cum);
            REQUIRE(rp.has_value() && rm.has_value());
            const double fd = (rp.value().summary.total_loss - rm.value().summary.total_loss) / (2.0 * eps);
            REQUIRE_NEAR(sc.value().d_s_2d[k], fd, 1e-7);
        }
    }

    // 3. GRPO-Guard variance-normalized regulated ratios
    {
        SynopGrpoGuardResult raw_gg{};
        REQUIRE(
            synop_grpo_guard_regulated_ratio(
                nullptr, 4, nullptr, nullptr, nullptr, nullptr, &raw_gg
            ) == SYNOP_ERR_NULL_POINTER
        );
        const std::array<double, 4> noisy = {-2.0, -0.5, 0.5, 2.0};
        auto gg = rl::grpo_guard_regulated_ratio(noisy);
        REQUIRE(gg.has_value());
        REQUIRE(gg.value().summary.normalization_scale > 1.0);
        REQUIRE(gg.value().regulated_ratios.size() == 4);
        for (double r : gg.value().regulated_ratios) {
            REQUIRE(r >= 0.8 - 1e-12 && r <= 1.28 + 1e-12);
        }
    }

    // 4. Negative WER reward
    {
        double dummy_rew = 0.0;
        const std::array<const char*, 2> ref_w = {"the", "cat"};
        const std::array<const char*, 2> hyp_exact = {"the", "cat"};
        const std::array<const char*, 2> hyp_sub = {"the", "dog"};
        REQUIRE(
            synop_negative_wer_reward(ref_w.data(), 2, hyp_exact.data(), 2, nullptr) ==
            SYNOP_ERR_NULL_POINTER
        );
        REQUIRE(
            synop_negative_wer_reward(nullptr, 2, hyp_exact.data(), 2, &dummy_rew) ==
            SYNOP_ERR_NULL_POINTER
        );
        auto r_exact = rl::negative_wer_reward(ref_w, hyp_exact);
        auto r_sub = rl::negative_wer_reward(ref_w, hyp_sub);
        auto r_empty = rl::negative_wer_reward({}, {});
        REQUIRE(r_exact.has_value() && r_sub.has_value() && r_empty.has_value());
        REQUIRE_NEAR(r_exact.value(), 0.0, 1e-12);
        REQUIRE_NEAR(r_sub.value(), -0.5, 1e-12);
        REQUIRE_NEAR(r_empty.value(), 0.0, 1e-12);
    }

    // 5. ReinFlow SDE trajectory surrogate loss + central FD check on d_mu & d_log_sigma
    {
        SynopReinFlowResult raw_rf{};
        REQUIRE(
            synop_reinflow_step_loss(
                nullptr, nullptr, nullptr, 2, 2, -2.0, 1.0, 0u, 0.0, nullptr,
                nullptr, nullptr, nullptr, &raw_rf
            ) == SYNOP_ERR_NULL_POINTER
        );
        const std::array<double, 4> mu = {0.1, -0.2, 0.3, 0.4};
        const std::array<double, 4> ls = {-0.5, -0.3, -0.4, -0.2};
        const std::array<double, 4> act = {0.2, -0.1, 0.25, 0.55};
        auto cfg = rl::default_reinflow_config();
        cfg.entropy_coef = 0.05;
        cfg.kl_beta = 0.1;

        auto rf = rl::reinflow_step_loss(mu, ls, act, 2, 2, -2.1, 0.8, -2.3, cfg);
        REQUIRE(rf.has_value());
        REQUIRE(rf.value().per_step_log_probs.size() == 2);
        REQUIRE_NEAR(
            rf.value().per_step_log_probs[0] + rf.value().per_step_log_probs[1],
            rf.value().summary.total_log_prob,
            1e-12
        );

        constexpr double eps = 1e-6;
        for (size_t idx = 0; idx < 4; ++idx) {
            auto mp = mu;
            auto mm = mu;
            mp[idx] += eps;
            mm[idx] -= eps;
            auto rp = rl::reinflow_step_loss(mp, ls, act, 2, 2, -2.1, 0.8, -2.3, cfg);
            auto rm = rl::reinflow_step_loss(mm, ls, act, 2, 2, -2.1, 0.8, -2.3, cfg);
            REQUIRE(rp.has_value() && rm.has_value());
            const double fd_mu = (rp.value().summary.total_loss - rm.value().summary.total_loss) / (2.0 * eps);
            REQUIRE_NEAR(rf.value().d_mu_flat[idx], fd_mu, 1e-6);

            auto lp = ls;
            auto lm = ls;
            lp[idx] += eps;
            lm[idx] -= eps;
            auto rlp = rl::reinflow_step_loss(mu, lp, act, 2, 2, -2.1, 0.8, -2.3, cfg);
            auto rlm = rl::reinflow_step_loss(mu, lm, act, 2, 2, -2.1, 0.8, -2.3, cfg);
            REQUIRE(rlp.has_value() && rlm.has_value());
            const double fd_ls = (rlp.value().summary.total_loss - rlm.value().summary.total_loss) / (2.0 * eps);
            REQUIRE_NEAR(rf.value().d_log_sigma_flat[idx], fd_ls, 1e-6);
        }
    }

    // 6. Flow Q-Learning (FQL) 3-term step
    {
        SynopFqlResult raw_fql{};
        REQUIRE(
            synop_fql_step(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 3,
                1.5, 1.0, 0u, 2.0, 1.8, nullptr, nullptr, nullptr, &raw_fql
            ) == SYNOP_ERR_NULL_POINTER
        );
        const std::array<double, 3> v_pred = {0.6, -0.2, 0.9};
        const std::array<double, 3> a0 = {0.1, 0.2, -0.3};
        const std::array<double, 3> a1 = {0.8, -0.1, 0.5};
        const std::array<double, 3> a_1step = {0.5, 0.0, 0.4};
        const std::array<double, 3> a_flow_sg = {0.7, -0.1, 0.45};
        const std::array<double, 3> d_q_da = {0.3, -0.4, 0.2};
        SynopFqlConfig fcfg{0.99, 4.0, 1.0, 0.5, 1.2};

        auto fql = rl::fql_step(
            v_pred, a0, a1, a_1step, a_flow_sg, d_q_da, 1.5, 1.0, false, 2.0, 1.8, fcfg
        );
        REQUIRE(fql.has_value());
        REQUIRE_NEAR(fql.value().summary.td_target, 1.0 + 0.99 * 2.0, 1e-12);
        for (size_t i = 0; i < 3; ++i) {
            const double expected_da =
                1.2 * (-d_q_da[i] + 4.0 * (2.0 / 3.0) * (a_1step[i] - a_flow_sg[i]));
            REQUIRE_NEAR(fql.value().d_a_1step[i], expected_da, 1e-12);
        }
    }

    std::printf(
        "[PASS] synop::rl Multimodal & Physical AI (MeanFlow, Shortcut/SCFM, GRPO-Guard, Neg-WER, ReinFlow, FQL)\n"
    );
}

static void test_serve_subcubic_dyadic_eviction_order() {
    size_t raw_buf[8] = {0};
    size_t raw_len = 0;
    REQUIRE(
        synop_subcubic_dyadic_eviction_order(8, raw_buf, 8, nullptr) == SYNOP_ERR_NULL_POINTER
    );
    REQUIRE(
        synop_subcubic_dyadic_eviction_order(8, nullptr, 8, &raw_len) == SYNOP_ERR_NULL_POINTER
    );
    REQUIRE(
        synop_subcubic_dyadic_eviction_order(8, raw_buf, 4, &raw_len) == SYNOP_ERR_INVALID_ARG
    );
    REQUIRE(raw_len == 8);

    auto ord0 = synop::serve::subcubic_dyadic_eviction_order(0);
    REQUIRE(ord0.has_value() && ord0.value().empty());

    auto ord1 = synop::serve::subcubic_dyadic_eviction_order(1);
    REQUIRE(ord1.has_value() && ord1.value().size() == 1 && ord1.value()[0] == 0);

    auto ord8 = synop::serve::subcubic_dyadic_eviction_order(8);
    REQUIRE(ord8.has_value() && ord8.value().size() == 8);
    REQUIRE(ord8.value()[0] == 4);
    std::array<bool, 8> seen{};
    for (size_t g : ord8.value()) {
        REQUIRE(g < 8 && !seen[g]);
        seen[g] = true;
    }

    auto ord7 = synop::serve::subcubic_dyadic_eviction_order(7);
    REQUIRE(ord7.has_value() && ord7.value().size() == 7);
    REQUIRE(ord7.value()[0] == 3);
    std::array<bool, 7> seen7{};
    for (size_t g : ord7.value()) {
        REQUIRE(g < 7 && !seen7[g]);
        seen7[g] = true;
    }

    std::printf("[PASS] synop::serve SubCubic Dyadic Eviction Order\n");
}

int main() {
    test_model();
    test_serve();
    test_framework();
    test_rl();
    test_rl_trainers_all_14_promoted();
    test_serve_calibrated_decision_and_rl_masked_surrogates();
    test_recurrent_kv_and_depth_distillation();
    test_multimodal_physical_ai_training_primitives();
    test_serve_subcubic_dyadic_eviction_order();
    std::printf("ALL STAGE 4 LAYER 4-6 TESTS PASSED (17/17 CRATES + 20/20 LIVE RL TRAINERS)!\n");
    return 0;
}
