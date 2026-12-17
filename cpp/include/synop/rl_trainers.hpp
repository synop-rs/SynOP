#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "synop/rl.hpp"
#include "synop/synop_c_rl_trainers.h"

namespace synop::rl {

// ============================================================================
// Default POD Config Factories (14 Trainers)
// ============================================================================

[[nodiscard]] inline SynopRlEnvPpoConfig default_env_ppo_config() noexcept {
    SynopRlEnvPpoConfig cfg{};
    cfg.learning_rate = 3e-4;
    cfg.max_grad_norm = 0.5;
    cfg.gamma = 0.99;
    cfg.gae_lambda = 0.95;
    cfg.clip_range = 0.2;
    cfg.vf_coef = 0.5;
    cfg.entropy_coef = 0.01;
    cfg.seed = 42;
    cfg.num_envs = 2;
    cfg.obs_dim = 4;
    cfg.action_dim = 2;
    cfg.rollout_steps = 8;
    cfg.ppo_epochs = 2;
    cfg.is_discrete = 0;
    return cfg;
}

[[nodiscard]] inline SynopRlSacConfig default_sac_config() noexcept {
    SynopRlSacConfig cfg{};
    cfg.learning_rate = 3e-4;
    cfg.max_grad_norm = 1.0;
    cfg.gamma = 0.99;
    cfg.tau = 0.005;
    cfg.initial_alpha = 0.2;
    cfg.target_entropy = -1.0;
    cfg.alpha_lr = 3e-4;
    cfg.per_alpha = 0.6;
    cfg.per_beta = 0.4;
    cfg.seed = 42;
    cfg.obs_dim = 4;
    cfg.action_dim = 2;
    cfg.batch_size = 8;
    cfg.learning_starts = 8;
    cfg.replay_capacity = 1024;
    cfg.auto_alpha = 1;
    cfg.use_prioritized_replay = 0;
    return cfg;
}

[[nodiscard]] inline SynopRlDqnConfig default_dqn_config() noexcept {
    SynopRlDqnConfig cfg{};
    cfg.learning_rate = 1e-3;
    cfg.max_grad_norm = 1.0;
    cfg.gamma = 0.99;
    cfg.target_tau = 1.0;
    cfg.huber_delta = 1.0;
    cfg.eps_start = 1.0;
    cfg.eps_end = 0.05;
    cfg.per_alpha = 0.6;
    cfg.per_beta = 0.4;
    cfg.seed = 42;
    cfg.obs_dim = 4;
    cfg.num_actions = 4;
    cfg.batch_size = 8;
    cfg.learning_starts = 8;
    cfg.target_update_every = 4;
    cfg.eps_decay_steps = 200;
    cfg.replay_capacity = 1024;
    cfg.use_prioritized_replay = 0;
    return cfg;
}

[[nodiscard]] inline SynopRlDreamerConfig default_dreamer_config() noexcept {
    SynopRlDreamerConfig cfg{};
    cfg.learning_rate = 3e-4;
    cfg.max_grad_norm = 1.0;
    cfg.world_model_lr = 3e-4;
    cfg.gamma = 0.99;
    cfg.gae_lambda = 0.95;
    cfg.per_alpha = 0.6;
    cfg.per_beta = 0.4;
    cfg.seed = 42;
    cfg.obs_dim = 4;
    cfg.action_dim = 2;
    cfg.latent_dim = 8;
    cfg.batch_size = 4;
    cfg.learning_starts = 4;
    cfg.imagination_horizon = 4;
    cfg.replay_capacity = 1024;
    cfg.use_prioritized_replay = 0;
    return cfg;
}

[[nodiscard]] inline SynopRlFlowGrpoConfig default_flow_grpo_config() noexcept {
    SynopRlFlowGrpoConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.clip_low = 0.1;
    cfg.clip_high = 0.1;
    cfg.kl_beta = 0.02;
    cfg.video_early_step_boost = 1.0f;
    cfg.group_size = 2;
    cfg.ppo_epochs = 1;
    cfg.kl_kind = SYNOP_RL_KL_K3;
    cfg.advantage_kind = SYNOP_RL_GRPO_ADV_STANDARD;
    cfg.max_steps = 32;
    cfg.max_sample_len = 256;
    cfg.weight_sync_every = 0;
    cfg.use_cached_ref = 1;
    return cfg;
}

[[nodiscard]] inline SynopRlDiffusionDpoConfig default_diffusion_dpo_config() noexcept {
    SynopRlDiffusionDpoConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.beta = 100.0;
    return cfg;
}

[[nodiscard]] inline SynopRlReflConfig default_refl_config() noexcept {
    SynopRlReflConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.reward_scale = 1.0;
    cfg.anchor_weight = 0.1;
    cfg.trunc_backprop_steps = 1;
    return cfg;
}

[[nodiscard]] inline SynopRlVideoGrpoConfig default_video_grpo_config() noexcept {
    SynopRlVideoGrpoConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.clip_low = 0.1;
    cfg.clip_high = 0.1;
    cfg.kl_beta = 0.02;
    cfg.temporal_smoothness_penalty = 0.1;
    cfg.flicker_penalty = 0.2;
    cfg.early_chunk_weight = 1.25f;
    cfg.group_size = 2;
    cfg.ppo_epochs = 1;
    cfg.kl_kind = SYNOP_RL_KL_K3;
    cfg.advantage_kind = SYNOP_RL_GRPO_ADV_STANDARD;
    cfg.max_chunks = 16;
    cfg.max_frames = 32;
    cfg.frame_latent_dim = 8;
    cfg.weight_sync_every = 0;
    cfg.use_cached_ref = 1;
    return cfg;
}

[[nodiscard]] inline SynopRlSelfForcingConfig default_self_forcing_config() noexcept {
    SynopRlSelfForcingConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.fake_score_lr = 2e-4;
    cfg.boundary_continuity_weight = 0.1;
    cfg.fake_score_steps_per_gen_step = 2;
    cfg.grad_horizon_chunks = 0;
    cfg.weight_sync_every = 0;
    cfg.normalize_dmd_grad = 1;
    return cfg;
}

[[nodiscard]] inline SynopRlAudioLmGrpoConfig default_audio_lm_grpo_config() noexcept {
    SynopRlAudioLmGrpoConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.clip_low = 0.2;
    cfg.clip_high = 0.2;
    cfg.kl_beta = 0.04;
    cfg.text_weight = 1.0;
    cfg.alignment_penalty_weight = 0.05;
    cfg.min_frames_per_tok = 1.0;
    cfg.max_frames_per_tok = 8.0;
    cfg.codebook_weights[0] = 1.0;
    cfg.codebook_weights[1] = 0.5;
    cfg.codebook_weights[2] = 0.25;
    cfg.codebook_weights[3] = 0.25;
    cfg.num_codebooks = 2;
    cfg.group_size = 2;
    cfg.ppo_epochs = 1;
    cfg.kl_kind = SYNOP_RL_KL_K3;
    cfg.advantage_kind = SYNOP_RL_GRPO_ADV_STANDARD;
    cfg.max_text_len = 64;
    cfg.max_audio_frames = 64;
    cfg.weight_sync_every = 0;
    cfg.use_cached_ref = 1;
    return cfg;
}

[[nodiscard]] inline SynopRlAudioLmDpoConfig default_audio_lm_dpo_config() noexcept {
    SynopRlAudioLmDpoConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.beta = 0.1;
    cfg.label_smoothing = 0.0;
    cfg.simpo_gamma = 0.5;
    cfg.text_weight = 1.0;
    cfg.codebook_weights[0] = 1.0;
    cfg.codebook_weights[1] = 0.5;
    cfg.codebook_weights[2] = 0.25;
    cfg.codebook_weights[3] = 0.25;
    cfg.dpo_kind = SYNOP_RL_DPO_SIGMOID;
    cfg.num_codebooks = 2;
    cfg.length_normalize = 1;
    cfg.use_cached_ref = 0;
    return cfg;
}

[[nodiscard]] inline SynopRlAudioLmOpdConfig default_audio_lm_opd_config() noexcept {
    SynopRlAudioLmOpdConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.text_weight = 1.0;
    cfg.acoustic_anchor_weight = 0.2;
    cfg.jsd_beta = 0.5;
    cfg.skew_alpha = 0.1;
    cfg.codebook_weights[0] = 1.0;
    cfg.codebook_weights[1] = 0.5;
    cfg.codebook_weights[2] = 0.25;
    cfg.codebook_weights[3] = 0.25;
    cfg.mode = SYNOP_RL_AUDIO_OPD_SPEECH_TO_SPEECH;
    cfg.opd_kind = SYNOP_RL_OPD_REVERSE_KL;
    cfg.num_codebooks = 2;
    cfg.group_size = 2;
    cfg.max_text_len = 64;
    cfg.max_audio_frames = 64;
    cfg.weight_sync_every = 0;
    return cfg;
}

[[nodiscard]] inline SynopRlDmdConfig default_dmd_config() noexcept {
    SynopRlDmdConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.fake_score_lr = 2e-4;
    cfg.gan_weight = 0.0;
    cfg.regression_anchor_weight = 0.0;
    cfg.fake_score_steps_per_gen_step = 2;
    cfg.weight_sync_every = 0;
    cfg.normalize_dmd_grad = 1;
    return cfg;
}

[[nodiscard]] inline SynopRlScmConfig default_scm_config() noexcept {
    SynopRlScmConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.huber_c = 0.05;
    cfg.tangent_warmup_steps = 10;
    return cfg;
}

// ============================================================================
// High-Level C++20 Batch & Callback Types
// ============================================================================

struct ConditioningPrompt {
    uint64_t prompt_id{0};
    std::vector<float> conditioning;
};

struct ControlActResult {
    float log_prob{0.0f};
    float value{0.0f};
};

struct ControlEvalResult {
    float log_prob{0.0f};
    float value{0.0f};
    float entropy{0.0f};
};

struct ControlUpdateInput {
    std::span<const float> obs_flat;
    size_t obs_dim{0};
    std::span<const float> actions_flat;
    size_t action_stride{0};
    std::span<const float> log_prob_grads;
    std::span<const float> returns;
    double vf_coef{0.5};
    double learning_rate{0.0};
    std::optional<double> max_grad_norm;
};

struct SacQPair {
    float q1{0.0f};
    float q2{0.0f};
};

struct SacCriticsUpdateInput {
    std::span<const float> obs_flat;
    size_t obs_dim{0};
    std::span<const float> actions_flat;
    size_t action_dim{0};
    std::span<const float> targets;
    std::span<const float> is_weights;
    double learning_rate{0.0};
};

struct DqnUpdateInput {
    std::span<const float> obs_flat;
    size_t obs_dim{0};
    std::span<const uint32_t> actions;
    std::span<const float> targets;
    std::span<const float> is_weights;
    double huber_delta{1.0};
    double learning_rate{0.0};
};

struct WorldUpdateInput {
    std::span<const float> obs_flat;
    size_t obs_dim{0};
    std::span<const float> actions_flat;
    size_t action_dim{0};
    std::span<const float> rewards;
    std::span<const float> next_obs_flat;
    std::span<const uint8_t> terminated;
    double learning_rate{0.0};
};

struct WorldImagineViews {
    std::span<const float> start_obs_flat;
    size_t batch_size{0};
    size_t obs_dim{0};
    size_t horizon{0};
    size_t latent_dim{0};
    size_t action_dim{0};
    std::span<float> out_latents_flat;
    std::span<float> out_actions_flat;
    std::span<float> out_rewards_flat;
    std::span<float> out_continues_flat;
    std::span<float> out_values_flat;
    std::span<float> out_log_probs_flat;
};

struct WorldUpdateAcInput {
    std::span<const float> latents_flat;
    std::span<const float> lambda_returns_flat;
    std::span<const float> advantages_flat;
    size_t batch_size{0};
    size_t horizon{0};
    size_t latent_dim{0};
    double learning_rate{0.0};
};

struct WorldUpdateAcResult {
    double actor_loss{0.0};
    double critic_loss{0.0};
    double grad_norm{0.0};
    std::optional<uint64_t> weight_generation;
};

struct DenoisingSampleView {
    uint64_t sample_id{0};
    uint64_t group_id{0};
    std::span<const float> timesteps;
    std::span<const float> step_log_probs;
    std::span<const float> final_sample;
    std::span<const float> prompt_embedding;
};

struct DenoisingRolloutOutput {
    std::array<size_t, 5> latent_shape{1, 1, 1, 1, 1};
    std::vector<float> timesteps;
    std::vector<float> step_log_probs;
    std::vector<float> step_ref_log_probs;
    std::vector<float> final_sample;
};

struct DiffusionDpoPairInput {
    uint64_t prompt_id{0};
    std::vector<float> chosen_pred;
    std::vector<float> chosen_target;
    std::vector<float> chosen_ref;
    std::vector<float> rejected_pred;
    std::vector<float> rejected_target;
    std::vector<float> rejected_ref;
};

struct ReflTrajectoryInput {
    std::vector<float> pred;
    std::vector<float> ref;
    std::vector<float> final_sample;
    std::vector<float> prompt_embedding;
};

struct VideoSampleView {
    uint64_t sample_id{0};
    uint64_t group_id{0};
    std::span<const float> chunk_log_probs;
    std::span<const float> frame_latents_flat;
    size_t num_frames{0};
    size_t frame_latent_dim{0};
    std::span<const float> conditioning;
};

struct VideoRolloutOutput {
    std::array<size_t, 5> latent_shape{1, 2, 1, 1, 1};
    std::vector<float> chunk_log_probs;
    std::vector<float> chunk_ref_log_probs;
    std::vector<float> frame_latents_flat;
    size_t num_frames{0};
    float fps{24.0f};
};

struct SelfForcingVideoItemInput {
    std::vector<std::vector<float>> chunk_noises;
    std::vector<std::vector<float>> chunk_diff_noises;
    std::vector<float> chunk_timesteps;
    std::vector<float> prompt_conditioning;
};

struct AudioLmSampleView {
    uint64_t sample_id{0};
    uint64_t group_id{0};
    std::span<const uint32_t> text_ids;
    std::span<const uint32_t> cb_tokens_flat;
    size_t num_codebooks{0};
    size_t audio_frames{0};
};

struct AudioLmRolloutOutput {
    std::vector<uint32_t> text_ids;
    std::vector<float> text_old_log_probs;
    std::vector<float> text_ref_log_probs;
    std::vector<std::vector<uint32_t>> codebook_tokens;
    std::vector<std::vector<float>> codebook_old_log_probs;
    std::vector<std::vector<float>> codebook_ref_log_probs;
    uint32_t sample_rate_hz{24000};
    float frame_rate_hz{25.0f};
};

struct AudioLmDpoPairInput {
    uint64_t prompt_id{0};
    std::vector<uint32_t> chosen_text_ids;
    std::vector<uint32_t> chosen_cb_tokens_flat;
    size_t chosen_audio_frames{0};
    std::vector<uint32_t> rejected_text_ids;
    std::vector<uint32_t> rejected_cb_tokens_flat;
    size_t rejected_audio_frames{0};
};

struct GeneratorApplyStepInput {
    std::span<const float> noise_flat;
    std::span<const size_t> noise_lens;
    std::span<const float> conds_flat;
    std::span<const size_t> cond_lens;
    std::span<const float> timesteps;
    std::span<const float> output_grads_flat;
    std::span<const size_t> grad_lens;
    double learning_rate{0.0};
    std::optional<double> max_grad_norm;
};

struct ScoreCriticUpdateInput {
    std::span<const float> noisy_flat;
    std::span<const size_t> noisy_lens;
    std::span<const float> conds_flat;
    std::span<const size_t> cond_lens;
    std::span<const float> timesteps;
    std::span<const float> targets_flat;
    double learning_rate{0.0};
};

struct GanUpdateInput {
    std::span<const float> real_noisy_flat;
    std::span<const float> fake_noisy_flat;
    std::span<const size_t> latent_lens;
    std::span<const float> conds_flat;
    std::span<const size_t> cond_lens;
    std::span<const float> timesteps;
    double learning_rate{0.0};
};

struct DmdBatchItemInput {
    std::vector<float> noise;
    std::vector<float> diffusion_noise;
    std::vector<float> conditioning;
    float timestep{0.5f};
    std::optional<std::vector<float>> real_sample;
    std::optional<std::vector<float>> ode_anchor;
};

struct ScmBatchItemInput {
    std::vector<float> clean_sample;
    std::vector<float> noise;
    std::vector<float> conditioning;
    float t_high{0.6f};
    float t_low{0.4f};
};

namespace detail {

struct FlattenedCondPrompts {
    std::vector<uint64_t> ids;
    std::vector<float> conds_flat;
    std::vector<size_t> lens;
};

inline FlattenedCondPrompts flatten_cond_prompts(std::span<const ConditioningPrompt> prompts) {
    FlattenedCondPrompts out{};
    out.ids.reserve(prompts.size());
    out.lens.reserve(prompts.size());
    for (const auto& p : prompts) {
        out.ids.push_back(p.prompt_id);
        out.lens.push_back(p.conditioning.size());
        out.conds_flat.insert(out.conds_flat.end(), p.conditioning.begin(), p.conditioning.end());
    }
    return out;
}

inline size_t sum_lens_c(const size_t* lens, size_t count) noexcept {
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        total += lens[i];
    }
    return total;
}

template <typename ResetFn>
inline SynopStatus invoke_env_reset(
    ResetFn& fn,
    size_t env_idx,
    bool has_seed,
    uint64_t seed,
    float* out_obs,
    size_t obs_dim
) noexcept {
    const Expected<void> res = fn(
        env_idx,
        has_seed ? std::optional<uint64_t>(seed) : std::nullopt,
        std::span<float>(out_obs, obs_dim)
    );
    return res ? SYNOP_OK : res.error().code;
}

template <typename StepFn>
inline SynopStatus invoke_env_step(
    StepFn& fn,
    size_t env_idx,
    const float* act,
    size_t act_dim,
    float* out_obs,
    size_t obs_dim,
    float* out_reward,
    bool* out_terminated,
    bool* out_truncated
) noexcept {
    const Expected<EnvStepOutput> res =
        fn(env_idx, std::span<const float>(act, act_dim), std::span<float>(out_obs, obs_dim));
    if (!res) {
        return res.error().code;
    }
    *out_reward = res.value().reward;
    *out_terminated = res.value().terminated;
    *out_truncated = res.value().truncated;
    return SYNOP_OK;
}

template <typename Fn>
inline SynopStatus invoke_gen_fwd(
    Fn& fn,
    const float* inp,
    size_t ld,
    const float* c,
    size_t cd,
    float t,
    float* out,
    size_t ol
) noexcept {
    const Expected<void> res = fn(
        std::span<const float>(inp, ld),
        std::span<const float>(c, cd),
        t,
        std::span<float>(out, ol)
    );
    return res ? SYNOP_OK : res.error().code;
}

template <typename Fn>
inline SynopStatus invoke_gen_step(
    Fn& fn,
    const float* nf,
    const size_t* nl,
    const float* cf,
    const size_t* cl,
    const float* ts,
    const float* gf,
    const size_t* gl,
    size_t bs,
    double lr,
    bool hc,
    double clip,
    double* out_gn,
    uint64_t* inout_gen
) noexcept {
    const GeneratorApplyStepInput in{
        std::span<const float>(nf, sum_lens_c(nl, bs)),
        std::span<const size_t>(nl, bs),
        std::span<const float>(cf, sum_lens_c(cl, bs)),
        std::span<const size_t>(cl, bs),
        std::span<const float>(ts, bs),
        std::span<const float>(gf, sum_lens_c(gl, bs)),
        std::span<const size_t>(gl, bs),
        lr,
        hc ? std::optional<double>(clip) : std::nullopt,
    };
    const Expected<ApplyStepResult> res = fn(in);
    if (!res) {
        return res.error().code;
    }
    *out_gn = res.value().grad_norm;
    if (res.value().weight_generation.has_value()) {
        *inout_gen = res.value().weight_generation.value();
    }
    return SYNOP_OK;
}

template <typename Fn>
inline SynopStatus invoke_score_upd(
    Fn& fn,
    const float* nf,
    const size_t* nl,
    const float* cf,
    const size_t* cl,
    const float* ts,
    const float* tf,
    size_t bs,
    double lr,
    double* out_gn
) noexcept {
    const size_t n_tot = sum_lens_c(nl, bs);
    const ScoreCriticUpdateInput in{
        std::span<const float>(nf, n_tot),
        std::span<const size_t>(nl, bs),
        std::span<const float>(cf, sum_lens_c(cl, bs)),
        std::span<const size_t>(cl, bs),
        std::span<const float>(ts, bs),
        std::span<const float>(tf, n_tot),
        lr,
    };
    const Expected<double> res = fn(in);
    if (!res) {
        return res.error().code;
    }
    *out_gn = res.value();
    return SYNOP_OK;
}

} // namespace detail

// ============================================================================
// 1. Control & World RL Trainers (4): EnvPpo, Sac, Dqn, Dreamer
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopEnvPpoTrainerHandle`.
class EnvPpoTrainer {
public:
    EnvPpoTrainer() noexcept : handle_(nullptr) {}
    explicit EnvPpoTrainer(SynopEnvPpoTrainerHandle* raw) noexcept : handle_(raw) {}
    EnvPpoTrainer(EnvPpoTrainer&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
    EnvPpoTrainer& operator=(EnvPpoTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    EnvPpoTrainer(const EnvPpoTrainer&) = delete;
    EnvPpoTrainer& operator=(const EnvPpoTrainer&) = delete;
    ~EnvPpoTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_env_ppo_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopEnvPpoTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopEnvPpoTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<EnvPpoTrainer> create_raw(
        const SynopRlEnvPpoConfig& config,
        SynopRlControlActFn act_fn,
        SynopRlControlValueFn value_fn,
        SynopRlControlEvalFn eval_fn,
        SynopRlControlUpdateFn update_fn,
        SynopRlEnvResetFn env_reset_fn,
        SynopRlEnvStepFn env_step_fn,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopEnvPpoTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_env_ppo_trainer_new(
            &config,
            act_fn,
            value_fn,
            eval_fn,
            update_fn,
            env_reset_fn,
            env_step_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return EnvPpoTrainer(raw);
    }

    template <
        typename ActFn,
        typename ValFn,
        typename EvalFn,
        typename UpdateFn,
        typename ResetFn,
        typename StepFn>
    [[nodiscard]] static Expected<EnvPpoTrainer> create(
        const SynopRlEnvPpoConfig& config,
        ActFn&& act_fn,
        ValFn&& value_fn,
        EvalFn&& eval_fn,
        UpdateFn&& update_fn,
        ResetFn&& env_reset_fn,
        StepFn&& env_step_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<ActFn> act;
            std::decay_t<ValFn> val;
            std::decay_t<EvalFn> eval;
            std::decay_t<UpdateFn> upd;
            std::decay_t<ResetFn> env_reset;
            std::decay_t<StepFn> env_step;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<ActFn>(act_fn),
            std::forward<ValFn>(value_fn),
            std::forward<EvalFn>(eval_fn),
            std::forward<UpdateFn>(update_fn),
            std::forward<ResetFn>(env_reset_fn),
            std::forward<StepFn>(env_step_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate EnvPpoTrainer bundle");
        }
        struct Thunk {
            static SynopStatus act(
                const float* o,
                size_t od,
                void* ud,
                float* oa,
                size_t ad,
                float* olp,
                float* ov
            ) noexcept {
                const Expected<ControlActResult> r = static_cast<Bundle*>(ud)->act(
                    std::span<const float>(o, od), std::span<float>(oa, ad)
                );
                if (!r) return r.error().code;
                *olp = r.value().log_prob;
                *ov = r.value().value;
                return SYNOP_OK;
            }
            static SynopStatus val(const float* o, size_t od, void* ud, float* ov) noexcept {
                const Expected<float> r = static_cast<Bundle*>(ud)->val(std::span<const float>(o, od));
                if (!r) return r.error().code;
                *ov = r.value();
                return SYNOP_OK;
            }
            static SynopStatus eval(
                const float* o,
                size_t od,
                const float* a,
                size_t ad,
                void* ud,
                float* olp,
                float* ov,
                float* oe
            ) noexcept {
                const Expected<ControlEvalResult> r = static_cast<Bundle*>(ud)->eval(
                    std::span<const float>(o, od), std::span<const float>(a, ad)
                );
                if (!r) return r.error().code;
                *olp = r.value().log_prob;
                *ov = r.value().value;
                *oe = r.value().entropy;
                return SYNOP_OK;
            }
            static SynopStatus upd(
                const float* o,
                size_t od,
                const float* a,
                size_t as,
                const float* lpg,
                const float* rets,
                size_t cnt,
                double vfc,
                double lr,
                bool hc,
                double clip,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                const ControlUpdateInput in{
                    std::span<const float>(o, cnt * od),
                    od,
                    std::span<const float>(a, cnt * as),
                    as,
                    std::span<const float>(lpg, cnt),
                    std::span<const float>(rets, cnt),
                    vfc,
                    lr,
                    hc ? std::optional<double>(clip) : std::nullopt,
                };
                const Expected<ApplyStepResult> r = static_cast<Bundle*>(ud)->upd(in);
                if (!r) return r.error().code;
                *gn = r.value().grad_norm;
                if (r.value().weight_generation.has_value()) {
                    *gen = r.value().weight_generation.value();
                }
                return SYNOP_OK;
            }
            static SynopStatus reset(
                size_t idx, bool hs, uint64_t s, void* ud, float* oo, size_t od
            ) noexcept {
                return detail::invoke_env_reset(static_cast<Bundle*>(ud)->env_reset, idx, hs, s, oo, od);
            }
            static SynopStatus step(
                size_t idx,
                const float* a,
                size_t ad,
                void* ud,
                float* oo,
                size_t od,
                float* rew,
                bool* term,
                bool* trunc
            ) noexcept {
                return detail::invoke_env_step(
                    static_cast<Bundle*>(ud)->env_step, idx, a, ad, oo, od, rew, term, trunc
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::act,
            &Thunk::val,
            &Thunk::eval,
            &Thunk::upd,
            &Thunk::reset,
            &Thunk::step,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) {
            delete bundle;
        }
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step() noexcept {
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_env_ppo_trainer_step(handle_, &sum);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return sum;
    }

private:
    SynopEnvPpoTrainerHandle* handle_;
};
static_assert(sizeof(EnvPpoTrainer) == sizeof(void*), "EnvPpoTrainer must be 8-byte RAII handle");

/// 8-byte move-only RAII wrapper around `SynopSacTrainerHandle`.
class SacTrainer {
public:
    SacTrainer() noexcept : handle_(nullptr) {}
    explicit SacTrainer(SynopSacTrainerHandle* raw) noexcept : handle_(raw) {}
    SacTrainer(SacTrainer&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
    SacTrainer& operator=(SacTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    SacTrainer(const SacTrainer&) = delete;
    SacTrainer& operator=(const SacTrainer&) = delete;
    ~SacTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_sac_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopSacTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopSacTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<SacTrainer> create_raw(
        const SynopRlSacConfig& config,
        SynopRlSacSampleFn sample_fn,
        SynopRlSacEvalQFn eval_q_fn,
        SynopRlSacEvalQFn eval_target_q_fn,
        SynopRlSacUpdateCriticsFn update_critics_fn,
        SynopRlSacUpdateActorFn update_actor_fn,
        SynopRlSoftTargetUpdateFn soft_update_fn,
        SynopRlEnvResetFn env_reset_fn,
        SynopRlEnvStepFn env_step_fn,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopSacTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_sac_trainer_new(
            &config,
            sample_fn,
            eval_q_fn,
            eval_target_q_fn,
            update_critics_fn,
            update_actor_fn,
            soft_update_fn,
            env_reset_fn,
            env_step_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SacTrainer(raw);
    }

    template <
        typename SampleFn,
        typename EvalQFn,
        typename EvalTargetQFn,
        typename UpdateCriticsFn,
        typename UpdateActorFn,
        typename SoftUpdateFn,
        typename ResetFn,
        typename StepFn>
    [[nodiscard]] static Expected<SacTrainer> create(
        const SynopRlSacConfig& config,
        SampleFn&& sample_fn,
        EvalQFn&& eval_q_fn,
        EvalTargetQFn&& eval_target_q_fn,
        UpdateCriticsFn&& update_critics_fn,
        UpdateActorFn&& update_actor_fn,
        SoftUpdateFn&& soft_update_fn,
        ResetFn&& env_reset_fn,
        StepFn&& env_step_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<SampleFn> sample;
            std::decay_t<EvalQFn> eval_q;
            std::decay_t<EvalTargetQFn> eval_tq;
            std::decay_t<UpdateCriticsFn> upd_c;
            std::decay_t<UpdateActorFn> upd_a;
            std::decay_t<SoftUpdateFn> soft;
            std::decay_t<ResetFn> env_reset;
            std::decay_t<StepFn> env_step;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<SampleFn>(sample_fn),
            std::forward<EvalQFn>(eval_q_fn),
            std::forward<EvalTargetQFn>(eval_target_q_fn),
            std::forward<UpdateCriticsFn>(update_critics_fn),
            std::forward<UpdateActorFn>(update_actor_fn),
            std::forward<SoftUpdateFn>(soft_update_fn),
            std::forward<ResetFn>(env_reset_fn),
            std::forward<StepFn>(env_step_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate SacTrainer bundle");
        }
        struct Thunk {
            static SynopStatus sample(
                const float* o, size_t od, bool det, void* ud, float* oa, size_t ad, float* olp
            ) noexcept {
                const Expected<float> r = static_cast<Bundle*>(ud)->sample(
                    std::span<const float>(o, od), det, std::span<float>(oa, ad)
                );
                if (!r) return r.error().code;
                *olp = r.value();
                return SYNOP_OK;
            }
            static SynopStatus eval_q(
                const float* o, size_t od, const float* a, size_t ad, void* ud, float* q1, float* q2
            ) noexcept {
                const Expected<SacQPair> r = static_cast<Bundle*>(ud)->eval_q(
                    std::span<const float>(o, od), std::span<const float>(a, ad)
                );
                if (!r) return r.error().code;
                *q1 = r.value().q1;
                *q2 = r.value().q2;
                return SYNOP_OK;
            }
            static SynopStatus eval_tq(
                const float* o, size_t od, const float* a, size_t ad, void* ud, float* q1, float* q2
            ) noexcept {
                const Expected<SacQPair> r = static_cast<Bundle*>(ud)->eval_tq(
                    std::span<const float>(o, od), std::span<const float>(a, ad)
                );
                if (!r) return r.error().code;
                *q1 = r.value().q1;
                *q2 = r.value().q2;
                return SYNOP_OK;
            }
            static SynopStatus upd_c(
                const float* o,
                size_t od,
                const float* a,
                size_t ad,
                const float* t,
                const float* w,
                size_t cnt,
                double lr,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                const SacCriticsUpdateInput in{
                    std::span<const float>(o, cnt * od),
                    od,
                    std::span<const float>(a, cnt * ad),
                    ad,
                    std::span<const float>(t, cnt),
                    std::span<const float>(w, cnt),
                    lr,
                };
                const Expected<ApplyStepResult> r = static_cast<Bundle*>(ud)->upd_c(in);
                if (!r) return r.error().code;
                *gn = r.value().grad_norm;
                if (r.value().weight_generation.has_value()) *gen = r.value().weight_generation.value();
                return SYNOP_OK;
            }
            static SynopStatus upd_a(
                const float* o,
                size_t od,
                size_t cnt,
                double alpha,
                double lr,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                const Expected<ApplyStepResult> r = static_cast<Bundle*>(ud)->upd_a(
                    std::span<const float>(o, cnt * od), od, alpha, lr
                );
                if (!r) return r.error().code;
                *gn = r.value().grad_norm;
                if (r.value().weight_generation.has_value()) *gen = r.value().weight_generation.value();
                return SYNOP_OK;
            }
            static SynopStatus soft(double tau, void* ud) noexcept {
                const Expected<void> r = static_cast<Bundle*>(ud)->soft(tau);
                return r ? SYNOP_OK : r.error().code;
            }
            static SynopStatus reset(
                size_t idx, bool hs, uint64_t s, void* ud, float* oo, size_t od
            ) noexcept {
                return detail::invoke_env_reset(static_cast<Bundle*>(ud)->env_reset, idx, hs, s, oo, od);
            }
            static SynopStatus step(
                size_t idx,
                const float* a,
                size_t ad,
                void* ud,
                float* oo,
                size_t od,
                float* rew,
                bool* term,
                bool* trunc
            ) noexcept {
                return detail::invoke_env_step(
                    static_cast<Bundle*>(ud)->env_step, idx, a, ad, oo, od, rew, term, trunc
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::sample,
            &Thunk::eval_q,
            &Thunk::eval_tq,
            &Thunk::upd_c,
            &Thunk::upd_a,
            &Thunk::soft,
            &Thunk::reset,
            &Thunk::step,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(size_t collect_steps = 1) noexcept {
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_sac_trainer_step(handle_, collect_steps, &sum);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return sum;
    }

private:
    SynopSacTrainerHandle* handle_;
};
static_assert(sizeof(SacTrainer) == sizeof(void*), "SacTrainer must be 8-byte RAII handle");

/// 8-byte move-only RAII wrapper around `SynopDqnTrainerHandle`.
class DqnTrainer {
public:
    DqnTrainer() noexcept : handle_(nullptr) {}
    explicit DqnTrainer(SynopDqnTrainerHandle* raw) noexcept : handle_(raw) {}
    DqnTrainer(DqnTrainer&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
    DqnTrainer& operator=(DqnTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    DqnTrainer(const DqnTrainer&) = delete;
    DqnTrainer& operator=(const DqnTrainer&) = delete;
    ~DqnTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_dqn_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopDqnTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopDqnTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<DqnTrainer> create_raw(
        const SynopRlDqnConfig& config,
        SynopRlDqnQValuesFn q_values_fn,
        SynopRlDqnQValuesFn target_q_values_fn,
        SynopRlDqnUpdateFn update_q_fn,
        SynopRlSoftTargetUpdateFn sync_target_fn,
        SynopRlEnvResetFn env_reset_fn,
        SynopRlEnvStepFn env_step_fn,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopDqnTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_dqn_trainer_new(
            &config,
            q_values_fn,
            target_q_values_fn,
            update_q_fn,
            sync_target_fn,
            env_reset_fn,
            env_step_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return DqnTrainer(raw);
    }

    template <
        typename QFn,
        typename TargetQFn,
        typename UpdateQFn,
        typename SyncFn,
        typename ResetFn,
        typename StepFn>
    [[nodiscard]] static Expected<DqnTrainer> create(
        const SynopRlDqnConfig& config,
        QFn&& q_values_fn,
        TargetQFn&& target_q_values_fn,
        UpdateQFn&& update_q_fn,
        SyncFn&& sync_target_fn,
        ResetFn&& env_reset_fn,
        StepFn&& env_step_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<QFn> q;
            std::decay_t<TargetQFn> tq;
            std::decay_t<UpdateQFn> upd;
            std::decay_t<SyncFn> sync;
            std::decay_t<ResetFn> env_reset;
            std::decay_t<StepFn> env_step;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<QFn>(q_values_fn),
            std::forward<TargetQFn>(target_q_values_fn),
            std::forward<UpdateQFn>(update_q_fn),
            std::forward<SyncFn>(sync_target_fn),
            std::forward<ResetFn>(env_reset_fn),
            std::forward<StepFn>(env_step_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate DqnTrainer bundle");
        }
        struct Thunk {
            static SynopStatus q(const float* o, size_t od, void* ud, float* oq, size_t na) noexcept {
                const Expected<void> r = static_cast<Bundle*>(ud)->q(
                    std::span<const float>(o, od), std::span<float>(oq, na)
                );
                return r ? SYNOP_OK : r.error().code;
            }
            static SynopStatus tq(const float* o, size_t od, void* ud, float* oq, size_t na) noexcept {
                const Expected<void> r = static_cast<Bundle*>(ud)->tq(
                    std::span<const float>(o, od), std::span<float>(oq, na)
                );
                return r ? SYNOP_OK : r.error().code;
            }
            static SynopStatus upd(
                const float* o,
                size_t od,
                const uint32_t* a,
                const float* t,
                const float* w,
                size_t cnt,
                double hd,
                double lr,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                const DqnUpdateInput in{
                    std::span<const float>(o, cnt * od),
                    od,
                    std::span<const uint32_t>(a, cnt),
                    std::span<const float>(t, cnt),
                    std::span<const float>(w, cnt),
                    hd,
                    lr,
                };
                const Expected<ApplyStepResult> r = static_cast<Bundle*>(ud)->upd(in);
                if (!r) return r.error().code;
                *gn = r.value().grad_norm;
                if (r.value().weight_generation.has_value()) *gen = r.value().weight_generation.value();
                return SYNOP_OK;
            }
            static SynopStatus sync(double tau, void* ud) noexcept {
                const Expected<void> r = static_cast<Bundle*>(ud)->sync(tau);
                return r ? SYNOP_OK : r.error().code;
            }
            static SynopStatus reset(
                size_t idx, bool hs, uint64_t s, void* ud, float* oo, size_t od
            ) noexcept {
                return detail::invoke_env_reset(static_cast<Bundle*>(ud)->env_reset, idx, hs, s, oo, od);
            }
            static SynopStatus step(
                size_t idx,
                const float* a,
                size_t ad,
                void* ud,
                float* oo,
                size_t od,
                float* rew,
                bool* term,
                bool* trunc
            ) noexcept {
                return detail::invoke_env_step(
                    static_cast<Bundle*>(ud)->env_step, idx, a, ad, oo, od, rew, term, trunc
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::q,
            &Thunk::tq,
            &Thunk::upd,
            &Thunk::sync,
            &Thunk::reset,
            &Thunk::step,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(size_t collect_steps = 1) noexcept {
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_dqn_trainer_step(handle_, collect_steps, &sum);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return sum;
    }

private:
    SynopDqnTrainerHandle* handle_;
};
static_assert(sizeof(DqnTrainer) == sizeof(void*), "DqnTrainer must be 8-byte RAII handle");

/// 8-byte move-only RAII wrapper around `SynopDreamerTrainerHandle`.
class DreamerTrainer {
public:
    DreamerTrainer() noexcept : handle_(nullptr) {}
    explicit DreamerTrainer(SynopDreamerTrainerHandle* raw) noexcept : handle_(raw) {}
    DreamerTrainer(DreamerTrainer&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
    DreamerTrainer& operator=(DreamerTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    DreamerTrainer(const DreamerTrainer&) = delete;
    DreamerTrainer& operator=(const DreamerTrainer&) = delete;
    ~DreamerTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_dreamer_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopDreamerTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopDreamerTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<DreamerTrainer> create_raw(
        const SynopRlDreamerConfig& config,
        SynopRlWorldUpdateFn update_wm_fn,
        SynopRlWorldImagineFn imagine_fn,
        SynopRlWorldUpdateAcFn update_ac_fn,
        SynopRlControlActFn act_real_fn,
        SynopRlEnvResetFn env_reset_fn,
        SynopRlEnvStepFn env_step_fn,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopDreamerTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_dreamer_trainer_new(
            &config,
            update_wm_fn,
            imagine_fn,
            update_ac_fn,
            act_real_fn,
            env_reset_fn,
            env_step_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return DreamerTrainer(raw);
    }

    template <
        typename UpdateWmFn,
        typename ImagineFn,
        typename UpdateAcFn,
        typename ActRealFn,
        typename ResetFn,
        typename StepFn>
    [[nodiscard]] static Expected<DreamerTrainer> create(
        const SynopRlDreamerConfig& config,
        UpdateWmFn&& update_wm_fn,
        ImagineFn&& imagine_fn,
        UpdateAcFn&& update_ac_fn,
        ActRealFn&& act_real_fn,
        ResetFn&& env_reset_fn,
        StepFn&& env_step_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<UpdateWmFn> upd_wm;
            std::decay_t<ImagineFn> imagine;
            std::decay_t<UpdateAcFn> upd_ac;
            std::decay_t<ActRealFn> act_real;
            std::decay_t<ResetFn> env_reset;
            std::decay_t<StepFn> env_step;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<UpdateWmFn>(update_wm_fn),
            std::forward<ImagineFn>(imagine_fn),
            std::forward<UpdateAcFn>(update_ac_fn),
            std::forward<ActRealFn>(act_real_fn),
            std::forward<ResetFn>(env_reset_fn),
            std::forward<StepFn>(env_step_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate DreamerTrainer bundle");
        }
        struct Thunk {
            static SynopStatus upd_wm(
                const float* o,
                size_t od,
                const float* a,
                size_t ad,
                const float* rew,
                const float* no,
                const uint8_t* term,
                size_t cnt,
                double lr,
                void* ud,
                SynopRlWorldModelUpdateStats* out
            ) noexcept {
                const WorldUpdateInput in{
                    std::span<const float>(o, cnt * od),
                    od,
                    std::span<const float>(a, cnt * ad),
                    ad,
                    std::span<const float>(rew, cnt),
                    std::span<const float>(no, cnt * od),
                    std::span<const uint8_t>(term, cnt),
                    lr,
                };
                const Expected<SynopRlWorldModelUpdateStats> r = static_cast<Bundle*>(ud)->upd_wm(in);
                if (!r) return r.error().code;
                *out = r.value();
                return SYNOP_OK;
            }
            static SynopStatus imagine(
                const float* so,
                size_t bs,
                size_t od,
                size_t h,
                size_t ld,
                size_t ad,
                void* ud,
                float* ol,
                float* oa,
                float* orw,
                float* oc,
                float* ov,
                float* olp
            ) noexcept {
                const size_t bh = bs * h;
                const WorldImagineViews views{
                    std::span<const float>(so, bs * od),
                    bs,
                    od,
                    h,
                    ld,
                    ad,
                    std::span<float>(ol, bh * ld),
                    std::span<float>(oa, bh * ad),
                    std::span<float>(orw, bh),
                    std::span<float>(oc, bh),
                    std::span<float>(ov, bh),
                    std::span<float>(olp, bh),
                };
                const Expected<void> r = static_cast<Bundle*>(ud)->imagine(views);
                return r ? SYNOP_OK : r.error().code;
            }
            static SynopStatus upd_ac(
                const float* lat,
                const float* ret,
                const float* adv,
                size_t bs,
                size_t h,
                size_t ld,
                double lr,
                void* ud,
                double* al,
                double* cl,
                double* gn,
                uint64_t* gen
            ) noexcept {
                const size_t bh = bs * h;
                const WorldUpdateAcInput in{
                    std::span<const float>(lat, bh * ld),
                    std::span<const float>(ret, bh),
                    std::span<const float>(adv, bh),
                    bs,
                    h,
                    ld,
                    lr,
                };
                const Expected<WorldUpdateAcResult> r = static_cast<Bundle*>(ud)->upd_ac(in);
                if (!r) return r.error().code;
                *al = r.value().actor_loss;
                *cl = r.value().critic_loss;
                *gn = r.value().grad_norm;
                if (r.value().weight_generation.has_value()) *gen = r.value().weight_generation.value();
                return SYNOP_OK;
            }
            static SynopStatus act_real(
                const float* o, size_t od, void* ud, float* oa, size_t ad, float* olp, float* ov
            ) noexcept {
                const Expected<ControlActResult> r = static_cast<Bundle*>(ud)->act_real(
                    std::span<const float>(o, od), std::span<float>(oa, ad)
                );
                if (!r) return r.error().code;
                *olp = r.value().log_prob;
                *ov = r.value().value;
                return SYNOP_OK;
            }
            static SynopStatus reset(
                size_t idx, bool hs, uint64_t s, void* ud, float* oo, size_t od
            ) noexcept {
                return detail::invoke_env_reset(static_cast<Bundle*>(ud)->env_reset, idx, hs, s, oo, od);
            }
            static SynopStatus step(
                size_t idx,
                const float* a,
                size_t ad,
                void* ud,
                float* oo,
                size_t od,
                float* rew,
                bool* term,
                bool* trunc
            ) noexcept {
                return detail::invoke_env_step(
                    static_cast<Bundle*>(ud)->env_step, idx, a, ad, oo, od, rew, term, trunc
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::upd_wm,
            &Thunk::imagine,
            &Thunk::upd_ac,
            &Thunk::act_real,
            &Thunk::reset,
            &Thunk::step,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(size_t collect_steps = 1) noexcept {
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_dreamer_trainer_step(handle_, collect_steps, &sum);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return sum;
    }

private:
    SynopDreamerTrainerHandle* handle_;
};
static_assert(sizeof(DreamerTrainer) == sizeof(void*), "DreamerTrainer must be 8-byte RAII handle");

// ============================================================================
// 2. Diffusion / Flow RL Trainers (3): FlowGrpo, DiffusionDpo, Refl
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopFlowGrpoTrainerHandle`.
class FlowGrpoTrainer {
public:
    FlowGrpoTrainer() noexcept : handle_(nullptr) {}
    explicit FlowGrpoTrainer(SynopFlowGrpoTrainerHandle* raw) noexcept : handle_(raw) {}
    FlowGrpoTrainer(FlowGrpoTrainer&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
    FlowGrpoTrainer& operator=(FlowGrpoTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    FlowGrpoTrainer(const FlowGrpoTrainer&) = delete;
    FlowGrpoTrainer& operator=(const FlowGrpoTrainer&) = delete;
    ~FlowGrpoTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_flow_grpo_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopFlowGrpoTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopFlowGrpoTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<FlowGrpoTrainer> create_raw(
        const SynopRlFlowGrpoConfig& config,
        SynopRlDenoisingVecFn policy_log_probs_fn,
        SynopRlApplyStepFn policy_apply_step_fn,
        SynopRlDenoisingRolloutFn rollout_fn,
        SynopRlDenoisingRewardFn reward_fn,
        SynopRlDenoisingVecFn ref_log_probs_fn = nullptr,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopFlowGrpoTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_flow_grpo_trainer_new(
            &config,
            policy_log_probs_fn,
            policy_apply_step_fn,
            rollout_fn,
            reward_fn,
            ref_log_probs_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return FlowGrpoTrainer(raw);
    }

    template <typename LogProbFn, typename ApplyStepFn, typename RolloutFn, typename RewardFn>
    [[nodiscard]] static Expected<FlowGrpoTrainer> create(
        const SynopRlFlowGrpoConfig& config,
        LogProbFn&& log_probs_fn,
        ApplyStepFn&& apply_step_fn,
        RolloutFn&& rollout_fn,
        RewardFn&& reward_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<RolloutFn> rollout;
            std::decay_t<RewardFn> reward;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<LogProbFn>(log_probs_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<RolloutFn>(rollout_fn),
            std::forward<RewardFn>(reward_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate FlowGrpoTrainer bundle");
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const float* ts,
                size_t ns,
                const float* slp,
                const float* fs,
                size_t sl,
                const float* pe,
                size_t cl,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                const DenoisingSampleView v{
                    sid,
                    gid,
                    std::span<const float>(ts, ns),
                    std::span<const float>(slp, ns),
                    std::span<const float>(fs, sl),
                    std::span<const float>(pe, cl),
                };
                const Expected<void> r = static_cast<Bundle*>(ud)->lp(v, std::span<float>(out, olen));
                return r ? SYNOP_OK : r.error().code;
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus rollout(
                uint64_t pid,
                const float* cond,
                size_t cl,
                size_t gi,
                void* ud,
                size_t* oshape,
                float* ots,
                float* oslp,
                float* osrlp,
                size_t max_steps,
                size_t* ons,
                bool* href,
                float* ofs,
                size_t max_sl,
                size_t* osl
            ) noexcept {
                const Expected<DenoisingRolloutOutput> r = static_cast<Bundle*>(ud)->rollout(
                    pid, std::span<const float>(cond, cl), gi
                );
                if (!r) return r.error().code;
                const auto& o = r.value();
                const size_t ns = o.timesteps.size();
                if (ns == 0 || ns > max_steps || o.step_log_probs.size() != ns ||
                    o.final_sample.size() > max_sl) {
                    return SYNOP_ERR_INVALID_ARG;
                }
                std::memcpy(oshape, o.latent_shape.data(), 5 * sizeof(size_t));
                std::memcpy(ots, o.timesteps.data(), ns * sizeof(float));
                std::memcpy(oslp, o.step_log_probs.data(), ns * sizeof(float));
                *ons = ns;
                if (!o.step_ref_log_probs.empty()) {
                    if (o.step_ref_log_probs.size() != ns) return SYNOP_ERR_INVALID_ARG;
                    std::memcpy(osrlp, o.step_ref_log_probs.data(), ns * sizeof(float));
                    *href = true;
                } else {
                    *href = false;
                }
                if (!o.final_sample.empty()) {
                    std::memcpy(ofs, o.final_sample.data(), o.final_sample.size() * sizeof(float));
                }
                *osl = o.final_sample.size();
                return SYNOP_OK;
            }
            static SynopStatus reward(
                uint64_t sid,
                uint64_t gid,
                const float* fs,
                size_t sl,
                const float* pe,
                size_t cl,
                void* ud,
                float* out_s
            ) noexcept {
                const Expected<float> r = static_cast<Bundle*>(ud)->reward(
                    sid, gid, std::span<const float>(fs, sl), std::span<const float>(pe, cl)
                );
                if (!r) return r.error().code;
                *out_s = r.value();
                return SYNOP_OK;
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::apply,
            &Thunk::rollout,
            &Thunk::reward,
            nullptr,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const ConditioningPrompt> prompts) {
        const auto flat = detail::flatten_cond_prompts(prompts);
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_flow_grpo_trainer_step(
            handle_, flat.ids.data(), flat.conds_flat.data(), flat.lens.data(), prompts.size(), &sum
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return sum;
    }

private:
    SynopFlowGrpoTrainerHandle* handle_;
};
static_assert(sizeof(FlowGrpoTrainer) == sizeof(void*), "FlowGrpoTrainer must be 8-byte RAII handle");

/// 8-byte move-only RAII wrapper around `SynopDiffusionDpoTrainerHandle`.
class DiffusionDpoTrainer {
public:
    DiffusionDpoTrainer() noexcept : handle_(nullptr) {}
    explicit DiffusionDpoTrainer(SynopDiffusionDpoTrainerHandle* raw) noexcept : handle_(raw) {}
    DiffusionDpoTrainer(DiffusionDpoTrainer&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
    DiffusionDpoTrainer& operator=(DiffusionDpoTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    DiffusionDpoTrainer(const DiffusionDpoTrainer&) = delete;
    DiffusionDpoTrainer& operator=(const DiffusionDpoTrainer&) = delete;
    ~DiffusionDpoTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_diffusion_dpo_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopDiffusionDpoTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopDiffusionDpoTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<DiffusionDpoTrainer> create_raw(
        const SynopRlDiffusionDpoConfig& config,
        SynopRlDenoisingVecFn policy_pred_fn,
        SynopRlApplyStepFn policy_apply_step_fn,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopDiffusionDpoTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_diffusion_dpo_trainer_new(
            &config, policy_pred_fn, policy_apply_step_fn, user_data, drop_fn, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return DiffusionDpoTrainer(raw);
    }

    template <typename PredFn, typename ApplyStepFn>
    [[nodiscard]] static Expected<DiffusionDpoTrainer> create(
        const SynopRlDiffusionDpoConfig& config,
        PredFn&& pred_fn,
        ApplyStepFn&& apply_step_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<PredFn> pred;
            std::decay_t<ApplyStepFn> apply;
        };
        auto* bundle = new (std::nothrow)
            Bundle{std::forward<PredFn>(pred_fn), std::forward<ApplyStepFn>(apply_step_fn)};
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate DiffusionDpoTrainer bundle");
        }
        struct Thunk {
            static SynopStatus pred(
                uint64_t sid,
                uint64_t gid,
                const float* ts,
                size_t ns,
                const float* slp,
                const float* fs,
                size_t sl,
                const float* pe,
                size_t cl,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                const DenoisingSampleView v{
                    sid,
                    gid,
                    std::span<const float>(ts, ns),
                    std::span<const float>(slp, 0),
                    std::span<const float>(fs, sl),
                    std::span<const float>(pe, cl),
                };
                (void)slp;
                const Expected<void> r =
                    static_cast<Bundle*>(ud)->pred(v, std::span<float>(out, olen));
                return r ? SYNOP_OK : r.error().code;
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::pred,
            &Thunk::apply,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const DiffusionDpoPairInput> pairs) {
        std::vector<uint64_t> pids;
        std::vector<float> c_pred, c_tgt, c_ref, r_pred, r_tgt, r_ref;
        std::vector<size_t> c_lens, r_lens;
        bool has_c_ref = !pairs.empty() && !pairs[0].chosen_ref.empty();
        bool has_r_ref = !pairs.empty() && !pairs[0].rejected_ref.empty();
        for (const auto& p : pairs) {
            if (p.chosen_pred.size() != p.chosen_target.size() ||
                p.rejected_pred.size() != p.rejected_target.size()) {
                return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "DiffusionDpo pred/target size mismatch");
            }
            pids.push_back(p.prompt_id);
            c_lens.push_back(p.chosen_pred.size());
            r_lens.push_back(p.rejected_pred.size());
            c_pred.insert(c_pred.end(), p.chosen_pred.begin(), p.chosen_pred.end());
            c_tgt.insert(c_tgt.end(), p.chosen_target.begin(), p.chosen_target.end());
            r_pred.insert(r_pred.end(), p.rejected_pred.begin(), p.rejected_pred.end());
            r_tgt.insert(r_tgt.end(), p.rejected_target.begin(), p.rejected_target.end());
            if (has_c_ref) c_ref.insert(c_ref.end(), p.chosen_ref.begin(), p.chosen_ref.end());
            if (has_r_ref) r_ref.insert(r_ref.end(), p.rejected_ref.begin(), p.rejected_ref.end());
        }
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_diffusion_dpo_trainer_step(
            handle_,
            pids.data(),
            c_pred.data(),
            c_tgt.data(),
            has_c_ref ? c_ref.data() : nullptr,
            c_lens.data(),
            r_pred.data(),
            r_tgt.data(),
            has_r_ref ? r_ref.data() : nullptr,
            r_lens.data(),
            pairs.size(),
            &sum
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return sum;
    }

private:
    SynopDiffusionDpoTrainerHandle* handle_;
};
static_assert(
    sizeof(DiffusionDpoTrainer) == sizeof(void*),
    "DiffusionDpoTrainer must be 8-byte RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopReflTrainerHandle`.
class ReflTrainer {
public:
    ReflTrainer() noexcept : handle_(nullptr) {}
    explicit ReflTrainer(SynopReflTrainerHandle* raw) noexcept : handle_(raw) {}
    ReflTrainer(ReflTrainer&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
    ReflTrainer& operator=(ReflTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    ReflTrainer(const ReflTrainer&) = delete;
    ReflTrainer& operator=(const ReflTrainer&) = delete;
    ~ReflTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_refl_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopReflTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopReflTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<ReflTrainer> create_raw(
        const SynopRlReflConfig& config,
        SynopRlDenoisingVecFn policy_pred_fn,
        SynopRlApplyStepFn policy_apply_step_fn,
        SynopRlDiffRewardFn diff_reward_fn,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopReflTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_refl_trainer_new(
            &config, policy_pred_fn, policy_apply_step_fn, diff_reward_fn, user_data, drop_fn, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ReflTrainer(raw);
    }

    template <typename PredFn, typename ApplyStepFn, typename DiffRewardFn>
    [[nodiscard]] static Expected<ReflTrainer> create(
        const SynopRlReflConfig& config,
        PredFn&& pred_fn,
        ApplyStepFn&& apply_step_fn,
        DiffRewardFn&& diff_reward_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<PredFn> pred;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<DiffRewardFn> diff_rew;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<PredFn>(pred_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<DiffRewardFn>(diff_reward_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate ReflTrainer bundle");
        }
        struct Thunk {
            static SynopStatus pred(
                uint64_t sid,
                uint64_t gid,
                const float* ts,
                size_t ns,
                const float*,
                const float* fs,
                size_t sl,
                const float* pe,
                size_t cl,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                const DenoisingSampleView v{
                    sid,
                    gid,
                    std::span<const float>(ts, ns),
                    std::span<const float>{},
                    std::span<const float>(fs, sl),
                    std::span<const float>(pe, cl),
                };
                const Expected<void> r =
                    static_cast<Bundle*>(ud)->pred(v, std::span<float>(out, olen));
                return r ? SYNOP_OK : r.error().code;
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus diff_rew(
                const float* pred_p,
                size_t pred_l,
                const float* fs,
                size_t sl,
                const float* pe,
                size_t cl,
                void* ud,
                float* orew,
                float* ograd
            ) noexcept {
                const Expected<float> r = static_cast<Bundle*>(ud)->diff_rew(
                    std::span<const float>(pred_p, pred_l),
                    std::span<const float>(fs, sl),
                    std::span<const float>(pe, cl),
                    std::span<float>(ograd, pred_l)
                );
                if (!r) return r.error().code;
                *orew = r.value();
                return SYNOP_OK;
            }
        };
        auto out = create_raw(
            config,
            &Thunk::pred,
            &Thunk::apply,
            &Thunk::diff_rew,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const ReflTrajectoryInput> trajs) {
        std::vector<float> p_flat, r_flat, s_flat, e_flat;
        std::vector<size_t> p_lens, s_lens, e_lens;
        bool has_ref = !trajs.empty() && !trajs[0].ref.empty();
        for (const auto& t : trajs) {
            p_lens.push_back(t.pred.size());
            s_lens.push_back(t.final_sample.size());
            e_lens.push_back(t.prompt_embedding.size());
            p_flat.insert(p_flat.end(), t.pred.begin(), t.pred.end());
            s_flat.insert(s_flat.end(), t.final_sample.begin(), t.final_sample.end());
            e_flat.insert(e_flat.end(), t.prompt_embedding.begin(), t.prompt_embedding.end());
            if (has_ref) r_flat.insert(r_flat.end(), t.ref.begin(), t.ref.end());
        }
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_refl_trainer_step(
            handle_,
            p_flat.data(),
            has_ref ? r_flat.data() : nullptr,
            p_lens.data(),
            s_flat.data(),
            s_lens.data(),
            e_flat.data(),
            e_lens.data(),
            trajs.size(),
            &sum
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return sum;
    }

private:
    SynopReflTrainerHandle* handle_;
};
static_assert(sizeof(ReflTrainer) == sizeof(void*), "ReflTrainer must be 8-byte RAII handle");

// ============================================================================
// 3. Video RL & Self-Forcing Trainers (2): VideoGrpo, SelfForcingVideo
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopVideoGrpoTrainerHandle`.
class VideoGrpoTrainer {
public:
    VideoGrpoTrainer() noexcept : handle_(nullptr) {}
    explicit VideoGrpoTrainer(SynopVideoGrpoTrainerHandle* raw) noexcept : handle_(raw) {}
    VideoGrpoTrainer(VideoGrpoTrainer&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
    VideoGrpoTrainer& operator=(VideoGrpoTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    VideoGrpoTrainer(const VideoGrpoTrainer&) = delete;
    VideoGrpoTrainer& operator=(const VideoGrpoTrainer&) = delete;
    ~VideoGrpoTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_video_grpo_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopVideoGrpoTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopVideoGrpoTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<VideoGrpoTrainer> create_raw(
        const SynopRlVideoGrpoConfig& config,
        SynopRlVideoVecFn policy_log_probs_fn,
        SynopRlApplyStepFn policy_apply_step_fn,
        SynopRlVideoRolloutFn rollout_fn,
        SynopRlVideoRewardFn reward_fn,
        SynopRlVideoVecFn ref_log_probs_fn = nullptr,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopVideoGrpoTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_video_grpo_trainer_new(
            &config,
            policy_log_probs_fn,
            policy_apply_step_fn,
            rollout_fn,
            reward_fn,
            ref_log_probs_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return VideoGrpoTrainer(raw);
    }

    template <typename LogProbFn, typename ApplyStepFn, typename RolloutFn, typename RewardFn>
    [[nodiscard]] static Expected<VideoGrpoTrainer> create(
        const SynopRlVideoGrpoConfig& config,
        LogProbFn&& log_probs_fn,
        ApplyStepFn&& apply_step_fn,
        RolloutFn&& rollout_fn,
        RewardFn&& reward_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<RolloutFn> rollout;
            std::decay_t<RewardFn> reward;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<LogProbFn>(log_probs_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<RolloutFn>(rollout_fn),
            std::forward<RewardFn>(reward_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate VideoGrpoTrainer bundle");
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const float* clp,
                size_t nc,
                const float* fl,
                size_t nf,
                size_t fd,
                const float* cond,
                size_t cl,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                const VideoSampleView v{
                    sid,
                    gid,
                    std::span<const float>(clp, nc),
                    std::span<const float>(fl, nf * fd),
                    nf,
                    fd,
                    std::span<const float>(cond, cl),
                };
                const Expected<void> r = static_cast<Bundle*>(ud)->lp(v, std::span<float>(out, olen));
                return r ? SYNOP_OK : r.error().code;
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus rollout(
                uint64_t pid,
                const float* cond,
                size_t cl,
                size_t gi,
                void* ud,
                size_t* oshape,
                float* oclp,
                float* ocrlp,
                size_t max_c,
                size_t* onc,
                bool* href,
                float* ofl,
                size_t max_f,
                size_t fd,
                size_t* onf,
                float* ofps
            ) noexcept {
                const Expected<VideoRolloutOutput> r = static_cast<Bundle*>(ud)->rollout(
                    pid, std::span<const float>(cond, cl), gi, fd
                );
                if (!r) return r.error().code;
                const auto& o = r.value();
                const size_t nc = o.chunk_log_probs.size();
                if (nc == 0 || nc > max_c || o.num_frames == 0 || o.num_frames > max_f ||
                    o.frame_latents_flat.size() != o.num_frames * fd) {
                    return SYNOP_ERR_INVALID_ARG;
                }
                std::memcpy(oshape, o.latent_shape.data(), 5 * sizeof(size_t));
                std::memcpy(oclp, o.chunk_log_probs.data(), nc * sizeof(float));
                *onc = nc;
                if (!o.chunk_ref_log_probs.empty()) {
                    if (o.chunk_ref_log_probs.size() != nc) return SYNOP_ERR_INVALID_ARG;
                    std::memcpy(ocrlp, o.chunk_ref_log_probs.data(), nc * sizeof(float));
                    *href = true;
                } else {
                    *href = false;
                }
                std::memcpy(ofl, o.frame_latents_flat.data(), o.frame_latents_flat.size() * sizeof(float));
                *onf = o.num_frames;
                *ofps = o.fps;
                return SYNOP_OK;
            }
            static SynopStatus reward(
                uint64_t sid,
                uint64_t gid,
                const float* fl,
                size_t nf,
                size_t fd,
                const float* cond,
                size_t cl,
                float fps,
                void* ud,
                float* out_s
            ) noexcept {
                const Expected<float> r = static_cast<Bundle*>(ud)->reward(
                    sid,
                    gid,
                    std::span<const float>(fl, nf * fd),
                    nf,
                    fd,
                    std::span<const float>(cond, cl),
                    fps
                );
                if (!r) return r.error().code;
                *out_s = r.value();
                return SYNOP_OK;
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::apply,
            &Thunk::rollout,
            &Thunk::reward,
            nullptr,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const ConditioningPrompt> prompts) {
        const auto flat = detail::flatten_cond_prompts(prompts);
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_video_grpo_trainer_step(
            handle_, flat.ids.data(), flat.conds_flat.data(), flat.lens.data(), prompts.size(), &sum
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return sum;
    }

private:
    SynopVideoGrpoTrainerHandle* handle_;
};
static_assert(
    sizeof(VideoGrpoTrainer) == sizeof(void*),
    "VideoGrpoTrainer must be 8-byte RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopSelfForcingVideoTrainerHandle`.
class SelfForcingVideoTrainer {
public:
    SelfForcingVideoTrainer() noexcept : handle_(nullptr) {}
    explicit SelfForcingVideoTrainer(SynopSelfForcingVideoTrainerHandle* raw) noexcept
        : handle_(raw) {}
    SelfForcingVideoTrainer(SelfForcingVideoTrainer&& o) noexcept
        : handle_(std::exchange(o.handle_, nullptr)) {}
    SelfForcingVideoTrainer& operator=(SelfForcingVideoTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    SelfForcingVideoTrainer(const SelfForcingVideoTrainer&) = delete;
    SelfForcingVideoTrainer& operator=(const SelfForcingVideoTrainer&) = delete;
    ~SelfForcingVideoTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_self_forcing_video_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopSelfForcingVideoTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopSelfForcingVideoTrainerHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<SelfForcingVideoTrainer> create_raw(
        const SynopRlSelfForcingConfig& config,
        SynopRlGeneratorFn generator_fn,
        SynopRlGeneratorApplyStepFn generator_apply_step_fn,
        SynopRlGeneratorFn real_score_fn,
        SynopRlGeneratorFn fake_score_fn,
        SynopRlScoreCriticUpdateFn update_fake_score_fn,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopSelfForcingVideoTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_self_forcing_video_trainer_new(
            &config,
            generator_fn,
            generator_apply_step_fn,
            real_score_fn,
            fake_score_fn,
            update_fake_score_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return SelfForcingVideoTrainer(raw);
    }

    template <
        typename GenFn,
        typename GenStepFn,
        typename RealScoreFn,
        typename FakeScoreFn,
        typename UpdateFakeFn>
    [[nodiscard]] static Expected<SelfForcingVideoTrainer> create(
        const SynopRlSelfForcingConfig& config,
        GenFn&& generator_fn,
        GenStepFn&& generator_apply_step_fn,
        RealScoreFn&& real_score_fn,
        FakeScoreFn&& fake_score_fn,
        UpdateFakeFn&& update_fake_score_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<GenFn> gen;
            std::decay_t<GenStepFn> gen_step;
            std::decay_t<RealScoreFn> real_s;
            std::decay_t<FakeScoreFn> fake_s;
            std::decay_t<UpdateFakeFn> upd_fake;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<GenFn>(generator_fn),
            std::forward<GenStepFn>(generator_apply_step_fn),
            std::forward<RealScoreFn>(real_score_fn),
            std::forward<FakeScoreFn>(fake_score_fn),
            std::forward<UpdateFakeFn>(update_fake_score_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate SelfForcingVideoTrainer bundle");
        }
        struct Thunk {
            static SynopStatus gen(
                const float* i, size_t ld, const float* c, size_t cd, float t, void* ud, float* o, size_t ol
            ) noexcept {
                return detail::invoke_gen_fwd(static_cast<Bundle*>(ud)->gen, i, ld, c, cd, t, o, ol);
            }
            static SynopStatus gen_step(
                const float* nf,
                const size_t* nl,
                const float* cf,
                const size_t* cl,
                const float* ts,
                const float* gf,
                const size_t* gl,
                size_t bs,
                double lr,
                bool hc,
                double clip,
                void* ud,
                double* gn,
                uint64_t* gen_id
            ) noexcept {
                return detail::invoke_gen_step(
                    static_cast<Bundle*>(ud)->gen_step,
                    nf,
                    nl,
                    cf,
                    cl,
                    ts,
                    gf,
                    gl,
                    bs,
                    lr,
                    hc,
                    clip,
                    gn,
                    gen_id
                );
            }
            static SynopStatus real_s(
                const float* i, size_t ld, const float* c, size_t cd, float t, void* ud, float* o, size_t ol
            ) noexcept {
                return detail::invoke_gen_fwd(static_cast<Bundle*>(ud)->real_s, i, ld, c, cd, t, o, ol);
            }
            static SynopStatus fake_s(
                const float* i, size_t ld, const float* c, size_t cd, float t, void* ud, float* o, size_t ol
            ) noexcept {
                return detail::invoke_gen_fwd(static_cast<Bundle*>(ud)->fake_s, i, ld, c, cd, t, o, ol);
            }
            static SynopStatus upd_fake(
                const float* nf,
                const size_t* nl,
                const float* cf,
                const size_t* cl,
                const float* ts,
                const float* tf,
                size_t bs,
                double lr,
                void* ud,
                double* gn
            ) noexcept {
                return detail::invoke_score_upd(
                    static_cast<Bundle*>(ud)->upd_fake, nf, nl, cf, cl, ts, tf, bs, lr, gn
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::gen,
            &Thunk::gen_step,
            &Thunk::real_s,
            &Thunk::fake_s,
            &Thunk::upd_fake,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(
        std::span<const SelfForcingVideoItemInput> items
    ) {
        if (items.empty() || items[0].chunk_noises.empty()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "SelfForcingVideo batch empty");
        }
        const size_t latent_dim = items[0].chunk_noises[0].size();
        std::vector<float> noises_flat, diff_flat, ts_flat, conds_flat;
        std::vector<size_t> chunks_per, cond_lens;
        for (const auto& it : items) {
            const size_t k = it.chunk_noises.size();
            if (k == 0 || it.chunk_diff_noises.size() != k || it.chunk_timesteps.size() != k) {
                return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "SelfForcingVideo chunk mismatch");
            }
            chunks_per.push_back(k);
            cond_lens.push_back(it.prompt_conditioning.size());
            conds_flat.insert(
                conds_flat.end(), it.prompt_conditioning.begin(), it.prompt_conditioning.end()
            );
            ts_flat.insert(ts_flat.end(), it.chunk_timesteps.begin(), it.chunk_timesteps.end());
            for (size_t c = 0; c < k; ++c) {
                if (it.chunk_noises[c].size() != latent_dim ||
                    it.chunk_diff_noises[c].size() != latent_dim) {
                    return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "SelfForcingVideo latent_dim mismatch");
                }
                noises_flat.insert(
                    noises_flat.end(), it.chunk_noises[c].begin(), it.chunk_noises[c].end()
                );
                diff_flat.insert(
                    diff_flat.end(), it.chunk_diff_noises[c].begin(), it.chunk_diff_noises[c].end()
                );
            }
        }
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_self_forcing_video_trainer_step(
            handle_,
            noises_flat.data(),
            diff_flat.data(),
            ts_flat.data(),
            chunks_per.data(),
            latent_dim,
            conds_flat.data(),
            cond_lens.data(),
            items.size(),
            &sum
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return sum;
    }

private:
    SynopSelfForcingVideoTrainerHandle* handle_;
};
static_assert(
    sizeof(SelfForcingVideoTrainer) == sizeof(void*),
    "SelfForcingVideoTrainer must be 8-byte RAII handle"
);

// ============================================================================
// 4. Audio LM Trainers (3): AudioLmGrpo, AudioLmDpo, AudioLmOpd
// ============================================================================

namespace detail {

template <typename Fn>
inline SynopStatus invoke_audio_vec(
    Fn& fn,
    uint64_t sid,
    uint64_t gid,
    const uint32_t* tids,
    size_t tl,
    const uint32_t* cbf,
    size_t ncb,
    size_t af,
    float* out,
    size_t olen
) noexcept {
    const AudioLmSampleView v{
        sid,
        gid,
        std::span<const uint32_t>(tids, tl),
        std::span<const uint32_t>(cbf, ncb * af),
        ncb,
        af,
    };
    const Expected<void> r = fn(v, std::span<float>(out, olen));
    return r ? SYNOP_OK : r.error().code;
}

template <typename Fn>
inline SynopStatus invoke_audio_rollout(
    Fn& fn,
    uint64_t pid,
    const uint32_t* pt,
    size_t pl,
    size_t gi,
    uint32_t* otids,
    float* otolp,
    float* otrlp,
    size_t max_tl,
    size_t* otl,
    uint32_t* ocbt,
    float* ocbolp,
    float* ocbrlp,
    size_t ncb,
    size_t max_af,
    size_t* oaf,
    bool* href,
    uint32_t* osr,
    float* ofr
) noexcept {
    const Expected<AudioLmRolloutOutput> r =
        fn(pid, std::span<const uint32_t>(pt, pl), gi, ncb);
    if (!r) return r.error().code;
    const auto& o = r.value();
    const size_t tl = o.text_ids.size();
    const size_t af = o.codebook_tokens.empty() ? 0 : o.codebook_tokens[0].size();
    if (tl > max_tl || af > max_af || o.text_old_log_probs.size() != tl ||
        o.codebook_tokens.size() != ncb || o.codebook_old_log_probs.size() != ncb) {
        return SYNOP_ERR_INVALID_ARG;
    }
    if (tl > 0) {
        std::memcpy(otids, o.text_ids.data(), tl * sizeof(uint32_t));
        std::memcpy(otolp, o.text_old_log_probs.data(), tl * sizeof(float));
    }
    *otl = tl;
    const bool has_ref = !o.text_ref_log_probs.empty() && o.codebook_ref_log_probs.size() == ncb;
    if (has_ref) {
        if (o.text_ref_log_probs.size() != tl) return SYNOP_ERR_INVALID_ARG;
        if (tl > 0) std::memcpy(otrlp, o.text_ref_log_probs.data(), tl * sizeof(float));
    }
    for (size_t q = 0; q < ncb; ++q) {
        if (o.codebook_tokens[q].size() != af || o.codebook_old_log_probs[q].size() != af) {
            return SYNOP_ERR_INVALID_ARG;
        }
        if (af > 0) {
            std::memcpy(ocbt + q * max_af, o.codebook_tokens[q].data(), af * sizeof(uint32_t));
            std::memcpy(ocbolp + q * max_af, o.codebook_old_log_probs[q].data(), af * sizeof(float));
            if (has_ref) {
                if (o.codebook_ref_log_probs[q].size() != af) return SYNOP_ERR_INVALID_ARG;
                std::memcpy(
                    ocbrlp + q * max_af, o.codebook_ref_log_probs[q].data(), af * sizeof(float)
                );
            }
        }
    }
    *oaf = af;
    *href = has_ref;
    *osr = o.sample_rate_hz;
    *ofr = o.frame_rate_hz;
    return SYNOP_OK;
}

} // namespace detail

/// 8-byte move-only RAII wrapper around `SynopAudioLmGrpoTrainerHandle`.
class AudioLmGrpoTrainer {
public:
    AudioLmGrpoTrainer() noexcept : handle_(nullptr) {}
    explicit AudioLmGrpoTrainer(SynopAudioLmGrpoTrainerHandle* raw) noexcept : handle_(raw) {}
    AudioLmGrpoTrainer(AudioLmGrpoTrainer&& o) noexcept
        : handle_(std::exchange(o.handle_, nullptr)) {}
    AudioLmGrpoTrainer& operator=(AudioLmGrpoTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    AudioLmGrpoTrainer(const AudioLmGrpoTrainer&) = delete;
    AudioLmGrpoTrainer& operator=(const AudioLmGrpoTrainer&) = delete;
    ~AudioLmGrpoTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_audio_lm_grpo_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioLmGrpoTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioLmGrpoTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<AudioLmGrpoTrainer> create_raw(
        const SynopRlAudioLmGrpoConfig& config,
        SynopRlAudioLmVecFn policy_log_probs_fn,
        SynopRlApplyStepFn policy_apply_step_fn,
        SynopRlAudioLmRolloutFn rollout_fn,
        SynopRlAudioLmRewardFn reward_fn,
        SynopRlAudioLmVecFn ref_log_probs_fn = nullptr,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopAudioLmGrpoTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_audio_lm_grpo_trainer_new(
            &config,
            policy_log_probs_fn,
            policy_apply_step_fn,
            rollout_fn,
            reward_fn,
            ref_log_probs_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AudioLmGrpoTrainer(raw);
    }

    template <typename LogProbFn, typename ApplyStepFn, typename RolloutFn, typename RewardFn>
    [[nodiscard]] static Expected<AudioLmGrpoTrainer> create(
        const SynopRlAudioLmGrpoConfig& config,
        LogProbFn&& log_probs_fn,
        ApplyStepFn&& apply_step_fn,
        RolloutFn&& rollout_fn,
        RewardFn&& reward_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<RolloutFn> rollout;
            std::decay_t<RewardFn> reward;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<LogProbFn>(log_probs_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<RolloutFn>(rollout_fn),
            std::forward<RewardFn>(reward_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate AudioLmGrpoTrainer bundle");
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* t,
                size_t tl,
                const uint32_t* cb,
                size_t ncb,
                size_t af,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_audio_vec(
                    static_cast<Bundle*>(ud)->lp, sid, gid, t, tl, cb, ncb, af, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus rollout(
                uint64_t pid,
                const uint32_t* pt,
                size_t pl,
                size_t gi,
                void* ud,
                uint32_t* otids,
                float* otolp,
                float* otrlp,
                size_t max_tl,
                size_t* otl,
                uint32_t* ocbt,
                float* ocbolp,
                float* ocbrlp,
                size_t ncb,
                size_t max_af,
                size_t* oaf,
                bool* href,
                uint32_t* osr,
                float* ofr
            ) noexcept {
                return detail::invoke_audio_rollout(
                    static_cast<Bundle*>(ud)->rollout,
                    pid,
                    pt,
                    pl,
                    gi,
                    otids,
                    otolp,
                    otrlp,
                    max_tl,
                    otl,
                    ocbt,
                    ocbolp,
                    ocbrlp,
                    ncb,
                    max_af,
                    oaf,
                    href,
                    osr,
                    ofr
                );
            }
            static SynopStatus reward(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* t,
                size_t tl,
                const uint32_t* cb,
                size_t ncb,
                size_t af,
                uint32_t sr,
                float fr,
                void* ud,
                float* out_s
            ) noexcept {
                const AudioLmSampleView v{
                    sid,
                    gid,
                    std::span<const uint32_t>(t, tl),
                    std::span<const uint32_t>(cb, ncb * af),
                    ncb,
                    af,
                };
                const Expected<float> r = static_cast<Bundle*>(ud)->reward(v, sr, fr);
                if (!r) return r.error().code;
                *out_s = r.value();
                return SYNOP_OK;
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::apply,
            &Thunk::rollout,
            &Thunk::reward,
            nullptr,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const RolloutPrompt> prompts) {
        const auto flat = detail::flatten_prompts(prompts);
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_audio_lm_grpo_trainer_step(
            handle_,
            flat.ids.data(),
            flat.tokens_flat.data(),
            flat.lens.data(),
            prompts.size(),
            &sum
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return sum;
    }

private:
    SynopAudioLmGrpoTrainerHandle* handle_;
};
static_assert(
    sizeof(AudioLmGrpoTrainer) == sizeof(void*),
    "AudioLmGrpoTrainer must be 8-byte RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopAudioLmDpoTrainerHandle`.
class AudioLmDpoTrainer {
public:
    AudioLmDpoTrainer() noexcept : handle_(nullptr) {}
    explicit AudioLmDpoTrainer(SynopAudioLmDpoTrainerHandle* raw) noexcept : handle_(raw) {}
    AudioLmDpoTrainer(AudioLmDpoTrainer&& o) noexcept
        : handle_(std::exchange(o.handle_, nullptr)) {}
    AudioLmDpoTrainer& operator=(AudioLmDpoTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    AudioLmDpoTrainer(const AudioLmDpoTrainer&) = delete;
    AudioLmDpoTrainer& operator=(const AudioLmDpoTrainer&) = delete;
    ~AudioLmDpoTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_audio_lm_dpo_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioLmDpoTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioLmDpoTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<AudioLmDpoTrainer> create_raw(
        const SynopRlAudioLmDpoConfig& config,
        SynopRlAudioLmVecFn policy_log_probs_fn,
        SynopRlApplyStepFn policy_apply_step_fn,
        SynopRlAudioLmVecFn ref_log_probs_fn = nullptr,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopAudioLmDpoTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_audio_lm_dpo_trainer_new(
            &config, policy_log_probs_fn, policy_apply_step_fn, ref_log_probs_fn, user_data, drop_fn, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AudioLmDpoTrainer(raw);
    }

    template <typename LogProbFn, typename ApplyStepFn>
    [[nodiscard]] static Expected<AudioLmDpoTrainer> create(
        const SynopRlAudioLmDpoConfig& config,
        LogProbFn&& log_probs_fn,
        ApplyStepFn&& apply_step_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ApplyStepFn> apply;
        };
        auto* bundle = new (std::nothrow)
            Bundle{std::forward<LogProbFn>(log_probs_fn), std::forward<ApplyStepFn>(apply_step_fn)};
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate AudioLmDpoTrainer bundle");
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* t,
                size_t tl,
                const uint32_t* cb,
                size_t ncb,
                size_t af,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_audio_vec(
                    static_cast<Bundle*>(ud)->lp, sid, gid, t, tl, cb, ncb, af, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::apply,
            nullptr,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    template <typename LogProbFn, typename ApplyStepFn, typename RefFn>
    [[nodiscard]] static Expected<AudioLmDpoTrainer> create_with_ref(
        const SynopRlAudioLmDpoConfig& config,
        LogProbFn&& log_probs_fn,
        ApplyStepFn&& apply_step_fn,
        RefFn&& ref_log_probs_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<RefFn> ref;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<LogProbFn>(log_probs_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<RefFn>(ref_log_probs_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate AudioLmDpoTrainer bundle");
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* t,
                size_t tl,
                const uint32_t* cb,
                size_t ncb,
                size_t af,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_audio_vec(
                    static_cast<Bundle*>(ud)->lp, sid, gid, t, tl, cb, ncb, af, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus ref(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* t,
                size_t tl,
                const uint32_t* cb,
                size_t ncb,
                size_t af,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_audio_vec(
                    static_cast<Bundle*>(ud)->ref, sid, gid, t, tl, cb, ncb, af, out, olen
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::apply,
            &Thunk::ref,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const AudioLmDpoPairInput> pairs) {
        std::vector<uint64_t> pids;
        std::vector<uint32_t> ct_flat, ca_flat, rt_flat, ra_flat;
        std::vector<size_t> ct_lens, ca_frames, rt_lens, ra_frames;
        for (const auto& p : pairs) {
            pids.push_back(p.prompt_id);
            ct_lens.push_back(p.chosen_text_ids.size());
            ca_frames.push_back(p.chosen_audio_frames);
            rt_lens.push_back(p.rejected_text_ids.size());
            ra_frames.push_back(p.rejected_audio_frames);
            ct_flat.insert(ct_flat.end(), p.chosen_text_ids.begin(), p.chosen_text_ids.end());
            ca_flat.insert(
                ca_flat.end(), p.chosen_cb_tokens_flat.begin(), p.chosen_cb_tokens_flat.end()
            );
            rt_flat.insert(rt_flat.end(), p.rejected_text_ids.begin(), p.rejected_text_ids.end());
            ra_flat.insert(
                ra_flat.end(), p.rejected_cb_tokens_flat.begin(), p.rejected_cb_tokens_flat.end()
            );
        }
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_audio_lm_dpo_trainer_step(
            handle_,
            pids.data(),
            ct_flat.data(),
            ct_lens.data(),
            ca_flat.data(),
            ca_frames.data(),
            rt_flat.data(),
            rt_lens.data(),
            ra_flat.data(),
            ra_frames.data(),
            pairs.size(),
            &sum
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return sum;
    }

private:
    SynopAudioLmDpoTrainerHandle* handle_;
};
static_assert(
    sizeof(AudioLmDpoTrainer) == sizeof(void*),
    "AudioLmDpoTrainer must be 8-byte RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopAudioLmOpdTrainerHandle`.
class AudioLmOpdTrainer {
public:
    AudioLmOpdTrainer() noexcept : handle_(nullptr) {}
    explicit AudioLmOpdTrainer(SynopAudioLmOpdTrainerHandle* raw) noexcept : handle_(raw) {}
    AudioLmOpdTrainer(AudioLmOpdTrainer&& o) noexcept
        : handle_(std::exchange(o.handle_, nullptr)) {}
    AudioLmOpdTrainer& operator=(AudioLmOpdTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    AudioLmOpdTrainer(const AudioLmOpdTrainer&) = delete;
    AudioLmOpdTrainer& operator=(const AudioLmOpdTrainer&) = delete;
    ~AudioLmOpdTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_audio_lm_opd_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopAudioLmOpdTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopAudioLmOpdTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<AudioLmOpdTrainer> create_raw(
        const SynopRlAudioLmOpdConfig& config,
        SynopRlAudioLmVecFn student_log_probs_fn,
        SynopRlApplyStepFn student_apply_step_fn,
        SynopRlAudioLmRolloutFn rollout_fn,
        SynopRlAudioLmVecFn teacher_log_probs_fn,
        SynopRlAudioLmVecFn acoustic_ref_log_probs_fn = nullptr,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopAudioLmOpdTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_audio_lm_opd_trainer_new(
            &config,
            student_log_probs_fn,
            student_apply_step_fn,
            rollout_fn,
            teacher_log_probs_fn,
            acoustic_ref_log_probs_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return AudioLmOpdTrainer(raw);
    }

    template <typename StudentLpFn, typename ApplyStepFn, typename RolloutFn, typename TeacherLpFn>
    [[nodiscard]] static Expected<AudioLmOpdTrainer> create(
        const SynopRlAudioLmOpdConfig& config,
        StudentLpFn&& student_lp_fn,
        ApplyStepFn&& apply_step_fn,
        RolloutFn&& rollout_fn,
        TeacherLpFn&& teacher_lp_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<StudentLpFn> stu;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<RolloutFn> rollout;
            std::decay_t<TeacherLpFn> tea;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<StudentLpFn>(student_lp_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<RolloutFn>(rollout_fn),
            std::forward<TeacherLpFn>(teacher_lp_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate AudioLmOpdTrainer bundle");
        }
        struct Thunk {
            static SynopStatus stu(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* t,
                size_t tl,
                const uint32_t* cb,
                size_t ncb,
                size_t af,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_audio_vec(
                    static_cast<Bundle*>(ud)->stu, sid, gid, t, tl, cb, ncb, af, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus rollout(
                uint64_t pid,
                const uint32_t* pt,
                size_t pl,
                size_t gi,
                void* ud,
                uint32_t* otids,
                float* otolp,
                float* otrlp,
                size_t max_tl,
                size_t* otl,
                uint32_t* ocbt,
                float* ocbolp,
                float* ocbrlp,
                size_t ncb,
                size_t max_af,
                size_t* oaf,
                bool* href,
                uint32_t* osr,
                float* ofr
            ) noexcept {
                return detail::invoke_audio_rollout(
                    static_cast<Bundle*>(ud)->rollout,
                    pid,
                    pt,
                    pl,
                    gi,
                    otids,
                    otolp,
                    otrlp,
                    max_tl,
                    otl,
                    ocbt,
                    ocbolp,
                    ocbrlp,
                    ncb,
                    max_af,
                    oaf,
                    href,
                    osr,
                    ofr
                );
            }
            static SynopStatus tea(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* t,
                size_t tl,
                const uint32_t* cb,
                size_t ncb,
                size_t af,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_audio_vec(
                    static_cast<Bundle*>(ud)->tea, sid, gid, t, tl, cb, ncb, af, out, olen
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::stu,
            &Thunk::apply,
            &Thunk::rollout,
            &Thunk::tea,
            nullptr,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const RolloutPrompt> prompts) {
        const auto flat = detail::flatten_prompts(prompts);
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_audio_lm_opd_trainer_step(
            handle_,
            flat.ids.data(),
            flat.tokens_flat.data(),
            flat.lens.data(),
            prompts.size(),
            &sum
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return sum;
    }

private:
    SynopAudioLmOpdTrainerHandle* handle_;
};
static_assert(
    sizeof(AudioLmOpdTrainer) == sizeof(void*),
    "AudioLmOpdTrainer must be 8-byte RAII handle"
);

// ============================================================================
// 5. Distillation Trainers (2): DmdTrainer & ScmTrainer
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopDmdTrainerHandle`.
class DmdTrainer {
public:
    DmdTrainer() noexcept : handle_(nullptr) {}
    explicit DmdTrainer(SynopDmdTrainerHandle* raw) noexcept : handle_(raw) {}
    DmdTrainer(DmdTrainer&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
    DmdTrainer& operator=(DmdTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    DmdTrainer(const DmdTrainer&) = delete;
    DmdTrainer& operator=(const DmdTrainer&) = delete;
    ~DmdTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_dmd_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopDmdTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopDmdTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<DmdTrainer> create_raw(
        const SynopRlDmdConfig& config,
        SynopRlGeneratorFn generator_fn,
        SynopRlGeneratorApplyStepFn generator_apply_step_fn,
        SynopRlGeneratorFn real_score_fn,
        SynopRlGeneratorFn fake_score_fn,
        SynopRlScoreCriticUpdateFn update_fake_score_fn,
        SynopRlGanLogitFn gan_logit_fn = nullptr,
        SynopRlGanUpdateFn update_gan_fn = nullptr,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopDmdTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_dmd_trainer_new(
            &config,
            generator_fn,
            generator_apply_step_fn,
            real_score_fn,
            fake_score_fn,
            update_fake_score_fn,
            gan_logit_fn,
            update_gan_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return DmdTrainer(raw);
    }

    template <
        typename GenFn,
        typename GenStepFn,
        typename RealScoreFn,
        typename FakeScoreFn,
        typename UpdateFakeFn>
    [[nodiscard]] static Expected<DmdTrainer> create(
        const SynopRlDmdConfig& config,
        GenFn&& generator_fn,
        GenStepFn&& generator_apply_step_fn,
        RealScoreFn&& real_score_fn,
        FakeScoreFn&& fake_score_fn,
        UpdateFakeFn&& update_fake_score_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<GenFn> gen;
            std::decay_t<GenStepFn> gen_step;
            std::decay_t<RealScoreFn> real_s;
            std::decay_t<FakeScoreFn> fake_s;
            std::decay_t<UpdateFakeFn> upd_fake;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<GenFn>(generator_fn),
            std::forward<GenStepFn>(generator_apply_step_fn),
            std::forward<RealScoreFn>(real_score_fn),
            std::forward<FakeScoreFn>(fake_score_fn),
            std::forward<UpdateFakeFn>(update_fake_score_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate DmdTrainer bundle");
        }
        struct Thunk {
            static SynopStatus gen(
                const float* i, size_t ld, const float* c, size_t cd, float t, void* ud, float* o, size_t ol
            ) noexcept {
                return detail::invoke_gen_fwd(static_cast<Bundle*>(ud)->gen, i, ld, c, cd, t, o, ol);
            }
            static SynopStatus gen_step(
                const float* nf,
                const size_t* nl,
                const float* cf,
                const size_t* cl,
                const float* ts,
                const float* gf,
                const size_t* gl,
                size_t bs,
                double lr,
                bool hc,
                double clip,
                void* ud,
                double* gn,
                uint64_t* gen_id
            ) noexcept {
                return detail::invoke_gen_step(
                    static_cast<Bundle*>(ud)->gen_step,
                    nf,
                    nl,
                    cf,
                    cl,
                    ts,
                    gf,
                    gl,
                    bs,
                    lr,
                    hc,
                    clip,
                    gn,
                    gen_id
                );
            }
            static SynopStatus real_s(
                const float* i, size_t ld, const float* c, size_t cd, float t, void* ud, float* o, size_t ol
            ) noexcept {
                return detail::invoke_gen_fwd(static_cast<Bundle*>(ud)->real_s, i, ld, c, cd, t, o, ol);
            }
            static SynopStatus fake_s(
                const float* i, size_t ld, const float* c, size_t cd, float t, void* ud, float* o, size_t ol
            ) noexcept {
                return detail::invoke_gen_fwd(static_cast<Bundle*>(ud)->fake_s, i, ld, c, cd, t, o, ol);
            }
            static SynopStatus upd_fake(
                const float* nf,
                const size_t* nl,
                const float* cf,
                const size_t* cl,
                const float* ts,
                const float* tf,
                size_t bs,
                double lr,
                void* ud,
                double* gn
            ) noexcept {
                return detail::invoke_score_upd(
                    static_cast<Bundle*>(ud)->upd_fake, nf, nl, cf, cl, ts, tf, bs, lr, gn
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::gen,
            &Thunk::gen_step,
            &Thunk::real_s,
            &Thunk::fake_s,
            &Thunk::upd_fake,
            nullptr,
            nullptr,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    template <
        typename GenFn,
        typename GenStepFn,
        typename RealScoreFn,
        typename FakeScoreFn,
        typename UpdateFakeFn,
        typename GanLogitFn,
        typename GanUpdateFn>
    [[nodiscard]] static Expected<DmdTrainer> create_with_gan(
        const SynopRlDmdConfig& config,
        GenFn&& generator_fn,
        GenStepFn&& generator_apply_step_fn,
        RealScoreFn&& real_score_fn,
        FakeScoreFn&& fake_score_fn,
        UpdateFakeFn&& update_fake_score_fn,
        GanLogitFn&& gan_logit_fn,
        GanUpdateFn&& update_gan_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<GenFn> gen;
            std::decay_t<GenStepFn> gen_step;
            std::decay_t<RealScoreFn> real_s;
            std::decay_t<FakeScoreFn> fake_s;
            std::decay_t<UpdateFakeFn> upd_fake;
            std::decay_t<GanLogitFn> gan_logit;
            std::decay_t<GanUpdateFn> upd_gan;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<GenFn>(generator_fn),
            std::forward<GenStepFn>(generator_apply_step_fn),
            std::forward<RealScoreFn>(real_score_fn),
            std::forward<FakeScoreFn>(fake_score_fn),
            std::forward<UpdateFakeFn>(update_fake_score_fn),
            std::forward<GanLogitFn>(gan_logit_fn),
            std::forward<GanUpdateFn>(update_gan_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate DmdTrainer GAN bundle");
        }
        struct Thunk {
            static SynopStatus gen(
                const float* i, size_t ld, const float* c, size_t cd, float t, void* ud, float* o, size_t ol
            ) noexcept {
                return detail::invoke_gen_fwd(static_cast<Bundle*>(ud)->gen, i, ld, c, cd, t, o, ol);
            }
            static SynopStatus gen_step(
                const float* nf,
                const size_t* nl,
                const float* cf,
                const size_t* cl,
                const float* ts,
                const float* gf,
                const size_t* gl,
                size_t bs,
                double lr,
                bool hc,
                double clip,
                void* ud,
                double* gn,
                uint64_t* gen_id
            ) noexcept {
                return detail::invoke_gen_step(
                    static_cast<Bundle*>(ud)->gen_step,
                    nf,
                    nl,
                    cf,
                    cl,
                    ts,
                    gf,
                    gl,
                    bs,
                    lr,
                    hc,
                    clip,
                    gn,
                    gen_id
                );
            }
            static SynopStatus real_s(
                const float* i, size_t ld, const float* c, size_t cd, float t, void* ud, float* o, size_t ol
            ) noexcept {
                return detail::invoke_gen_fwd(static_cast<Bundle*>(ud)->real_s, i, ld, c, cd, t, o, ol);
            }
            static SynopStatus fake_s(
                const float* i, size_t ld, const float* c, size_t cd, float t, void* ud, float* o, size_t ol
            ) noexcept {
                return detail::invoke_gen_fwd(static_cast<Bundle*>(ud)->fake_s, i, ld, c, cd, t, o, ol);
            }
            static SynopStatus upd_fake(
                const float* nf,
                const size_t* nl,
                const float* cf,
                const size_t* cl,
                const float* ts,
                const float* tf,
                size_t bs,
                double lr,
                void* ud,
                double* gn
            ) noexcept {
                return detail::invoke_score_upd(
                    static_cast<Bundle*>(ud)->upd_fake, nf, nl, cf, cl, ts, tf, bs, lr, gn
                );
            }
            static SynopStatus gan_logit(
                const float* nx, size_t ld, const float* c, size_t cd, float t, void* ud, float* ol
            ) noexcept {
                const Expected<float> r = static_cast<Bundle*>(ud)->gan_logit(
                    std::span<const float>(nx, ld), std::span<const float>(c, cd), t
                );
                if (!r) return r.error().code;
                *ol = r.value();
                return SYNOP_OK;
            }
            static SynopStatus upd_gan(
                const float* rf,
                const float* ff,
                const size_t* ll,
                const float* cf,
                const size_t* cl,
                const float* ts,
                size_t bs,
                double lr,
                void* ud,
                double* gn
            ) noexcept {
                const size_t l_tot = detail::sum_lens_c(ll, bs);
                const GanUpdateInput in{
                    std::span<const float>(rf, l_tot),
                    std::span<const float>(ff, l_tot),
                    std::span<const size_t>(ll, bs),
                    std::span<const float>(cf, detail::sum_lens_c(cl, bs)),
                    std::span<const size_t>(cl, bs),
                    std::span<const float>(ts, bs),
                    lr,
                };
                const Expected<double> r = static_cast<Bundle*>(ud)->upd_gan(in);
                if (!r) return r.error().code;
                *gn = r.value();
                return SYNOP_OK;
            }
        };
        auto out = create_raw(
            config,
            &Thunk::gen,
            &Thunk::gen_step,
            &Thunk::real_s,
            &Thunk::fake_s,
            &Thunk::upd_fake,
            &Thunk::gan_logit,
            &Thunk::upd_gan,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const DmdBatchItemInput> items) {
        std::vector<float> n_flat, dn_flat, c_flat, ts, real_flat, anc_flat;
        std::vector<size_t> l_lens, c_lens;
        bool has_real = !items.empty() && items[0].real_sample.has_value();
        bool has_anc = !items.empty() && items[0].ode_anchor.has_value();
        for (const auto& it : items) {
            if (it.noise.size() != it.diffusion_noise.size()) {
                return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "DMD noise/diff_noise mismatch");
            }
            l_lens.push_back(it.noise.size());
            c_lens.push_back(it.conditioning.size());
            n_flat.insert(n_flat.end(), it.noise.begin(), it.noise.end());
            dn_flat.insert(dn_flat.end(), it.diffusion_noise.begin(), it.diffusion_noise.end());
            c_flat.insert(c_flat.end(), it.conditioning.begin(), it.conditioning.end());
            ts.push_back(it.timestep);
            if (has_real) {
                if (!it.real_sample.has_value()) {
                    return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "DMD inconsistent real_sample");
                }
                real_flat.insert(
                    real_flat.end(), it.real_sample->begin(), it.real_sample->end()
                );
            }
            if (has_anc) {
                if (!it.ode_anchor.has_value()) {
                    return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "DMD inconsistent ode_anchor");
                }
                anc_flat.insert(anc_flat.end(), it.ode_anchor->begin(), it.ode_anchor->end());
            }
        }
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_dmd_trainer_step(
            handle_,
            n_flat.data(),
            dn_flat.data(),
            l_lens.data(),
            c_flat.data(),
            c_lens.data(),
            ts.data(),
            has_real ? real_flat.data() : nullptr,
            has_anc ? anc_flat.data() : nullptr,
            items.size(),
            &sum
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return sum;
    }

private:
    SynopDmdTrainerHandle* handle_;
};
static_assert(sizeof(DmdTrainer) == sizeof(void*), "DmdTrainer must be 8-byte RAII handle");

/// 8-byte move-only RAII wrapper around `SynopScmTrainerHandle`.
class ScmTrainer {
public:
    ScmTrainer() noexcept : handle_(nullptr) {}
    explicit ScmTrainer(SynopScmTrainerHandle* raw) noexcept : handle_(raw) {}
    ScmTrainer(ScmTrainer&& o) noexcept : handle_(std::exchange(o.handle_, nullptr)) {}
    ScmTrainer& operator=(ScmTrainer&& o) noexcept {
        if (this != &o) {
            reset();
            handle_ = std::exchange(o.handle_, nullptr);
        }
        return *this;
    }
    ScmTrainer(const ScmTrainer&) = delete;
    ScmTrainer& operator=(const ScmTrainer&) = delete;
    ~ScmTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_scm_trainer_free(handle_);
            handle_ = nullptr;
        }
    }
    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopScmTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopScmTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<ScmTrainer> create_raw(
        const SynopRlScmConfig& config,
        SynopRlGeneratorFn generator_fn,
        SynopRlGeneratorApplyStepFn generator_apply_step_fn,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopScmTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_scm_trainer_new(
            &config, generator_fn, generator_apply_step_fn, user_data, drop_fn, &raw
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return ScmTrainer(raw);
    }

    template <typename GenFn, typename GenStepFn>
    [[nodiscard]] static Expected<ScmTrainer> create(
        const SynopRlScmConfig& config,
        GenFn&& generator_fn,
        GenStepFn&& generator_apply_step_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<GenFn> gen;
            std::decay_t<GenStepFn> gen_step;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<GenFn>(generator_fn),
            std::forward<GenStepFn>(generator_apply_step_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate ScmTrainer bundle");
        }
        struct Thunk {
            static SynopStatus gen(
                const float* i, size_t ld, const float* c, size_t cd, float t, void* ud, float* o, size_t ol
            ) noexcept {
                return detail::invoke_gen_fwd(static_cast<Bundle*>(ud)->gen, i, ld, c, cd, t, o, ol);
            }
            static SynopStatus gen_step(
                const float* nf,
                const size_t* nl,
                const float* cf,
                const size_t* cl,
                const float* ts,
                const float* gf,
                const size_t* gl,
                size_t bs,
                double lr,
                bool hc,
                double clip,
                void* ud,
                double* gn,
                uint64_t* gen_id
            ) noexcept {
                return detail::invoke_gen_step(
                    static_cast<Bundle*>(ud)->gen_step,
                    nf,
                    nl,
                    cf,
                    cl,
                    ts,
                    gf,
                    gl,
                    bs,
                    lr,
                    hc,
                    clip,
                    gn,
                    gen_id
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::gen,
            &Thunk::gen_step,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) delete bundle;
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const ScmBatchItemInput> items) {
        std::vector<float> clean_flat, n_flat, c_flat, th, tl;
        std::vector<size_t> l_lens, c_lens;
        for (const auto& it : items) {
            if (it.clean_sample.size() != it.noise.size()) {
                return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "sCM clean/noise mismatch");
            }
            l_lens.push_back(it.clean_sample.size());
            c_lens.push_back(it.conditioning.size());
            clean_flat.insert(clean_flat.end(), it.clean_sample.begin(), it.clean_sample.end());
            n_flat.insert(n_flat.end(), it.noise.begin(), it.noise.end());
            c_flat.insert(c_flat.end(), it.conditioning.begin(), it.conditioning.end());
            th.push_back(it.t_high);
            tl.push_back(it.t_low);
        }
        SynopRlStepSummary sum{};
        const SynopStatus st = synop_rl_scm_trainer_step(
            handle_,
            clean_flat.data(),
            n_flat.data(),
            l_lens.data(),
            c_flat.data(),
            c_lens.data(),
            th.data(),
            tl.data(),
            items.size(),
            &sum
        );
        if (st != SYNOP_OK) return ErrorInfo::from_last_error(st);
        return sum;
    }

private:
    SynopScmTrainerHandle* handle_;
};
static_assert(sizeof(ScmTrainer) == sizeof(void*), "ScmTrainer must be 8-byte RAII handle");

} // namespace synop::rl
