/* Pure ISO C99 ABI subheader for SynOP Layer 6 Universal RL Live Trainers (14 additional
 * trainers completing 20 / 20 live callback-bridged RL trainers across Rust / C99 / C++20).
 * Included inside `synop_c.h` right after `synop_c_rl.h` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_RL_TRAINERS_H_
#define SYNOP_C_RL_TRAINERS_H_

#include "synop_c_rl.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopEnvPpoTrainerHandle SynopEnvPpoTrainerHandle;
typedef struct SynopSacTrainerHandle SynopSacTrainerHandle;
typedef struct SynopDqnTrainerHandle SynopDqnTrainerHandle;
typedef struct SynopDreamerTrainerHandle SynopDreamerTrainerHandle;
typedef struct SynopFlowGrpoTrainerHandle SynopFlowGrpoTrainerHandle;
typedef struct SynopDiffusionDpoTrainerHandle SynopDiffusionDpoTrainerHandle;
typedef struct SynopReflTrainerHandle SynopReflTrainerHandle;
typedef struct SynopVideoGrpoTrainerHandle SynopVideoGrpoTrainerHandle;
typedef struct SynopSelfForcingVideoTrainerHandle SynopSelfForcingVideoTrainerHandle;
typedef struct SynopAudioLmGrpoTrainerHandle SynopAudioLmGrpoTrainerHandle;
typedef struct SynopAudioLmDpoTrainerHandle SynopAudioLmDpoTrainerHandle;
typedef struct SynopAudioLmOpdTrainerHandle SynopAudioLmOpdTrainerHandle;
typedef struct SynopDmdTrainerHandle SynopDmdTrainerHandle;
typedef struct SynopScmTrainerHandle SynopScmTrainerHandle;

/* Audio LM OPD mode tag macros */
#define SYNOP_RL_AUDIO_OPD_SPEECH_TO_SPEECH 0u
#define SYNOP_RL_AUDIO_OPD_TEXT_TO_AUDIO    1u

#define SYNOP_RL_MAX_AUDIO_CODEBOOKS        8u

/* ============================================================================
 * Fixed-Layout C99 POD Config & Stats Structs (Zero Uninitialized Padding)
 * ============================================================================ */

typedef struct SynopRlWorldModelUpdateStats {
    double dynamics_kl;
    double recon_loss;
    double reward_loss;
    double continue_loss;
    double grad_norm;
} SynopRlWorldModelUpdateStats;
SYNOP_STATIC_ASSERT(
    sizeof(SynopRlWorldModelUpdateStats) == 40,
    "SynopRlWorldModelUpdateStats size"
);

typedef struct SynopRlEnvPpoConfig {
    double learning_rate;
    double max_grad_norm;
    double gamma;
    double gae_lambda;
    double clip_range;
    double vf_coef;
    double entropy_coef;
    uint64_t seed;
    uint32_t num_envs;
    uint32_t obs_dim;
    uint32_t action_dim;
    uint32_t rollout_steps;
    uint32_t ppo_epochs;
    uint8_t is_discrete;
    uint8_t _pad0[3];
} SynopRlEnvPpoConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlEnvPpoConfig) == 88, "SynopRlEnvPpoConfig size");

typedef struct SynopRlSacConfig {
    double learning_rate;
    double max_grad_norm;
    double gamma;
    double tau;
    double initial_alpha;
    double target_entropy;
    double alpha_lr;
    double per_alpha;
    double per_beta;
    uint64_t seed;
    uint32_t obs_dim;
    uint32_t action_dim;
    uint32_t batch_size;
    uint32_t learning_starts;
    uint32_t replay_capacity;
    uint8_t auto_alpha;
    uint8_t use_prioritized_replay;
    uint8_t _pad0[2];
} SynopRlSacConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlSacConfig) == 104, "SynopRlSacConfig size");

typedef struct SynopRlDqnConfig {
    double learning_rate;
    double max_grad_norm;
    double gamma;
    double target_tau;
    double huber_delta;
    double eps_start;
    double eps_end;
    double per_alpha;
    double per_beta;
    uint64_t seed;
    uint32_t obs_dim;
    uint32_t num_actions;
    uint32_t batch_size;
    uint32_t learning_starts;
    uint32_t target_update_every;
    uint32_t eps_decay_steps;
    uint32_t replay_capacity;
    uint8_t use_prioritized_replay;
    uint8_t _pad0[3];
} SynopRlDqnConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlDqnConfig) == 112, "SynopRlDqnConfig size");

typedef struct SynopRlDreamerConfig {
    double learning_rate;
    double max_grad_norm;
    double world_model_lr;
    double gamma;
    double gae_lambda;
    double per_alpha;
    double per_beta;
    uint64_t seed;
    uint32_t obs_dim;
    uint32_t action_dim;
    uint32_t latent_dim;
    uint32_t batch_size;
    uint32_t learning_starts;
    uint32_t imagination_horizon;
    uint32_t replay_capacity;
    uint8_t use_prioritized_replay;
    uint8_t _pad0[3];
} SynopRlDreamerConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlDreamerConfig) == 96, "SynopRlDreamerConfig size");

typedef struct SynopRlFlowGrpoConfig {
    double learning_rate;
    double max_grad_norm;
    double clip_low;
    double clip_high;
    double kl_beta;
    float video_early_step_boost;
    uint32_t group_size;
    uint32_t ppo_epochs;
    uint32_t kl_kind;
    uint32_t advantage_kind;
    uint32_t max_steps;
    uint32_t max_sample_len;
    uint32_t weight_sync_every;
    uint8_t use_cached_ref;
    uint8_t _pad0[7];
} SynopRlFlowGrpoConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlFlowGrpoConfig) == 80, "SynopRlFlowGrpoConfig size");

typedef struct SynopRlDiffusionDpoConfig {
    double learning_rate;
    double max_grad_norm;
    double beta;
} SynopRlDiffusionDpoConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlDiffusionDpoConfig) == 24, "SynopRlDiffusionDpoConfig size");

typedef struct SynopRlReflConfig {
    double learning_rate;
    double max_grad_norm;
    double reward_scale;
    double anchor_weight;
    uint32_t trunc_backprop_steps;
    uint8_t _pad0[4];
} SynopRlReflConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlReflConfig) == 40, "SynopRlReflConfig size");

typedef struct SynopRlVideoGrpoConfig {
    double learning_rate;
    double max_grad_norm;
    double clip_low;
    double clip_high;
    double kl_beta;
    double temporal_smoothness_penalty;
    double flicker_penalty;
    float early_chunk_weight;
    uint32_t group_size;
    uint32_t ppo_epochs;
    uint32_t kl_kind;
    uint32_t advantage_kind;
    uint32_t max_chunks;
    uint32_t max_frames;
    uint32_t frame_latent_dim;
    uint32_t weight_sync_every;
    uint8_t use_cached_ref;
    uint8_t _pad0[3];
} SynopRlVideoGrpoConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlVideoGrpoConfig) == 96, "SynopRlVideoGrpoConfig size");

typedef struct SynopRlSelfForcingConfig {
    double learning_rate;
    double max_grad_norm;
    double fake_score_lr;
    double boundary_continuity_weight;
    uint32_t fake_score_steps_per_gen_step;
    uint32_t grad_horizon_chunks;
    uint32_t weight_sync_every;
    uint8_t normalize_dmd_grad;
    uint8_t _pad0[3];
} SynopRlSelfForcingConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlSelfForcingConfig) == 48, "SynopRlSelfForcingConfig size");

typedef struct SynopRlAudioLmGrpoConfig {
    double learning_rate;
    double max_grad_norm;
    double clip_low;
    double clip_high;
    double kl_beta;
    double text_weight;
    double alignment_penalty_weight;
    double min_frames_per_tok;
    double max_frames_per_tok;
    double codebook_weights[SYNOP_RL_MAX_AUDIO_CODEBOOKS];
    uint32_t num_codebooks;
    uint32_t group_size;
    uint32_t ppo_epochs;
    uint32_t kl_kind;
    uint32_t advantage_kind;
    uint32_t max_text_len;
    uint32_t max_audio_frames;
    uint32_t weight_sync_every;
    uint8_t use_cached_ref;
    uint8_t _pad0[7];
} SynopRlAudioLmGrpoConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlAudioLmGrpoConfig) == 176, "SynopRlAudioLmGrpoConfig size");

typedef struct SynopRlAudioLmDpoConfig {
    double learning_rate;
    double max_grad_norm;
    double beta;
    double label_smoothing;
    double simpo_gamma;
    double text_weight;
    double codebook_weights[SYNOP_RL_MAX_AUDIO_CODEBOOKS];
    uint32_t dpo_kind;
    uint32_t num_codebooks;
    uint8_t length_normalize;
    uint8_t use_cached_ref;
    uint8_t _pad0[6];
} SynopRlAudioLmDpoConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlAudioLmDpoConfig) == 128, "SynopRlAudioLmDpoConfig size");

typedef struct SynopRlAudioLmOpdConfig {
    double learning_rate;
    double max_grad_norm;
    double text_weight;
    double acoustic_anchor_weight;
    double jsd_beta;
    double skew_alpha;
    double codebook_weights[SYNOP_RL_MAX_AUDIO_CODEBOOKS];
    uint32_t mode;
    uint32_t opd_kind;
    uint32_t num_codebooks;
    uint32_t group_size;
    uint32_t max_text_len;
    uint32_t max_audio_frames;
    uint32_t weight_sync_every;
    uint32_t _pad0;
} SynopRlAudioLmOpdConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlAudioLmOpdConfig) == 144, "SynopRlAudioLmOpdConfig size");

typedef struct SynopRlDmdConfig {
    double learning_rate;
    double max_grad_norm;
    double fake_score_lr;
    double gan_weight;
    double regression_anchor_weight;
    uint32_t fake_score_steps_per_gen_step;
    uint32_t weight_sync_every;
    uint8_t normalize_dmd_grad;
    uint8_t _pad0[7];
} SynopRlDmdConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlDmdConfig) == 56, "SynopRlDmdConfig size");

typedef struct SynopRlScmConfig {
    double learning_rate;
    double max_grad_norm;
    double huber_c;
    uint32_t tangent_warmup_steps;
    uint32_t _pad0;
} SynopRlScmConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlScmConfig) == 32, "SynopRlScmConfig size");

/* ============================================================================
 * Pure C99 Callback Typedefs
 * ============================================================================ */

typedef SynopStatus (*SynopRlControlActFn)(
    const float* obs,
    size_t obs_dim,
    void* user_data,
    float* out_action,
    size_t action_dim,
    float* out_log_prob,
    float* out_value
);

typedef SynopStatus (*SynopRlControlValueFn)(
    const float* obs,
    size_t obs_dim,
    void* user_data,
    float* out_value
);

typedef SynopStatus (*SynopRlControlEvalFn)(
    const float* obs,
    size_t obs_dim,
    const float* action,
    size_t action_dim,
    void* user_data,
    float* out_log_prob,
    float* out_value,
    float* out_entropy
);

typedef SynopStatus (*SynopRlControlUpdateFn)(
    const float* obs_flat,
    size_t obs_dim,
    const float* actions_flat,
    size_t action_stride,
    const float* log_prob_grads,
    const float* returns,
    size_t count,
    double vf_coef,
    double learning_rate,
    bool has_max_grad_norm,
    double max_grad_norm,
    void* user_data,
    double* out_grad_norm,
    uint64_t* inout_weight_generation
);

typedef SynopStatus (*SynopRlSacSampleFn)(
    const float* obs,
    size_t obs_dim,
    bool deterministic,
    void* user_data,
    float* out_action,
    size_t action_dim,
    float* out_log_prob
);

typedef SynopStatus (*SynopRlSacEvalQFn)(
    const float* obs,
    size_t obs_dim,
    const float* action,
    size_t action_dim,
    void* user_data,
    float* out_q1,
    float* out_q2
);

typedef SynopStatus (*SynopRlSacUpdateCriticsFn)(
    const float* obs_flat,
    size_t obs_dim,
    const float* actions_flat,
    size_t action_dim,
    const float* targets,
    const float* is_weights,
    size_t count,
    double learning_rate,
    void* user_data,
    double* out_grad_norm,
    uint64_t* inout_weight_generation
);

typedef SynopStatus (*SynopRlSacUpdateActorFn)(
    const float* obs_flat,
    size_t obs_dim,
    size_t count,
    double alpha,
    double learning_rate,
    void* user_data,
    double* out_grad_norm,
    uint64_t* inout_weight_generation
);

typedef SynopStatus (*SynopRlSoftTargetUpdateFn)(
    double tau,
    void* user_data
);

typedef SynopStatus (*SynopRlDqnQValuesFn)(
    const float* obs,
    size_t obs_dim,
    void* user_data,
    float* out_q_values,
    size_t num_actions
);

typedef SynopStatus (*SynopRlDqnUpdateFn)(
    const float* obs_flat,
    size_t obs_dim,
    const uint32_t* actions,
    const float* targets,
    const float* is_weights,
    size_t count,
    double huber_delta,
    double learning_rate,
    void* user_data,
    double* out_grad_norm,
    uint64_t* inout_weight_generation
);

typedef SynopStatus (*SynopRlWorldUpdateFn)(
    const float* obs_flat,
    size_t obs_dim,
    const float* actions_flat,
    size_t action_dim,
    const float* rewards,
    const float* next_obs_flat,
    const uint8_t* terminated,
    size_t count,
    double learning_rate,
    void* user_data,
    SynopRlWorldModelUpdateStats* out_stats
);

typedef SynopStatus (*SynopRlWorldImagineFn)(
    const float* start_obs_flat,
    size_t batch_size,
    size_t obs_dim,
    size_t horizon,
    size_t latent_dim,
    size_t action_dim,
    void* user_data,
    float* out_latents_flat,
    float* out_actions_flat,
    float* out_rewards_flat,
    float* out_continues_flat,
    float* out_values_flat,
    float* out_log_probs_flat
);

typedef SynopStatus (*SynopRlWorldUpdateAcFn)(
    const float* latents_flat,
    const float* lambda_returns_flat,
    const float* advantages_flat,
    size_t batch_size,
    size_t horizon,
    size_t latent_dim,
    double learning_rate,
    void* user_data,
    double* out_actor_loss,
    double* out_critic_loss,
    double* out_grad_norm,
    uint64_t* inout_weight_generation
);

typedef SynopStatus (*SynopRlDenoisingVecFn)(
    uint64_t sample_id,
    uint64_t group_id,
    const float* timesteps,
    size_t num_steps,
    const float* step_log_probs,
    const float* final_sample,
    size_t sample_len,
    const float* prompt_embedding,
    size_t cond_len,
    void* user_data,
    float* out_values,
    size_t out_len
);

typedef SynopStatus (*SynopRlDenoisingRolloutFn)(
    uint64_t prompt_id,
    const float* conditioning,
    size_t cond_len,
    size_t group_member_idx,
    void* user_data,
    size_t* out_latent_shape,
    float* out_timesteps,
    float* out_step_log_probs,
    float* out_step_ref_log_probs,
    size_t max_steps,
    size_t* out_num_steps,
    bool* out_has_ref_log_probs,
    float* out_final_sample,
    size_t max_sample_len,
    size_t* out_sample_len
);

typedef SynopStatus (*SynopRlDenoisingRewardFn)(
    uint64_t sample_id,
    uint64_t group_id,
    const float* final_sample,
    size_t sample_len,
    const float* prompt_embedding,
    size_t cond_len,
    void* user_data,
    float* out_score
);

typedef SynopStatus (*SynopRlDiffRewardFn)(
    const float* pred,
    size_t pred_len,
    const float* final_sample,
    size_t sample_len,
    const float* prompt_embedding,
    size_t cond_len,
    void* user_data,
    float* out_reward,
    float* out_grad
);

typedef SynopStatus (*SynopRlVideoRolloutFn)(
    uint64_t prompt_id,
    const float* conditioning,
    size_t cond_len,
    size_t group_member_idx,
    void* user_data,
    size_t* out_latent_shape,
    float* out_chunk_log_probs,
    float* out_chunk_ref_log_probs,
    size_t max_chunks,
    size_t* out_num_chunks,
    bool* out_has_ref_log_probs,
    float* out_frame_latents_flat,
    size_t max_frames,
    size_t frame_latent_dim,
    size_t* out_num_frames,
    float* out_fps
);

typedef SynopStatus (*SynopRlVideoVecFn)(
    uint64_t sample_id,
    uint64_t group_id,
    const float* chunk_log_probs,
    size_t num_chunks,
    const float* frame_latents_flat,
    size_t num_frames,
    size_t frame_latent_dim,
    const float* conditioning,
    size_t cond_len,
    void* user_data,
    float* out_values,
    size_t out_len
);

typedef SynopStatus (*SynopRlVideoRewardFn)(
    uint64_t sample_id,
    uint64_t group_id,
    const float* frame_latents_flat,
    size_t num_frames,
    size_t frame_latent_dim,
    const float* conditioning,
    size_t cond_len,
    float fps,
    void* user_data,
    float* out_score
);

typedef SynopStatus (*SynopRlAudioLmRolloutFn)(
    uint64_t prompt_id,
    const uint32_t* prompt_tokens,
    size_t prompt_len,
    size_t group_member_idx,
    void* user_data,
    uint32_t* out_text_ids,
    float* out_text_old_lps,
    float* out_text_ref_lps,
    size_t max_text_len,
    size_t* out_text_len,
    uint32_t* out_cb_tokens_flat,
    float* out_cb_old_lps_flat,
    float* out_cb_ref_lps_flat,
    size_t num_codebooks,
    size_t max_audio_frames,
    size_t* out_audio_frames,
    bool* out_has_ref_log_probs,
    uint32_t* out_sample_rate_hz,
    float* out_frame_rate_hz
);

typedef SynopStatus (*SynopRlAudioLmVecFn)(
    uint64_t sample_id,
    uint64_t group_id,
    const uint32_t* text_ids,
    size_t text_len,
    const uint32_t* cb_tokens_flat,
    size_t num_codebooks,
    size_t audio_frames,
    void* user_data,
    float* out_values,
    size_t out_len
);

typedef SynopStatus (*SynopRlAudioLmRewardFn)(
    uint64_t sample_id,
    uint64_t group_id,
    const uint32_t* text_ids,
    size_t text_len,
    const uint32_t* cb_tokens_flat,
    size_t num_codebooks,
    size_t audio_frames,
    uint32_t sample_rate_hz,
    float frame_rate_hz,
    void* user_data,
    float* out_score
);

typedef SynopStatus (*SynopRlGeneratorFn)(
    const float* input,
    size_t latent_dim,
    const float* conditioning,
    size_t cond_dim,
    float timestep,
    void* user_data,
    float* out_sample,
    size_t out_len
);

typedef SynopStatus (*SynopRlGeneratorApplyStepFn)(
    const float* noise_flat,
    const size_t* noise_lens,
    const float* conds_flat,
    const size_t* cond_lens,
    const float* timesteps,
    const float* output_grads_flat,
    const size_t* grad_lens,
    size_t batch_size,
    double learning_rate,
    bool has_max_grad_norm,
    double max_grad_norm,
    void* user_data,
    double* out_grad_norm,
    uint64_t* inout_weight_generation
);

typedef SynopStatus (*SynopRlScoreCriticUpdateFn)(
    const float* noisy_flat,
    const size_t* noisy_lens,
    const float* conds_flat,
    const size_t* cond_lens,
    const float* timesteps,
    const float* targets_flat,
    size_t batch_size,
    double learning_rate,
    void* user_data,
    double* out_grad_norm
);

typedef SynopStatus (*SynopRlGanLogitFn)(
    const float* noisy_x,
    size_t latent_dim,
    const float* conditioning,
    size_t cond_dim,
    float timestep,
    void* user_data,
    float* out_logit
);

typedef SynopStatus (*SynopRlGanUpdateFn)(
    const float* real_noisy_flat,
    const float* fake_noisy_flat,
    const size_t* latent_lens,
    const float* conds_flat,
    const size_t* cond_lens,
    const float* timesteps,
    size_t batch_size,
    double learning_rate,
    void* user_data,
    double* out_grad_norm
);

/* ============================================================================
 * 1. Control & World RL Trainers (4): EnvPPO, SAC, DQN, Dreamer
 * ============================================================================ */

SynopStatus synop_rl_env_ppo_trainer_new(
    const SynopRlEnvPpoConfig* config,
    SynopRlControlActFn act_fn,
    SynopRlControlValueFn value_fn,
    SynopRlControlEvalFn eval_fn,
    SynopRlControlUpdateFn update_fn,
    SynopRlEnvResetFn env_reset_fn,
    SynopRlEnvStepFn env_step_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopEnvPpoTrainerHandle** out_handle
);
void synop_rl_env_ppo_trainer_free(SynopEnvPpoTrainerHandle* handle);
SynopStatus synop_rl_env_ppo_trainer_step(
    SynopEnvPpoTrainerHandle* handle,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_sac_trainer_new(
    const SynopRlSacConfig* config,
    SynopRlSacSampleFn sample_fn,
    SynopRlSacEvalQFn eval_q_fn,
    SynopRlSacEvalQFn eval_target_q_fn,
    SynopRlSacUpdateCriticsFn update_critics_fn,
    SynopRlSacUpdateActorFn update_actor_fn,
    SynopRlSoftTargetUpdateFn soft_update_fn,
    SynopRlEnvResetFn env_reset_fn,
    SynopRlEnvStepFn env_step_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopSacTrainerHandle** out_handle
);
void synop_rl_sac_trainer_free(SynopSacTrainerHandle* handle);
SynopStatus synop_rl_sac_trainer_step(
    SynopSacTrainerHandle* handle,
    size_t collect_steps,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_dqn_trainer_new(
    const SynopRlDqnConfig* config,
    SynopRlDqnQValuesFn q_values_fn,
    SynopRlDqnQValuesFn target_q_values_fn,
    SynopRlDqnUpdateFn update_q_fn,
    SynopRlSoftTargetUpdateFn sync_target_fn,
    SynopRlEnvResetFn env_reset_fn,
    SynopRlEnvStepFn env_step_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopDqnTrainerHandle** out_handle
);
void synop_rl_dqn_trainer_free(SynopDqnTrainerHandle* handle);
SynopStatus synop_rl_dqn_trainer_step(
    SynopDqnTrainerHandle* handle,
    size_t collect_steps,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_dreamer_trainer_new(
    const SynopRlDreamerConfig* config,
    SynopRlWorldUpdateFn update_wm_fn,
    SynopRlWorldImagineFn imagine_fn,
    SynopRlWorldUpdateAcFn update_ac_fn,
    SynopRlControlActFn act_real_fn,
    SynopRlEnvResetFn env_reset_fn,
    SynopRlEnvStepFn env_step_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopDreamerTrainerHandle** out_handle
);
void synop_rl_dreamer_trainer_free(SynopDreamerTrainerHandle* handle);
SynopStatus synop_rl_dreamer_trainer_step(
    SynopDreamerTrainerHandle* handle,
    size_t collect_steps,
    SynopRlStepSummary* out_summary
);

/* ============================================================================
 * 2. Diffusion / Flow RL Trainers (3): FlowGRPO, DiffusionDPO, ReFL
 * ============================================================================ */

SynopStatus synop_rl_flow_grpo_trainer_new(
    const SynopRlFlowGrpoConfig* config,
    SynopRlDenoisingVecFn policy_log_probs_fn,
    SynopRlApplyStepFn policy_apply_step_fn,
    SynopRlDenoisingRolloutFn rollout_fn,
    SynopRlDenoisingRewardFn reward_fn,
    SynopRlDenoisingVecFn ref_log_probs_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopFlowGrpoTrainerHandle** out_handle
);
void synop_rl_flow_grpo_trainer_free(SynopFlowGrpoTrainerHandle* handle);
SynopStatus synop_rl_flow_grpo_trainer_step(
    SynopFlowGrpoTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const float* conds_flat,
    const size_t* cond_lens,
    size_t prompt_count,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_diffusion_dpo_trainer_new(
    const SynopRlDiffusionDpoConfig* config,
    SynopRlDenoisingVecFn policy_pred_fn,
    SynopRlApplyStepFn policy_apply_step_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopDiffusionDpoTrainerHandle** out_handle
);
void synop_rl_diffusion_dpo_trainer_free(SynopDiffusionDpoTrainerHandle* handle);
SynopStatus synop_rl_diffusion_dpo_trainer_step(
    SynopDiffusionDpoTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const float* chosen_pred_flat,
    const float* chosen_target_flat,
    const float* chosen_ref_flat,
    const size_t* chosen_lens,
    const float* rejected_pred_flat,
    const float* rejected_target_flat,
    const float* rejected_ref_flat,
    const size_t* rejected_lens,
    size_t pair_count,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_refl_trainer_new(
    const SynopRlReflConfig* config,
    SynopRlDenoisingVecFn policy_pred_fn,
    SynopRlApplyStepFn policy_apply_step_fn,
    SynopRlDiffRewardFn diff_reward_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopReflTrainerHandle** out_handle
);
void synop_rl_refl_trainer_free(SynopReflTrainerHandle* handle);
SynopStatus synop_rl_refl_trainer_step(
    SynopReflTrainerHandle* handle,
    const float* pred_flat,
    const float* ref_flat,
    const size_t* pred_lens,
    const float* final_sample_flat,
    const size_t* final_sample_lens,
    const float* prompt_emb_flat,
    const size_t* prompt_emb_lens,
    size_t traj_count,
    SynopRlStepSummary* out_summary
);

/* ============================================================================
 * 3. Video RL & Self-Forcing Trainers (2): VideoGRPO, SelfForcingVideo
 * ============================================================================ */

SynopStatus synop_rl_video_grpo_trainer_new(
    const SynopRlVideoGrpoConfig* config,
    SynopRlVideoVecFn policy_log_probs_fn,
    SynopRlApplyStepFn policy_apply_step_fn,
    SynopRlVideoRolloutFn rollout_fn,
    SynopRlVideoRewardFn reward_fn,
    SynopRlVideoVecFn ref_log_probs_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopVideoGrpoTrainerHandle** out_handle
);
void synop_rl_video_grpo_trainer_free(SynopVideoGrpoTrainerHandle* handle);
SynopStatus synop_rl_video_grpo_trainer_step(
    SynopVideoGrpoTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const float* conds_flat,
    const size_t* cond_lens,
    size_t prompt_count,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_self_forcing_video_trainer_new(
    const SynopRlSelfForcingConfig* config,
    SynopRlGeneratorFn generator_fn,
    SynopRlGeneratorApplyStepFn generator_apply_step_fn,
    SynopRlGeneratorFn real_score_fn,
    SynopRlGeneratorFn fake_score_fn,
    SynopRlScoreCriticUpdateFn update_fake_score_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopSelfForcingVideoTrainerHandle** out_handle
);
void synop_rl_self_forcing_video_trainer_free(SynopSelfForcingVideoTrainerHandle* handle);
SynopStatus synop_rl_self_forcing_video_trainer_step(
    SynopSelfForcingVideoTrainerHandle* handle,
    const float* chunk_noises_flat,
    const float* chunk_diff_noises_flat,
    const float* chunk_timesteps_flat,
    const size_t* chunks_per_item,
    size_t chunk_latent_dim,
    const float* prompt_conds_flat,
    const size_t* prompt_cond_lens,
    size_t item_count,
    SynopRlStepSummary* out_summary
);

/* ============================================================================
 * 4. Audio LM Trainers (3): AudioLmGRPO, AudioLmDPO, AudioLmOPD
 * ============================================================================ */

SynopStatus synop_rl_audio_lm_grpo_trainer_new(
    const SynopRlAudioLmGrpoConfig* config,
    SynopRlAudioLmVecFn policy_log_probs_fn,
    SynopRlApplyStepFn policy_apply_step_fn,
    SynopRlAudioLmRolloutFn rollout_fn,
    SynopRlAudioLmRewardFn reward_fn,
    SynopRlAudioLmVecFn ref_log_probs_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopAudioLmGrpoTrainerHandle** out_handle
);
void synop_rl_audio_lm_grpo_trainer_free(SynopAudioLmGrpoTrainerHandle* handle);
SynopStatus synop_rl_audio_lm_grpo_trainer_step(
    SynopAudioLmGrpoTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const uint32_t* prompt_tokens_flat,
    const size_t* prompt_token_lens,
    size_t prompt_count,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_audio_lm_dpo_trainer_new(
    const SynopRlAudioLmDpoConfig* config,
    SynopRlAudioLmVecFn policy_log_probs_fn,
    SynopRlApplyStepFn policy_apply_step_fn,
    SynopRlAudioLmVecFn ref_log_probs_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopAudioLmDpoTrainerHandle** out_handle
);
void synop_rl_audio_lm_dpo_trainer_free(SynopAudioLmDpoTrainerHandle* handle);
SynopStatus synop_rl_audio_lm_dpo_trainer_step(
    SynopAudioLmDpoTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const uint32_t* chosen_text_ids_flat,
    const size_t* chosen_text_lens,
    const uint32_t* chosen_cb_tokens_flat,
    const size_t* chosen_audio_frames,
    const uint32_t* rejected_text_ids_flat,
    const size_t* rejected_text_lens,
    const uint32_t* rejected_cb_tokens_flat,
    const size_t* rejected_audio_frames,
    size_t pair_count,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_audio_lm_opd_trainer_new(
    const SynopRlAudioLmOpdConfig* config,
    SynopRlAudioLmVecFn student_log_probs_fn,
    SynopRlApplyStepFn student_apply_step_fn,
    SynopRlAudioLmRolloutFn rollout_fn,
    SynopRlAudioLmVecFn teacher_log_probs_fn,
    SynopRlAudioLmVecFn acoustic_ref_log_probs_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopAudioLmOpdTrainerHandle** out_handle
);
void synop_rl_audio_lm_opd_trainer_free(SynopAudioLmOpdTrainerHandle* handle);
SynopStatus synop_rl_audio_lm_opd_trainer_step(
    SynopAudioLmOpdTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const uint32_t* prompt_tokens_flat,
    const size_t* prompt_token_lens,
    size_t prompt_count,
    SynopRlStepSummary* out_summary
);

/* ============================================================================
 * 5. Distillation Trainers (2): DMD / DMD2 & sCM
 * ============================================================================ */

SynopStatus synop_rl_dmd_trainer_new(
    const SynopRlDmdConfig* config,
    SynopRlGeneratorFn generator_fn,
    SynopRlGeneratorApplyStepFn generator_apply_step_fn,
    SynopRlGeneratorFn real_score_fn,
    SynopRlGeneratorFn fake_score_fn,
    SynopRlScoreCriticUpdateFn update_fake_score_fn,
    SynopRlGanLogitFn gan_logit_fn,
    SynopRlGanUpdateFn update_gan_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopDmdTrainerHandle** out_handle
);
void synop_rl_dmd_trainer_free(SynopDmdTrainerHandle* handle);
SynopStatus synop_rl_dmd_trainer_step(
    SynopDmdTrainerHandle* handle,
    const float* noises_flat,
    const float* diff_noises_flat,
    const size_t* latent_lens,
    const float* conds_flat,
    const size_t* cond_lens,
    const float* timesteps,
    const float* real_samples_flat,
    const float* ode_anchors_flat,
    size_t batch_size,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_scm_trainer_new(
    const SynopRlScmConfig* config,
    SynopRlGeneratorFn generator_fn,
    SynopRlGeneratorApplyStepFn generator_apply_step_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopScmTrainerHandle** out_handle
);
void synop_rl_scm_trainer_free(SynopScmTrainerHandle* handle);
SynopStatus synop_rl_scm_trainer_step(
    SynopScmTrainerHandle* handle,
    const float* clean_samples_flat,
    const float* noises_flat,
    const size_t* latent_lens,
    const float* conds_flat,
    const size_t* cond_lens,
    const float* t_highs,
    const float* t_lows,
    size_t batch_size,
    SynopRlStepSummary* out_summary
);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_RL_TRAINERS_H_ */
