/* Pure ISO C99 ABI subheader for SynOP Layer 6 Universal RL
 * (`synop::rl` / `synop-framework::rl`, 141/141 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `SynopGrpoLossResult` (or standalone).
 * Note: `SynopGrpoLossResult`, `synop_rl_grpo_loss`, and `synop_rl_opd_divergence_loss` are
 * declared in `synop_c.h` and are intentionally NOT redefined here.
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_RL_H_
#define SYNOP_C_RL_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopUniformReplayBufferHandle SynopUniformReplayBufferHandle;
typedef struct SynopPrioritizedReplayBufferHandle SynopPrioritizedReplayBufferHandle;
typedef struct SynopReplayBatchHandle SynopReplayBatchHandle;
typedef struct SynopGrpoNormalizerHandle SynopGrpoNormalizerHandle;
typedef struct SynopRlooEstimatorHandle SynopRlooEstimatorHandle;
typedef struct SynopGaeEstimatorHandle SynopGaeEstimatorHandle;
typedef struct SynopNoOpWeightSyncHandle SynopNoOpWeightSyncHandle;
typedef struct SynopCachedRefPolicyHandle SynopCachedRefPolicyHandle;
typedef struct SynopCompositeRewardHandle SynopCompositeRewardHandle;
typedef struct SynopSyncVecEnvHandle SynopSyncVecEnvHandle;
typedef struct SynopGrpoTrainerHandle SynopGrpoTrainerHandle;
typedef struct SynopPpoTrainerHandle SynopPpoTrainerHandle;
typedef struct SynopDpoTrainerHandle SynopDpoTrainerHandle;
typedef struct SynopSftTrainerHandle SynopSftTrainerHandle;
typedef struct SynopOpdTrainerHandle SynopOpdTrainerHandle;
typedef struct SynopRewardTrainerHandle SynopRewardTrainerHandle;

/* Fixed-width enum tag macros (no raw C enum >= 0x80000000). */
#define SYNOP_RL_KL_K1 0u
#define SYNOP_RL_KL_K2 1u
#define SYNOP_RL_KL_K3 2u

#define SYNOP_RL_DPO_SIGMOID 0u
#define SYNOP_RL_DPO_IPO     1u
#define SYNOP_RL_DPO_CDPO    2u
#define SYNOP_RL_DPO_SIMPO   3u

#define SYNOP_RL_OPD_REVERSE_KL 0u
#define SYNOP_RL_OPD_FORWARD_KL 1u
#define SYNOP_RL_OPD_JSD        2u
#define SYNOP_RL_OPD_SKEW_KL    3u

#define SYNOP_RL_GRPO_ADV_STANDARD 0u
#define SYNOP_RL_GRPO_ADV_DR_GRPO  1u
#define SYNOP_RL_GRPO_ADV_RLOO     2u

#define SYNOP_RL_PREF_ALGO_DPO_SIGMOID 0u
#define SYNOP_RL_PREF_ALGO_DPO_IPO     1u
#define SYNOP_RL_PREF_ALGO_DPO_CDPO    2u
#define SYNOP_RL_PREF_ALGO_DPO_SIMPO   3u
#define SYNOP_RL_PREF_ALGO_ORPO        4u
#define SYNOP_RL_PREF_ALGO_KTO         5u

#define SYNOP_RL_SCORING_LOG       0u
#define SYNOP_RL_SCORING_BRIER     1u
#define SYNOP_RL_SCORING_SPHERICAL 2u
#define SYNOP_RL_SCORING_HYBRID    3u

#define SYNOP_DISTILL_MODE_LADDER      0u
#define SYNOP_DISTILL_MODE_TOP_TEACHER 1u

#define SYNOP_DISTILL_DIV_FORWARD_KL     0u
#define SYNOP_DISTILL_DIV_REVERSE_KL     1u
#define SYNOP_DISTILL_DIV_JENSEN_SHANNON 2u
#define SYNOP_DISTILL_DIV_SKEW_KL        3u

/* C99 callback function pointer types for live RL adapters & trainers. */
typedef void (*SynopRlDropFn)(void* user_data);

typedef SynopStatus (*SynopRlRewardSampleFn)(
    uint64_t sample_id,
    uint64_t group_id,
    const uint32_t* prompt_ids,
    size_t prompt_len,
    const uint32_t* response_ids,
    size_t response_len,
    const float* old_log_probs,
    size_t old_log_probs_len,
    void* user_data,
    float* out_score
);

typedef SynopStatus (*SynopRlSampleVecFn)(
    uint64_t sample_id,
    uint64_t group_id,
    const uint32_t* prompt_ids,
    size_t prompt_len,
    const uint32_t* response_ids,
    size_t response_len,
    const float* old_log_probs,
    size_t old_log_probs_len,
    void* user_data,
    float* out_values,
    size_t out_len
);

typedef SynopStatus (*SynopRlApplyStepFn)(
    const float* grads_flat,
    const size_t* sample_grad_lens,
    size_t num_samples,
    double learning_rate,
    bool has_max_grad_norm,
    double max_grad_norm,
    void* user_data,
    double* out_grad_norm,
    uint64_t* inout_weight_generation
);

typedef SynopStatus (*SynopRlRolloutSampleFn)(
    uint64_t prompt_id,
    const uint32_t* prompt_ids,
    size_t prompt_len,
    size_t group_member_idx,
    void* user_data,
    uint32_t* out_response_ids,
    float* out_old_log_probs,
    float* out_ref_log_probs,
    float* out_values,
    size_t max_response_len,
    size_t* out_response_len,
    bool* out_has_ref_log_probs,
    bool* out_has_values
);

typedef SynopStatus (*SynopRlEnvResetFn)(
    size_t env_idx,
    bool has_seed,
    uint64_t seed,
    void* user_data,
    float* out_obs,
    size_t obs_dim
);

typedef SynopStatus (*SynopRlEnvStepFn)(
    size_t env_idx,
    const float* action,
    size_t action_dim,
    void* user_data,
    float* out_obs,
    size_t obs_dim,
    float* out_reward,
    bool* out_terminated,
    bool* out_truncated
);

/* Fixed-layout POD structs matching `crates/synop-ffi/src/rl.rs` exact sizes. */

typedef struct SynopRlPolicyLossSummary {
    double total_loss;
    double policy_loss;
    double kl_loss;
    double entropy_bonus;
    double clip_fraction;
    double approx_kl;
} SynopRlPolicyLossSummary;
SYNOP_STATIC_ASSERT(sizeof(SynopRlPolicyLossSummary) == 48, "SynopRlPolicyLossSummary size");

typedef struct SynopRlPreferenceLossSummary {
    double loss;
    double chosen_reward_mean;
    double rejected_reward_mean;
    double margin_mean;
    double accuracy;
} SynopRlPreferenceLossSummary;
SYNOP_STATIC_ASSERT(
    sizeof(SynopRlPreferenceLossSummary) == 40,
    "SynopRlPreferenceLossSummary size"
);

typedef struct SynopRlOpdLossSummary {
    double loss;
    double mean_log_ratio;
} SynopRlOpdLossSummary;
SYNOP_STATIC_ASSERT(sizeof(SynopRlOpdLossSummary) == 16, "SynopRlOpdLossSummary size");

typedef struct SynopRlDiffusionDpoSummary {
    double loss;
    double implicit_margin;
} SynopRlDiffusionDpoSummary;
SYNOP_STATIC_ASSERT(sizeof(SynopRlDiffusionDpoSummary) == 16, "SynopRlDiffusionDpoSummary size");

typedef struct SynopRlSacAlphaSummary {
    double loss;
    double grad_log_alpha;
} SynopRlSacAlphaSummary;
SYNOP_STATIC_ASSERT(sizeof(SynopRlSacAlphaSummary) == 16, "SynopRlSacAlphaSummary size");

typedef struct SynopRlAlignmentSpan {
    uint64_t text_start;
    uint64_t text_end;
    uint64_t audio_frame_start;
    uint64_t audio_frame_end;
} SynopRlAlignmentSpan;
SYNOP_STATIC_ASSERT(sizeof(SynopRlAlignmentSpan) == 32, "SynopRlAlignmentSpan size");

typedef struct SynopRlReplayTransitionInfo {
    uint64_t index;
    float weight;
    float reward;
    float log_prob;
    float value;
    uint32_t obs_len;
    uint32_t action_len;
    uint32_t next_obs_len;
    uint8_t terminated;
    uint8_t truncated;
    uint8_t done;
    uint8_t _pad0;
} SynopRlReplayTransitionInfo;
SYNOP_STATIC_ASSERT(
    sizeof(SynopRlReplayTransitionInfo) == 40,
    "SynopRlReplayTransitionInfo size"
);

typedef struct SynopRlCatalog {
    uint32_t rl_pub_use_symbol_count;
    uint32_t loss_kernel_count;
    uint32_t advantage_estimator_count;
    uint32_t trainer_family_count;
    uint32_t replay_buffer_count;
    uint32_t adapter_count;
    uint32_t kl_estimator_count;
    uint32_t opd_divergence_count;
} SynopRlCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopRlCatalog) == 32, "SynopRlCatalog size");

typedef struct SynopRlWeightSyncReceipt {
    uint64_t generation;
    uint64_t synced_tensors;
    char backend_tag[32];
} SynopRlWeightSyncReceipt;
SYNOP_STATIC_ASSERT(sizeof(SynopRlWeightSyncReceipt) == 48, "SynopRlWeightSyncReceipt size");

typedef struct SynopRlEnvStepInfo {
    float reward;
    uint32_t obs_len;
    uint8_t terminated;
    uint8_t truncated;
    uint8_t done;
    uint8_t episode_done;
    uint8_t _pad0[4];
} SynopRlEnvStepInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopRlEnvStepInfo) == 16, "SynopRlEnvStepInfo size");

typedef struct SynopRlStepSummary {
    uint64_t step;
    double loss;
    double grad_norm;
    uint64_t weight_generation;
    double aux_metrics[4];
} SynopRlStepSummary;
SYNOP_STATIC_ASSERT(sizeof(SynopRlStepSummary) == 64, "SynopRlStepSummary size");

typedef struct SynopRlGrpoConfig {
    double learning_rate;
    double max_grad_norm;
    double clip_low;
    double clip_high;
    double kl_beta;
    uint32_t group_size;
    uint32_t ppo_epochs;
    uint32_t kl_kind;
    uint32_t advantage_kind;
    uint32_t max_response_len;
    uint32_t weight_sync_every;
    uint8_t use_cached_ref;
    uint8_t _pad0[7];
} SynopRlGrpoConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlGrpoConfig) == 72, "SynopRlGrpoConfig size");

typedef struct SynopRlPpoConfig {
    double learning_rate;
    double max_grad_norm;
    double gamma;
    double gae_lambda;
    double clip_range;
    double vf_coef;
    double entropy_coef;
    double kl_coef;
    uint32_t ppo_epochs;
    uint32_t kl_kind;
    uint32_t max_response_len;
    uint32_t weight_sync_every;
    uint8_t use_cached_ref;
    uint8_t _pad0[7];
} SynopRlPpoConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlPpoConfig) == 88, "SynopRlPpoConfig size");

typedef struct SynopRlDpoConfig {
    double learning_rate;
    double max_grad_norm;
    double beta;
    double label_smoothing;
    double simpo_gamma;
    double orpo_lambda;
    double kto_desirable_w;
    double kto_undesirable_w;
    uint32_t algorithm;
    uint8_t length_normalize;
    uint8_t use_cached_ref;
    uint8_t _pad0[2];
} SynopRlDpoConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlDpoConfig) == 72, "SynopRlDpoConfig size");

typedef struct SynopRlSftConfig {
    double learning_rate;
    double max_grad_norm;
    uint8_t completion_only;
    uint8_t _pad0[7];
} SynopRlSftConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlSftConfig) == 24, "SynopRlSftConfig size");

typedef struct SynopRlOpdConfig {
    double learning_rate;
    double max_grad_norm;
    double distill_weight;
    double rl_weight;
    double clip_range;
    double jsd_beta;
    double skew_alpha;
    uint32_t group_size;
    uint32_t opd_kind;
    uint32_t max_response_len;
    uint32_t weight_sync_every;
} SynopRlOpdConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlOpdConfig) == 72, "SynopRlOpdConfig size");

typedef struct SynopRlRewardConfig {
    double learning_rate;
    double max_grad_norm;
    double margin;
} SynopRlRewardConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRlRewardConfig) == 24, "SynopRlRewardConfig size");

typedef struct SynopRlCalibratedLossResult {
    double total_loss;
    double scoring_loss;
    double nll;
    double brier;
    double spherical;
    double margin_loss;
    double kl_anchor;
    double confidence;
    uint64_t predicted_class;
    uint8_t is_correct;
    uint8_t _pad0[7];
} SynopRlCalibratedLossResult;
SYNOP_STATIC_ASSERT(
    sizeof(SynopRlCalibratedLossResult) == 80,
    "SynopRlCalibratedLossResult size"
);

typedef struct SynopDepthDistillationResult {
    double kl_loss;
    double ce_loss;
    double anchor_kl_loss;
    double total_loss;
    double self_spec_accept_prob;
    uint32_t student_depth;
    uint32_t teacher_depth;
    uint8_t teacher_student_top1_match;
    uint8_t _pad[7];
} SynopDepthDistillationResult;
SYNOP_STATIC_ASSERT(
    sizeof(SynopDepthDistillationResult) == 56,
    "SynopDepthDistillationResult size"
);

typedef struct SynopMeanFlowResult {
    double r;
    double t;
    double interval_span;
    double adaptive_weight;
    double mse_loss;
    double loss;
    double effective_potential_loss;
    double one_step_nfe_residual;
} SynopMeanFlowResult;
SYNOP_STATIC_ASSERT(sizeof(SynopMeanFlowResult) == 64, "SynopMeanFlowResult size");

typedef struct SynopShortcutScfmResult {
    double t;
    double step_size_d;
    double sc_loss;
    double fm_loss;
    double cumulative_loss;
    double total_loss;
} SynopShortcutScfmResult;
SYNOP_STATIC_ASSERT(sizeof(SynopShortcutScfmResult) == 48, "SynopShortcutScfmResult size");

typedef struct SynopGrpoGuardConfig {
    double target_std;
    double variance_eps;
    double eps_low;
    double eps_high;
    uint8_t center_log_ratios;
    uint8_t always_normalize;
    uint8_t _pad0[6];
} SynopGrpoGuardConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopGrpoGuardConfig) == 40, "SynopGrpoGuardConfig size");

typedef struct SynopGrpoGuardResult {
    double raw_mean;
    double raw_std;
    double normalization_scale;
    double clip_fraction;
} SynopGrpoGuardResult;
SYNOP_STATIC_ASSERT(sizeof(SynopGrpoGuardResult) == 32, "SynopGrpoGuardResult size");

typedef struct SynopReinFlowConfig {
    double clip_low;
    double clip_high;
    double entropy_coef;
    double kl_beta;
    double min_log_sigma;
    double max_log_sigma;
    uint32_t kl_kind;
    uint8_t use_dr_grpo;
    uint8_t _pad0[3];
} SynopReinFlowConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopReinFlowConfig) == 56, "SynopReinFlowConfig size");

typedef struct SynopReinFlowResult {
    double total_log_prob;
    double importance_ratio;
    double policy_loss;
    double entropy;
    double kl_loss;
    double approx_kl;
    double total_loss;
    uint8_t clipped;
    uint8_t _pad0[7];
} SynopReinFlowResult;
SYNOP_STATIC_ASSERT(sizeof(SynopReinFlowResult) == 64, "SynopReinFlowResult size");

typedef struct SynopFqlConfig {
    double gamma;
    double alpha_distill;
    double bc_weight;
    double critic_weight;
    double actor_weight;
} SynopFqlConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopFqlConfig) == 40, "SynopFqlConfig size");

typedef struct SynopFqlResult {
    double bc_loss;
    double td_target;
    double td_error;
    double critic_loss;
    double distill_mse;
    double actor_loss;
    double total_loss;
    double d_q_pred;
} SynopFqlResult;
SYNOP_STATIC_ASSERT(sizeof(SynopFqlResult) == 64, "SynopFqlResult size");

/* 1. Advantages & Returns */
SynopStatus synop_rl_grpo_advantages(
    const uint64_t* group_ids,
    const float* rewards,
    size_t len,
    bool scale_by_std,
    double eps,
    float* out_advantages
);
SynopStatus synop_rl_rloo_advantages(
    const uint64_t* group_ids,
    const float* rewards,
    size_t len,
    float* out_advantages
);
SynopStatus synop_rl_gae_advantages(
    const float* rewards,
    const float* values,
    const uint8_t* dones,
    size_t len,
    float last_value,
    double gamma,
    double gae_lambda,
    bool normalize,
    float* out_advantages,
    float* out_returns
);
SynopStatus synop_rl_monte_carlo_returns(
    const float* rewards,
    const uint8_t* dones,
    size_t len,
    double gamma,
    float* out_returns
);
SynopStatus synop_rl_n_step_td_targets(
    const float* rewards,
    const uint8_t* dones,
    const float* bootstrap_values,
    size_t len,
    double gamma,
    size_t n_step,
    float* out_targets
);

/* 2. Policy / Preference / LLM / SFT / Reward Modeling */
SynopStatus synop_rl_kl_divergence(
    double log_pi,
    double log_ref,
    uint32_t kl_kind,
    double* out_kl
);
SynopStatus synop_rl_ppo_clip_loss(
    const float* new_log_probs,
    const float* old_log_probs,
    const float* advantages,
    size_t len,
    double clip_low,
    double clip_high,
    double entropy_coef,
    const float* ref_log_probs,
    double kl_coef,
    uint32_t kl_kind,
    SynopRlPolicyLossSummary* out_summary,
    float* out_grads
);
SynopStatus synop_rl_grpo_loss_ex(
    const float* new_log_probs,
    const float* old_log_probs,
    const float* ref_log_probs,
    const float* advantages,
    size_t len,
    double clip_low,
    double clip_high,
    double kl_beta,
    uint32_t kl_kind,
    SynopRlPolicyLossSummary* out_summary,
    float* out_grads
);
SynopStatus synop_rl_sft_masked_ce_loss(
    const float* token_log_probs,
    const uint8_t* loss_mask,
    size_t len,
    double* out_loss,
    float* out_grads
);
SynopStatus synop_rl_dpo_loss(
    const float* policy_chosen_logp,
    const float* policy_rejected_logp,
    const float* ref_chosen_logp,
    const float* ref_rejected_logp,
    size_t len,
    double beta,
    uint32_t dpo_kind,
    double label_smoothing,
    double simpo_gamma,
    SynopRlPreferenceLossSummary* out_summary,
    float* out_chosen_grads,
    float* out_rejected_grads
);
SynopStatus synop_rl_kto_loss(
    const float* policy_logp,
    const float* ref_logp,
    const uint8_t* desirable,
    size_t len,
    double beta,
    double desirable_weight,
    double undesirable_weight,
    double* out_loss,
    float* out_grads
);
SynopStatus synop_rl_orpo_loss(
    const float* chosen_avg_logp,
    const float* rejected_avg_logp,
    size_t len,
    double lam,
    SynopRlPreferenceLossSummary* out_summary,
    float* out_chosen_grads,
    float* out_rejected_grads
);
SynopStatus synop_rl_bradley_terry_reward_loss(
    const float* chosen_scores,
    const float* rejected_scores,
    size_t len,
    double margin,
    SynopRlPreferenceLossSummary* out_summary,
    float* out_chosen_grads,
    float* out_rejected_grads
);

/* 3. On-Policy Distillation (OPD / GKD) */
SynopStatus synop_rl_opd_divergence_loss_ex(
    const float* student_log_probs,
    const float* teacher_log_probs,
    const float* weights,
    size_t len,
    uint32_t opd_kind,
    double beta,
    double alpha,
    SynopRlOpdLossSummary* out_summary,
    float* out_grads
);
SynopStatus synop_rl_opd_hybrid_advantage(
    const float* student_log_probs,
    const float* teacher_log_probs,
    size_t len,
    float rl_advantage,
    double rl_weight,
    double opd_weight,
    float* out_advantages
);

/* 4. Distribution Matching Distillation (DMD / DMD2) & Consistency (sCM) */
SynopStatus synop_rl_dmd_score_matching_grad(
    const float* x_fake,
    const float* real_score_pred,
    const float* fake_score_pred,
    size_t len,
    double timestep_weight,
    bool normalize,
    double* out_loss,
    float* out_grads
);
SynopStatus synop_rl_fake_score_denoising_loss(
    const float* fake_score_pred,
    const float* target,
    size_t len,
    double weight,
    double* out_loss
);
SynopStatus synop_rl_dmd2_gan_critic_loss(
    const float* real_logits,
    const float* fake_logits,
    size_t len,
    double* out_loss
);
SynopStatus synop_rl_dmd2_gan_generator_loss(
    const float* fake_logits,
    size_t len,
    double* out_loss
);
SynopStatus synop_rl_dmd_regression_anchor_loss(
    const float* x_fake,
    const float* x_anchor,
    size_t len,
    double weight,
    double* out_loss,
    float* out_grads
);
SynopStatus synop_rl_scm_consistency_loss(
    const float* pred_t,
    const float* target_t_minus_dt,
    size_t len,
    double huber_c,
    double weight,
    double* out_loss,
    float* out_grads
);

/* 5. Image / Video Diffusion & Flow RL + Audio LM RL */
SynopStatus synop_rl_ddpo_flow_grpo_loss(
    const float* new_step_log_probs,
    const float* old_step_log_probs,
    const float* ref_step_log_probs,
    const float* step_weights,
    size_t len,
    float advantage,
    double clip_low,
    double clip_high,
    double kl_beta,
    uint32_t kl_kind,
    SynopRlPolicyLossSummary* out_summary,
    float* out_grads
);
SynopStatus synop_rl_diffusion_dpo_loss(
    const float* model_pred_w,
    const float* target_w,
    const float* ref_pred_w,
    const float* model_pred_l,
    const float* target_l,
    const float* ref_pred_l,
    size_t len,
    double beta,
    SynopRlDiffusionDpoSummary* out_summary,
    float* out_winner_grads,
    float* out_loser_grads
);
SynopStatus synop_rl_refl_direct_reward_loss(
    float reward_score,
    double reward_scale,
    const float* model_pred,
    const float* anchor_pred,
    size_t len,
    double anchor_weight,
    double* out_loss,
    float* out_grads
);
SynopStatus synop_rl_video_temporal_consistency_loss(
    const float* flat_frame_latents,
    size_t num_frames,
    size_t frame_dim,
    double first_order_weight,
    double flicker_weight,
    double* out_loss
);
SynopStatus synop_rl_rvq_multi_codebook_grpo_loss(
    const float* new_text_lp,
    const float* old_text_lp,
    const float* ref_text_lp,
    size_t text_len,
    const float* new_cb_flat,
    const float* old_cb_flat,
    const float* ref_cb_flat,
    const size_t* cb_lens,
    size_t num_codebooks,
    double text_weight,
    const double* codebook_weights,
    float advantage,
    double clip_low,
    double clip_high,
    double kl_beta,
    uint32_t kl_kind,
    SynopRlPolicyLossSummary* out_summary,
    float* out_grads,
    size_t out_grads_cap,
    size_t* out_grads_len
);
SynopStatus synop_rl_audio_text_alignment_loss(
    const SynopRlAlignmentSpan* spans,
    size_t span_count,
    double min_frames_per_tok,
    double max_frames_per_tok,
    double* out_loss
);

/* 6. Classic Control / Offline / World Model (DreamerV3) RL */
SynopStatus synop_rl_sac_critic_loss(
    const float* q_pred,
    const float* q_target,
    const float* is_weights,
    size_t len,
    double* out_loss,
    float* out_td_errors
);
SynopStatus synop_rl_sac_actor_loss(
    const float* log_probs,
    const float* min_q_values,
    size_t len,
    double alpha,
    double* out_loss
);
SynopStatus synop_rl_sac_alpha_loss(
    double log_alpha,
    const float* log_probs,
    size_t len,
    double target_entropy,
    SynopRlSacAlphaSummary* out_summary
);
SynopStatus synop_rl_td3_actor_loss(
    const float* q1_values,
    size_t len,
    double* out_loss
);
SynopStatus synop_rl_double_dqn_huber_loss(
    const float* q_taken,
    const float* targets,
    const float* is_weights,
    size_t len,
    double delta,
    double* out_loss,
    float* out_td_errors
);
SynopStatus synop_rl_cql_conservative_penalty(
    const float* flat_q_all_actions,
    size_t num_samples,
    size_t num_actions,
    const float* q_dataset,
    double cql_alpha,
    double* out_loss
);
SynopStatus synop_rl_iql_expectile_loss(
    const float* q_values,
    const float* v_values,
    size_t len,
    double tau,
    double* out_loss
);
SynopStatus synop_rl_dreamer_lambda_returns(
    const float* rewards,
    const float* values,
    const float* continues,
    size_t len,
    double gamma,
    double gae_lambda,
    float* out_returns
);
SynopStatus synop_rl_world_dynamics_kl_loss(
    const float* post_log_probs,
    const float* prior_log_probs,
    size_t len,
    double free_bits,
    double* out_loss
);
double synop_rl_symlog(double x);
double synop_rl_symexp(double x);

/* 7. Replay Buffers (`UniformReplayBuffer`, `PrioritizedReplayBuffer`, `ReplayBatch`) */
SynopStatus synop_rl_uniform_replay_new(
    size_t capacity,
    uint64_t seed,
    SynopUniformReplayBufferHandle** out_handle
);
void synop_rl_uniform_replay_free(SynopUniformReplayBufferHandle* handle);
SynopStatus synop_rl_uniform_replay_capacity(
    const SynopUniformReplayBufferHandle* handle,
    size_t* out_cap
);
SynopStatus synop_rl_uniform_replay_len(
    const SynopUniformReplayBufferHandle* handle,
    size_t* out_len
);
SynopStatus synop_rl_uniform_replay_push(
    SynopUniformReplayBufferHandle* handle,
    const float* obs,
    size_t obs_len,
    const float* action,
    size_t action_len,
    float reward,
    const float* next_obs,
    size_t next_obs_len,
    bool terminated,
    bool truncated,
    float log_prob,
    float value
);
SynopStatus synop_rl_uniform_replay_sample(
    SynopUniformReplayBufferHandle* handle,
    size_t batch_size,
    SynopReplayBatchHandle** out_batch
);

SynopStatus synop_rl_prioritized_replay_new(
    size_t capacity,
    double alpha,
    double beta,
    uint64_t seed,
    SynopPrioritizedReplayBufferHandle** out_handle
);
void synop_rl_prioritized_replay_free(SynopPrioritizedReplayBufferHandle* handle);
SynopStatus synop_rl_prioritized_replay_capacity(
    const SynopPrioritizedReplayBufferHandle* handle,
    size_t* out_cap
);
SynopStatus synop_rl_prioritized_replay_len(
    const SynopPrioritizedReplayBufferHandle* handle,
    size_t* out_len
);
SynopStatus synop_rl_prioritized_replay_set_beta(
    SynopPrioritizedReplayBufferHandle* handle,
    double beta
);
SynopStatus synop_rl_prioritized_replay_push(
    SynopPrioritizedReplayBufferHandle* handle,
    const float* obs,
    size_t obs_len,
    const float* action,
    size_t action_len,
    float reward,
    const float* next_obs,
    size_t next_obs_len,
    bool terminated,
    bool truncated,
    float log_prob,
    float value
);
SynopStatus synop_rl_prioritized_replay_sample(
    SynopPrioritizedReplayBufferHandle* handle,
    size_t batch_size,
    SynopReplayBatchHandle** out_batch
);
SynopStatus synop_rl_prioritized_replay_update_priorities(
    SynopPrioritizedReplayBufferHandle* handle,
    const uint64_t* indices,
    const float* td_errors,
    size_t count
);

void synop_rl_replay_batch_free(SynopReplayBatchHandle* handle);
SynopStatus synop_rl_replay_batch_len(
    const SynopReplayBatchHandle* handle,
    size_t* out_len
);
SynopStatus synop_rl_replay_batch_item_info(
    const SynopReplayBatchHandle* handle,
    size_t index,
    SynopRlReplayTransitionInfo* out_info
);
SynopStatus synop_rl_replay_batch_copy_obs(
    const SynopReplayBatchHandle* handle,
    size_t index,
    float* out_buf,
    size_t cap
);
SynopStatus synop_rl_replay_batch_copy_action(
    const SynopReplayBatchHandle* handle,
    size_t index,
    float* out_buf,
    size_t cap
);
SynopStatus synop_rl_replay_batch_copy_next_obs(
    const SynopReplayBatchHandle* handle,
    size_t index,
    float* out_buf,
    size_t cap
);

/* 8. Full 141-Symbol RL Catalog */
SynopStatus synop_rl_catalog(SynopRlCatalog* out_catalog);

/* 9. Live Estimators & Adapters (`GrpoGroupNormalizer`, `RlooEstimator`, `GaeEstimator`,
 *    `NoOpWeightSync`, `CachedRefPolicy`, `CompositeReward` + `FnReward`, `SyncVecEnv`) */
SynopStatus synop_rl_grpo_normalizer_new(
    bool scale_by_std,
    double eps,
    SynopGrpoNormalizerHandle** out_handle
);
void synop_rl_grpo_normalizer_free(SynopGrpoNormalizerHandle* handle);
SynopStatus synop_rl_grpo_normalizer_compute(
    const SynopGrpoNormalizerHandle* handle,
    const uint64_t* group_ids,
    const float* rewards,
    size_t len,
    float* out_advantages
);

SynopStatus synop_rl_rloo_estimator_new(SynopRlooEstimatorHandle** out_handle);
void synop_rl_rloo_estimator_free(SynopRlooEstimatorHandle* handle);
SynopStatus synop_rl_rloo_estimator_compute(
    const SynopRlooEstimatorHandle* handle,
    const uint64_t* group_ids,
    const float* rewards,
    size_t len,
    float* out_advantages
);

SynopStatus synop_rl_gae_estimator_new(
    double gamma,
    double gae_lambda,
    bool normalize,
    SynopGaeEstimatorHandle** out_handle
);
void synop_rl_gae_estimator_free(SynopGaeEstimatorHandle* handle);
SynopStatus synop_rl_gae_estimator_compute(
    const SynopGaeEstimatorHandle* handle,
    const float* rewards,
    const float* values,
    const uint8_t* dones,
    size_t len,
    float last_value,
    float* out_advantages,
    float* out_returns
);

SynopStatus synop_rl_noop_weight_sync_new(SynopNoOpWeightSyncHandle** out_handle);
void synop_rl_noop_weight_sync_free(SynopNoOpWeightSyncHandle* handle);
SynopStatus synop_rl_noop_weight_sync_sync(
    const SynopNoOpWeightSyncHandle* handle,
    uint64_t generation,
    const char* const* param_names,
    size_t param_count,
    SynopRlWeightSyncReceipt* out_receipt
);

SynopStatus synop_rl_cached_ref_policy_new(SynopCachedRefPolicyHandle** out_handle);
void synop_rl_cached_ref_policy_free(SynopCachedRefPolicyHandle* handle);
SynopStatus synop_rl_cached_ref_policy_insert_token_sample(
    SynopCachedRefPolicyHandle* handle,
    uint64_t sample_id,
    uint64_t group_id,
    const uint32_t* prompt_ids,
    size_t prompt_len,
    const uint32_t* response_ids,
    size_t response_len,
    const float* old_log_probs,
    const float* ref_log_probs,
    size_t log_prob_len
);
SynopStatus synop_rl_cached_ref_policy_len(
    const SynopCachedRefPolicyHandle* handle,
    size_t* out_len
);
SynopStatus synop_rl_cached_ref_policy_lookup(
    const SynopCachedRefPolicyHandle* handle,
    uint64_t sample_id,
    float* out_log_probs,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_rl_composite_reward_new(SynopCompositeRewardHandle** out_handle);
void synop_rl_composite_reward_free(SynopCompositeRewardHandle* handle);
SynopStatus synop_rl_composite_reward_len(
    const SynopCompositeRewardHandle* handle,
    size_t* out_len
);
SynopStatus synop_rl_composite_reward_add_fn(
    SynopCompositeRewardHandle* handle,
    const char* name_cstr,
    float weight,
    SynopRlRewardSampleFn cb,
    void* user_data,
    SynopRlDropFn drop_fn
);
SynopStatus synop_rl_composite_reward_score_tokens(
    const SynopCompositeRewardHandle* handle,
    const uint64_t* sample_ids,
    const uint64_t* group_ids,
    const uint32_t* prompt_ids_flat,
    const size_t* prompt_lens,
    const uint32_t* response_ids_flat,
    const size_t* response_lens,
    const float* old_log_probs_flat,
    const size_t* old_log_prob_lens,
    size_t sample_count,
    float* out_scores
);

SynopStatus synop_rl_sync_vec_env_new(
    size_t num_envs,
    size_t obs_dim,
    size_t action_dim,
    SynopRlEnvResetFn reset_fn,
    SynopRlEnvStepFn step_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopSyncVecEnvHandle** out_handle
);
void synop_rl_sync_vec_env_free(SynopSyncVecEnvHandle* handle);
SynopStatus synop_rl_sync_vec_env_num_envs(
    const SynopSyncVecEnvHandle* handle,
    size_t* out_num_envs
);
SynopStatus synop_rl_sync_vec_env_obs_dim(
    const SynopSyncVecEnvHandle* handle,
    size_t* out_obs_dim
);
SynopStatus synop_rl_sync_vec_env_action_dim(
    const SynopSyncVecEnvHandle* handle,
    size_t* out_action_dim
);
SynopStatus synop_rl_sync_vec_env_reset_all(
    SynopSyncVecEnvHandle* handle,
    bool has_seed,
    uint64_t seed,
    float* out_obs_flat,
    size_t out_obs_len
);
SynopStatus synop_rl_sync_vec_env_step_all(
    SynopSyncVecEnvHandle* handle,
    const float* actions_flat,
    size_t actions_len,
    float* out_obs_flat,
    size_t out_obs_len,
    SynopRlEnvStepInfo* out_steps,
    size_t steps_len
);

/* 10. Live Callback-Bridged RL Trainers (`GrpoTrainer`, `PpoTrainer`, `DpoTrainer`,
 *     `SftTrainer`, `OpdTrainer`, `RewardTrainer`) */
SynopStatus synop_rl_grpo_trainer_new(
    const SynopRlGrpoConfig* config,
    SynopRlSampleVecFn policy_log_probs_fn,
    SynopRlApplyStepFn policy_apply_step_fn,
    SynopRlRolloutSampleFn rollout_fn,
    SynopRlRewardSampleFn reward_fn,
    SynopRlSampleVecFn ref_log_probs_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopGrpoTrainerHandle** out_handle
);
void synop_rl_grpo_trainer_free(SynopGrpoTrainerHandle* handle);
SynopStatus synop_rl_grpo_trainer_step(
    SynopGrpoTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const uint32_t* prompt_tokens_flat,
    const size_t* prompt_token_lens,
    size_t prompt_count,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_ppo_trainer_new(
    const SynopRlPpoConfig* config,
    SynopRlSampleVecFn policy_log_probs_fn,
    SynopRlSampleVecFn policy_values_fn,
    SynopRlApplyStepFn policy_apply_step_fn,
    SynopRlRolloutSampleFn rollout_fn,
    SynopRlRewardSampleFn reward_fn,
    SynopRlSampleVecFn ref_log_probs_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopPpoTrainerHandle** out_handle
);
void synop_rl_ppo_trainer_free(SynopPpoTrainerHandle* handle);
SynopStatus synop_rl_ppo_trainer_step(
    SynopPpoTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const uint32_t* prompt_tokens_flat,
    const size_t* prompt_token_lens,
    size_t prompt_count,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_dpo_trainer_new(
    const SynopRlDpoConfig* config,
    SynopRlSampleVecFn policy_log_probs_fn,
    SynopRlApplyStepFn policy_apply_step_fn,
    SynopRlSampleVecFn ref_log_probs_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopDpoTrainerHandle** out_handle
);
void synop_rl_dpo_trainer_free(SynopDpoTrainerHandle* handle);
SynopStatus synop_rl_dpo_trainer_step(
    SynopDpoTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const uint32_t* prompt_tokens_flat,
    const size_t* prompt_token_lens,
    const uint32_t* chosen_ids_flat,
    const float* chosen_ref_lps_flat,
    const size_t* chosen_lens,
    const uint32_t* rejected_ids_flat,
    const float* rejected_ref_lps_flat,
    const size_t* rejected_lens,
    size_t pair_count,
    SynopRlStepSummary* out_summary
);
SynopStatus synop_rl_dpo_trainer_kto_step(
    SynopDpoTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const uint32_t* prompt_tokens_flat,
    const size_t* prompt_token_lens,
    const uint32_t* response_ids_flat,
    const float* ref_lps_flat,
    const size_t* response_lens,
    const uint8_t* desirable,
    size_t sample_count,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_sft_trainer_new(
    const SynopRlSftConfig* config,
    SynopRlSampleVecFn policy_log_probs_fn,
    SynopRlApplyStepFn policy_apply_step_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopSftTrainerHandle** out_handle
);
void synop_rl_sft_trainer_free(SynopSftTrainerHandle* handle);
SynopStatus synop_rl_sft_trainer_step(
    SynopSftTrainerHandle* handle,
    const uint32_t* input_ids_flat,
    const size_t* input_lens,
    const uint32_t* target_ids_flat,
    const uint8_t* loss_masks_flat,
    const size_t* target_lens,
    size_t sample_count,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_opd_trainer_new(
    const SynopRlOpdConfig* config,
    SynopRlSampleVecFn student_log_probs_fn,
    SynopRlApplyStepFn student_apply_step_fn,
    SynopRlRolloutSampleFn rollout_fn,
    SynopRlSampleVecFn teacher_log_probs_fn,
    SynopRlRewardSampleFn reward_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopOpdTrainerHandle** out_handle
);
void synop_rl_opd_trainer_free(SynopOpdTrainerHandle* handle);
SynopStatus synop_rl_opd_trainer_step(
    SynopOpdTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const uint32_t* prompt_tokens_flat,
    const size_t* prompt_token_lens,
    size_t prompt_count,
    SynopRlStepSummary* out_summary
);

SynopStatus synop_rl_reward_trainer_new(
    const SynopRlRewardConfig* config,
    SynopRlSampleVecFn model_log_probs_fn,
    SynopRlSampleVecFn model_values_fn,
    SynopRlApplyStepFn model_apply_step_fn,
    void* user_data,
    SynopRlDropFn drop_fn,
    SynopRewardTrainerHandle** out_handle
);
void synop_rl_reward_trainer_free(SynopRewardTrainerHandle* handle);
SynopStatus synop_rl_reward_trainer_step(
    SynopRewardTrainerHandle* handle,
    const uint64_t* prompt_ids,
    const uint32_t* prompt_tokens_flat,
    const size_t* prompt_token_lens,
    const uint32_t* chosen_ids_flat,
    const size_t* chosen_lens,
    const uint32_t* rejected_ids_flat,
    const size_t* rejected_lens,
    size_t pair_count,
    SynopRlStepSummary* out_summary
);

/* 11. RLCD Proper Scoring & Masked Agentic Surrogates (PPO / CISPO / GSPO) */
SynopStatus synop_rl_calibrated_decision_loss(
    const double* candidate_logits,
    const double* ref_logits,
    size_t num_candidates,
    size_t target_class,
    uint32_t rule_tag,
    double kl_coef,
    double temperature,
    double* out_probs,
    double* out_d_logits,
    SynopRlCalibratedLossResult* out_result
);
SynopStatus synop_rl_rlcd_reward(
    const double* probs,
    size_t num_candidates,
    size_t target_class,
    uint32_t rule_tag,
    double* out_reward
);
SynopStatus synop_rl_ppo_clip_loss_masked(
    const float* new_logp,
    const float* old_logp,
    const float* advantages,
    const float* mask,
    size_t len,
    double clip_eps,
    float* out_grad_new,
    SynopRlPolicyLossSummary* out_summary
);
SynopStatus synop_rl_cispo_loss_masked(
    const float* new_logp,
    const float* old_logp,
    const float* advantages,
    const float* mask,
    size_t len,
    double clip_eps_low,
    double clip_eps_high,
    float* out_grad_new,
    SynopRlPolicyLossSummary* out_summary
);
SynopStatus synop_rl_gspo_loss_masked(
    const float* new_logp,
    const float* old_logp,
    const float* advantages,
    const float* mask,
    const size_t* seq_lens,
    size_t num_seqs,
    double clip_eps,
    float* out_grad_new,
    SynopRlPolicyLossSummary* out_summary
);

/* 12. Model-Agnostic Elastic Depth Distillation */
SynopStatus synop_distill_depth_step(
    const double* student_logits,
    const double* teacher_logits,
    const double* anchor_logits_or_null,
    size_t vocab_size,
    int64_t target_token_or_neg1,
    uint32_t student_depth,
    uint32_t teacher_depth,
    uint32_t max_loops,
    double temperature,
    uint32_t mode_tag,
    uint32_t divergence_tag,
    double kl_weight,
    double ce_weight,
    double anchor_kl_weight,
    double* out_d_student_logits_or_null,
    SynopDepthDistillationResult* out_result
);

/* 13. Multimodal & Physical AI Distillation / RL Primitives
 *     (MeanFlow, Shortcut/SCFM, GRPO-Guard, Negative-WER, ReinFlow, FQL) */
SynopStatus synop_mean_flow_step(
    const double* u_pred,
    const double* v_t,
    const double* jvp_du_dt,
    size_t dim,
    double r,
    double t,
    double adaptive_p,
    double adaptive_c,
    uint8_t has_jvp_clip_norm,
    double jvp_clip_norm,
    double* out_u_target_or_null,
    double* out_d_u_pred_or_null,
    SynopMeanFlowResult* out_result
);
SynopStatus synop_shortcut_scfm_step(
    const double* s_2d,
    const double* s_1,
    const double* s_2,
    size_t dim,
    double t,
    double step_size_d,
    const double* fm_s_base_or_null,
    const double* fm_v_true_or_null,
    const double* cumulative_target_or_null,
    double sc_weight,
    double fm_weight,
    double cumulative_weight,
    double* out_s_target_or_null,
    double* out_d_s_2d_or_null,
    double* out_d_s_base_or_null,
    SynopShortcutScfmResult* out_result
);
SynopStatus synop_grpo_guard_regulated_ratio(
    const double* group_log_ratios,
    size_t group_size,
    const SynopGrpoGuardConfig* config_or_null,
    double* out_normalized_log_ratios_or_null,
    double* out_unclipped_ratios_or_null,
    double* out_regulated_ratios_or_null,
    SynopGrpoGuardResult* out_result
);
SynopStatus synop_negative_wer_reward(
    const char* const* reference_words,
    size_t reference_count,
    const char* const* hypothesis_words,
    size_t hypothesis_count,
    double* out_reward
);
SynopStatus synop_reinflow_step_loss(
    const double* mu_flat,
    const double* log_sigma_flat,
    const double* next_actions_flat,
    size_t num_steps,
    size_t action_dim,
    double old_log_prob,
    double advantage,
    uint8_t has_ref_log_prob,
    double ref_log_prob,
    const SynopReinFlowConfig* config_or_null,
    double* out_per_step_log_probs_or_null,
    double* out_d_mu_flat_or_null,
    double* out_d_log_sigma_flat_or_null,
    SynopReinFlowResult* out_result
);
SynopStatus synop_fql_step(
    const double* v_pred,
    const double* a0_noise,
    const double* a1_data,
    const double* a_1step,
    const double* a_flow_sg,
    const double* d_q_da,
    size_t action_dim,
    double q_pred,
    double reward,
    uint8_t done,
    double next_target_q,
    double q_1step,
    const SynopFqlConfig* config_or_null,
    double* out_d_v_pred_or_null,
    double* out_d_a_1step_or_null,
    SynopFqlResult* out_result
);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_RL_H_ */
