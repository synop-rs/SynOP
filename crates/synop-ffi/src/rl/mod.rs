//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 6 Universal RL (`synop::rl` /
//! `synop-framework::rl`, 141/141 `pub use` parity + 100% `synop-node/src/rl.rs` parity).
//!
//! Note: `synop_rl_grpo_loss`, `synop_rl_opd_divergence_loss`, and `SynopGrpoLossResult`
//! are already exported by `crate` (`lib.rs` / `synop_c.h`). This module provides the
//! complete universal RL surface without colliding with those existing symbols:
//! - Advantages & returns: GRPO/Dr.GRPO, RLOO, GAE, Monte Carlo, n-step TD, Dreamer lambda-returns, symlog/symexp
//! - Policy/Preference/LLM/SFT/RM: KL K1/K2/K3, PPO-Clip, GRPO-Ex (full grads + KL kind),
//!   SFT masked CE, DPO/IPO/cDPO/SimPO, KTO, ORPO, Bradley-Terry
//! - On-Policy Distillation (OPD): OPD-Ex (Reverse/Forward/JSD/Skew KL + weights + grads), Hybrid RL+OPD advantage
//! - DMD / DMD2 & sCM: score matching grad, fake score denoising, GAN critic/gen, regression anchor, sCM consistency
//! - Diffusion / Flow / Video / Audio LM RL: DDPO/Flow-GRPO, Diffusion-DPO, ReFL, video temporal consistency,
//!   RVQ multi-codebook GRPO, audio-text alignment
//! - Classic Control / Offline / World Model RL: SAC (critic, actor, alpha), TD3, Double-DQN Huber,
//!   CQL conservative penalty, IQL expectile, World dynamics KL
//! - Opaque 8B RAII Replay Buffers: `UniformReplayBuffer`, `PrioritizedReplayBuffer`, `ReplayBatch`


mod types;
mod core_losses;
mod domain_losses;
mod replay;
mod callbacks;
mod adapters;
mod trainers;
mod calibrated_masked;
mod depth_distill;
mod multimodal_training;
#[cfg(test)]
mod live_bridge_tests;

pub use types::{
    SYNOP_DISTILL_DIV_FORWARD_KL, SYNOP_DISTILL_DIV_JENSEN_SHANNON, SYNOP_DISTILL_DIV_REVERSE_KL,
    SYNOP_DISTILL_DIV_SKEW_KL, SYNOP_DISTILL_MODE_LADDER, SYNOP_DISTILL_MODE_TOP_TEACHER,
    SYNOP_RL_DPO_CDPO, SYNOP_RL_DPO_IPO, SYNOP_RL_DPO_SIGMOID, SYNOP_RL_DPO_SIMPO,
    SYNOP_RL_GRPO_ADV_DR_GRPO, SYNOP_RL_GRPO_ADV_RLOO, SYNOP_RL_GRPO_ADV_STANDARD,
    SYNOP_RL_KL_K1, SYNOP_RL_KL_K2, SYNOP_RL_KL_K3, SYNOP_RL_OPD_FORWARD_KL, SYNOP_RL_OPD_JSD,
    SYNOP_RL_OPD_REVERSE_KL, SYNOP_RL_OPD_SKEW_KL, SYNOP_RL_PREF_ALGO_DPO_CDPO,
    SYNOP_RL_PREF_ALGO_DPO_IPO, SYNOP_RL_PREF_ALGO_DPO_SIGMOID, SYNOP_RL_PREF_ALGO_DPO_SIMPO,
    SYNOP_RL_PREF_ALGO_KTO, SYNOP_RL_PREF_ALGO_ORPO, SYNOP_RL_SCORING_BRIER,
    SYNOP_RL_SCORING_HYBRID, SYNOP_RL_SCORING_LOG, SYNOP_RL_SCORING_SPHERICAL,
    SynopCachedRefPolicyHandle, SynopCompositeRewardHandle, SynopDepthDistillationResult,
    SynopDpoTrainerHandle, SynopFqlConfig, SynopFqlResult, SynopGaeEstimatorHandle,
    SynopGrpoGuardConfig, SynopGrpoGuardResult, SynopGrpoNormalizerHandle,
    SynopGrpoTrainerHandle, SynopMeanFlowResult, SynopNoOpWeightSyncHandle, SynopOpdTrainerHandle,
    SynopPpoTrainerHandle, SynopPrioritizedReplayBufferHandle, SynopReinFlowConfig,
    SynopReinFlowResult, SynopReplayBatchHandle, SynopRewardTrainerHandle, SynopRlAlignmentSpan,
    SynopRlApplyStepFn, SynopRlCalibratedLossResult, SynopRlCatalog, SynopRlDiffusionDpoSummary,
    SynopRlDpoConfig, SynopRlDropFn, SynopRlEnvResetFn, SynopRlEnvStepFn, SynopRlEnvStepInfo,
    SynopRlGrpoConfig, SynopRlOpdConfig, SynopRlOpdLossSummary, SynopRlPolicyLossSummary,
    SynopRlPpoConfig, SynopRlPreferenceLossSummary, SynopRlReplayTransitionInfo,
    SynopRlRewardConfig, SynopRlRewardSampleFn, SynopRlRolloutSampleFn, SynopRlSacAlphaSummary,
    SynopRlSampleVecFn, SynopRlSftConfig, SynopRlStepSummary, SynopRlWeightSyncReceipt,
    SynopRlooEstimatorHandle, SynopSftTrainerHandle, SynopShortcutScfmResult,
    SynopSyncVecEnvHandle, SynopUniformReplayBufferHandle,
};

pub use core_losses::{
    synop_rl_bradley_terry_reward_loss, synop_rl_dmd2_gan_critic_loss,
    synop_rl_dmd2_gan_generator_loss, synop_rl_dmd_regression_anchor_loss,
    synop_rl_dmd_score_matching_grad, synop_rl_dpo_loss, synop_rl_fake_score_denoising_loss,
    synop_rl_gae_advantages, synop_rl_grpo_advantages, synop_rl_grpo_loss_ex,
    synop_rl_kl_divergence, synop_rl_kto_loss, synop_rl_monte_carlo_returns,
    synop_rl_n_step_td_targets, synop_rl_opd_divergence_loss_ex, synop_rl_opd_hybrid_advantage,
    synop_rl_orpo_loss, synop_rl_ppo_clip_loss, synop_rl_rloo_advantages,
    synop_rl_scm_consistency_loss, synop_rl_sft_masked_ce_loss,
};

pub use domain_losses::{
    synop_rl_audio_text_alignment_loss, synop_rl_cql_conservative_penalty,
    synop_rl_ddpo_flow_grpo_loss, synop_rl_diffusion_dpo_loss, synop_rl_double_dqn_huber_loss,
    synop_rl_dreamer_lambda_returns, synop_rl_iql_expectile_loss,
    synop_rl_refl_direct_reward_loss, synop_rl_rvq_multi_codebook_grpo_loss,
    synop_rl_sac_actor_loss, synop_rl_sac_alpha_loss, synop_rl_sac_critic_loss, synop_rl_symexp,
    synop_rl_symlog, synop_rl_td3_actor_loss, synop_rl_video_temporal_consistency_loss,
    synop_rl_world_dynamics_kl_loss,
};

pub use replay::{
    synop_rl_catalog, synop_rl_prioritized_replay_capacity, synop_rl_prioritized_replay_free,
    synop_rl_prioritized_replay_len, synop_rl_prioritized_replay_new,
    synop_rl_prioritized_replay_push, synop_rl_prioritized_replay_sample,
    synop_rl_prioritized_replay_set_beta, synop_rl_prioritized_replay_update_priorities,
    synop_rl_replay_batch_copy_action, synop_rl_replay_batch_copy_next_obs,
    synop_rl_replay_batch_copy_obs, synop_rl_replay_batch_free, synop_rl_replay_batch_item_info,
    synop_rl_replay_batch_len, synop_rl_uniform_replay_capacity, synop_rl_uniform_replay_free,
    synop_rl_uniform_replay_len, synop_rl_uniform_replay_new, synop_rl_uniform_replay_push,
    synop_rl_uniform_replay_sample,
};

pub use adapters::{
    synop_rl_cached_ref_policy_free, synop_rl_cached_ref_policy_insert_token_sample,
    synop_rl_cached_ref_policy_len, synop_rl_cached_ref_policy_lookup,
    synop_rl_cached_ref_policy_new, synop_rl_composite_reward_add_fn,
    synop_rl_composite_reward_free, synop_rl_composite_reward_len,
    synop_rl_composite_reward_new, synop_rl_composite_reward_score_tokens,
    synop_rl_gae_estimator_compute, synop_rl_gae_estimator_free, synop_rl_gae_estimator_new,
    synop_rl_grpo_normalizer_compute, synop_rl_grpo_normalizer_free,
    synop_rl_grpo_normalizer_new, synop_rl_noop_weight_sync_free, synop_rl_noop_weight_sync_new,
    synop_rl_noop_weight_sync_sync, synop_rl_rloo_estimator_compute,
    synop_rl_rloo_estimator_free, synop_rl_rloo_estimator_new, synop_rl_sync_vec_env_action_dim,
    synop_rl_sync_vec_env_free, synop_rl_sync_vec_env_new, synop_rl_sync_vec_env_num_envs,
    synop_rl_sync_vec_env_obs_dim, synop_rl_sync_vec_env_reset_all,
    synop_rl_sync_vec_env_step_all,
};

pub use trainers::{
    synop_rl_dpo_trainer_free, synop_rl_dpo_trainer_kto_step, synop_rl_dpo_trainer_new,
    synop_rl_dpo_trainer_step, synop_rl_grpo_trainer_free, synop_rl_grpo_trainer_new,
    synop_rl_grpo_trainer_step, synop_rl_opd_trainer_free, synop_rl_opd_trainer_new,
    synop_rl_opd_trainer_step, synop_rl_ppo_trainer_free, synop_rl_ppo_trainer_new,
    synop_rl_ppo_trainer_step, synop_rl_reward_trainer_free, synop_rl_reward_trainer_new,
    synop_rl_reward_trainer_step, synop_rl_sft_trainer_free, synop_rl_sft_trainer_new,
    synop_rl_sft_trainer_step,
};

pub use calibrated_masked::{
    synop_rl_calibrated_decision_loss, synop_rl_cispo_loss_masked, synop_rl_gspo_loss_masked,
    synop_rl_ppo_clip_loss_masked, synop_rl_rlcd_reward,
};

pub use depth_distill::synop_distill_depth_step;

pub use multimodal_training::{
    synop_fql_step, synop_grpo_guard_regulated_ratio, synop_mean_flow_step,
    synop_negative_wer_reward, synop_reinflow_step_loss, synop_shortcut_scfm_step,
};

pub(crate) use types::{map_rl_err, parse_kl_kind};

pub(crate) use callbacks::{
    CxxCallbackOwner, CxxEnv, build_prompts_from_flat,
    cb_status_to_framework_err, checked_sum_lens, make_train_config,
    step_summary_to_pod,
};
