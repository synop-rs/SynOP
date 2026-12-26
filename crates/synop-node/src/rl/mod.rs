//! Layer 6 (`synop::rl` / `synop-framework::rl`) full Node-API v9 bindings:
//! - Advantages & returns: GRPO, RLOO, GAE, Monte Carlo, n-step TD, Dreamer lambda-returns, symlog/symexp
//! - Policy/Preference/LLM/SFT: PPO-Clip, GRPO, SFT masked CE, DPO/IPO/cDPO/SimPO, KTO, ORPO, Bradley-Terry
//! - On-Policy Distillation (OPD): reverse/forward/JSD/skew KL, hybrid RL+OPD advantage
//! - Distribution Matching Distillation (DMD/DMD2) & Consistency (sCM): score matching, GAN critic/gen, anchor, fake score
//! - Visual/Video/Audio RL: DDPO/Flow-GRPO, Diffusion-DPO, ReFL, video temporal consistency, RVQ multi-codebook GRPO, audio-text alignment
//! - Classic/Offline/World-Model RL: SAC, TD3, Double-DQN, CQL, IQL, World Dynamics KL
//! - Replay buffers: `NativeUniformReplayBuffer`, `NativePrioritizedReplayBuffer`

mod objectives;
mod diffusion_classic;
mod calibrated_masked;
mod multimodal_robotics;

pub use objectives::{
    rl_grpo_advantages,
    rl_rloo_advantages,
    GaeResult,
    rl_gae_advantages,
    rl_monte_carlo_returns,
    rl_n_step_td_targets,
    rl_kl_divergence,
    PpoClipLossResult,
    rl_ppo_clip_loss,
    DpoLossResult,
    rl_dpo_loss,
    ScalarGradResult,
    rl_sft_masked_ce_loss,
    rl_kto_loss,
    PreferenceMarginResult,
    rl_orpo_loss,
    rl_bradley_terry_reward_loss,
    OpdDivergenceResult,
    rl_opd_divergence_loss_ex,
    rl_opd_hybrid_advantage,
};
pub use diffusion_classic::{
    rl_dmd_score_matching_grad,
    rl_dmd2_gan_critic_loss,
    rl_dmd2_gan_generator_loss,
    rl_dmd_regression_anchor_loss,
    rl_fake_score_denoising_loss,
    rl_scm_consistency_loss,
    PolicyStepLossResult,
    rl_ddpo_flow_grpo_loss,
    DiffusionDpoResult,
    rl_diffusion_dpo_loss,
    rl_refl_direct_reward_loss,
    rl_video_temporal_consistency_loss,
    rl_rvq_multi_codebook_grpo_loss,
    AlignmentSpanInput,
    rl_audio_text_alignment_loss,
    rl_sac_critic_loss,
    rl_sac_actor_loss,
    SacAlphaResult,
    rl_sac_alpha_loss,
    rl_td3_actor_loss,
    rl_double_dqn_huber_loss,
    rl_cql_conservative_penalty,
    rl_iql_expectile_loss,
    rl_dreamer_lambda_returns,
    rl_world_dynamics_kl_loss,
    rl_symlog,
    rl_symexp,
    ReplayBatchObj,
    NativeUniformReplayBuffer,
    NativePrioritizedReplayBuffer,
};
pub use calibrated_masked::{
    CalibratedLossResult,
    MaskedPolicyLossResult,
    rl_calibrated_decision_loss,
    rl_rlcd_reward,
    rl_ppo_clip_loss_masked,
    rl_cispo_loss_masked,
    rl_gspo_loss_masked,
};
pub use multimodal_robotics::{
    GrpoGuardRatioResult,
    ReinFlowStepResult,
    FqlStepInputObj,
    FqlStepResult,
    rl_grpo_guard_regulated_ratio,
    rl_negative_wer_reward,
    rl_reinflow_step_loss,
    rl_fql_step,
};
