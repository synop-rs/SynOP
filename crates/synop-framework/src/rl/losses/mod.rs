//! Pure-functional, numerically guarded RL loss kernels spanning all three domains:
//!
//! 1. **LLM / Multimodal TRL**: SFT masked CE, Bradley-Terry RM, DPO / IPO / cDPO / SimPO,
//!    KTO, ORPO, GRPO / Dr.GRPO, PPO-clip, and Schulman K1/K2/K3 KL estimators.
//! 2. **Image & Video Diffusion / Flow RL**: DDPO / Flow-GRPO / DanceGRPO per-step denoising
//!    clipped surrogate + KL, Diffusion-DPO / Flow-DPO velocity/noise MSE margin, and ReFL.
//! 3. **General Control & Offline RL**: SAC (critic, actor, auto-alpha), TD3, Double-DQN Huber,
//!    CQL conservative penalty, and IQL expectile regression.

mod diffusion_control;
mod distillation;
mod multimodal_world;
mod policy;
mod preference;

pub use diffusion_control::{
    cql_conservative_penalty, ddpo_flow_grpo_loss, diffusion_dpo_loss, double_dqn_huber_loss,
    iql_expectile_loss, refl_direct_reward_loss, sac_actor_loss, sac_alpha_loss, sac_critic_loss,
    td3_actor_loss,
};
pub use distillation::{
    dmd2_gan_critic_loss, dmd2_gan_generator_loss, dmd_regression_anchor_loss,
    dmd_score_matching_grad, fake_score_denoising_loss, opd_divergence_loss, opd_hybrid_advantage,
    scm_consistency_loss, OpdDivergenceKind, OpdLossOutput,
};
pub use multimodal_world::{
    audio_text_alignment_loss, dreamer_lambda_returns, rvq_multi_codebook_grpo_loss, symexp,
    symlog, video_temporal_consistency_loss, world_dynamics_kl_loss,
};
pub use policy::{
    ensure_finite_f32, ensure_finite_f64, ensure_finite_f64_slice, ensure_finite_metrics,
    ensure_finite_scalar, grpo_loss, kl_divergence, ppo_clip_loss, sft_masked_ce_loss,
    KlEstimator, PolicyLossOutput,
};
pub use preference::{
    bradley_terry_reward_loss, dpo_loss, kto_loss, orpo_loss, DpoLossKind, PreferenceLossOutput,
};
