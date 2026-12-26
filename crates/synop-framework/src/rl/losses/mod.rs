//! Pure Reinforcement Learning loss kernels ONLY (no SFT, no offline DPO/KTO/ORPO, no distillation).
//!
//! 1. **On-Policy PG**: `ppo_clip_loss`, `ppo_clip_loss_masked`, `grpo_loss`, `grpo_loss_masked`,
//!    `cispo_loss_masked`, `gspo_loss_masked`, `surrogate_policy_loss_masked`, `SurrogateObjective`,
//!    `kl_divergence`, `KlEstimator`, `PolicyLossOutput`
//! 2. **Generative / Multimodal RL**: `ddpo_flow_grpo_loss`, `rvq_multi_codebook_grpo_loss`,
//!    `dreamer_lambda_returns`, `world_dynamics_kl_loss`
//! 3. **Off-Policy Control & Offline RL**: `sac_critic_loss`, `sac_actor_loss`, `sac_alpha_loss`,
//!    `td3_actor_loss`, `double_dqn_huber_loss`, `cql_conservative_penalty`, `iql_expectile_loss`

mod diffusion_control;
mod multimodal_world;
mod policy;

pub use diffusion_control::{
    cql_conservative_penalty, ddpo_flow_grpo_loss, double_dqn_huber_loss, iql_expectile_loss,
    sac_actor_loss, sac_alpha_loss, sac_critic_loss, td3_actor_loss,
};
pub use multimodal_world::{
    dreamer_lambda_returns, rvq_multi_codebook_grpo_loss, world_dynamics_kl_loss,
};
pub use policy::{
    cispo_loss_masked, grpo_loss, grpo_loss_masked, gspo_loss_masked, kl_divergence, ppo_clip_loss,
    ppo_clip_loss_masked, surrogate_policy_loss_masked, KlEstimator, PolicyLossOutput,
    SurrogateObjective,
};
