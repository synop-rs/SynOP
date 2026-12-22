//! `synop::rl` — Universal, thin, service-composable Reinforcement Learning & Distillation subsystem.
//!
//! Covers all RL & distillation domains through open SPIs (`PolicyBackend`, `RolloutBackend`,
//! `RewardFn`, `ReferencePolicy`, `TeacherPolicy`, `GeneratorBackend`, `ScoreCriticBackend`,
//! `WorldModelBackend`, `WeightSyncPort`, `Env`/`VecEnv`, `ReplayBuffer`):
//! - **LLM / Multimodal RLHF & RLVR (TRL-style)**: `SftTrainer`, `RewardTrainer`, `DpoTrainer`
//!   (DPO/IPO/cDPO/SimPO/KTO/ORPO), `GrpoTrainer` (GRPO/Dr.GRPO/RLOO), `PpoTrainer`
//! - **Distillation (OPD / DMD / DMD2 / sCM)**: `OpdTrainer` (Reverse-KL/Forward-KL/JSD/Skew-KL
//!   + hybrid OPD+RLVR), `DmdTrainer` (DMD/DMD2 two-time-scale + GAN), `ScmTrainer` (sCM/TrigFlow)
//! - **Image & Video Diffusion / Flow RL**: `FlowGrpoTrainer`, `DiffusionDpoTrainer`, `ReflTrainer`
//! - **Video-Native & Autoregressive Video RL**: `VideoGrpoTrainer` (Diffusion Forcing + temporal
//!   consistency/anti-flicker), `SelfForcingVideoTrainer` (CausVid / Self-Forcing causal chunk DMD)
//! - **Audio Language Model / Speech Codec-LM RL**: `AudioLmGrpoTrainer`, `AudioLmDpoTrainer`,
//!   `AudioLmOpdTrainer` (text + multi-codebook RVQ, Speech-to-Speech & cross-modal Text→Audio OPD)
//! - **General Control, Offline & World Model RL**: `EnvPpoTrainer`, `SacTrainer`, `DqnTrainer`,
//!   `DreamerTrainer` (Dyna/DreamerV3), plus CQL / IQL loss kernels

pub mod adapters;
pub mod advantage;
pub mod dist_reshard;
pub mod losses;
pub mod space;
pub mod spi;
pub mod trainers;

pub use adapters::{
    CachedRefPolicy, FnReward, HotSwapWeightSync, LocalServeRollout, LoraDisableRef, NoOpWeightSync,
};
pub use advantage::{
    monte_carlo_returns, n_step_td_targets, GaeEstimator, GaeOutput, GrpoGroupNormalizer,
    RlooEstimator,
};
pub use dist_reshard::RlWeightSyncResharder;
pub use losses::{
    audio_text_alignment_loss, bradley_terry_reward_loss, cql_conservative_penalty,
    ddpo_flow_grpo_loss, diffusion_dpo_loss, dmd2_gan_critic_loss, dmd2_gan_generator_loss,
    dmd_regression_anchor_loss, dmd_score_matching_grad, double_dqn_huber_loss, dpo_loss,
    dreamer_lambda_returns, fake_score_denoising_loss, grpo_loss, iql_expectile_loss,
    kl_divergence, kto_loss, opd_divergence_loss, opd_hybrid_advantage, orpo_loss, ppo_clip_loss,
    refl_direct_reward_loss, rvq_multi_codebook_grpo_loss, sac_actor_loss, sac_alpha_loss,
    sac_critic_loss, scm_consistency_loss, sft_masked_ce_loss, symexp, symlog, td3_actor_loss,
    video_temporal_consistency_loss, world_dynamics_kl_loss, DpoLossKind, KlEstimator,
    OpdDivergenceKind, OpdLossOutput, PolicyLossOutput, PreferenceLossOutput,
};
pub use space::{
    Action, ActionSpace, AlignmentSpan, AudioLmRollout, DenoisingTrajectory, EnvTransition,
    KtoSample, ObservationSpace, PreferencePair, RolloutPrompt, RolloutSample, SamplePayload,
    SftSample, TokenRollout, VideoTrajectory, WorldImaginationRollout,
};
pub use spi::{
    CompositeReward, Env, EnvStep, GeneratorBackend, PolicyBackend, PrioritizedReplayBuffer,
    ReferencePolicy, ReplayBatch, ReplayBuffer, RewardFn, RewardOutcome, RolloutBackend,
    ScoreCriticBackend, SyncVecEnv, TeacherPolicy, UniformReplayBuffer, VecEnv, WeightSyncPort,
    WeightSyncReceipt, WorldModelBackend, WorldModelUpdateStats,
};
pub use trainers::{
    ActorCriticAction, ActorCriticEval, AudioLmDpoConfig, AudioLmDpoTrainer, AudioLmGrpoConfig,
    AudioLmGrpoTrainer, AudioLmOpdConfig, AudioLmOpdMode, AudioLmOpdTrainer, ControlActorCritic,
    DifferentiableReward, DiffusionDpoConfig, DiffusionDpoTrainer, DmdBatchItem, DmdConfig,
    DmdTrainer, DpoConfig, DpoTrainer, DqnAgentBackend, DqnConfig, DqnTrainer, DreamerConfig,
    DreamerTrainer, EnvPpoConfig, EnvPpoTrainer, FlowGrpoConfig, FlowGrpoTrainer,
    GrpoAdvantageKind, GrpoConfig, GrpoTrainer, OpdConfig, OpdTrainer, PpoConfig, PpoTrainer,
    PreferenceAlgorithm, ReflConfig, ReflTrainer, RewardConfig, RewardTrainer, SacActorSample,
    SacAgentBackend, SacConfig, SacTrainer, ScmBatchItem, ScmConfig, ScmTrainer, SelfForcingConfig,
    SelfForcingVideoItem, SelfForcingVideoTrainer, SftConfig, SftTrainer, VideoGrpoConfig,
    VideoGrpoTrainer,
};
