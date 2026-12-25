//! `synop_framework::rl` — Pure Reinforcement Learning ONLY.
//!
//! Explicitly contrasts with non-RL sibling modules in `synop-framework`:
//! - [`crate::supervised`]: Supervised Fine-Tuning (`SftTrainer`)
//! - [`crate::alignment`]: Offline Preference Optimization & Reward Modeling (`DpoTrainer`, `RewardTrainer`, `DiffusionDpoTrainer`, `AudioLmDpoTrainer`)
//! - [`crate::distill`]: Knowledge/Diffusion/Video Distillation & Direct Reward Fine-Tuning (`OpdTrainer`, `DmdTrainer`, `ScmTrainer`, `AudioLmOpdTrainer`, `SelfForcingVideoTrainer`, `ReflTrainer`)
//! - [`crate::runtime`]: Shared Weight-Sync Resharding & Serving Adapters (`WeightSyncResharder`, `HotSwapWeightSync`, `LocalServeRollout`, `LoraDisableRef`, `CachedRefPolicy`)
//! - `synop_math`: General mathematical transforms (`symlog`, `symexp`, `sigmoid_f64`, `log_sigmoid_f64`)

pub mod advantage;
pub mod losses;
pub mod space;
pub mod spi;
pub mod trainers;

pub use advantage::{
    monte_carlo_returns, n_step_td_targets, GaeEstimator, GaeOutput, GrpoGroupNormalizer,
    RlooEstimator,
};
pub use losses::{
    cql_conservative_penalty, ddpo_flow_grpo_loss, double_dqn_huber_loss, dreamer_lambda_returns,
    grpo_loss, iql_expectile_loss, kl_divergence, ppo_clip_loss, rvq_multi_codebook_grpo_loss,
    sac_actor_loss, sac_alpha_loss, sac_critic_loss, td3_actor_loss, world_dynamics_kl_loss,
    KlEstimator, PolicyLossOutput,
};
pub use space::{
    Action, ActionSpace, AlignmentSpan, AudioLmRollout, DenoisingTrajectory, EnvTransition,
    ObservationSpace, RolloutPrompt, RolloutSample, SamplePayload, TokenRollout, VideoTrajectory,
    WorldImaginationRollout,
};
pub use spi::{
    CompositeReward, Env, EnvStep, FnReward, GeneratorBackend, PolicyBackend,
    PrioritizedReplayBuffer, ReferencePolicy, ReplayBatch, ReplayBuffer, RewardFn, RewardOutcome,
    RolloutBackend, ScoreCriticBackend, SyncVecEnv, TeacherPolicy, UniformReplayBuffer, VecEnv,
    WeightSyncPort, WeightSyncReceipt, WorldModelBackend, WorldModelUpdateStats,
};
pub use trainers::{
    ActorCriticAction, ActorCriticEval, AudioLmGrpoConfig, AudioLmGrpoTrainer, ControlActorCritic,
    DqnAgentBackend, DqnConfig, DqnTrainer, DreamerConfig, DreamerTrainer, EnvPpoConfig,
    EnvPpoTrainer, FlowGrpoConfig, FlowGrpoTrainer, GrpoAdvantageKind, GrpoConfig, GrpoTrainer,
    PpoConfig, PpoTrainer, SacActorSample, SacAgentBackend, SacConfig, SacTrainer, VideoGrpoConfig,
    VideoGrpoTrainer,
};
