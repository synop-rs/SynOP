//! `synop_framework::rl` — Pure Reinforcement Learning ONLY.
//!
//! Explicitly contrasts with non-RL sibling modules in `synop-framework`:
//! - [`crate::supervised`]: Supervised Fine-Tuning (`SftTrainer`)
//! - [`crate::alignment`]: Offline Preference Optimization & Reward Modeling (`DpoTrainer`, `RewardTrainer`, `DiffusionDpoTrainer`, `AudioLmDpoTrainer`)
//! - [`crate::distill`]: Knowledge/Elastic-Depth/Diffusion/Flow/Video/World/Audio Distillation & Direct Reward Fine-Tuning (`OpdTrainer`, `DepthDistillationTrainer`, `DmdTrainer`, `ScmTrainer`, `MeanFlowTrainer`, `ShortcutScfmTrainer`, `AudioLmOpdTrainer`, `OfflineStreamingConsistencyTrainer`, `SelfForcingVideoTrainer`, `CausVidWorldDistillTrainer`, `ReflTrainer`)
//! - [`crate::runtime`]: Shared Weight-Sync Resharding & Serving Adapters (`WeightSyncResharder`, `HotSwapWeightSync`, `LocalServeRollout`, `LoraDisableRef`, `CachedRefPolicy`)
//! - `synop_math`: General mathematical transforms (`symlog`, `symexp`, `sigmoid_f64`, `log_sigmoid_f64`)

pub mod advantage;
pub mod calibrated_decision;
pub mod losses;
pub mod space;
pub mod spi;
pub mod trainers;

pub use advantage::{
    monte_carlo_returns, n_step_td_targets, GaeEstimator, GaeOutput, GrpoGroupNormalizer,
    RlooEstimator,
};
pub use calibrated_decision::{
    calibrated_decision_loss, evaluate_calibrated_batch, evaluate_calibrated_soft_batch,
    rlcd_reward_from_outcome, tree_factorized_calibrated_loss,
    tree_factorized_calibrated_soft_loss, tree_path_calibrated_step, BatchCalibrationStats,
    CalibratedDecisionLossOutput, CalibratedDecisionObjective, CalibratedDecisionStepOutput,
    DecisionTarget, ProperScoringRule, TreeListwiseMarginLoss,
};
pub use losses::{
    cispo_loss_masked, cql_conservative_penalty, ddpo_flow_grpo_loss, double_dqn_huber_loss,
    dreamer_lambda_returns, grpo_loss, grpo_loss_masked, gspo_loss_masked, iql_expectile_loss,
    kl_divergence, ppo_clip_loss, ppo_clip_loss_masked, rvq_multi_codebook_grpo_loss,
    sac_actor_loss, sac_alpha_loss, sac_critic_loss, surrogate_policy_loss_masked, td3_actor_loss,
    world_dynamics_kl_loss, KlEstimator, PolicyLossOutput, SurrogateObjective,
};
pub use space::{
    Action, ActionChunkTransition, ActionSpace, AgenticTrajectory, AlignmentSpan, AudioLmRollout,
    DenoisingTrajectory, EnvTransition, MultiAgentStep, MultiAgentTransition, ObservationSpace,
    RolloutPrompt, RolloutSample, SamplePayload, TokenRollout, VideoTrajectory,
    WorldImaginationRollout,
};
pub use spi::{
    ActionChunkEnv, ActionChunkPolicy, ChunkWorldImaginer, CompositeReward, Env, EnvStep, FnReward,
    GeneratorBackend, MultiAgentActorCritic, MultiAgentEnv, PolicyBackend, PrioritizedReplayBuffer,
    ReferencePolicy, ReplayBatch, ReplayBuffer, RewardFn, RewardOutcome, RolloutBackend,
    ScoreCriticBackend, SyncVecEnv, TeacherPolicy, UniformReplayBuffer, VecEnv, WeightSyncPort,
    WeightSyncReceipt, WorldModelBackend, WorldModelUpdateStats,
};
pub use trainers::{
    clamp_action_chunk_safe, flow_bc_interpolant, fql_step, grpo_guard_regulated_ratio,
    negative_wer_reward, reinflow_gaussian_log_prob, reinflow_step_loss, ActorCriticAction,
    ActorCriticEval, AgenticGrpoConfig, AgenticGrpoTrainer, AudioLmGrpoConfig,
    AudioLmGrpoTrainer, CascadeKlHandoff, CascadeOfflineStepOutput, CascadeOnlineStepOutput,
    CascadeRlConfig, CascadeRlOrchestrator, CascadeRlStage, CascadeRlTelemetry,
    CascadeTransitionPolicy, ControlActorCritic, DqnAgentBackend, DqnConfig, DqnTrainer,
    DreamerConfig, DreamerTrainer, EnvPpoConfig, EnvPpoTrainer, FlowGrpoConfig, FlowGrpoTrainer,
    FlowQlearningConfig, FlowQlearningTrainer, FqlBatchReport, FqlStepInput, FqlStepOutput,
    GrpoAdvantageKind, GrpoConfig, GrpoGuardConfig, GrpoGuardRatioOutput, GrpoTrainer, MappoConfig,
    MappoTrainer, PpoConfig, PpoTrainer, ReinFlowConfig, ReinFlowGroupReport, ReinFlowStepOutput,
    ReinFlowTrainer, ReinFlowTrajectoryInput, RoboticsChunkPpoConfig, RoboticsChunkPpoTrainer,
    SacActorSample, SacAgentBackend, SacConfig, SacTrainer, VideoGrpoConfig, VideoGrpoTrainer,
};
