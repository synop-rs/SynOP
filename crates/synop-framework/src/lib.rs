//! # `synop-framework` (Layer 6: Composable Training, Alignment, Distillation, Runtime & Pure RL)
//!
//! Cleanly separated Layer-6 modules with zero external crates:
//! - [`core`]: Domain-agnostic training configuration, callbacks, checkpointing, grad accumulation & numeric guards
//! - [`runtime`]: Shared weight-sync resharding (`synop-dist`), serving rollout bridges & LoRA/reference adapters
//! - [`supervised`]: Pure supervised fine-tuning (`SftTrainer`, `sft_masked_ce_loss`)
//! - [`alignment`]: Offline preference optimization & reward modeling (`DpoTrainer`, `RewardTrainer`, `DiffusionDpoTrainer`, `AudioLmDpoTrainer`)
//! - [`distill`]: Knowledge/elastic-depth/diffusion/flow/video/world/audio distillation & direct differentiable fine-tuning (`OpdTrainer`, `DepthDistillationTrainer`, `DmdTrainer`, `ScmTrainer`, `MeanFlowTrainer`, `ShortcutScfmTrainer`, `AudioLmOpdTrainer`, `OfflineStreamingConsistencyTrainer`, `SelfForcingVideoTrainer`, `CausVidWorldDistillTrainer`, `ReflTrainer`)
//! - [`rl`]: Pure Reinforcement Learning ONLY (on-policy PG, cascade RL, flow/video/audio GRPO, off-policy value/AC, robotics flow RL, model-based world RL)

#![forbid(unsafe_code)]

pub mod alignment;
pub mod core;
pub mod distill;
pub mod rl;
pub mod runtime;
pub mod supervised;

pub use crate::core::{
    clip_grad_norm_l2, ensure_finite_f32, ensure_finite_f64, ensure_finite_f64_slice,
    ensure_finite_metrics, ensure_finite_scalar, Callback, CallbackAction, CallbackChain,
    CheckpointMeta, CheckpointPort, CheckpointSnapshot, DiagnosticsCallback,
    DiagnosticsCallbackConfig, DiagnosticsProbeFn, DomainAuditFn, DomainGuardCallback,
    DomainGuardConfig, DomainGuardRecord, DomainRepairFn, FrameworkError, FrameworkResult,
    GradAccumController, HistoryCallback, InMemoryCheckpointStore, MetricMap, StepSummary,
    TrainConfig, TrainEvent, TrainRunSummary,
};
pub use crate::distill::asr_consistency::{
    asr_consistency_frame_step, asr_consistency_sequence_step, AsrConsistencyConfig,
    AsrConsistencyStepOutput, OfflineStreamingConsistencyTrainer,
};
pub use crate::distill::causvid::{
    causvid_world_distill_step, ActionGuidanceScores, CausVidConfig, CausVidStepOutput,
    CausVidWorldDistillTrainer,
};
pub use crate::distill::depth_distillation::{
    depth_distillation_step, depth_ladder_schedule, DepthDistillationBatchReport,
    DepthDistillationConfig, DepthDistillationMode, DepthDistillationStepOutput,
    DepthDistillationTrainer,
};
pub use crate::distill::mean_flow::{
    mean_flow_fixed_weight_surrogate, mean_flow_step, MeanFlowConfig, MeanFlowStepOutput,
    MeanFlowTrainer,
};
pub use crate::distill::shortcut_scfm::{
    cumulative_velocity_from_steps, shortcut_midpoint_state, shortcut_scfm_step,
    shortcut_step_sizes, ShortcutScfmConfig, ShortcutScfmStepOutput, ShortcutScfmTrainer,
};
pub use crate::rl::calibrated_decision::{
    calibrated_decision_loss, evaluate_calibrated_batch, evaluate_calibrated_soft_batch,
    rlcd_reward_from_outcome, tree_factorized_calibrated_loss,
    tree_factorized_calibrated_soft_loss, tree_path_calibrated_step, BatchCalibrationStats,
    CalibratedDecisionLossOutput, CalibratedDecisionObjective, CalibratedDecisionStepOutput,
    DecisionTarget, ProperScoringRule, TreeListwiseMarginLoss,
};
pub use crate::rl::trainers::audio_lm::negative_wer_reward;
pub use crate::rl::trainers::diffusion::{
    grpo_guard_regulated_ratio, GrpoGuardConfig, GrpoGuardRatioOutput,
};
pub use crate::rl::trainers::llm::{
    CascadeKlHandoff, CascadeOfflineStepOutput, CascadeOnlineStepOutput, CascadeRlConfig,
    CascadeRlOrchestrator, CascadeRlStage, CascadeRlTelemetry, CascadeTransitionPolicy,
};
pub use crate::rl::trainers::robotics::{
    flow_bc_interpolant, fql_step, reinflow_gaussian_log_prob, reinflow_step_loss,
    FlowQlearningConfig, FlowQlearningTrainer, FqlBatchReport, FqlStepInput, FqlStepOutput,
    ReinFlowConfig, ReinFlowGroupReport, ReinFlowStepOutput, ReinFlowTrainer,
    ReinFlowTrajectoryInput,
};
