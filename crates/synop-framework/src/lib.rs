//! # `synop-framework` (Layer 6: Composable Training, Alignment, Distillation, Runtime & Pure RL)
//!
//! Cleanly separated Layer-6 modules with zero external crates:
//! - [`core`]: Domain-agnostic training configuration, callbacks, checkpointing, grad accumulation & numeric guards
//! - [`runtime`]: Shared weight-sync resharding (`synop-dist`), serving rollout bridges & LoRA/reference adapters
//! - [`supervised`]: Pure supervised fine-tuning (`SftTrainer`, `sft_masked_ce_loss`)
//! - [`alignment`]: Offline preference optimization & reward modeling (`DpoTrainer`, `RewardTrainer`, `DiffusionDpoTrainer`, `AudioLmDpoTrainer`)
//! - [`distill`]: Knowledge/elastic-depth/diffusion/video distillation & direct differentiable fine-tuning (`OpdTrainer`, `DepthDistillationTrainer`, `DmdTrainer`, `ScmTrainer`, `AudioLmOpdTrainer`, `SelfForcingVideoTrainer`, `ReflTrainer`)
//! - [`rl`]: Pure Reinforcement Learning ONLY (on-policy PG, off-policy value/AC, model-based world RL)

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
pub use crate::distill::depth_distillation::{
    depth_distillation_step, depth_ladder_schedule, DepthDistillationBatchReport,
    DepthDistillationConfig, DepthDistillationMode, DepthDistillationStepOutput,
    DepthDistillationTrainer,
};
pub use crate::rl::calibrated_decision::{
    calibrated_decision_loss, evaluate_calibrated_batch, evaluate_calibrated_soft_batch,
    rlcd_reward_from_outcome, tree_factorized_calibrated_loss,
    tree_factorized_calibrated_soft_loss, tree_path_calibrated_step, BatchCalibrationStats,
    CalibratedDecisionLossOutput, CalibratedDecisionObjective, CalibratedDecisionStepOutput,
    DecisionTarget, ProperScoringRule, TreeListwiseMarginLoss,
};
