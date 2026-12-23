//! # `synop-framework` (Layer 6: Thin Composable Training & Universal RL Framework)
//!
//! Deliberately minimal core orchestration (`core`) + universal Reinforcement Learning (`rl`)
//! with zero external crates so external libraries, research pipelines, and production services
//! plug in cleanly via open SPI traits without vendor lock-in.

#![forbid(unsafe_code)]

pub mod core;
pub mod rl;

pub use crate::core::{
    clip_grad_norm_l2, Callback, CallbackAction, CallbackChain, CheckpointMeta, CheckpointPort,
    CheckpointSnapshot, DiagnosticsCallback, DiagnosticsCallbackConfig, DiagnosticsProbeFn,
    DomainAuditFn, DomainGuardCallback, DomainGuardConfig, DomainGuardRecord, DomainRepairFn,
    FrameworkError, FrameworkResult, GradAccumController, HistoryCallback,
    InMemoryCheckpointStore, MetricMap, StepSummary, TrainConfig, TrainEvent, TrainRunSummary,
};
