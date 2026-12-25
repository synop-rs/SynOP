//! Layer 6 core training primitives (thin, domain-agnostic, zero external crates).

pub mod callback;
pub mod checkpoint;
pub mod config;
pub mod domain_callback;
pub mod numeric;
pub mod trainer;

pub use callback::{
    Callback, CallbackAction, CallbackChain, DiagnosticsCallback, DiagnosticsCallbackConfig,
    DiagnosticsProbeFn, HistoryCallback, TrainEvent,
};
pub use checkpoint::{CheckpointMeta, CheckpointPort, CheckpointSnapshot, InMemoryCheckpointStore};
pub use config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
pub use domain_callback::{
    DomainAuditFn, DomainGuardCallback, DomainGuardConfig, DomainGuardRecord, DomainRepairFn,
};
pub use numeric::{
    ensure_finite_f32, ensure_finite_f64, ensure_finite_f64_slice, ensure_finite_metrics,
    ensure_finite_scalar,
};
pub use trainer::{clip_grad_norm_l2, GradAccumController, StepSummary, TrainRunSummary};
