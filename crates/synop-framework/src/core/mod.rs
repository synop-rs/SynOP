//! Layer 6 core training primitives (thin, domain-agnostic, zero external crates).

pub mod callback;
pub mod checkpoint;
pub mod config;
pub mod trainer;

pub use callback::{
    Callback, CallbackAction, CallbackChain, DiagnosticsCallback, DiagnosticsCallbackConfig,
    DiagnosticsProbeFn, HistoryCallback, TrainEvent,
};
pub use checkpoint::{CheckpointMeta, CheckpointPort, CheckpointSnapshot, InMemoryCheckpointStore};
pub use config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
pub use trainer::{clip_grad_norm_l2, GradAccumController, StepSummary, TrainRunSummary};
