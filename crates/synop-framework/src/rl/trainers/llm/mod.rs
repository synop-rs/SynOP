//! Pure RL LLM trainers (`GrpoTrainer`, `AgenticGrpoTrainer`, `PpoTrainer`, `CascadeRlOrchestrator`).

pub mod agentic_grpo;
pub mod cascade_rl;
pub mod grpo;
pub mod ppo;

pub use agentic_grpo::{AgenticGrpoConfig, AgenticGrpoTrainer};
pub use cascade_rl::{
    CascadeKlHandoff, CascadeOfflineStepOutput, CascadeOnlineStepOutput, CascadeRlConfig,
    CascadeRlOrchestrator, CascadeRlStage, CascadeRlTelemetry, CascadeTransitionPolicy,
};
pub use grpo::{GrpoAdvantageKind, GrpoConfig, GrpoTrainer};
pub use ppo::{PpoConfig, PpoTrainer};
