//! Pure RL LLM trainers (`GrpoTrainer`, `AgenticGrpoTrainer`, `PpoTrainer`).

pub mod agentic_grpo;
pub mod grpo;
pub mod ppo;

pub use agentic_grpo::{AgenticGrpoConfig, AgenticGrpoTrainer};
pub use grpo::{GrpoAdvantageKind, GrpoConfig, GrpoTrainer};
pub use ppo::{PpoConfig, PpoTrainer};
