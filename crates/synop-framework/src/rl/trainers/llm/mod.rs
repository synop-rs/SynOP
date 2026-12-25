//! Pure RL LLM trainers (`GrpoTrainer`, `PpoTrainer`).

pub mod grpo;
pub mod ppo;

pub use grpo::{GrpoAdvantageKind, GrpoConfig, GrpoTrainer};
pub use ppo::{PpoConfig, PpoTrainer};
