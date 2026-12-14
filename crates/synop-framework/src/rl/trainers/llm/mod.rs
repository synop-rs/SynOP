//! TRL-style LLM / Multimodal RLHF & RLVR trainers.

pub mod dpo;
pub mod grpo;
pub mod ppo;
pub mod reward;
pub mod sft;

pub use dpo::{DpoConfig, DpoTrainer, PreferenceAlgorithm};
pub use grpo::{GrpoAdvantageKind, GrpoConfig, GrpoTrainer};
pub use ppo::{PpoConfig, PpoTrainer};
pub use reward::{RewardConfig, RewardTrainer};
pub use sft::{SftConfig, SftTrainer};
