//! Audio Language Model / Speech Codec-LM RL & Distillation Trainers.

pub mod audio_dpo;
pub mod audio_grpo;
pub mod audio_opd;

pub use audio_dpo::{AudioLmDpoConfig, AudioLmDpoTrainer};
pub use audio_grpo::{AudioLmGrpoConfig, AudioLmGrpoTrainer};
pub use audio_opd::{AudioLmOpdConfig, AudioLmOpdMode, AudioLmOpdTrainer};
