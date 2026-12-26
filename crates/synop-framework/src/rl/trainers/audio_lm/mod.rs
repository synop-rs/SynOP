//! Pure RL Audio-LM trainer (`AudioLmGrpoTrainer`) and ASR WER reward kernel.

pub mod audio_grpo;

pub use audio_grpo::{negative_wer_reward, AudioLmGrpoConfig, AudioLmGrpoTrainer};
