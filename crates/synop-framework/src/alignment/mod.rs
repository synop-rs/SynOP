//! Offline Preference Alignment & Reward Modeling (DPO / IPO / cDPO / SimPO / KTO / ORPO /
//! Bradley-Terry RM / Diffusion-DPO / AudioLM-DPO) — non-RL static preference optimization.

pub mod audio_dpo;
pub mod diffusion_dpo;
pub mod dpo;
pub mod losses;
pub mod reward;

pub use crate::rl::space::{KtoSample, PreferencePair};
pub use audio_dpo::{AudioLmDpoConfig, AudioLmDpoTrainer};
pub use diffusion_dpo::{DiffusionDpoConfig, DiffusionDpoTrainer};
pub use dpo::{DpoConfig, DpoTrainer, PreferenceAlgorithm};
pub use losses::{
    bradley_terry_reward_loss, diffusion_dpo_loss, dpo_loss, kto_loss, orpo_loss, DpoLossKind,
    PreferenceLossOutput,
};
pub use reward::{RewardConfig, RewardTrainer};
