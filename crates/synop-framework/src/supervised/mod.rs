//! Supervised Fine-Tuning (SFT) — pure completion-masked cross-entropy training (non-RL).

pub mod losses;
pub mod sft;

pub use crate::rl::space::SftSample;
pub use losses::sft_masked_ce_loss;
pub use sft::{SftConfig, SftTrainer};
