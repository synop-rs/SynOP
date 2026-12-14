//! Image (`T = 1`) and Video (`T > 1`) Diffusion & Flow-Matching RL trainers.

pub mod diffusion_dpo;
pub mod flow_grpo;
pub mod refl;

pub use diffusion_dpo::{DiffusionDpoConfig, DiffusionDpoTrainer};
pub use flow_grpo::{FlowGrpoConfig, FlowGrpoTrainer};
pub use refl::{DifferentiableReward, ReflConfig, ReflTrainer};
