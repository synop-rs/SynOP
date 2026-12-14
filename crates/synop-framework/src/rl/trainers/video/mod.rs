//! Video-Native RL & Autoregressive Video Distillation Trainers (Video-GRPO / DanceGRPO,
//! CausVid / Self-Forcing).

pub mod self_forcing;
pub mod video_grpo;

pub use self_forcing::{SelfForcingConfig, SelfForcingVideoItem, SelfForcingVideoTrainer};
pub use video_grpo::{VideoGrpoConfig, VideoGrpoTrainer};
