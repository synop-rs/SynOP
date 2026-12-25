//! Pure Reinforcement Learning trainer families ONLY (9 pure RL trainers):
//! - LLM On-Policy PG (`llm`): `GrpoTrainer`, `PpoTrainer`
//! - Image/Video Diffusion & Flow RL (`diffusion`): `FlowGrpoTrainer`
//! - Video-Native RL (`video`): `VideoGrpoTrainer`
//! - Audio Language Model RL (`audio_lm`): `AudioLmGrpoTrainer`
//! - General Control & Robotics RL (`control`): `EnvPpoTrainer`, `SacTrainer`, `DqnTrainer`
//! - Model-Based World Model RL (`world`): `DreamerTrainer`
//!
//! Non-RL trainers live in their dedicated peer modules:
//! `crate::supervised` (SFT), `crate::alignment` (DPO/KTO/ORPO/RM), `crate::distill` (OPD/DMD/sCM/SelfForcing/ReFL).

pub mod audio_lm;
pub mod control;
pub mod diffusion;
pub mod llm;
pub mod video;
pub mod world;

pub use audio_lm::{AudioLmGrpoConfig, AudioLmGrpoTrainer};
pub use control::{
    ActorCriticAction, ActorCriticEval, ControlActorCritic, DqnAgentBackend, DqnConfig,
    DqnTrainer, EnvPpoConfig, EnvPpoTrainer, SacActorSample, SacAgentBackend, SacConfig,
    SacTrainer,
};
pub use diffusion::{FlowGrpoConfig, FlowGrpoTrainer};
pub use llm::{GrpoAdvantageKind, GrpoConfig, GrpoTrainer, PpoConfig, PpoTrainer};
pub use video::{VideoGrpoConfig, VideoGrpoTrainer};
pub use world::{DreamerConfig, DreamerTrainer};
