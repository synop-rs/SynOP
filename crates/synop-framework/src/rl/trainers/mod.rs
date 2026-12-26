//! Pure Reinforcement Learning trainer families ONLY:
//! - LLM On-Policy PG (`llm`): `GrpoTrainer`, `AgenticGrpoTrainer`, `PpoTrainer`
//! - Image/Video Diffusion & Flow RL (`diffusion`): `FlowGrpoTrainer`
//! - Video-Native RL (`video`): `VideoGrpoTrainer`
//! - Audio Language Model RL (`audio_lm`): `AudioLmGrpoTrainer`
//! - General Control RL (`control`): `EnvPpoTrainer`, `SacTrainer`, `DqnTrainer`
//! - Multi-Agent RL (`multi_agent`): `MappoTrainer`
//! - Robotics / VLA Action-Chunk RL (`robotics`): `RoboticsChunkPpoTrainer`
//! - Model-Based World Model RL (`world`): `DreamerTrainer`
//!
//! Non-RL trainers live in their dedicated peer modules:
//! `crate::supervised` (SFT), `crate::alignment` (DPO/KTO/ORPO/RM), `crate::distill` (OPD/DMD/sCM/SelfForcing/ReFL).

pub mod audio_lm;
pub mod control;
pub mod diffusion;
pub mod llm;
pub mod multi_agent;
pub mod robotics;
pub mod video;
pub mod world;

pub use audio_lm::{AudioLmGrpoConfig, AudioLmGrpoTrainer};
pub use control::{
    ActorCriticAction, ActorCriticEval, ControlActorCritic, DqnAgentBackend, DqnConfig,
    DqnTrainer, EnvPpoConfig, EnvPpoTrainer, SacActorSample, SacAgentBackend, SacConfig,
    SacTrainer,
};
pub use diffusion::{FlowGrpoConfig, FlowGrpoTrainer};
pub use llm::{
    AgenticGrpoConfig, AgenticGrpoTrainer, GrpoAdvantageKind, GrpoConfig, GrpoTrainer, PpoConfig,
    PpoTrainer,
};
pub use multi_agent::{MappoConfig, MappoTrainer};
pub use robotics::{clamp_action_chunk_safe, RoboticsChunkPpoConfig, RoboticsChunkPpoTrainer};
pub use video::{VideoGrpoConfig, VideoGrpoTrainer};
pub use world::{DreamerConfig, DreamerTrainer};
