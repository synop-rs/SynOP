//! Pure Reinforcement Learning trainer families ONLY:
//! - LLM On-Policy PG & Cascade RL (`llm`): `GrpoTrainer`, `AgenticGrpoTrainer`, `PpoTrainer`, `CascadeRlOrchestrator`
//! - Image/Video Diffusion & Flow RL (`diffusion`): `FlowGrpoTrainer` (+ `GrpoGuardConfig`)
//! - Video-Native RL (`video`): `VideoGrpoTrainer`
//! - Audio Language Model RL (`audio_lm`): `AudioLmGrpoTrainer` (+ `negative_wer_reward`)
//! - General Control RL (`control`): `EnvPpoTrainer`, `SacTrainer`, `DqnTrainer`
//! - Multi-Agent RL (`multi_agent`): `MappoTrainer`
//! - Robotics / VLA Action-Chunk & Flow RL (`robotics`): `RoboticsChunkPpoTrainer`, `ReinFlowTrainer`, `FlowQlearningTrainer`
//! - Model-Based World Model RL (`world`): `DreamerTrainer`
//!
//! Non-RL trainers live in their dedicated peer modules:
//! `crate::supervised` (SFT), `crate::alignment` (DPO/KTO/ORPO/RM),
//! `crate::distill` (OPD/ElasticDepth/DMD/sCM/MeanFlow/ShortcutSCFM/AsrConsistency/SelfForcing/CausVid/ReFL).

pub mod audio_lm;
pub mod control;
pub mod diffusion;
pub mod llm;
pub mod multi_agent;
pub mod robotics;
pub mod video;
pub mod world;

pub use audio_lm::{negative_wer_reward, AudioLmGrpoConfig, AudioLmGrpoTrainer};
pub use control::{
    ActorCriticAction, ActorCriticEval, ControlActorCritic, DqnAgentBackend, DqnConfig,
    DqnTrainer, EnvPpoConfig, EnvPpoTrainer, SacActorSample, SacAgentBackend, SacConfig,
    SacTrainer,
};
pub use diffusion::{
    grpo_guard_regulated_ratio, FlowGrpoConfig, FlowGrpoTrainer, GrpoGuardConfig,
    GrpoGuardRatioOutput,
};
pub use llm::{
    AgenticGrpoConfig, AgenticGrpoTrainer, CascadeKlHandoff, CascadeOfflineStepOutput,
    CascadeOnlineStepOutput, CascadeRlConfig, CascadeRlOrchestrator, CascadeRlStage,
    CascadeRlTelemetry, CascadeTransitionPolicy, GrpoAdvantageKind, GrpoConfig, GrpoTrainer,
    PpoConfig, PpoTrainer,
};
pub use multi_agent::{MappoConfig, MappoTrainer};
pub use robotics::{
    clamp_action_chunk_safe, flow_bc_interpolant, fql_step, reinflow_gaussian_log_prob,
    reinflow_step_loss, FlowQlearningConfig, FlowQlearningTrainer, FqlBatchReport, FqlStepInput,
    FqlStepOutput, ReinFlowConfig, ReinFlowGroupReport, ReinFlowStepOutput, ReinFlowTrainer,
    ReinFlowTrajectoryInput, RoboticsChunkPpoConfig, RoboticsChunkPpoTrainer,
};
pub use video::{VideoGrpoConfig, VideoGrpoTrainer};
pub use world::{DreamerConfig, DreamerTrainer};
