//! Unified RL & Distillation trainer families across:
//! - LLM / Multimodal TRL (`llm`)
//! - On-Policy & Distribution Matching Distillation (`distill`: OPD/GKD, DMD/DMD2, sCM)
//! - Image/Video Diffusion & Flow RL (`diffusion`)
//! - Video-Native RL & Autoregressive Video Distillation (`video`: Video-GRPO, CausVid/Self-Forcing)
//! - Audio Language Model / Speech Codec-LM RL (`audio_lm`: Multi-Codebook RVQ GRPO/DPO/OPD)
//! - General Control & Robotics RL (`control`: EnvPPO, SAC, Double-DQN)
//! - Model-Based World Model RL (`world`: DreamerV3 / Dyna)

pub mod audio_lm;
pub mod control;
pub mod diffusion;
pub mod distill;
pub mod llm;
pub mod video;
pub mod world;

pub use audio_lm::{
    AudioLmDpoConfig, AudioLmDpoTrainer, AudioLmGrpoConfig, AudioLmGrpoTrainer, AudioLmOpdConfig,
    AudioLmOpdMode, AudioLmOpdTrainer,
};
pub use control::{
    ActorCriticAction, ActorCriticEval, ControlActorCritic, DqnAgentBackend, DqnConfig,
    DqnTrainer, EnvPpoConfig, EnvPpoTrainer, SacActorSample, SacAgentBackend, SacConfig,
    SacTrainer,
};
pub use diffusion::{
    DifferentiableReward, DiffusionDpoConfig, DiffusionDpoTrainer, FlowGrpoConfig, FlowGrpoTrainer,
    ReflConfig, ReflTrainer,
};
pub use distill::{
    DmdBatchItem, DmdConfig, DmdTrainer, OpdConfig, OpdTrainer, ScmBatchItem, ScmConfig,
    ScmTrainer,
};
pub use llm::{
    DpoConfig, DpoTrainer, GrpoAdvantageKind, GrpoConfig, GrpoTrainer, PpoConfig, PpoTrainer,
    PreferenceAlgorithm, RewardConfig, RewardTrainer, SftConfig, SftTrainer,
};
pub use video::{
    SelfForcingConfig, SelfForcingVideoItem, SelfForcingVideoTrainer, VideoGrpoConfig,
    VideoGrpoTrainer,
};
pub use world::{DreamerConfig, DreamerTrainer};
