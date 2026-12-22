//! Full 20 / 20 live callback-bridged RL trainer bindings (`synop_framework::rl`) for Node-API v9.
//!
//! Every `Native*Trainer` instantiates and steps the real Rust trainer struct from
//! `synop_framework::rl` using synchronous JavaScript/TypeScript callbacks executed on the
//! N-API main thread via a thread-ID-verified RAII `EnvScope` + `JsCallback` reference store:
//!
//! 1. **LLM / Text RL & Distillation (6)**:
//!    `NativeGrpoTrainer`, `NativePpoTrainer`, `NativeDpoTrainer`, `NativeSftTrainer`,
//!    `NativeOpdTrainer`, `NativeRewardTrainer`
//! 2. **Control & World-Model RL (4)**:
//!    `NativeEnvPpoTrainer`, `NativeSacTrainer`, `NativeDqnTrainer`, `NativeDreamerTrainer`
//! 3. **Diffusion / Flow RL (3)**:
//!    `NativeFlowGrpoTrainer`, `NativeDiffusionDpoTrainer`, `NativeReflTrainer`
//! 4. **Video-Native RL & Self-Forcing Distillation (2)**:
//!    `NativeVideoGrpoTrainer`, `NativeSelfForcingVideoTrainer`
//! 5. **Audio Language Model RL & OPD (3)**:
//!    `NativeAudioLmGrpoTrainer`, `NativeAudioLmDpoTrainer`, `NativeAudioLmOpdTrainer`
//! 6. **Distribution Matching & Consistency Distillation (2)**:
//!    `NativeDmdTrainer`, `NativeScmTrainer`

mod bridge;
mod dto;
mod configs;
mod adapters_core;
mod adapters_agents;
mod trainers_llm;
mod trainers_control_diffusion;
mod trainers_media_distill;

pub use dto::{
    RlStepSummaryObj, RolloutPromptObj, TokenRolloutObj, TokenSampleViewObj,
    TokenPreferencePairObj, TokenKtoSampleObj, SftSampleObj, DenoisingTrajectoryObj,
    DenoisingSampleViewObj, DenoisingPreferencePairObj, VideoTrajectoryObj, VideoSampleViewObj,
    AudioLmRolloutObj, AudioLmSampleViewObj, AudioLmPreferencePairObj, SelfForcingVideoItemObj,
    DmdBatchItemObj, ScmBatchItemObj, ControlUpdateBatchObj, SacCriticUpdateBatchObj,
    DqnUpdateBatchObj, DreamerWorldUpdateBatchObj, WorldModelUpdateStatsObj,
    WorldImaginationRolloutObj, DreamerAcUpdateBatchObj, GeneratorStepBatchObj,
    ScoreCriticUpdateBatchObj, GanCriticUpdateBatchObj,
};
pub use configs::{
    GrpoTrainerConfigObj, PpoTrainerConfigObj, DpoTrainerConfigObj, SftTrainerConfigObj,
    OpdTrainerConfigObj, RewardTrainerConfigObj, EnvPpoTrainerConfigObj, SacTrainerConfigObj,
    DqnTrainerConfigObj, DreamerTrainerConfigObj, FlowGrpoTrainerConfigObj,
    DiffusionDpoTrainerConfigObj, ReflTrainerConfigObj, VideoGrpoTrainerConfigObj,
    SelfForcingTrainerConfigObj, AudioLmGrpoTrainerConfigObj, AudioLmDpoTrainerConfigObj,
    AudioLmOpdTrainerConfigObj, DmdTrainerConfigObj, ScmTrainerConfigObj,
};
pub use trainers_llm::{
    NativeGrpoTrainer, NativePpoTrainer, NativeDpoTrainer, NativeSftTrainer, NativeOpdTrainer,
    NativeRewardTrainer,
};
pub use trainers_control_diffusion::{
    NativeEnvPpoTrainer, NativeSacTrainer, NativeDqnTrainer, NativeDreamerTrainer,
    NativeFlowGrpoTrainer, NativeDiffusionDpoTrainer, NativeReflTrainer,
};
pub use trainers_media_distill::{
    NativeVideoGrpoTrainer, NativeSelfForcingVideoTrainer, NativeAudioLmGrpoTrainer,
    NativeAudioLmDpoTrainer, NativeAudioLmOpdTrainer, NativeDmdTrainer, NativeScmTrainer,
};
