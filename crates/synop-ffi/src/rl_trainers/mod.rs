//! Pure C99 ABI (`extern "C"`) bindings for the remaining 14 live callback-bridged RL trainers
//! in `synop_framework::rl`, bringing SynOP to 20 / 20 live RL trainers across Rust / C99 / C++20:
//!
//! 1. **Control & World RL (4)**:
//!    - `EnvPpoTrainer` (`ControlActorCritic` + `SyncVecEnv`)
//!    - `SacTrainer` (`SacAgentBackend` + `Env` + Uniform/PER `ReplayBuffer`)
//!    - `DqnTrainer` (`DqnAgentBackend` + discrete `Env` + Uniform/PER `ReplayBuffer`)
//!    - `DreamerTrainer` (`WorldModelBackend` + `Env` + Uniform/PER `ReplayBuffer`)
//! 2. **Generative / Multimodal / Distillation RL (10)**:
//!    - `FlowGrpoTrainer`, `DiffusionDpoTrainer`, `ReflTrainer`
//!    - `VideoGrpoTrainer`, `SelfForcingVideoTrainer`
//!    - `AudioLmGrpoTrainer`, `AudioLmDpoTrainer`, `AudioLmOpdTrainer`
//!    - `DmdTrainer`, `ScmTrainer`


mod types;
mod callbacks;
mod control_bridges;
mod world_bridges;
mod diffusion_video_bridges;
mod audio_distill_bridges;
mod control_trainers;
mod diffusion_video_trainers;
mod audio_distill_trainers;
#[cfg(test)]
mod tests;

pub use types::{
    SYNOP_RL_AUDIO_OPD_SPEECH_TO_SPEECH, SYNOP_RL_AUDIO_OPD_TEXT_TO_AUDIO,
    SynopRlAudioLmDpoConfig, SynopRlAudioLmGrpoConfig, SynopRlAudioLmOpdConfig,
    SynopRlDiffusionDpoConfig, SynopRlDmdConfig, SynopRlDqnConfig, SynopRlDreamerConfig,
    SynopRlEnvPpoConfig, SynopRlFlowGrpoConfig, SynopRlReflConfig, SynopRlSacConfig,
    SynopRlScmConfig, SynopRlSelfForcingConfig, SynopRlVideoGrpoConfig,
    SynopRlWorldModelUpdateStats,
};

pub use callbacks::{
    SynopRlAudioLmRewardFn, SynopRlAudioLmRolloutFn, SynopRlAudioLmVecFn, SynopRlControlActFn,
    SynopRlControlEvalFn, SynopRlControlUpdateFn, SynopRlControlValueFn,
    SynopRlDenoisingRewardFn, SynopRlDenoisingRolloutFn, SynopRlDenoisingVecFn,
    SynopRlDiffRewardFn, SynopRlDqnQValuesFn, SynopRlDqnUpdateFn, SynopRlGanLogitFn,
    SynopRlGanUpdateFn, SynopRlGeneratorApplyStepFn, SynopRlGeneratorFn, SynopRlSacEvalQFn,
    SynopRlSacSampleFn, SynopRlSacUpdateActorFn, SynopRlSacUpdateCriticsFn,
    SynopRlScoreCriticUpdateFn, SynopRlSoftTargetUpdateFn, SynopRlVideoRewardFn,
    SynopRlVideoRolloutFn, SynopRlVideoVecFn, SynopRlWorldImagineFn, SynopRlWorldUpdateAcFn,
    SynopRlWorldUpdateFn,
};

pub use control_trainers::{
    SynopAudioLmDpoTrainerHandle, SynopAudioLmGrpoTrainerHandle, SynopAudioLmOpdTrainerHandle,
    SynopDiffusionDpoTrainerHandle, SynopDmdTrainerHandle, SynopDqnTrainerHandle,
    SynopDreamerTrainerHandle, SynopEnvPpoTrainerHandle, SynopFlowGrpoTrainerHandle,
    SynopReflTrainerHandle, SynopSacTrainerHandle, SynopScmTrainerHandle,
    SynopSelfForcingVideoTrainerHandle, SynopVideoGrpoTrainerHandle, synop_rl_dqn_trainer_free,
    synop_rl_dqn_trainer_new, synop_rl_dqn_trainer_step, synop_rl_dreamer_trainer_free,
    synop_rl_dreamer_trainer_new, synop_rl_dreamer_trainer_step, synop_rl_env_ppo_trainer_free,
    synop_rl_env_ppo_trainer_new, synop_rl_env_ppo_trainer_step, synop_rl_sac_trainer_free,
    synop_rl_sac_trainer_new, synop_rl_sac_trainer_step,
};

pub use diffusion_video_trainers::{
    synop_rl_diffusion_dpo_trainer_free, synop_rl_diffusion_dpo_trainer_new,
    synop_rl_diffusion_dpo_trainer_step, synop_rl_flow_grpo_trainer_free,
    synop_rl_flow_grpo_trainer_new, synop_rl_flow_grpo_trainer_step, synop_rl_refl_trainer_free,
    synop_rl_refl_trainer_new, synop_rl_refl_trainer_step,
    synop_rl_self_forcing_video_trainer_free, synop_rl_self_forcing_video_trainer_new,
    synop_rl_self_forcing_video_trainer_step, synop_rl_video_grpo_trainer_free,
    synop_rl_video_grpo_trainer_new, synop_rl_video_grpo_trainer_step,
};

pub use audio_distill_trainers::{
    synop_rl_audio_lm_dpo_trainer_free, synop_rl_audio_lm_dpo_trainer_new,
    synop_rl_audio_lm_dpo_trainer_step, synop_rl_audio_lm_grpo_trainer_free,
    synop_rl_audio_lm_grpo_trainer_new, synop_rl_audio_lm_grpo_trainer_step,
    synop_rl_audio_lm_opd_trainer_free, synop_rl_audio_lm_opd_trainer_new,
    synop_rl_audio_lm_opd_trainer_step, synop_rl_dmd_trainer_free, synop_rl_dmd_trainer_new,
    synop_rl_dmd_trainer_step, synop_rl_scm_trainer_free, synop_rl_scm_trainer_new,
    synop_rl_scm_trainer_step,
};
