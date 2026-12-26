//! Knowledge, Elastic Depth, Diffusion, Flow, World-Model & Audio Distillation plus Direct
//! Differentiable Reward Fine-Tuning (OPD, Elastic Depth Distillation, DMD/DMD2, sCM/TrigFlow,
//! MeanFlow, Shortcut/SCFM, AudioLM-OPD, Offline-Streaming ASR Consistency, Self-Forcing Video,
//! CausVid/Vid2World, ReFL/DRaFT) — strictly non-RL.

pub mod asr_consistency;
pub mod audio_opd;
pub mod causvid;
pub mod depth_distillation;
pub mod dmd;
pub mod losses;
pub mod mean_flow;
pub mod opd;
pub mod refl;
pub mod scm;
pub mod self_forcing;
pub mod shortcut_scfm;

pub use asr_consistency::{
    asr_consistency_frame_step, asr_consistency_sequence_step, AsrConsistencyConfig,
    AsrConsistencyStepOutput, OfflineStreamingConsistencyTrainer,
};
pub use audio_opd::{AudioLmOpdConfig, AudioLmOpdMode, AudioLmOpdTrainer};
pub use causvid::{
    causvid_world_distill_step, ActionGuidanceScores, CausVidConfig, CausVidStepOutput,
    CausVidWorldDistillTrainer,
};
pub use depth_distillation::{
    depth_distillation_step, depth_ladder_schedule, DepthDistillationBatchReport,
    DepthDistillationConfig, DepthDistillationMode, DepthDistillationStepOutput,
    DepthDistillationTrainer,
};
pub use dmd::{DmdBatchItem, DmdConfig, DmdTrainer};
pub use losses::{
    audio_text_alignment_loss, dmd2_gan_critic_loss, dmd2_gan_generator_loss,
    dmd_regression_anchor_loss, dmd_score_matching_grad, fake_score_denoising_loss,
    opd_divergence_loss, opd_hybrid_advantage, refl_direct_reward_loss, scm_consistency_loss,
    video_temporal_consistency_loss, OpdDivergenceKind, OpdLossOutput,
};
pub use mean_flow::{
    mean_flow_fixed_weight_surrogate, mean_flow_step, MeanFlowConfig, MeanFlowStepOutput,
    MeanFlowTrainer,
};
pub use opd::{OpdConfig, OpdTrainer};
pub use refl::{DifferentiableReward, ReflConfig, ReflTrainer};
pub use scm::{ScmBatchItem, ScmConfig, ScmTrainer};
pub use self_forcing::{SelfForcingConfig, SelfForcingVideoItem, SelfForcingVideoTrainer};
pub use shortcut_scfm::{
    cumulative_velocity_from_steps, shortcut_midpoint_state, shortcut_scfm_step,
    shortcut_step_sizes, ShortcutScfmConfig, ShortcutScfmStepOutput, ShortcutScfmTrainer,
};
