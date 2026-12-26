//! Knowledge, Elastic Depth, Diffusion, Video & Audio Distillation plus Direct Differentiable
//! Reward Fine-Tuning (OPD, Elastic Depth Distillation, DMD/DMD2, sCM/TrigFlow, AudioLM-OPD,
//! Self-Forcing Video, ReFL/DRaFT) — non-RL.

pub mod audio_opd;
pub mod depth_distillation;
pub mod dmd;
pub mod losses;
pub mod opd;
pub mod refl;
pub mod scm;
pub mod self_forcing;

pub use audio_opd::{AudioLmOpdConfig, AudioLmOpdMode, AudioLmOpdTrainer};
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
pub use opd::{OpdConfig, OpdTrainer};
pub use refl::{DifferentiableReward, ReflConfig, ReflTrainer};
pub use scm::{ScmBatchItem, ScmConfig, ScmTrainer};
pub use self_forcing::{SelfForcingConfig, SelfForcingVideoItem, SelfForcingVideoTrainer};
