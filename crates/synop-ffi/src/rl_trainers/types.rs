use synop_framework::rl::{Action, GrpoAdvantageKind, RolloutPrompt};
use synop_framework::alignment::DpoLossKind;
use synop_framework::distill::OpdDivergenceKind;
use crate::firewall::{FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, require_slice};
use crate::rl::{
    SYNOP_RL_DPO_CDPO, SYNOP_RL_DPO_IPO, SYNOP_RL_DPO_SIGMOID, SYNOP_RL_DPO_SIMPO,
    SYNOP_RL_GRPO_ADV_DR_GRPO, SYNOP_RL_GRPO_ADV_RLOO, SYNOP_RL_GRPO_ADV_STANDARD,
    SYNOP_RL_OPD_FORWARD_KL, SYNOP_RL_OPD_JSD, SYNOP_RL_OPD_REVERSE_KL, SYNOP_RL_OPD_SKEW_KL,
    checked_sum_lens,
};

// ============================================================================
// Constants & Internal Helpers
// ============================================================================

pub const SYNOP_RL_AUDIO_OPD_SPEECH_TO_SPEECH: u32 = 0;
pub const SYNOP_RL_AUDIO_OPD_TEXT_TO_AUDIO: u32 = 1;

const MAX_AUDIO_CODEBOOKS: usize = 8;
pub(super) const DEFAULT_MAX_STEPS: usize = 64;
pub(super) const DEFAULT_MAX_SAMPLE_LEN: usize = 4096;
pub(super) const DEFAULT_MAX_CHUNKS: usize = 32;
pub(super) const DEFAULT_MAX_FRAMES: usize = 64;
pub(super) const DEFAULT_FRAME_LATENT_DIM: usize = 16;
pub(super) const DEFAULT_MAX_TEXT_LEN: usize = 256;
pub(super) const DEFAULT_MAX_AUDIO_FRAMES: usize = 256;
const HARD_CAP: usize = 1_048_576;

#[inline]
pub(super) fn require_cb<T>(cb: Option<T>, name: &str) -> FfiResult<T> {
    cb.ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null callback: {name}")))
}

#[inline]
pub(super) fn resolve_cap(raw: u32, default_val: usize, name: &str) -> FfiResult<usize> {
    let v = if raw == 0 { default_val } else { raw as usize };
    if v > HARD_CAP {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("{name} {v} exceeds limit {HARD_CAP}"),
        ));
    }
    Ok(v)
}

#[inline]
pub(super) fn parse_advantage_kind(kind: u32) -> FfiResult<GrpoAdvantageKind> {
    match kind {
        SYNOP_RL_GRPO_ADV_STANDARD => Ok(GrpoAdvantageKind::StandardGrpo),
        SYNOP_RL_GRPO_ADV_DR_GRPO => Ok(GrpoAdvantageKind::DrGrpo),
        SYNOP_RL_GRPO_ADV_RLOO => Ok(GrpoAdvantageKind::Rloo),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown advantage_kind {other} (expected 0=StandardGrpo, 1=DrGrpo, 2=Rloo)"),
        )),
    }
}

#[inline]
pub(super) fn parse_dpo_kind(kind: u32, label_smoothing: f64, simpo_gamma: f64) -> FfiResult<DpoLossKind> {
    match kind {
        SYNOP_RL_DPO_SIGMOID => Ok(DpoLossKind::Sigmoid),
        SYNOP_RL_DPO_IPO => Ok(DpoLossKind::Ipo),
        SYNOP_RL_DPO_CDPO => Ok(DpoLossKind::Cdpo { label_smoothing }),
        SYNOP_RL_DPO_SIMPO => Ok(DpoLossKind::SimPo { gamma: simpo_gamma }),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown dpo_kind {other} (expected 0..=3)"),
        )),
    }
}

#[inline]
pub(super) fn parse_opd_kind(kind: u32, jsd_beta: f64, skew_alpha: f64) -> FfiResult<OpdDivergenceKind> {
    match kind {
        SYNOP_RL_OPD_REVERSE_KL => Ok(OpdDivergenceKind::ReverseKl),
        SYNOP_RL_OPD_FORWARD_KL => Ok(OpdDivergenceKind::ForwardKl),
        SYNOP_RL_OPD_JSD => Ok(OpdDivergenceKind::GeneralizedJsd { beta: jsd_beta }),
        SYNOP_RL_OPD_SKEW_KL => Ok(OpdDivergenceKind::SkewKl { alpha: skew_alpha }),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown opd_kind {other} (expected 0..=3)"),
        )),
    }
}

#[inline]
pub(super) fn optional_f32_slice<'a>(ptr: *const f32, len: usize, name: &str) -> FfiResult<Option<&'a [f32]>> {
    if ptr.is_null() {
        Ok(None)
    } else {
        Ok(Some(require_slice(ptr, len, name)?))
    }
}

pub(super) fn build_cond_prompts_from_flat(
    prompt_ids: *const u64,
    conds_flat: *const f32,
    cond_lens: *const usize,
    prompt_count: usize,
) -> FfiResult<Vec<RolloutPrompt>> {
    let pids = require_slice(prompt_ids, prompt_count, "prompt_ids")?;
    let clens = require_slice(cond_lens, prompt_count, "cond_lens")?;
    let total = checked_sum_lens(clens, "cond_lens")?;
    let flat = require_slice(conds_flat, total, "conds_flat")?;
    let mut out = Vec::with_capacity(prompt_count);
    let mut off = 0usize;
    for i in 0..prompt_count {
        let l = clens[i];
        out.push(RolloutPrompt::from_conditioning(
            pids[i],
            flat[off..off + l].to_vec(),
        ));
        off += l;
    }
    Ok(out)
}

pub(super) fn flatten_vecs_f32(vecs: &[Vec<f32>]) -> (Vec<f32>, Vec<usize>) {
    let total: usize = vecs.iter().map(Vec::len).sum();
    let mut flat = Vec::with_capacity(total);
    let mut lens = Vec::with_capacity(vecs.len());
    for v in vecs {
        lens.push(v.len());
        flat.extend_from_slice(v);
    }
    (flat, lens)
}

pub(super) fn action_to_stride_vec(action: &Action, is_discrete: bool, action_dim: usize) -> Vec<f32> {
    if is_discrete {
        match action {
            Action::Discrete(idx) => vec![*idx as f32],
            Action::Continuous(v) => vec![v.first().copied().unwrap_or(0.0)],
            Action::Tokens(t) => vec![t.first().copied().unwrap_or(0) as f32],
        }
    } else {
        match action {
            Action::Continuous(v) => v.clone(),
            Action::Discrete(idx) => {
                let mut out = vec![0.0f32; action_dim.max(1)];
                out[0] = *idx as f32;
                out
            }
            Action::Tokens(t) => t.iter().map(|&x| x as f32).collect(),
        }
    }
}

pub(super) fn validate_codebooks(raw: u32, weights: &[f64; MAX_AUDIO_CODEBOOKS]) -> FfiResult<(usize, Vec<f64>)> {
    let n = raw as usize;
    if n == 0 || n > MAX_AUDIO_CODEBOOKS {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("num_codebooks must be in 1..={MAX_AUDIO_CODEBOOKS}, got {n}"),
        ));
    }
    Ok((n, weights[..n].to_vec()))
}

// ============================================================================
// Fixed-Layout C99 POD Structs (Zero Uninitialized Padding)
// ============================================================================

/// C99 POD stats returned by `SynopRlWorldUpdateFn` (`40` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlWorldModelUpdateStats {
    pub dynamics_kl: f64,
    pub recon_loss: f64,
    pub reward_loss: f64,
    pub continue_loss: f64,
    pub grad_norm: f64,
}

/// C99 POD configuration for `EnvPpoTrainer` (`88` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlEnvPpoConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub gamma: f64,
    pub gae_lambda: f64,
    pub clip_range: f64,
    pub vf_coef: f64,
    pub entropy_coef: f64,
    pub seed: u64,
    pub num_envs: u32,
    pub obs_dim: u32,
    pub action_dim: u32,
    pub rollout_steps: u32,
    pub ppo_epochs: u32,
    pub is_discrete: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD configuration for `SacTrainer` (`104` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlSacConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub gamma: f64,
    pub tau: f64,
    pub initial_alpha: f64,
    pub target_entropy: f64,
    pub alpha_lr: f64,
    pub per_alpha: f64,
    pub per_beta: f64,
    pub seed: u64,
    pub obs_dim: u32,
    pub action_dim: u32,
    pub batch_size: u32,
    pub learning_starts: u32,
    pub replay_capacity: u32,
    pub auto_alpha: u8,
    pub use_prioritized_replay: u8,
    pub _pad0: [u8; 2],
}

/// C99 POD configuration for `DqnTrainer` (`112` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlDqnConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub gamma: f64,
    pub target_tau: f64,
    pub huber_delta: f64,
    pub eps_start: f64,
    pub eps_end: f64,
    pub per_alpha: f64,
    pub per_beta: f64,
    pub seed: u64,
    pub obs_dim: u32,
    pub num_actions: u32,
    pub batch_size: u32,
    pub learning_starts: u32,
    pub target_update_every: u32,
    pub eps_decay_steps: u32,
    pub replay_capacity: u32,
    pub use_prioritized_replay: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD configuration for `DreamerTrainer` (`96` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlDreamerConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub world_model_lr: f64,
    pub gamma: f64,
    pub gae_lambda: f64,
    pub per_alpha: f64,
    pub per_beta: f64,
    pub seed: u64,
    pub obs_dim: u32,
    pub action_dim: u32,
    pub latent_dim: u32,
    pub batch_size: u32,
    pub learning_starts: u32,
    pub imagination_horizon: u32,
    pub replay_capacity: u32,
    pub use_prioritized_replay: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD configuration for `FlowGrpoTrainer` (`80` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlFlowGrpoConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub clip_low: f64,
    pub clip_high: f64,
    pub kl_beta: f64,
    pub video_early_step_boost: f32,
    pub group_size: u32,
    pub ppo_epochs: u32,
    pub kl_kind: u32,
    pub advantage_kind: u32,
    pub max_steps: u32,
    pub max_sample_len: u32,
    pub weight_sync_every: u32,
    pub use_cached_ref: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD configuration for `DiffusionDpoTrainer` (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlDiffusionDpoConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub beta: f64,
}

/// C99 POD configuration for `ReflTrainer` (`40` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlReflConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub reward_scale: f64,
    pub anchor_weight: f64,
    pub trunc_backprop_steps: u32,
    pub _pad0: [u8; 4],
}

/// C99 POD configuration for `VideoGrpoTrainer` (`96` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlVideoGrpoConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub clip_low: f64,
    pub clip_high: f64,
    pub kl_beta: f64,
    pub temporal_smoothness_penalty: f64,
    pub flicker_penalty: f64,
    pub early_chunk_weight: f32,
    pub group_size: u32,
    pub ppo_epochs: u32,
    pub kl_kind: u32,
    pub advantage_kind: u32,
    pub max_chunks: u32,
    pub max_frames: u32,
    pub frame_latent_dim: u32,
    pub weight_sync_every: u32,
    pub use_cached_ref: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD configuration for `SelfForcingVideoTrainer` (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlSelfForcingConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub fake_score_lr: f64,
    pub boundary_continuity_weight: f64,
    pub fake_score_steps_per_gen_step: u32,
    pub grad_horizon_chunks: u32,
    pub weight_sync_every: u32,
    pub normalize_dmd_grad: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD configuration for `AudioLmGrpoTrainer` (`176` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlAudioLmGrpoConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub clip_low: f64,
    pub clip_high: f64,
    pub kl_beta: f64,
    pub text_weight: f64,
    pub alignment_penalty_weight: f64,
    pub min_frames_per_tok: f64,
    pub max_frames_per_tok: f64,
    pub codebook_weights: [f64; MAX_AUDIO_CODEBOOKS],
    pub num_codebooks: u32,
    pub group_size: u32,
    pub ppo_epochs: u32,
    pub kl_kind: u32,
    pub advantage_kind: u32,
    pub max_text_len: u32,
    pub max_audio_frames: u32,
    pub weight_sync_every: u32,
    pub use_cached_ref: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD configuration for `AudioLmDpoTrainer` (`128` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlAudioLmDpoConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub beta: f64,
    pub label_smoothing: f64,
    pub simpo_gamma: f64,
    pub text_weight: f64,
    pub codebook_weights: [f64; MAX_AUDIO_CODEBOOKS],
    pub dpo_kind: u32,
    pub num_codebooks: u32,
    pub length_normalize: u8,
    pub use_cached_ref: u8,
    pub _pad0: [u8; 6],
}

/// C99 POD configuration for `AudioLmOpdTrainer` (`144` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlAudioLmOpdConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub text_weight: f64,
    pub acoustic_anchor_weight: f64,
    pub jsd_beta: f64,
    pub skew_alpha: f64,
    pub codebook_weights: [f64; MAX_AUDIO_CODEBOOKS],
    pub mode: u32,
    pub opd_kind: u32,
    pub num_codebooks: u32,
    pub group_size: u32,
    pub max_text_len: u32,
    pub max_audio_frames: u32,
    pub weight_sync_every: u32,
    pub _pad0: u32,
}

/// C99 POD configuration for `DmdTrainer` (`56` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlDmdConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub fake_score_lr: f64,
    pub gan_weight: f64,
    pub regression_anchor_weight: f64,
    pub fake_score_steps_per_gen_step: u32,
    pub weight_sync_every: u32,
    pub normalize_dmd_grad: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD configuration for `ScmTrainer` (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlScmConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub huber_c: f64,
    pub tangent_warmup_steps: u32,
    pub _pad0: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopRlWorldModelUpdateStats>() == 40);
    assert!(core::mem::size_of::<SynopRlEnvPpoConfig>() == 88);
    assert!(core::mem::size_of::<SynopRlSacConfig>() == 104);
    assert!(core::mem::size_of::<SynopRlDqnConfig>() == 112);
    assert!(core::mem::size_of::<SynopRlDreamerConfig>() == 96);
    assert!(core::mem::size_of::<SynopRlFlowGrpoConfig>() == 80);
    assert!(core::mem::size_of::<SynopRlDiffusionDpoConfig>() == 24);
    assert!(core::mem::size_of::<SynopRlReflConfig>() == 40);
    assert!(core::mem::size_of::<SynopRlVideoGrpoConfig>() == 96);
    assert!(core::mem::size_of::<SynopRlSelfForcingConfig>() == 48);
    assert!(core::mem::size_of::<SynopRlAudioLmGrpoConfig>() == 176);
    assert!(core::mem::size_of::<SynopRlAudioLmDpoConfig>() == 128);
    assert!(core::mem::size_of::<SynopRlAudioLmOpdConfig>() == 144);
    assert!(core::mem::size_of::<SynopRlDmdConfig>() == 56);
    assert!(core::mem::size_of::<SynopRlScmConfig>() == 32);
};

