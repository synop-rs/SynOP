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

use core::ffi::c_void;
use core::ptr::NonNull;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use synop_framework::rl::{
    Action, ActionSpace, ActorCriticAction, ActorCriticEval, AudioLmDpoConfig, AudioLmDpoTrainer,
    AudioLmGrpoConfig, AudioLmGrpoTrainer, AudioLmOpdConfig, AudioLmOpdMode, AudioLmOpdTrainer,
    AudioLmRollout, CachedRefPolicy, ControlActorCritic, DenoisingTrajectory, DifferentiableReward,
    DiffusionDpoConfig, DiffusionDpoTrainer, DmdBatchItem, DmdConfig, DmdTrainer, DpoLossKind,
    DqnAgentBackend, DqnConfig, DqnTrainer, DreamerConfig, DreamerTrainer, Env, EnvPpoConfig,
    EnvPpoTrainer, EnvStep, EnvTransition, FlowGrpoConfig, FlowGrpoTrainer, FnReward,
    GeneratorBackend, GrpoAdvantageKind, NoOpWeightSync, ObservationSpace, OpdDivergenceKind,
    PolicyBackend, PreferencePair, PrioritizedReplayBuffer, ReferencePolicy, ReflConfig,
    ReflTrainer, ReplayBatch, ReplayBuffer, RewardFn, RewardOutcome, RolloutBackend, RolloutPrompt,
    RolloutSample, SacActorSample, SacAgentBackend, SacConfig, SacTrainer, ScmBatchItem, ScmConfig,
    ScmTrainer, ScoreCriticBackend, SelfForcingConfig, SelfForcingVideoItem,
    SelfForcingVideoTrainer, SyncVecEnv, TeacherPolicy, UniformReplayBuffer, VideoGrpoConfig,
    VideoGrpoTrainer, VideoTrajectory, WorldImaginationRollout, WorldModelBackend,
    WorldModelUpdateStats,
};
use synop_framework::{FrameworkError, FrameworkResult};

use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, FfiResult, SynopStatus,
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SYNOP_OK,
};
use crate::rl::{
    build_prompts_from_flat, cb_status_to_framework_err, checked_sum_lens, make_train_config,
    map_rl_err, parse_kl_kind, step_summary_to_pod, CxxCallbackOwner, CxxEnv, SynopRlApplyStepFn,
    SynopRlDropFn, SynopRlEnvResetFn, SynopRlEnvStepFn, SynopRlStepSummary, SYNOP_RL_DPO_CDPO,
    SYNOP_RL_DPO_IPO, SYNOP_RL_DPO_SIGMOID, SYNOP_RL_DPO_SIMPO, SYNOP_RL_GRPO_ADV_DR_GRPO,
    SYNOP_RL_GRPO_ADV_RLOO, SYNOP_RL_GRPO_ADV_STANDARD, SYNOP_RL_OPD_FORWARD_KL, SYNOP_RL_OPD_JSD,
    SYNOP_RL_OPD_REVERSE_KL, SYNOP_RL_OPD_SKEW_KL,
};

// ============================================================================
// Constants & Internal Helpers
// ============================================================================

pub const SYNOP_RL_AUDIO_OPD_SPEECH_TO_SPEECH: u32 = 0;
pub const SYNOP_RL_AUDIO_OPD_TEXT_TO_AUDIO: u32 = 1;

const MAX_AUDIO_CODEBOOKS: usize = 8;
const DEFAULT_MAX_STEPS: usize = 64;
const DEFAULT_MAX_SAMPLE_LEN: usize = 4096;
const DEFAULT_MAX_CHUNKS: usize = 32;
const DEFAULT_MAX_FRAMES: usize = 64;
const DEFAULT_FRAME_LATENT_DIM: usize = 16;
const DEFAULT_MAX_TEXT_LEN: usize = 256;
const DEFAULT_MAX_AUDIO_FRAMES: usize = 256;
const HARD_CAP: usize = 1_048_576;

#[inline]
fn require_cb<T>(cb: Option<T>, name: &str) -> FfiResult<T> {
    cb.ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null callback: {name}")))
}

#[inline]
fn resolve_cap(raw: u32, default_val: usize, name: &str) -> FfiResult<usize> {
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
fn parse_advantage_kind(kind: u32) -> FfiResult<GrpoAdvantageKind> {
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
fn parse_dpo_kind(kind: u32, label_smoothing: f64, simpo_gamma: f64) -> FfiResult<DpoLossKind> {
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
fn parse_opd_kind(kind: u32, jsd_beta: f64, skew_alpha: f64) -> FfiResult<OpdDivergenceKind> {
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
fn optional_f32_slice<'a>(ptr: *const f32, len: usize, name: &str) -> FfiResult<Option<&'a [f32]>> {
    if ptr.is_null() {
        Ok(None)
    } else {
        Ok(Some(require_slice(ptr, len, name)?))
    }
}

fn build_cond_prompts_from_flat(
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

fn flatten_vecs_f32(vecs: &[Vec<f32>]) -> (Vec<f32>, Vec<usize>) {
    let total: usize = vecs.iter().map(Vec::len).sum();
    let mut flat = Vec::with_capacity(total);
    let mut lens = Vec::with_capacity(vecs.len());
    for v in vecs {
        lens.push(v.len());
        flat.extend_from_slice(v);
    }
    (flat, lens)
}

fn action_to_stride_vec(action: &Action, is_discrete: bool, action_dim: usize) -> Vec<f32> {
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

fn validate_codebooks(raw: u32, weights: &[f64; MAX_AUDIO_CODEBOOKS]) -> FfiResult<(usize, Vec<f64>)> {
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

// ============================================================================
// Pure C99 Callback Typedefs
// ============================================================================

/// Control/World actor-critic action selection callback (`EnvPpoTrainer` & `DreamerTrainer::act_real`).
pub type SynopRlControlActFn = unsafe extern "C" fn(
    obs: *const f32,
    obs_dim: usize,
    user_data: *mut c_void,
    out_action: *mut f32,
    action_dim: usize,
    out_log_prob: *mut f32,
    out_value: *mut f32,
) -> SynopStatus;

/// Control critic scalar value evaluation callback (`EnvPpoTrainer`).
pub type SynopRlControlValueFn = unsafe extern "C" fn(
    obs: *const f32,
    obs_dim: usize,
    user_data: *mut c_void,
    out_value: *mut f32,
) -> SynopStatus;

/// Control `(obs, action)` policy & critic evaluation callback (`EnvPpoTrainer`).
pub type SynopRlControlEvalFn = unsafe extern "C" fn(
    obs: *const f32,
    obs_dim: usize,
    action: *const f32,
    action_dim: usize,
    user_data: *mut c_void,
    out_log_prob: *mut f32,
    out_value: *mut f32,
    out_entropy: *mut f32,
) -> SynopStatus;

/// Control actor-critic PPO update callback (`EnvPpoTrainer`).
pub type SynopRlControlUpdateFn = unsafe extern "C" fn(
    obs_flat: *const f32,
    obs_dim: usize,
    actions_flat: *const f32,
    action_stride: usize,
    log_prob_grads: *const f32,
    returns: *const f32,
    count: usize,
    vf_coef: f64,
    learning_rate: f64,
    has_max_grad_norm: bool,
    max_grad_norm: f64,
    user_data: *mut c_void,
    out_grad_norm: *mut f64,
    inout_weight_generation: *mut u64,
) -> SynopStatus;

/// SAC stochastic/deterministic continuous actor sample callback.
pub type SynopRlSacSampleFn = unsafe extern "C" fn(
    obs: *const f32,
    obs_dim: usize,
    deterministic: bool,
    user_data: *mut c_void,
    out_action: *mut f32,
    action_dim: usize,
    out_log_prob: *mut f32,
) -> SynopStatus;

/// SAC twin Q-network evaluation callback (online & target).
pub type SynopRlSacEvalQFn = unsafe extern "C" fn(
    obs: *const f32,
    obs_dim: usize,
    action: *const f32,
    action_dim: usize,
    user_data: *mut c_void,
    out_q1: *mut f32,
    out_q2: *mut f32,
) -> SynopStatus;

/// SAC twin critic batch update callback.
pub type SynopRlSacUpdateCriticsFn = unsafe extern "C" fn(
    obs_flat: *const f32,
    obs_dim: usize,
    actions_flat: *const f32,
    action_dim: usize,
    targets: *const f32,
    is_weights: *const f32,
    count: usize,
    learning_rate: f64,
    user_data: *mut c_void,
    out_grad_norm: *mut f64,
    inout_weight_generation: *mut u64,
) -> SynopStatus;

/// SAC actor batch update callback.
pub type SynopRlSacUpdateActorFn = unsafe extern "C" fn(
    obs_flat: *const f32,
    obs_dim: usize,
    count: usize,
    alpha: f64,
    learning_rate: f64,
    user_data: *mut c_void,
    out_grad_norm: *mut f64,
    inout_weight_generation: *mut u64,
) -> SynopStatus;

/// Shared Polyak / hard target network synchronization callback (`SacTrainer` & `DqnTrainer`).
pub type SynopRlSoftTargetUpdateFn =
    unsafe extern "C" fn(tau: f64, user_data: *mut c_void) -> SynopStatus;

/// Discrete DQN Q-values evaluation callback (online & target).
pub type SynopRlDqnQValuesFn = unsafe extern "C" fn(
    obs: *const f32,
    obs_dim: usize,
    user_data: *mut c_void,
    out_q_values: *mut f32,
    num_actions: usize,
) -> SynopStatus;

/// Discrete DQN Q-network Huber update callback.
pub type SynopRlDqnUpdateFn = unsafe extern "C" fn(
    obs_flat: *const f32,
    obs_dim: usize,
    actions: *const u32,
    targets: *const f32,
    is_weights: *const f32,
    count: usize,
    huber_delta: f64,
    learning_rate: f64,
    user_data: *mut c_void,
    out_grad_norm: *mut f64,
    inout_weight_generation: *mut u64,
) -> SynopStatus;

/// Dreamer world-model dynamics/decoder/reward/continue update callback.
pub type SynopRlWorldUpdateFn = unsafe extern "C" fn(
    obs_flat: *const f32,
    obs_dim: usize,
    actions_flat: *const f32,
    action_dim: usize,
    rewards: *const f32,
    next_obs_flat: *const f32,
    terminated: *const u8,
    count: usize,
    learning_rate: f64,
    user_data: *mut c_void,
    out_stats: *mut SynopRlWorldModelUpdateStats,
) -> SynopStatus;

/// Dreamer latent imagination rollout callback (`batch_size * horizon`).
pub type SynopRlWorldImagineFn = unsafe extern "C" fn(
    start_obs_flat: *const f32,
    batch_size: usize,
    obs_dim: usize,
    horizon: usize,
    latent_dim: usize,
    action_dim: usize,
    user_data: *mut c_void,
    out_latents_flat: *mut f32,
    out_actions_flat: *mut f32,
    out_rewards_flat: *mut f32,
    out_continues_flat: *mut f32,
    out_values_flat: *mut f32,
    out_log_probs_flat: *mut f32,
) -> SynopStatus;

/// Dreamer imagined actor-critic update callback.
pub type SynopRlWorldUpdateAcFn = unsafe extern "C" fn(
    latents_flat: *const f32,
    lambda_returns_flat: *const f32,
    advantages_flat: *const f32,
    batch_size: usize,
    horizon: usize,
    latent_dim: usize,
    learning_rate: f64,
    user_data: *mut c_void,
    out_actor_loss: *mut f64,
    out_critic_loss: *mut f64,
    out_grad_norm: *mut f64,
    inout_weight_generation: *mut u64,
) -> SynopStatus;

/// Denoising policy/ref log-prob or velocity/noise prediction callback (`FlowGrpo`, `DiffusionDpo`, `Refl`).
pub type SynopRlDenoisingVecFn = unsafe extern "C" fn(
    sample_id: u64,
    group_id: u64,
    timesteps: *const f32,
    num_steps: usize,
    step_log_probs: *const f32,
    final_sample: *const f32,
    sample_len: usize,
    prompt_embedding: *const f32,
    cond_len: usize,
    user_data: *mut c_void,
    out_values: *mut f32,
    out_len: usize,
) -> SynopStatus;

/// Denoising trajectory rollout generator callback (`FlowGrpoTrainer`).
pub type SynopRlDenoisingRolloutFn = unsafe extern "C" fn(
    prompt_id: u64,
    conditioning: *const f32,
    cond_len: usize,
    group_member_idx: usize,
    user_data: *mut c_void,
    out_latent_shape: *mut usize,
    out_timesteps: *mut f32,
    out_step_log_probs: *mut f32,
    out_step_ref_log_probs: *mut f32,
    max_steps: usize,
    out_num_steps: *mut usize,
    out_has_ref_log_probs: *mut bool,
    out_final_sample: *mut f32,
    max_sample_len: usize,
    out_sample_len: *mut usize,
) -> SynopStatus;

/// Denoising trajectory scalar reward callback (`FlowGrpoTrainer`).
pub type SynopRlDenoisingRewardFn = unsafe extern "C" fn(
    sample_id: u64,
    group_id: u64,
    final_sample: *const f32,
    sample_len: usize,
    prompt_embedding: *const f32,
    cond_len: usize,
    user_data: *mut c_void,
    out_score: *mut f32,
) -> SynopStatus;

/// Differentiable reward + gradient callback (`ReflTrainer`).
pub type SynopRlDiffRewardFn = unsafe extern "C" fn(
    pred: *const f32,
    pred_len: usize,
    final_sample: *const f32,
    sample_len: usize,
    prompt_embedding: *const f32,
    cond_len: usize,
    user_data: *mut c_void,
    out_reward: *mut f32,
    out_grad: *mut f32,
) -> SynopStatus;

/// Video trajectory rollout generator callback (`VideoGrpoTrainer`).
pub type SynopRlVideoRolloutFn = unsafe extern "C" fn(
    prompt_id: u64,
    conditioning: *const f32,
    cond_len: usize,
    group_member_idx: usize,
    user_data: *mut c_void,
    out_latent_shape: *mut usize,
    out_chunk_log_probs: *mut f32,
    out_chunk_ref_log_probs: *mut f32,
    max_chunks: usize,
    out_num_chunks: *mut usize,
    out_has_ref_log_probs: *mut bool,
    out_frame_latents_flat: *mut f32,
    max_frames: usize,
    frame_latent_dim: usize,
    out_num_frames: *mut usize,
    out_fps: *mut f32,
) -> SynopStatus;

/// Video policy/ref chunk log-prob callback (`VideoGrpoTrainer`).
pub type SynopRlVideoVecFn = unsafe extern "C" fn(
    sample_id: u64,
    group_id: u64,
    chunk_log_probs: *const f32,
    num_chunks: usize,
    frame_latents_flat: *const f32,
    num_frames: usize,
    frame_latent_dim: usize,
    conditioning: *const f32,
    cond_len: usize,
    user_data: *mut c_void,
    out_values: *mut f32,
    out_len: usize,
) -> SynopStatus;

/// Video trajectory scalar reward callback (`VideoGrpoTrainer`).
pub type SynopRlVideoRewardFn = unsafe extern "C" fn(
    sample_id: u64,
    group_id: u64,
    frame_latents_flat: *const f32,
    num_frames: usize,
    frame_latent_dim: usize,
    conditioning: *const f32,
    cond_len: usize,
    fps: f32,
    user_data: *mut c_void,
    out_score: *mut f32,
) -> SynopStatus;

/// Audio LM multi-codebook RVQ rollout generator callback (`AudioLmGrpoTrainer`, `AudioLmOpdTrainer`).
pub type SynopRlAudioLmRolloutFn = unsafe extern "C" fn(
    prompt_id: u64,
    prompt_tokens: *const u32,
    prompt_len: usize,
    group_member_idx: usize,
    user_data: *mut c_void,
    out_text_ids: *mut u32,
    out_text_old_lps: *mut f32,
    out_text_ref_lps: *mut f32,
    max_text_len: usize,
    out_text_len: *mut usize,
    out_cb_tokens_flat: *mut u32,
    out_cb_old_lps_flat: *mut f32,
    out_cb_ref_lps_flat: *mut f32,
    num_codebooks: usize,
    max_audio_frames: usize,
    out_audio_frames: *mut usize,
    out_has_ref_log_probs: *mut bool,
    out_sample_rate_hz: *mut u32,
    out_frame_rate_hz: *mut f32,
) -> SynopStatus;

/// Audio LM policy/ref/teacher log-prob callback (`AudioLmGrpo`, `AudioLmDpo`, `AudioLmOpd`).
pub type SynopRlAudioLmVecFn = unsafe extern "C" fn(
    sample_id: u64,
    group_id: u64,
    text_ids: *const u32,
    text_len: usize,
    cb_tokens_flat: *const u32,
    num_codebooks: usize,
    audio_frames: usize,
    user_data: *mut c_void,
    out_values: *mut f32,
    out_len: usize,
) -> SynopStatus;

/// Audio LM scalar reward callback (`AudioLmGrpoTrainer`).
pub type SynopRlAudioLmRewardFn = unsafe extern "C" fn(
    sample_id: u64,
    group_id: u64,
    text_ids: *const u32,
    text_len: usize,
    cb_tokens_flat: *const u32,
    num_codebooks: usize,
    audio_frames: usize,
    sample_rate_hz: u32,
    frame_rate_hz: f32,
    user_data: *mut c_void,
    out_score: *mut f32,
) -> SynopStatus;

/// Student generator / real-score / fake-score forward callback (`Dmd`, `SelfForcing`, `Scm`).
pub type SynopRlGeneratorFn = unsafe extern "C" fn(
    input: *const f32,
    latent_dim: usize,
    conditioning: *const f32,
    cond_dim: usize,
    timestep: f32,
    user_data: *mut c_void,
    out_sample: *mut f32,
    out_len: usize,
) -> SynopStatus;

/// Student generator optimization step callback (`Dmd`, `SelfForcing`, `Scm`).
pub type SynopRlGeneratorApplyStepFn = unsafe extern "C" fn(
    noise_flat: *const f32,
    noise_lens: *const usize,
    conds_flat: *const f32,
    cond_lens: *const usize,
    timesteps: *const f32,
    output_grads_flat: *const f32,
    grad_lens: *const usize,
    batch_size: usize,
    learning_rate: f64,
    has_max_grad_norm: bool,
    max_grad_norm: f64,
    user_data: *mut c_void,
    out_grad_norm: *mut f64,
    inout_weight_generation: *mut u64,
) -> SynopStatus;

/// Fake-score critic denoising update callback (`Dmd`, `SelfForcing`).
pub type SynopRlScoreCriticUpdateFn = unsafe extern "C" fn(
    noisy_flat: *const f32,
    noisy_lens: *const usize,
    conds_flat: *const f32,
    cond_lens: *const usize,
    timesteps: *const f32,
    targets_flat: *const f32,
    batch_size: usize,
    learning_rate: f64,
    user_data: *mut c_void,
    out_grad_norm: *mut f64,
) -> SynopStatus;

/// Optional DMD2 GAN discriminator logit callback (`DmdTrainer`).
pub type SynopRlGanLogitFn = unsafe extern "C" fn(
    noisy_x: *const f32,
    latent_dim: usize,
    conditioning: *const f32,
    cond_dim: usize,
    timestep: f32,
    user_data: *mut c_void,
    out_logit: *mut f32,
) -> SynopStatus;

/// Optional DMD2 GAN discriminator update callback (`DmdTrainer`).
pub type SynopRlGanUpdateFn = unsafe extern "C" fn(
    real_noisy_flat: *const f32,
    fake_noisy_flat: *const f32,
    latent_lens: *const usize,
    conds_flat: *const f32,
    cond_lens: *const usize,
    timesteps: *const f32,
    batch_size: usize,
    learning_rate: f64,
    user_data: *mut c_void,
    out_grad_norm: *mut f64,
) -> SynopStatus;

// ============================================================================
// Callback-Bridged Backend Implementations
// ============================================================================

enum CxxReplayBuffer {
    Uniform(UniformReplayBuffer),
    Prioritized(PrioritizedReplayBuffer),
}

impl CxxReplayBuffer {
    fn from_params(
        capacity: u32,
        use_per: u8,
        per_alpha: f64,
        per_beta: f64,
        seed: u64,
    ) -> FfiResult<Self> {
        let cap = if capacity == 0 { 1024 } else { capacity as usize };
        if use_per != 0 {
            let per = PrioritizedReplayBuffer::new(cap, per_alpha, per_beta, seed)
                .map_err(map_rl_err)?;
            Ok(Self::Prioritized(per))
        } else {
            let uni = UniformReplayBuffer::new(cap, seed).map_err(map_rl_err)?;
            Ok(Self::Uniform(uni))
        }
    }
}

impl ReplayBuffer for CxxReplayBuffer {
    fn capacity(&self) -> usize {
        match self {
            Self::Uniform(b) => b.capacity(),
            Self::Prioritized(b) => b.capacity(),
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Uniform(b) => b.len(),
            Self::Prioritized(b) => b.len(),
        }
    }
    fn push(&mut self, transition: EnvTransition) {
        match self {
            Self::Uniform(b) => b.push(transition),
            Self::Prioritized(b) => b.push(transition),
        }
    }
    fn sample(&mut self, batch_size: usize) -> FrameworkResult<ReplayBatch> {
        match self {
            Self::Uniform(b) => b.sample(batch_size),
            Self::Prioritized(b) => b.sample(batch_size),
        }
    }
    fn update_priorities(&mut self, indices: &[usize], td_errors: &[f32]) -> FrameworkResult<()> {
        match self {
            Self::Uniform(b) => b.update_priorities(indices, td_errors),
            Self::Prioritized(b) => b.update_priorities(indices, td_errors),
        }
    }
}

/// Environment bridge supporting discrete action spaces (for `DqnTrainer` and discrete `EnvPpoTrainer`).
struct CxxDiscreteEnv {
    env_idx: usize,
    obs_dim: usize,
    num_actions: usize,
    reset_fn: SynopRlEnvResetFn,
    step_fn: SynopRlEnvStepFn,
    owner: Arc<CxxCallbackOwner>,
}

impl Env for CxxDiscreteEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(self.obs_dim)
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(self.num_actions)
    }

    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        let mut obs = vec![0.0f32; self.obs_dim];
        let (has_seed, seed_val) = match seed {
            Some(s) => (true, s),
            None => (false, 0),
        };
        // SAFETY: `obs` has length `obs_dim`; `reset_fn` obeys `SynopRlEnvResetFn`.
        let st = unsafe {
            (self.reset_fn)(
                self.env_idx,
                has_seed,
                seed_val,
                self.owner.ptr(),
                obs.as_mut_ptr(),
                self.obs_dim,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, "CxxDiscreteEnv::reset"));
        }
        Ok(obs)
    }

    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let idx = action.as_discrete().ok_or_else(|| {
            FrameworkError::InvalidConfig("CxxDiscreteEnv requires Action::Discrete".to_owned())
        })?;
        let act_f32 = [idx as f32];
        let mut obs = vec![0.0f32; self.obs_dim];
        let mut reward = 0.0f32;
        let mut terminated = false;
        let mut truncated = false;
        // SAFETY: `act_f32` has 1 element, `obs` has `obs_dim` elements, out pointers are valid.
        let st = unsafe {
            (self.step_fn)(
                self.env_idx,
                act_f32.as_ptr(),
                1,
                self.owner.ptr(),
                obs.as_mut_ptr(),
                self.obs_dim,
                &mut reward,
                &mut terminated,
                &mut truncated,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, "CxxDiscreteEnv::step"));
        }
        Ok(EnvStep {
            obs,
            reward,
            terminated,
            truncated,
            info: Default::default(),
        })
    }
}

struct CxxControlActorCritic {
    obs_dim: usize,
    action_dim: usize,
    is_discrete: bool,
    act_fn: SynopRlControlActFn,
    value_fn: SynopRlControlValueFn,
    eval_fn: SynopRlControlEvalFn,
    update_fn: SynopRlControlUpdateFn,
    owner: Arc<CxxCallbackOwner>,
    weight_gen: u64,
}

impl ControlActorCritic for CxxControlActorCritic {
    fn act(&mut self, obs: &[f32]) -> FrameworkResult<ActorCriticAction> {
        let stride = if self.is_discrete { 1 } else { self.action_dim };
        let mut act_buf = vec![0.0f32; stride];
        let mut log_prob = 0.0f32;
        let mut value = 0.0f32;
        // SAFETY: `obs` and `act_buf` are valid for their lengths and out ptrs are live.
        let st = unsafe {
            (self.act_fn)(
                obs.as_ptr(),
                obs.len(),
                self.owner.ptr(),
                act_buf.as_mut_ptr(),
                stride,
                &mut log_prob,
                &mut value,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, "CxxControlActorCritic::act"));
        }
        let action = if self.is_discrete {
            let idx = (act_buf[0].max(0.0) as usize).min(self.action_dim.saturating_sub(1));
            Action::Discrete(idx)
        } else {
            Action::Continuous(act_buf)
        };
        Ok(ActorCriticAction {
            action,
            log_prob,
            value,
        })
    }

    fn value(&self, obs: &[f32]) -> FrameworkResult<f32> {
        let mut val = 0.0f32;
        // SAFETY: `obs` and `&mut val` are valid for the duration of the call.
        let st = unsafe { (self.value_fn)(obs.as_ptr(), obs.len(), self.owner.ptr(), &mut val) };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxControlActorCritic::value",
            ));
        }
        Ok(val)
    }

    fn evaluate(&self, obs: &[f32], action: &Action) -> FrameworkResult<ActorCriticEval> {
        let act_vec = action_to_stride_vec(action, self.is_discrete, self.action_dim);
        let mut lp = 0.0f32;
        let mut val = 0.0f32;
        let mut ent = 0.0f32;
        // SAFETY: `obs`, `act_vec`, and out pointers are valid for the call.
        let st = unsafe {
            (self.eval_fn)(
                obs.as_ptr(),
                obs.len(),
                act_vec.as_ptr(),
                act_vec.len(),
                self.owner.ptr(),
                &mut lp,
                &mut val,
                &mut ent,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxControlActorCritic::evaluate",
            ));
        }
        Ok(ActorCriticEval {
            log_prob: lp,
            value: val,
            entropy: ent,
        })
    }

    fn update(
        &mut self,
        transitions: &[EnvTransition],
        log_prob_grads: &[f32],
        returns: &[f32],
        vf_coef: f64,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let count = transitions.len();
        let action_stride = if self.is_discrete { 1 } else { self.action_dim };
        let mut obs_flat = Vec::with_capacity(count * self.obs_dim);
        let mut act_flat = Vec::with_capacity(count * action_stride);
        for tr in transitions {
            obs_flat.extend_from_slice(&tr.obs);
            act_flat.extend_from_slice(&action_to_stride_vec(
                &tr.action,
                self.is_discrete,
                self.action_dim,
            ));
        }
        let (has_clip, clip_val) = match max_grad_norm {
            Some(v) => (true, v),
            None => (false, 0.0),
        };
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: All flattened buffers and out pointers are valid for the duration of the call.
        let st = unsafe {
            (self.update_fn)(
                obs_flat.as_ptr(),
                self.obs_dim,
                act_flat.as_ptr(),
                action_stride,
                log_prob_grads.as_ptr(),
                returns.as_ptr(),
                count,
                vf_coef,
                learning_rate,
                has_clip,
                clip_val,
                self.owner.ptr(),
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxControlActorCritic::update",
            ));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

struct CxxSacAgentBackend {
    obs_dim: usize,
    action_dim: usize,
    sample_fn: SynopRlSacSampleFn,
    eval_q_fn: SynopRlSacEvalQFn,
    eval_target_q_fn: SynopRlSacEvalQFn,
    update_critics_fn: SynopRlSacUpdateCriticsFn,
    update_actor_fn: SynopRlSacUpdateActorFn,
    soft_update_fn: SynopRlSoftTargetUpdateFn,
    owner: Arc<CxxCallbackOwner>,
    weight_gen: u64,
}

impl SacAgentBackend for CxxSacAgentBackend {
    fn sample_action(&mut self, obs: &[f32], deterministic: bool) -> FrameworkResult<SacActorSample> {
        let mut act = vec![0.0f32; self.action_dim];
        let mut lp = 0.0f32;
        // SAFETY: `obs`, `act`, and `&mut lp` are valid for the call.
        let st = unsafe {
            (self.sample_fn)(
                obs.as_ptr(),
                obs.len(),
                deterministic,
                self.owner.ptr(),
                act.as_mut_ptr(),
                self.action_dim,
                &mut lp,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::sample_action",
            ));
        }
        Ok(SacActorSample {
            action: act,
            log_prob: lp,
        })
    }

    fn eval_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        let mut q1 = 0.0f32;
        let mut q2 = 0.0f32;
        // SAFETY: `obs`, `action`, and out pointers are valid.
        let st = unsafe {
            (self.eval_q_fn)(
                obs.as_ptr(),
                obs.len(),
                action.as_ptr(),
                action.len(),
                self.owner.ptr(),
                &mut q1,
                &mut q2,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::eval_q_pair",
            ));
        }
        Ok((q1, q2))
    }

    fn eval_target_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        let mut q1 = 0.0f32;
        let mut q2 = 0.0f32;
        // SAFETY: `obs`, `action`, and out pointers are valid.
        let st = unsafe {
            (self.eval_target_q_fn)(
                obs.as_ptr(),
                obs.len(),
                action.as_ptr(),
                action.len(),
                self.owner.ptr(),
                &mut q1,
                &mut q2,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::eval_target_q_pair",
            ));
        }
        Ok((q1, q2))
    }

    fn update_critics(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let count = transitions.len();
        let mut obs_flat = Vec::with_capacity(count * self.obs_dim);
        let mut act_flat = Vec::with_capacity(count * self.action_dim);
        for tr in transitions {
            obs_flat.extend_from_slice(&tr.obs);
            let act = tr.action.as_continuous().ok_or_else(|| {
                FrameworkError::InvalidConfig("SAC requires Continuous actions".to_owned())
            })?;
            act_flat.extend_from_slice(act);
        }
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: All flattened buffers and out pointers are valid for the call.
        let st = unsafe {
            (self.update_critics_fn)(
                obs_flat.as_ptr(),
                self.obs_dim,
                act_flat.as_ptr(),
                self.action_dim,
                targets.as_ptr(),
                is_weights.as_ptr(),
                count,
                learning_rate,
                self.owner.ptr(),
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::update_critics",
            ));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn update_actor(
        &mut self,
        obs_batch: &[Vec<f32>],
        alpha: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let count = obs_batch.len();
        let mut obs_flat = Vec::with_capacity(count * self.obs_dim);
        for o in obs_batch {
            obs_flat.extend_from_slice(o);
        }
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: `obs_flat` and out pointers are valid for the call.
        let st = unsafe {
            (self.update_actor_fn)(
                obs_flat.as_ptr(),
                self.obs_dim,
                count,
                alpha,
                learning_rate,
                self.owner.ptr(),
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::update_actor",
            ));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn soft_update_targets(&mut self, tau: f64) -> FrameworkResult<()> {
        // SAFETY: `soft_update_fn` obeys `SynopRlSoftTargetUpdateFn`.
        let st = unsafe { (self.soft_update_fn)(tau, self.owner.ptr()) };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::soft_update_targets",
            ));
        }
        Ok(())
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

struct CxxDqnAgentBackend {
    obs_dim: usize,
    num_actions: usize,
    q_values_fn: SynopRlDqnQValuesFn,
    target_q_values_fn: SynopRlDqnQValuesFn,
    update_q_fn: SynopRlDqnUpdateFn,
    sync_target_fn: SynopRlSoftTargetUpdateFn,
    owner: Arc<CxxCallbackOwner>,
    weight_gen: u64,
}

impl DqnAgentBackend for CxxDqnAgentBackend {
    fn q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        let mut qs = vec![0.0f32; self.num_actions];
        // SAFETY: `obs` and `qs` are valid for their lengths.
        let st = unsafe {
            (self.q_values_fn)(
                obs.as_ptr(),
                obs.len(),
                self.owner.ptr(),
                qs.as_mut_ptr(),
                self.num_actions,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxDqnAgentBackend::q_values",
            ));
        }
        Ok(qs)
    }

    fn target_q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        let mut qs = vec![0.0f32; self.num_actions];
        // SAFETY: `obs` and `qs` are valid for their lengths.
        let st = unsafe {
            (self.target_q_values_fn)(
                obs.as_ptr(),
                obs.len(),
                self.owner.ptr(),
                qs.as_mut_ptr(),
                self.num_actions,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxDqnAgentBackend::target_q_values",
            ));
        }
        Ok(qs)
    }

    fn update_q_network(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        huber_delta: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let count = transitions.len();
        let mut obs_flat = Vec::with_capacity(count * self.obs_dim);
        let mut actions = Vec::with_capacity(count);
        for tr in transitions {
            obs_flat.extend_from_slice(&tr.obs);
            let a = tr.action.as_discrete().ok_or_else(|| {
                FrameworkError::InvalidConfig("DQN requires Discrete actions".to_owned())
            })?;
            actions.push(a as u32);
        }
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: All slices and out pointers are valid for the call.
        let st = unsafe {
            (self.update_q_fn)(
                obs_flat.as_ptr(),
                self.obs_dim,
                actions.as_ptr(),
                targets.as_ptr(),
                is_weights.as_ptr(),
                count,
                huber_delta,
                learning_rate,
                self.owner.ptr(),
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxDqnAgentBackend::update_q_network",
            ));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn sync_target_network(&mut self, tau: f64) -> FrameworkResult<()> {
        // SAFETY: `sync_target_fn` obeys `SynopRlSoftTargetUpdateFn`.
        let st = unsafe { (self.sync_target_fn)(tau, self.owner.ptr()) };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxDqnAgentBackend::sync_target_network",
            ));
        }
        Ok(())
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

struct CxxWorldModelBackend {
    obs_dim: usize,
    action_dim: usize,
    latent_dim: usize,
    update_wm_fn: SynopRlWorldUpdateFn,
    imagine_fn: SynopRlWorldImagineFn,
    update_ac_fn: SynopRlWorldUpdateAcFn,
    act_real_fn: SynopRlControlActFn,
    owner: Arc<CxxCallbackOwner>,
    weight_gen: u64,
}

impl WorldModelBackend for CxxWorldModelBackend {
    fn update_world_model(
        &mut self,
        transitions: &[EnvTransition],
        learning_rate: f64,
    ) -> FrameworkResult<WorldModelUpdateStats> {
        let count = transitions.len();
        let mut obs_flat = Vec::with_capacity(count * self.obs_dim);
        let mut act_flat = Vec::with_capacity(count * self.action_dim);
        let mut rewards = Vec::with_capacity(count);
        let mut next_obs_flat = Vec::with_capacity(count * self.obs_dim);
        let mut terminated = Vec::with_capacity(count);
        for tr in transitions {
            obs_flat.extend_from_slice(&tr.obs);
            act_flat.extend_from_slice(&action_to_stride_vec(
                &tr.action,
                false,
                self.action_dim,
            ));
            rewards.push(tr.reward);
            next_obs_flat.extend_from_slice(&tr.next_obs);
            terminated.push(u8::from(tr.terminated));
        }
        let mut pod = SynopRlWorldModelUpdateStats::default();
        // SAFETY: All flattened arrays and `&mut pod` are valid for the call.
        let st = unsafe {
            (self.update_wm_fn)(
                obs_flat.as_ptr(),
                self.obs_dim,
                act_flat.as_ptr(),
                self.action_dim,
                rewards.as_ptr(),
                next_obs_flat.as_ptr(),
                terminated.as_ptr(),
                count,
                learning_rate,
                self.owner.ptr(),
                &mut pod,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxWorldModelBackend::update_world_model",
            ));
        }
        Ok(WorldModelUpdateStats {
            dynamics_kl: pod.dynamics_kl,
            recon_loss: pod.recon_loss,
            reward_loss: pod.reward_loss,
            continue_loss: pod.continue_loss,
            grad_norm: pod.grad_norm,
        })
    }

    fn imagine_rollouts(
        &mut self,
        start_obs: &[Vec<f32>],
        horizon: usize,
    ) -> FrameworkResult<Vec<WorldImaginationRollout>> {
        let batch_size = start_obs.len();
        let mut start_flat = Vec::with_capacity(batch_size * self.obs_dim);
        for o in start_obs {
            start_flat.extend_from_slice(o);
        }
        let bh = batch_size * horizon;
        let mut latents_flat = vec![0.0f32; bh * self.latent_dim];
        let mut actions_flat = vec![0.0f32; bh * self.action_dim];
        let mut rewards_flat = vec![0.0f32; bh];
        let mut continues_flat = vec![0.0f32; bh];
        let mut values_flat = vec![0.0f32; bh];
        let mut log_probs_flat = vec![0.0f32; bh];

        // SAFETY: All output buffers are sized to `batch_size * horizon * dim`.
        let st = unsafe {
            (self.imagine_fn)(
                start_flat.as_ptr(),
                batch_size,
                self.obs_dim,
                horizon,
                self.latent_dim,
                self.action_dim,
                self.owner.ptr(),
                latents_flat.as_mut_ptr(),
                actions_flat.as_mut_ptr(),
                rewards_flat.as_mut_ptr(),
                continues_flat.as_mut_ptr(),
                values_flat.as_mut_ptr(),
                log_probs_flat.as_mut_ptr(),
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxWorldModelBackend::imagine_rollouts",
            ));
        }

        let mut out = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let mut latents = Vec::with_capacity(horizon);
            let mut actions = Vec::with_capacity(horizon);
            let base = b * horizon;
            for h in 0..horizon {
                let idx = base + h;
                latents.push(
                    latents_flat[idx * self.latent_dim..(idx + 1) * self.latent_dim].to_vec(),
                );
                actions.push(Action::Continuous(
                    actions_flat[idx * self.action_dim..(idx + 1) * self.action_dim].to_vec(),
                ));
            }
            out.push(WorldImaginationRollout {
                latent_states: latents,
                actions,
                predicted_rewards: rewards_flat[base..base + horizon].to_vec(),
                predicted_continues: continues_flat[base..base + horizon].to_vec(),
                values: values_flat[base..base + horizon].to_vec(),
                log_probs: log_probs_flat[base..base + horizon].to_vec(),
            });
        }
        Ok(out)
    }

    fn update_actor_critic_imagined(
        &mut self,
        imaginations: &[WorldImaginationRollout],
        lambda_returns: &[Vec<f32>],
        advantages: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<(f64, f64, f64)> {
        let batch_size = imaginations.len();
        let horizon = imaginations.first().map_or(0, |im| im.latent_states.len());
        let mut latents_flat = Vec::with_capacity(batch_size * horizon * self.latent_dim);
        let mut rets_flat = Vec::with_capacity(batch_size * horizon);
        let mut advs_flat = Vec::with_capacity(batch_size * horizon);
        for ((im, r), a) in imaginations
            .iter()
            .zip(lambda_returns.iter())
            .zip(advantages.iter())
        {
            for l in &im.latent_states {
                latents_flat.extend_from_slice(l);
            }
            rets_flat.extend_from_slice(r);
            advs_flat.extend_from_slice(a);
        }
        let mut actor_loss = 0.0f64;
        let mut critic_loss = 0.0f64;
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: All flattened arrays and out pointers are valid for the call.
        let st = unsafe {
            (self.update_ac_fn)(
                latents_flat.as_ptr(),
                rets_flat.as_ptr(),
                advs_flat.as_ptr(),
                batch_size,
                horizon,
                self.latent_dim,
                learning_rate,
                self.owner.ptr(),
                &mut actor_loss,
                &mut critic_loss,
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxWorldModelBackend::update_actor_critic_imagined",
            ));
        }
        self.weight_gen = next_gen;
        Ok((actor_loss, critic_loss, grad_norm))
    }

    fn act_real(&mut self, obs: &[f32]) -> FrameworkResult<(Action, f32, f32)> {
        let mut act = vec![0.0f32; self.action_dim];
        let mut lp = 0.0f32;
        let mut val = 0.0f32;
        // SAFETY: `obs`, `act`, and out pointers are valid for the call.
        let st = unsafe {
            (self.act_real_fn)(
                obs.as_ptr(),
                obs.len(),
                self.owner.ptr(),
                act.as_mut_ptr(),
                self.action_dim,
                &mut lp,
                &mut val,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxWorldModelBackend::act_real",
            ));
        }
        Ok((Action::Continuous(act), lp, val))
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

// ============================================================================
// Denoising / Video / AudioLM / Generator / ScoreCritic Bridges
// ============================================================================

#[derive(Clone, Copy)]
enum DenoisingEvalMode {
    StepLogProbs,
    PredVelocity,
}

fn eval_denoising_vec_cb(
    cb: SynopRlDenoisingVecFn,
    user_data: *mut c_void,
    samples: &[RolloutSample],
    mode: DenoisingEvalMode,
    ctx: &str,
) -> FrameworkResult<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(samples.len());
    for s in samples {
        let traj = s.as_denoising().ok_or_else(|| {
            FrameworkError::InvalidConfig(format!("{ctx}: expected DenoisingTrajectory sample"))
        })?;
        let target_len = match mode {
            DenoisingEvalMode::StepLogProbs => traj.step_log_probs.len(),
            DenoisingEvalMode::PredVelocity => traj.pred_velocity_or_eps.len(),
        };
        if target_len == 0 {
            out.push(Vec::new());
            continue;
        }
        let mut buf = vec![0.0f32; target_len];
        // SAFETY: All slice pointers and `buf` are valid for their lengths.
        let st = unsafe {
            cb(
                s.sample_id,
                s.group_id,
                traj.timesteps.as_ptr(),
                traj.timesteps.len(),
                traj.step_log_probs.as_ptr(),
                traj.final_sample.as_ptr(),
                traj.final_sample.len(),
                traj.prompt_embedding.as_ptr(),
                traj.prompt_embedding.len(),
                user_data,
                buf.as_mut_ptr(),
                target_len,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, ctx));
        }
        out.push(buf);
    }
    Ok(out)
}

fn call_apply_step_cb(
    apply_fn: SynopRlApplyStepFn,
    user_data: *mut c_void,
    sample_grad_signals: &[Vec<f32>],
    learning_rate: f64,
    max_grad_norm: Option<f64>,
    weight_gen: &mut u64,
    ctx: &str,
) -> FrameworkResult<f64> {
    let (flat, lens) = flatten_vecs_f32(sample_grad_signals);
    let mut grad_norm = 0.0f64;
    let mut next_gen = weight_gen.saturating_add(1);
    let (has_clip, clip_val) = match max_grad_norm {
        Some(v) => (true, v),
        None => (false, 0.0),
    };
    // SAFETY: `flat`, `lens`, `grad_norm`, and `next_gen` are valid for the call.
    let st = unsafe {
        apply_fn(
            flat.as_ptr(),
            lens.as_ptr(),
            lens.len(),
            learning_rate,
            has_clip,
            clip_val,
            user_data,
            &mut grad_norm,
            &mut next_gen,
        )
    };
    if st != SYNOP_OK {
        return Err(cb_status_to_framework_err(st, ctx));
    }
    if !grad_norm.is_finite() {
        return Err(FrameworkError::NumericalError(format!(
            "{ctx} returned non-finite grad_norm {grad_norm}"
        )));
    }
    *weight_gen = next_gen;
    Ok(grad_norm)
}

struct CxxDenoisingPolicyBackend {
    eval_fn: SynopRlDenoisingVecFn,
    apply_step_fn: SynopRlApplyStepFn,
    mode: DenoisingEvalMode,
    owner: Arc<CxxCallbackOwner>,
    weight_gen: u64,
}

impl PolicyBackend for CxxDenoisingPolicyBackend {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_denoising_vec_cb(
            self.eval_fn,
            self.owner.ptr(),
            samples,
            self.mode,
            "CxxDenoisingPolicyBackend::compute_log_probs",
        )
    }

    fn apply_step(
        &mut self,
        _samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        call_apply_step_cb(
            self.apply_step_fn,
            self.owner.ptr(),
            sample_grad_signals,
            learning_rate,
            max_grad_norm,
            &mut self.weight_gen,
            "CxxDenoisingPolicyBackend::apply_step",
        )
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

struct CxxDenoisingRefPolicy {
    ref_fn: SynopRlDenoisingVecFn,
    owner: Arc<CxxCallbackOwner>,
}

impl ReferencePolicy for CxxDenoisingRefPolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_denoising_vec_cb(
            self.ref_fn,
            self.owner.ptr(),
            samples,
            DenoisingEvalMode::StepLogProbs,
            "CxxDenoisingRefPolicy::ref_log_probs",
        )
    }
}

struct CxxDenoisingRolloutBackend {
    rollout_fn: SynopRlDenoisingRolloutFn,
    max_steps: usize,
    max_sample_len: usize,
    owner: Arc<CxxCallbackOwner>,
    next_sample_id: AtomicU64,
}

impl RolloutBackend for CxxDenoisingRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        if prompts.is_empty() || group_size == 0 {
            return Err(FrameworkError::EmptyBatch(
                "CxxDenoisingRolloutBackend::generate",
            ));
        }
        let mut samples = Vec::with_capacity(prompts.len() * group_size);
        for p in prompts {
            for g in 0..group_size {
                let mut shape = [1usize, 1, 1, 1, 1];
                let mut timesteps = vec![0.0f32; self.max_steps];
                let mut step_lps = vec![0.0f32; self.max_steps];
                let mut step_ref_lps = vec![0.0f32; self.max_steps];
                let mut final_sample = vec![0.0f32; self.max_sample_len];
                let mut out_steps = 0usize;
                let mut has_ref = false;
                let mut out_sample_len = 0usize;
                // SAFETY: All pre-allocated buffers match `max_steps` / `max_sample_len` / 5.
                let st = unsafe {
                    (self.rollout_fn)(
                        p.prompt_id,
                        p.conditioning.as_ptr(),
                        p.conditioning.len(),
                        g,
                        self.owner.ptr(),
                        shape.as_mut_ptr(),
                        timesteps.as_mut_ptr(),
                        step_lps.as_mut_ptr(),
                        step_ref_lps.as_mut_ptr(),
                        self.max_steps,
                        &mut out_steps,
                        &mut has_ref,
                        final_sample.as_mut_ptr(),
                        self.max_sample_len,
                        &mut out_sample_len,
                    )
                };
                if st != SYNOP_OK {
                    return Err(cb_status_to_framework_err(
                        st,
                        "CxxDenoisingRolloutBackend::generate",
                    ));
                }
                if out_steps == 0 || out_steps > self.max_steps {
                    return Err(FrameworkError::RolloutError(format!(
                        "denoising rollout returned invalid num_steps {out_steps} (max {})",
                        self.max_steps
                    )));
                }
                if out_sample_len > self.max_sample_len {
                    return Err(FrameworkError::RolloutError(format!(
                        "denoising rollout returned invalid sample_len {out_sample_len} (max {})",
                        self.max_sample_len
                    )));
                }
                timesteps.truncate(out_steps);
                step_lps.truncate(out_steps);
                final_sample.truncate(out_sample_len);
                let ref_opt = if has_ref {
                    step_ref_lps.truncate(out_steps);
                    Some(step_ref_lps)
                } else {
                    None
                };
                let sid = self.next_sample_id.fetch_add(1, Ordering::Relaxed);
                samples.push(RolloutSample::denoising(
                    sid,
                    p.prompt_id,
                    DenoisingTrajectory {
                        latent_shape: shape,
                        timesteps,
                        step_log_probs: step_lps,
                        step_ref_log_probs: ref_opt,
                        step_weights: None,
                        pred_velocity_or_eps: Vec::new(),
                        ref_velocity_or_eps: None,
                        target_velocity_or_eps: Vec::new(),
                        final_sample,
                        prompt_embedding: p.conditioning.clone(),
                    },
                ));
            }
        }
        Ok(samples)
    }
}

fn make_cxx_denoising_reward_fn(
    name: String,
    cb: SynopRlDenoisingRewardFn,
    owner: Arc<CxxCallbackOwner>,
) -> Arc<dyn RewardFn> {
    Arc::new(FnReward::new(name, move |samples: &[RolloutSample]| {
        let mut outcomes = Vec::with_capacity(samples.len());
        for s in samples {
            let traj = s.as_denoising().ok_or_else(|| {
                FrameworkError::RewardError(
                    "CxxDenoisingRewardFn expected DenoisingTrajectory".to_owned(),
                )
            })?;
            let mut score = 0.0f32;
            // SAFETY: Slice pointers and `&mut score` are valid for the call.
            let st = unsafe {
                cb(
                    s.sample_id,
                    s.group_id,
                    traj.final_sample.as_ptr(),
                    traj.final_sample.len(),
                    traj.prompt_embedding.as_ptr(),
                    traj.prompt_embedding.len(),
                    owner.ptr(),
                    &mut score,
                )
            };
            if st != SYNOP_OK {
                return Err(cb_status_to_framework_err(st, "CxxDenoisingRewardFn::score"));
            }
            outcomes.push(RewardOutcome::scalar(score));
        }
        Ok(outcomes)
    }))
}

struct CxxDiffReward {
    cb: SynopRlDiffRewardFn,
    owner: Arc<CxxCallbackOwner>,
}

impl DifferentiableReward for CxxDiffReward {
    fn score_and_grad(
        &self,
        traj: &DenoisingTrajectory,
        pred: &[f32],
    ) -> FrameworkResult<(f32, Vec<f32>)> {
        let mut reward = 0.0f32;
        let mut grad = vec![0.0f32; pred.len()];
        // SAFETY: All slices, `&mut reward`, and `grad` are valid for their lengths.
        let st = unsafe {
            (self.cb)(
                pred.as_ptr(),
                pred.len(),
                traj.final_sample.as_ptr(),
                traj.final_sample.len(),
                traj.prompt_embedding.as_ptr(),
                traj.prompt_embedding.len(),
                self.owner.ptr(),
                &mut reward,
                grad.as_mut_ptr(),
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxDiffReward::score_and_grad",
            ));
        }
        Ok((reward, grad))
    }
}

fn eval_video_vec_cb(
    cb: SynopRlVideoVecFn,
    user_data: *mut c_void,
    samples: &[RolloutSample],
    ctx: &str,
) -> FrameworkResult<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(samples.len());
    for s in samples {
        let vid = s.as_video().ok_or_else(|| {
            FrameworkError::InvalidConfig(format!("{ctx}: expected VideoTrajectory sample"))
        })?;
        let target_len = vid.chunk_log_probs.len();
        if target_len == 0 {
            out.push(Vec::new());
            continue;
        }
        let num_frames = vid.frame_latents.len();
        let frame_dim = vid.frame_latents.first().map_or(0, Vec::len);
        let mut frames_flat = Vec::with_capacity(num_frames * frame_dim);
        for f in &vid.frame_latents {
            frames_flat.extend_from_slice(f);
        }
        let mut buf = vec![0.0f32; target_len];
        // SAFETY: All slice pointers and `buf` are valid for their lengths.
        let st = unsafe {
            cb(
                s.sample_id,
                s.group_id,
                vid.chunk_log_probs.as_ptr(),
                target_len,
                frames_flat.as_ptr(),
                num_frames,
                frame_dim,
                vid.conditioning.as_ptr(),
                vid.conditioning.len(),
                user_data,
                buf.as_mut_ptr(),
                target_len,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, ctx));
        }
        out.push(buf);
    }
    Ok(out)
}

struct CxxVideoPolicyBackend {
    log_probs_fn: SynopRlVideoVecFn,
    apply_step_fn: SynopRlApplyStepFn,
    owner: Arc<CxxCallbackOwner>,
    weight_gen: u64,
}

impl PolicyBackend for CxxVideoPolicyBackend {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_video_vec_cb(
            self.log_probs_fn,
            self.owner.ptr(),
            samples,
            "CxxVideoPolicyBackend::compute_log_probs",
        )
    }

    fn apply_step(
        &mut self,
        _samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        call_apply_step_cb(
            self.apply_step_fn,
            self.owner.ptr(),
            sample_grad_signals,
            learning_rate,
            max_grad_norm,
            &mut self.weight_gen,
            "CxxVideoPolicyBackend::apply_step",
        )
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

struct CxxVideoRefPolicy {
    ref_fn: SynopRlVideoVecFn,
    owner: Arc<CxxCallbackOwner>,
}

impl ReferencePolicy for CxxVideoRefPolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_video_vec_cb(
            self.ref_fn,
            self.owner.ptr(),
            samples,
            "CxxVideoRefPolicy::ref_log_probs",
        )
    }
}

struct CxxVideoRolloutBackend {
    rollout_fn: SynopRlVideoRolloutFn,
    max_chunks: usize,
    max_frames: usize,
    frame_latent_dim: usize,
    owner: Arc<CxxCallbackOwner>,
    next_sample_id: AtomicU64,
}

impl RolloutBackend for CxxVideoRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        if prompts.is_empty() || group_size == 0 {
            return Err(FrameworkError::EmptyBatch("CxxVideoRolloutBackend::generate"));
        }
        let mut samples = Vec::with_capacity(prompts.len() * group_size);
        for p in prompts {
            for g in 0..group_size {
                let mut shape = [1usize, 1, 1, 1, 1];
                let mut chunk_lps = vec![0.0f32; self.max_chunks];
                let mut chunk_ref_lps = vec![0.0f32; self.max_chunks];
                let mut frames_flat = vec![0.0f32; self.max_frames * self.frame_latent_dim];
                let mut out_chunks = 0usize;
                let mut has_ref = false;
                let mut out_frames = 0usize;
                let mut out_fps = 24.0f32;
                // SAFETY: All pre-allocated buffers match their respective capacities.
                let st = unsafe {
                    (self.rollout_fn)(
                        p.prompt_id,
                        p.conditioning.as_ptr(),
                        p.conditioning.len(),
                        g,
                        self.owner.ptr(),
                        shape.as_mut_ptr(),
                        chunk_lps.as_mut_ptr(),
                        chunk_ref_lps.as_mut_ptr(),
                        self.max_chunks,
                        &mut out_chunks,
                        &mut has_ref,
                        frames_flat.as_mut_ptr(),
                        self.max_frames,
                        self.frame_latent_dim,
                        &mut out_frames,
                        &mut out_fps,
                    )
                };
                if st != SYNOP_OK {
                    return Err(cb_status_to_framework_err(
                        st,
                        "CxxVideoRolloutBackend::generate",
                    ));
                }
                if out_chunks == 0 || out_chunks > self.max_chunks {
                    return Err(FrameworkError::RolloutError(format!(
                        "video rollout returned invalid num_chunks {out_chunks} (max {})",
                        self.max_chunks
                    )));
                }
                if out_frames == 0 || out_frames > self.max_frames {
                    return Err(FrameworkError::RolloutError(format!(
                        "video rollout returned invalid num_frames {out_frames} (max {})",
                        self.max_frames
                    )));
                }
                chunk_lps.truncate(out_chunks);
                let ref_opt = if has_ref {
                    chunk_ref_lps.truncate(out_chunks);
                    Some(chunk_ref_lps)
                } else {
                    None
                };
                let mut frame_latents = Vec::with_capacity(out_frames);
                for f in 0..out_frames {
                    frame_latents.push(
                        frames_flat[f * self.frame_latent_dim..(f + 1) * self.frame_latent_dim]
                            .to_vec(),
                    );
                }
                let per_frame_timesteps: Vec<f32> = (0..out_frames)
                    .map(|f| (f as f32 + 1.0) / (out_frames as f32))
                    .collect();
                let mut chunk_boundaries = Vec::with_capacity(out_chunks + 1);
                for c in 0..=out_chunks {
                    chunk_boundaries.push((c * out_frames) / out_chunks);
                }
                if shape[1] == 0 {
                    shape[1] = out_frames;
                }
                let sid = self.next_sample_id.fetch_add(1, Ordering::Relaxed);
                samples.push(RolloutSample::video(
                    sid,
                    p.prompt_id,
                    VideoTrajectory {
                        latent_shape: shape,
                        per_frame_timesteps,
                        chunk_boundaries,
                        chunk_log_probs: chunk_lps,
                        chunk_ref_log_probs: ref_opt,
                        frame_latents,
                        motion_magnitudes: Vec::new(),
                        conditioning: p.conditioning.clone(),
                        fps: out_fps,
                    },
                ));
            }
        }
        Ok(samples)
    }
}

fn make_cxx_video_reward_fn(
    name: String,
    cb: SynopRlVideoRewardFn,
    owner: Arc<CxxCallbackOwner>,
) -> Arc<dyn RewardFn> {
    Arc::new(FnReward::new(name, move |samples: &[RolloutSample]| {
        let mut outcomes = Vec::with_capacity(samples.len());
        for s in samples {
            let vid = s.as_video().ok_or_else(|| {
                FrameworkError::RewardError("CxxVideoRewardFn expected VideoTrajectory".to_owned())
            })?;
            let num_frames = vid.frame_latents.len();
            let frame_dim = vid.frame_latents.first().map_or(0, Vec::len);
            let mut frames_flat = Vec::with_capacity(num_frames * frame_dim);
            for f in &vid.frame_latents {
                frames_flat.extend_from_slice(f);
            }
            let mut score = 0.0f32;
            // SAFETY: All slice pointers and `&mut score` are valid for the call.
            let st = unsafe {
                cb(
                    s.sample_id,
                    s.group_id,
                    frames_flat.as_ptr(),
                    num_frames,
                    frame_dim,
                    vid.conditioning.as_ptr(),
                    vid.conditioning.len(),
                    vid.fps,
                    owner.ptr(),
                    &mut score,
                )
            };
            if st != SYNOP_OK {
                return Err(cb_status_to_framework_err(st, "CxxVideoRewardFn::score"));
            }
            outcomes.push(RewardOutcome::scalar(score));
        }
        Ok(outcomes)
    }))
}

fn eval_audio_lm_vec_cb(
    cb: SynopRlAudioLmVecFn,
    user_data: *mut c_void,
    samples: &[RolloutSample],
    text_only: bool,
    ctx: &str,
) -> FrameworkResult<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(samples.len());
    for s in samples {
        let aud = s.as_audio_lm().ok_or_else(|| {
            FrameworkError::InvalidConfig(format!("{ctx}: expected AudioLmRollout sample"))
        })?;
        let text_len = aud.text_ids.len();
        let num_cbs = aud.codebook_tokens.len();
        let audio_frames = aud.num_audio_frames();
        let target_len = if text_only {
            text_len
        } else {
            text_len + aud.codebook_tokens.iter().map(Vec::len).sum::<usize>()
        };
        if target_len == 0 {
            out.push(Vec::new());
            continue;
        }
        let mut cb_flat = Vec::with_capacity(num_cbs * audio_frames);
        for cb_vec in &aud.codebook_tokens {
            cb_flat.extend_from_slice(cb_vec);
        }
        let mut buf = vec![0.0f32; target_len];
        // SAFETY: All slice pointers and `buf` are valid for their lengths.
        let st = unsafe {
            cb(
                s.sample_id,
                s.group_id,
                aud.text_ids.as_ptr(),
                text_len,
                cb_flat.as_ptr(),
                num_cbs,
                audio_frames,
                user_data,
                buf.as_mut_ptr(),
                target_len,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, ctx));
        }
        out.push(buf);
    }
    Ok(out)
}

struct CxxAudioLmPolicyBackend {
    log_probs_fn: SynopRlAudioLmVecFn,
    apply_step_fn: SynopRlApplyStepFn,
    owner: Arc<CxxCallbackOwner>,
    weight_gen: u64,
}

impl PolicyBackend for CxxAudioLmPolicyBackend {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_audio_lm_vec_cb(
            self.log_probs_fn,
            self.owner.ptr(),
            samples,
            false,
            "CxxAudioLmPolicyBackend::compute_log_probs",
        )
    }

    fn apply_step(
        &mut self,
        _samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        call_apply_step_cb(
            self.apply_step_fn,
            self.owner.ptr(),
            sample_grad_signals,
            learning_rate,
            max_grad_norm,
            &mut self.weight_gen,
            "CxxAudioLmPolicyBackend::apply_step",
        )
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

struct CxxAudioLmRefPolicy {
    ref_fn: SynopRlAudioLmVecFn,
    owner: Arc<CxxCallbackOwner>,
}

impl ReferencePolicy for CxxAudioLmRefPolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_audio_lm_vec_cb(
            self.ref_fn,
            self.owner.ptr(),
            samples,
            false,
            "CxxAudioLmRefPolicy::ref_log_probs",
        )
    }
}

struct CxxAudioLmTeacherPolicy {
    teacher_fn: SynopRlAudioLmVecFn,
    text_only: bool,
    owner: Arc<CxxCallbackOwner>,
}

impl TeacherPolicy for CxxAudioLmTeacherPolicy {
    fn teacher_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_audio_lm_vec_cb(
            self.teacher_fn,
            self.owner.ptr(),
            samples,
            self.text_only,
            "CxxAudioLmTeacherPolicy::teacher_log_probs",
        )
    }
}

struct CxxAudioLmRolloutBackend {
    rollout_fn: SynopRlAudioLmRolloutFn,
    num_codebooks: usize,
    max_text_len: usize,
    max_audio_frames: usize,
    owner: Arc<CxxCallbackOwner>,
    next_sample_id: AtomicU64,
}

impl RolloutBackend for CxxAudioLmRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        if prompts.is_empty() || group_size == 0 {
            return Err(FrameworkError::EmptyBatch(
                "CxxAudioLmRolloutBackend::generate",
            ));
        }
        let mut samples = Vec::with_capacity(prompts.len() * group_size);
        for p in prompts {
            for g in 0..group_size {
                let mut text_ids = vec![0u32; self.max_text_len];
                let mut text_old_lps = vec![0.0f32; self.max_text_len];
                let mut text_ref_lps = vec![0.0f32; self.max_text_len];
                let mut cb_tokens_flat = vec![0u32; self.num_codebooks * self.max_audio_frames];
                let mut cb_old_lps_flat = vec![0.0f32; self.num_codebooks * self.max_audio_frames];
                let mut cb_ref_lps_flat = vec![0.0f32; self.num_codebooks * self.max_audio_frames];
                let mut out_text_len = 0usize;
                let mut out_audio_frames = 0usize;
                let mut has_ref = false;
                let mut sample_rate_hz = 24_000u32;
                let mut frame_rate_hz = 25.0f32;

                // SAFETY: All pre-allocated buffers match their capacity parameters.
                let st = unsafe {
                    (self.rollout_fn)(
                        p.prompt_id,
                        p.token_ids.as_ptr(),
                        p.token_ids.len(),
                        g,
                        self.owner.ptr(),
                        text_ids.as_mut_ptr(),
                        text_old_lps.as_mut_ptr(),
                        text_ref_lps.as_mut_ptr(),
                        self.max_text_len,
                        &mut out_text_len,
                        cb_tokens_flat.as_mut_ptr(),
                        cb_old_lps_flat.as_mut_ptr(),
                        cb_ref_lps_flat.as_mut_ptr(),
                        self.num_codebooks,
                        self.max_audio_frames,
                        &mut out_audio_frames,
                        &mut has_ref,
                        &mut sample_rate_hz,
                        &mut frame_rate_hz,
                    )
                };
                if st != SYNOP_OK {
                    return Err(cb_status_to_framework_err(
                        st,
                        "CxxAudioLmRolloutBackend::generate",
                    ));
                }
                if out_text_len > self.max_text_len || out_audio_frames > self.max_audio_frames {
                    return Err(FrameworkError::RolloutError(format!(
                        "audio_lm rollout out of bounds: text={out_text_len}/{}, frames={out_audio_frames}/{}",
                        self.max_text_len, self.max_audio_frames
                    )));
                }
                if out_text_len == 0 && out_audio_frames == 0 {
                    return Err(FrameworkError::RolloutError(
                        "audio_lm rollout produced empty text and empty audio".to_owned(),
                    ));
                }
                text_ids.truncate(out_text_len);
                text_old_lps.truncate(out_text_len);
                let text_ref_opt = if has_ref {
                    text_ref_lps.truncate(out_text_len);
                    Some(text_ref_lps)
                } else {
                    None
                };
                let mut codebook_tokens = Vec::with_capacity(self.num_codebooks);
                let mut codebook_old_log_probs = Vec::with_capacity(self.num_codebooks);
                let mut codebook_ref_vec = Vec::with_capacity(self.num_codebooks);
                for q in 0..self.num_codebooks {
                    let row_start = q * self.max_audio_frames;
                    codebook_tokens
                        .push(cb_tokens_flat[row_start..row_start + out_audio_frames].to_vec());
                    codebook_old_log_probs
                        .push(cb_old_lps_flat[row_start..row_start + out_audio_frames].to_vec());
                    if has_ref {
                        codebook_ref_vec
                            .push(cb_ref_lps_flat[row_start..row_start + out_audio_frames].to_vec());
                    }
                }
                let sid = self.next_sample_id.fetch_add(1, Ordering::Relaxed);
                samples.push(RolloutSample::audio_lm(
                    sid,
                    p.prompt_id,
                    AudioLmRollout {
                        text_ids,
                        text_old_log_probs: text_old_lps,
                        text_ref_log_probs: text_ref_opt,
                        codebook_tokens,
                        codebook_old_log_probs,
                        codebook_ref_log_probs: if has_ref { Some(codebook_ref_vec) } else { None },
                        alignment_spans: Vec::new(),
                        sample_rate_hz,
                        frame_rate_hz,
                        transcript: None,
                        speaker_embedding: Vec::new(),
                    },
                ));
            }
        }
        Ok(samples)
    }
}

fn make_cxx_audio_lm_reward_fn(
    name: String,
    cb: SynopRlAudioLmRewardFn,
    owner: Arc<CxxCallbackOwner>,
) -> Arc<dyn RewardFn> {
    Arc::new(FnReward::new(name, move |samples: &[RolloutSample]| {
        let mut outcomes = Vec::with_capacity(samples.len());
        for s in samples {
            let aud = s.as_audio_lm().ok_or_else(|| {
                FrameworkError::RewardError(
                    "CxxAudioLmRewardFn expected AudioLmRollout".to_owned(),
                )
            })?;
            let num_cbs = aud.codebook_tokens.len();
            let frames = aud.num_audio_frames();
            let mut cb_flat = Vec::with_capacity(num_cbs * frames);
            for cb_vec in &aud.codebook_tokens {
                cb_flat.extend_from_slice(cb_vec);
            }
            let mut score = 0.0f32;
            // SAFETY: All slice pointers and `&mut score` are valid for the call.
            let st = unsafe {
                cb(
                    s.sample_id,
                    s.group_id,
                    aud.text_ids.as_ptr(),
                    aud.text_ids.len(),
                    cb_flat.as_ptr(),
                    num_cbs,
                    frames,
                    aud.sample_rate_hz,
                    aud.frame_rate_hz,
                    owner.ptr(),
                    &mut score,
                )
            };
            if st != SYNOP_OK {
                return Err(cb_status_to_framework_err(st, "CxxAudioLmRewardFn::score"));
            }
            outcomes.push(RewardOutcome::scalar(score));
        }
        Ok(outcomes)
    }))
}

struct CxxGeneratorBackend {
    generate_fn: SynopRlGeneratorFn,
    apply_step_fn: SynopRlGeneratorApplyStepFn,
    owner: Arc<CxxCallbackOwner>,
    weight_gen: u64,
}

impl GeneratorBackend for CxxGeneratorBackend {
    fn generate(
        &self,
        noise: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let mut out = vec![0.0f32; noise.len()];
        // SAFETY: `noise`, `conditioning`, and `out` are valid for their lengths.
        let st = unsafe {
            (self.generate_fn)(
                noise.as_ptr(),
                noise.len(),
                conditioning.as_ptr(),
                conditioning.len(),
                timestep,
                self.owner.ptr(),
                out.as_mut_ptr(),
                out.len(),
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxGeneratorBackend::generate",
            ));
        }
        Ok(out)
    }

    fn apply_generator_step(
        &mut self,
        noise_batch: &[Vec<f32>],
        conditioning_batch: &[Vec<f32>],
        timesteps: &[f32],
        output_grads: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let (noise_flat, noise_lens) = flatten_vecs_f32(noise_batch);
        let (conds_flat, cond_lens) = flatten_vecs_f32(conditioning_batch);
        let (grads_flat, grad_lens) = flatten_vecs_f32(output_grads);
        let (has_clip, clip_val) = match max_grad_norm {
            Some(v) => (true, v),
            None => (false, 0.0),
        };
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: All flattened vectors and out pointers are valid for the call.
        let st = unsafe {
            (self.apply_step_fn)(
                noise_flat.as_ptr(),
                noise_lens.as_ptr(),
                conds_flat.as_ptr(),
                cond_lens.as_ptr(),
                timesteps.as_ptr(),
                grads_flat.as_ptr(),
                grad_lens.as_ptr(),
                noise_batch.len(),
                learning_rate,
                has_clip,
                clip_val,
                self.owner.ptr(),
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxGeneratorBackend::apply_generator_step",
            ));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

struct CxxScoreCriticBackend {
    real_score_fn: SynopRlGeneratorFn,
    fake_score_fn: SynopRlGeneratorFn,
    update_fake_fn: SynopRlScoreCriticUpdateFn,
    gan_logit_fn: Option<SynopRlGanLogitFn>,
    update_gan_fn: Option<SynopRlGanUpdateFn>,
    owner: Arc<CxxCallbackOwner>,
}

impl ScoreCriticBackend for CxxScoreCriticBackend {
    fn predict_real_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let mut out = vec![0.0f32; noisy_x.len()];
        // SAFETY: `noisy_x`, `conditioning`, and `out` are valid for their lengths.
        let st = unsafe {
            (self.real_score_fn)(
                noisy_x.as_ptr(),
                noisy_x.len(),
                conditioning.as_ptr(),
                conditioning.len(),
                timestep,
                self.owner.ptr(),
                out.as_mut_ptr(),
                out.len(),
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxScoreCriticBackend::predict_real_score",
            ));
        }
        Ok(out)
    }

    fn predict_fake_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let mut out = vec![0.0f32; noisy_x.len()];
        // SAFETY: `noisy_x`, `conditioning`, and `out` are valid for their lengths.
        let st = unsafe {
            (self.fake_score_fn)(
                noisy_x.as_ptr(),
                noisy_x.len(),
                conditioning.as_ptr(),
                conditioning.len(),
                timestep,
                self.owner.ptr(),
                out.as_mut_ptr(),
                out.len(),
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxScoreCriticBackend::predict_fake_score",
            ));
        }
        Ok(out)
    }

    fn update_fake_score(
        &mut self,
        noisy_batch: &[Vec<f32>],
        conditioning_batch: &[Vec<f32>],
        timesteps: &[f32],
        targets: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let (noisy_flat, noisy_lens) = flatten_vecs_f32(noisy_batch);
        let (conds_flat, cond_lens) = flatten_vecs_f32(conditioning_batch);
        let (targets_flat, _) = flatten_vecs_f32(targets);
        let mut grad_norm = 0.0f64;
        // SAFETY: All flattened vectors and `&mut grad_norm` are valid for the call.
        let st = unsafe {
            (self.update_fake_fn)(
                noisy_flat.as_ptr(),
                noisy_lens.as_ptr(),
                conds_flat.as_ptr(),
                cond_lens.as_ptr(),
                timesteps.as_ptr(),
                targets_flat.as_ptr(),
                noisy_batch.len(),
                learning_rate,
                self.owner.ptr(),
                &mut grad_norm,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxScoreCriticBackend::update_fake_score",
            ));
        }
        Ok(grad_norm)
    }

    fn gan_logit(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Option<f32>> {
        let Some(cb) = self.gan_logit_fn else {
            return Ok(None);
        };
        let mut logit = 0.0f32;
        // SAFETY: `noisy_x`, `conditioning`, and `&mut logit` are valid.
        let st = unsafe {
            cb(
                noisy_x.as_ptr(),
                noisy_x.len(),
                conditioning.as_ptr(),
                conditioning.len(),
                timestep,
                self.owner.ptr(),
                &mut logit,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxScoreCriticBackend::gan_logit",
            ));
        }
        Ok(Some(logit))
    }

    fn update_gan_critic(
        &mut self,
        real_noisy: &[Vec<f32>],
        fake_noisy: &[Vec<f32>],
        conditioning: &[Vec<f32>],
        timesteps: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let Some(cb) = self.update_gan_fn else {
            return Ok(0.0);
        };
        let (real_flat, latent_lens) = flatten_vecs_f32(real_noisy);
        let (fake_flat, _) = flatten_vecs_f32(fake_noisy);
        let (conds_flat, cond_lens) = flatten_vecs_f32(conditioning);
        let mut grad_norm = 0.0f64;
        // SAFETY: All flattened vectors and `&mut grad_norm` are valid.
        let st = unsafe {
            cb(
                real_flat.as_ptr(),
                fake_flat.as_ptr(),
                latent_lens.as_ptr(),
                conds_flat.as_ptr(),
                cond_lens.as_ptr(),
                timesteps.as_ptr(),
                real_noisy.len(),
                learning_rate,
                self.owner.ptr(),
                &mut grad_norm,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxScoreCriticBackend::update_gan_critic",
            ));
        }
        Ok(grad_norm)
    }
}

// ============================================================================
// Opaque 8-Byte RAII Trainer Handles (14 Trainers)
// ============================================================================

pub struct SynopEnvPpoTrainerHandle {
    inner: EnvPpoTrainer<CxxControlActorCritic, SyncVecEnv>,
}

pub struct SynopSacTrainerHandle {
    inner: SacTrainer<CxxSacAgentBackend, CxxEnv, CxxReplayBuffer>,
}

pub struct SynopDqnTrainerHandle {
    inner: DqnTrainer<CxxDqnAgentBackend, CxxDiscreteEnv, CxxReplayBuffer>,
}

pub struct SynopDreamerTrainerHandle {
    inner: DreamerTrainer<CxxWorldModelBackend, CxxEnv, CxxReplayBuffer>,
}

pub struct SynopFlowGrpoTrainerHandle {
    inner: FlowGrpoTrainer<CxxDenoisingPolicyBackend>,
}

pub struct SynopDiffusionDpoTrainerHandle {
    inner: DiffusionDpoTrainer<CxxDenoisingPolicyBackend>,
}

pub struct SynopReflTrainerHandle {
    inner: ReflTrainer<CxxDenoisingPolicyBackend>,
}

pub struct SynopVideoGrpoTrainerHandle {
    inner: VideoGrpoTrainer<CxxVideoPolicyBackend>,
}

pub struct SynopSelfForcingVideoTrainerHandle {
    inner: SelfForcingVideoTrainer<CxxGeneratorBackend, CxxScoreCriticBackend>,
}

pub struct SynopAudioLmGrpoTrainerHandle {
    inner: AudioLmGrpoTrainer<CxxAudioLmPolicyBackend>,
}

pub struct SynopAudioLmDpoTrainerHandle {
    inner: AudioLmDpoTrainer<CxxAudioLmPolicyBackend>,
    num_codebooks: usize,
}

pub struct SynopAudioLmOpdTrainerHandle {
    inner: AudioLmOpdTrainer<CxxAudioLmPolicyBackend>,
}

pub struct SynopDmdTrainerHandle {
    inner: DmdTrainer<CxxGeneratorBackend, CxxScoreCriticBackend>,
}

pub struct SynopScmTrainerHandle {
    inner: ScmTrainer<CxxGeneratorBackend>,
}

// ============================================================================
// 1. Control & World RL Trainers (4): EnvPPO, SAC, DQN, Dreamer
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_env_ppo_trainer_new(
    config: *const SynopRlEnvPpoConfig,
    act_fn: Option<SynopRlControlActFn>,
    value_fn: Option<SynopRlControlValueFn>,
    eval_fn: Option<SynopRlControlEvalFn>,
    update_fn: Option<SynopRlControlUpdateFn>,
    env_reset_fn: Option<SynopRlEnvResetFn>,
    env_step_fn: Option<SynopRlEnvStepFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopEnvPpoTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let act_cb = require_cb(act_fn, "act_fn")?;
        let val_cb = require_cb(value_fn, "value_fn")?;
        let eval_cb = require_cb(eval_fn, "eval_fn")?;
        let upd_cb = require_cb(update_fn, "update_fn")?;
        let reset_cb = require_cb(env_reset_fn, "env_reset_fn")?;
        let step_cb = require_cb(env_step_fn, "env_step_fn")?;

        if cfg.num_envs == 0 || cfg.obs_dim == 0 || cfg.action_dim == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "EnvPpoConfig num_envs, obs_dim, and action_dim must be >= 1".to_owned(),
            ));
        }

        let mut tc = make_train_config(cfg.learning_rate, cfg.max_grad_norm, 0);
        tc.seed = cfg.seed;
        let rust_cfg = EnvPpoConfig {
            train: tc,
            rollout_steps: cfg.rollout_steps as usize,
            ppo_epochs: cfg.ppo_epochs as usize,
            gamma: cfg.gamma,
            gae_lambda: cfg.gae_lambda,
            clip_range: cfg.clip_range,
            vf_coef: cfg.vf_coef,
            entropy_coef: cfg.entropy_coef,
        };

        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let is_discrete = cfg.is_discrete != 0;
        let obs_dim = cfg.obs_dim as usize;
        let action_dim = cfg.action_dim as usize;
        let mut envs: Vec<Box<dyn Env>> = Vec::with_capacity(cfg.num_envs as usize);
        for idx in 0..(cfg.num_envs as usize) {
            if is_discrete {
                envs.push(Box::new(CxxDiscreteEnv {
                    env_idx: idx,
                    obs_dim,
                    num_actions: action_dim,
                    reset_fn: reset_cb,
                    step_fn: step_cb,
                    owner: Arc::clone(&owner),
                }));
            } else {
                envs.push(Box::new(CxxEnv {
                    env_idx: idx,
                    obs_dim,
                    action_dim,
                    reset_fn: reset_cb,
                    step_fn: step_cb,
                    owner: Arc::clone(&owner),
                }));
            }
        }
        let vec_env = SyncVecEnv::new(envs).map_err(map_rl_err)?;
        let agent = CxxControlActorCritic {
            obs_dim,
            action_dim,
            is_discrete,
            act_fn: act_cb,
            value_fn: val_cb,
            eval_fn: eval_cb,
            update_fn: upd_cb,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let trainer = EnvPpoTrainer::new(rust_cfg, agent, vec_env).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopEnvPpoTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_env_ppo_trainer_free(handle: *mut SynopEnvPpoTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_env_ppo_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_env_ppo_trainer_step(
    handle: *mut SynopEnvPpoTrainerHandle,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let summary = h.inner.train_step().map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            [
                "env_ppo/value_loss",
                "env_ppo/clip_fraction",
                "env_ppo/mean_step_reward",
                "env_ppo/env_steps_total",
            ],
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_sac_trainer_new(
    config: *const SynopRlSacConfig,
    sample_fn: Option<SynopRlSacSampleFn>,
    eval_q_fn: Option<SynopRlSacEvalQFn>,
    eval_target_q_fn: Option<SynopRlSacEvalQFn>,
    update_critics_fn: Option<SynopRlSacUpdateCriticsFn>,
    update_actor_fn: Option<SynopRlSacUpdateActorFn>,
    soft_update_fn: Option<SynopRlSoftTargetUpdateFn>,
    env_reset_fn: Option<SynopRlEnvResetFn>,
    env_step_fn: Option<SynopRlEnvStepFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopSacTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let s_cb = require_cb(sample_fn, "sample_fn")?;
        let eq_cb = require_cb(eval_q_fn, "eval_q_fn")?;
        let etq_cb = require_cb(eval_target_q_fn, "eval_target_q_fn")?;
        let uc_cb = require_cb(update_critics_fn, "update_critics_fn")?;
        let ua_cb = require_cb(update_actor_fn, "update_actor_fn")?;
        let su_cb = require_cb(soft_update_fn, "soft_update_fn")?;
        let reset_cb = require_cb(env_reset_fn, "env_reset_fn")?;
        let step_cb = require_cb(env_step_fn, "env_step_fn")?;

        if cfg.obs_dim == 0 || cfg.action_dim == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "SacConfig obs_dim and action_dim must be >= 1".to_owned(),
            ));
        }

        let mut tc = make_train_config(cfg.learning_rate, cfg.max_grad_norm, 0);
        tc.seed = cfg.seed;
        let rust_cfg = SacConfig {
            train: tc,
            gamma: cfg.gamma,
            tau: cfg.tau,
            batch_size: cfg.batch_size as usize,
            learning_starts: cfg.learning_starts as usize,
            initial_alpha: cfg.initial_alpha,
            auto_alpha: cfg.auto_alpha != 0,
            target_entropy: cfg.target_entropy,
            alpha_lr: cfg.alpha_lr,
        };
        let replay = CxxReplayBuffer::from_params(
            cfg.replay_capacity,
            cfg.use_prioritized_replay,
            cfg.per_alpha,
            cfg.per_beta,
            cfg.seed,
        )?;
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let agent = CxxSacAgentBackend {
            obs_dim: cfg.obs_dim as usize,
            action_dim: cfg.action_dim as usize,
            sample_fn: s_cb,
            eval_q_fn: eq_cb,
            eval_target_q_fn: etq_cb,
            update_critics_fn: uc_cb,
            update_actor_fn: ua_cb,
            soft_update_fn: su_cb,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let env = CxxEnv {
            env_idx: 0,
            obs_dim: cfg.obs_dim as usize,
            action_dim: cfg.action_dim as usize,
            reset_fn: reset_cb,
            step_fn: step_cb,
            owner: Arc::clone(&owner),
        };
        let trainer = SacTrainer::new(rust_cfg, agent, env, replay).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopSacTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sac_trainer_free(handle: *mut SynopSacTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_sac_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_sac_trainer_step(
    handle: *mut SynopSacTrainerHandle,
    collect_steps: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let summary = h.inner.train_step(collect_steps).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            ["sac/critic_loss", "sac/actor_loss", "sac/alpha", "sac/env_steps"],
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_dqn_trainer_new(
    config: *const SynopRlDqnConfig,
    q_values_fn: Option<SynopRlDqnQValuesFn>,
    target_q_values_fn: Option<SynopRlDqnQValuesFn>,
    update_q_fn: Option<SynopRlDqnUpdateFn>,
    sync_target_fn: Option<SynopRlSoftTargetUpdateFn>,
    env_reset_fn: Option<SynopRlEnvResetFn>,
    env_step_fn: Option<SynopRlEnvStepFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopDqnTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let q_cb = require_cb(q_values_fn, "q_values_fn")?;
        let tq_cb = require_cb(target_q_values_fn, "target_q_values_fn")?;
        let uq_cb = require_cb(update_q_fn, "update_q_fn")?;
        let st_cb = require_cb(sync_target_fn, "sync_target_fn")?;
        let reset_cb = require_cb(env_reset_fn, "env_reset_fn")?;
        let step_cb = require_cb(env_step_fn, "env_step_fn")?;

        if cfg.obs_dim == 0 || cfg.num_actions == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "DqnConfig obs_dim and num_actions must be >= 1".to_owned(),
            ));
        }

        let mut tc = make_train_config(cfg.learning_rate, cfg.max_grad_norm, 0);
        tc.seed = cfg.seed;
        let rust_cfg = DqnConfig {
            train: tc,
            gamma: cfg.gamma,
            batch_size: cfg.batch_size as usize,
            learning_starts: cfg.learning_starts as usize,
            target_update_every: cfg.target_update_every as usize,
            target_tau: cfg.target_tau,
            huber_delta: cfg.huber_delta,
            eps_start: cfg.eps_start,
            eps_end: cfg.eps_end,
            eps_decay_steps: cfg.eps_decay_steps as usize,
        };
        let replay = CxxReplayBuffer::from_params(
            cfg.replay_capacity,
            cfg.use_prioritized_replay,
            cfg.per_alpha,
            cfg.per_beta,
            cfg.seed,
        )?;
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let agent = CxxDqnAgentBackend {
            obs_dim: cfg.obs_dim as usize,
            num_actions: cfg.num_actions as usize,
            q_values_fn: q_cb,
            target_q_values_fn: tq_cb,
            update_q_fn: uq_cb,
            sync_target_fn: st_cb,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let env = CxxDiscreteEnv {
            env_idx: 0,
            obs_dim: cfg.obs_dim as usize,
            num_actions: cfg.num_actions as usize,
            reset_fn: reset_cb,
            step_fn: step_cb,
            owner: Arc::clone(&owner),
        };
        let trainer = DqnTrainer::new(rust_cfg, agent, env, replay).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopDqnTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dqn_trainer_free(handle: *mut SynopDqnTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_dqn_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_dqn_trainer_step(
    handle: *mut SynopDqnTrainerHandle,
    collect_steps: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let summary = h.inner.train_step(collect_steps).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            ["dqn/epsilon", "dqn/mean_step_reward", "dqn/env_steps", ""],
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_dreamer_trainer_new(
    config: *const SynopRlDreamerConfig,
    update_wm_fn: Option<SynopRlWorldUpdateFn>,
    imagine_fn: Option<SynopRlWorldImagineFn>,
    update_ac_fn: Option<SynopRlWorldUpdateAcFn>,
    act_real_fn: Option<SynopRlControlActFn>,
    env_reset_fn: Option<SynopRlEnvResetFn>,
    env_step_fn: Option<SynopRlEnvStepFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopDreamerTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let wm_cb = require_cb(update_wm_fn, "update_wm_fn")?;
        let img_cb = require_cb(imagine_fn, "imagine_fn")?;
        let ac_cb = require_cb(update_ac_fn, "update_ac_fn")?;
        let act_cb = require_cb(act_real_fn, "act_real_fn")?;
        let reset_cb = require_cb(env_reset_fn, "env_reset_fn")?;
        let step_cb = require_cb(env_step_fn, "env_step_fn")?;

        if cfg.obs_dim == 0 || cfg.action_dim == 0 || cfg.latent_dim == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "DreamerConfig obs_dim, action_dim, and latent_dim must be >= 1".to_owned(),
            ));
        }

        let mut tc = make_train_config(cfg.learning_rate, cfg.max_grad_norm, 0);
        tc.seed = cfg.seed;
        let rust_cfg = DreamerConfig {
            train: tc,
            world_model_lr: cfg.world_model_lr,
            batch_size: cfg.batch_size as usize,
            learning_starts: cfg.learning_starts as usize,
            imagination_horizon: cfg.imagination_horizon as usize,
            gamma: cfg.gamma,
            lambda: cfg.gae_lambda,
        };
        let replay = CxxReplayBuffer::from_params(
            cfg.replay_capacity,
            cfg.use_prioritized_replay,
            cfg.per_alpha,
            cfg.per_beta,
            cfg.seed,
        )?;
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let world = CxxWorldModelBackend {
            obs_dim: cfg.obs_dim as usize,
            action_dim: cfg.action_dim as usize,
            latent_dim: cfg.latent_dim as usize,
            update_wm_fn: wm_cb,
            imagine_fn: img_cb,
            update_ac_fn: ac_cb,
            act_real_fn: act_cb,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let env = CxxEnv {
            env_idx: 0,
            obs_dim: cfg.obs_dim as usize,
            action_dim: cfg.action_dim as usize,
            reset_fn: reset_cb,
            step_fn: step_cb,
            owner: Arc::clone(&owner),
        };
        let trainer = DreamerTrainer::new(rust_cfg, world, env, replay).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopDreamerTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dreamer_trainer_free(handle: *mut SynopDreamerTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_dreamer_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_dreamer_trainer_step(
    handle: *mut SynopDreamerTrainerHandle,
    collect_steps: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let summary = h.inner.train_step(collect_steps).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            [
                "dreamer/world_model_loss",
                "dreamer/dynamics_kl",
                "dreamer/actor_loss",
                "dreamer/critic_loss",
            ],
        );
        Ok(())
    })
}

// ============================================================================
// 2. Diffusion / Flow RL Trainers (3): FlowGRPO, DiffusionDPO, ReFL
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_flow_grpo_trainer_new(
    config: *const SynopRlFlowGrpoConfig,
    policy_log_probs_fn: Option<SynopRlDenoisingVecFn>,
    policy_apply_step_fn: Option<SynopRlApplyStepFn>,
    rollout_fn: Option<SynopRlDenoisingRolloutFn>,
    reward_fn: Option<SynopRlDenoisingRewardFn>,
    ref_log_probs_fn: Option<SynopRlDenoisingVecFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopFlowGrpoTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lp_cb = require_cb(policy_log_probs_fn, "policy_log_probs_fn")?;
        let step_cb = require_cb(policy_apply_step_fn, "policy_apply_step_fn")?;
        let roll_cb = require_cb(rollout_fn, "rollout_fn")?;
        let rew_cb = require_cb(reward_fn, "reward_fn")?;

        let kl_estimator = parse_kl_kind(cfg.kl_kind)?;
        let advantage_kind = parse_advantage_kind(cfg.advantage_kind)?;
        let max_steps = resolve_cap(cfg.max_steps, DEFAULT_MAX_STEPS, "max_steps")?;
        let max_sample_len =
            resolve_cap(cfg.max_sample_len, DEFAULT_MAX_SAMPLE_LEN, "max_sample_len")?;
        let rust_cfg = FlowGrpoConfig {
            train: make_train_config(
                cfg.learning_rate,
                cfg.max_grad_norm,
                cfg.weight_sync_every,
            ),
            group_size: cfg.group_size as usize,
            ppo_epochs: cfg.ppo_epochs as usize,
            clip_low: cfg.clip_low,
            clip_high: cfg.clip_high,
            kl_beta: cfg.kl_beta,
            kl_estimator,
            advantage_kind,
            video_early_step_boost: cfg.video_early_step_boost,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let policy = CxxDenoisingPolicyBackend {
            eval_fn: lp_cb,
            apply_step_fn: step_cb,
            mode: DenoisingEvalMode::StepLogProbs,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let rollout: Arc<dyn RolloutBackend> = Arc::new(CxxDenoisingRolloutBackend {
            rollout_fn: roll_cb,
            max_steps,
            max_sample_len,
            owner: Arc::clone(&owner),
            next_sample_id: AtomicU64::new(1),
        });
        let reward = make_cxx_denoising_reward_fn(
            "cxx_flow_grpo_reward".to_owned(),
            rew_cb,
            Arc::clone(&owner),
        );
        let mut trainer =
            FlowGrpoTrainer::new(rust_cfg, policy, rollout, reward).map_err(map_rl_err)?;
        if let Some(rf) = ref_log_probs_fn {
            trainer = trainer.with_ref_policy(Arc::new(CxxDenoisingRefPolicy {
                ref_fn: rf,
                owner: Arc::clone(&owner),
            }));
        } else if cfg.use_cached_ref != 0 {
            trainer = trainer.with_ref_policy(Arc::new(CachedRefPolicy));
        }
        if cfg.weight_sync_every > 0 {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopFlowGrpoTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_flow_grpo_trainer_free(handle: *mut SynopFlowGrpoTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_flow_grpo_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_flow_grpo_trainer_step(
    handle: *mut SynopFlowGrpoTrainerHandle,
    prompt_ids: *const u64,
    conds_flat: *const f32,
    cond_lens: *const usize,
    prompt_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let prompts = build_cond_prompts_from_flat(prompt_ids, conds_flat, cond_lens, prompt_count)?;
        let summary = h.inner.train_step(&prompts).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            [
                "flow_grpo/kl",
                "flow_grpo/clip_fraction",
                "flow_grpo/reward_mean",
                "flow_grpo/mean_frames",
            ],
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_diffusion_dpo_trainer_new(
    config: *const SynopRlDiffusionDpoConfig,
    policy_pred_fn: Option<SynopRlDenoisingVecFn>,
    policy_apply_step_fn: Option<SynopRlApplyStepFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopDiffusionDpoTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let pred_cb = require_cb(policy_pred_fn, "policy_pred_fn")?;
        let step_cb = require_cb(policy_apply_step_fn, "policy_apply_step_fn")?;

        let rust_cfg = DiffusionDpoConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, 0),
            beta: cfg.beta,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let policy = CxxDenoisingPolicyBackend {
            eval_fn: pred_cb,
            apply_step_fn: step_cb,
            mode: DenoisingEvalMode::PredVelocity,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let trainer = DiffusionDpoTrainer::new(rust_cfg, policy).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopDiffusionDpoTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_diffusion_dpo_trainer_free(handle: *mut SynopDiffusionDpoTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_diffusion_dpo_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_diffusion_dpo_trainer_step(
    handle: *mut SynopDiffusionDpoTrainerHandle,
    prompt_ids: *const u64,
    chosen_pred_flat: *const f32,
    chosen_target_flat: *const f32,
    chosen_ref_flat: *const f32,
    chosen_lens: *const usize,
    rejected_pred_flat: *const f32,
    rejected_target_flat: *const f32,
    rejected_ref_flat: *const f32,
    rejected_lens: *const usize,
    pair_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let pids = require_slice(prompt_ids, pair_count, "prompt_ids")?;
        let clens = require_slice(chosen_lens, pair_count, "chosen_lens")?;
        let rlens = require_slice(rejected_lens, pair_count, "rejected_lens")?;
        let c_total = checked_sum_lens(clens, "chosen_lens")?;
        let r_total = checked_sum_lens(rlens, "rejected_lens")?;
        let c_pred = require_slice(chosen_pred_flat, c_total, "chosen_pred_flat")?;
        let c_tgt = require_slice(chosen_target_flat, c_total, "chosen_target_flat")?;
        let c_ref = optional_f32_slice(chosen_ref_flat, c_total, "chosen_ref_flat")?;
        let r_pred = require_slice(rejected_pred_flat, r_total, "rejected_pred_flat")?;
        let r_tgt = require_slice(rejected_target_flat, r_total, "rejected_target_flat")?;
        let r_ref = optional_f32_slice(rejected_ref_flat, r_total, "rejected_ref_flat")?;

        let mut pairs = Vec::with_capacity(pair_count);
        let mut c_off = 0usize;
        let mut r_off = 0usize;
        for i in 0..pair_count {
            let cl = clens[i];
            let rl = rlens[i];
            let chosen = DenoisingTrajectory {
                latent_shape: [1, 1, 1, 1, cl.max(1)],
                timesteps: vec![0.5],
                step_log_probs: Vec::new(),
                step_ref_log_probs: None,
                step_weights: None,
                pred_velocity_or_eps: c_pred[c_off..c_off + cl].to_vec(),
                ref_velocity_or_eps: c_ref.map(|s| s[c_off..c_off + cl].to_vec()),
                target_velocity_or_eps: c_tgt[c_off..c_off + cl].to_vec(),
                final_sample: c_pred[c_off..c_off + cl].to_vec(),
                prompt_embedding: Vec::new(),
            };
            let rejected = DenoisingTrajectory {
                latent_shape: [1, 1, 1, 1, rl.max(1)],
                timesteps: vec![0.5],
                step_log_probs: Vec::new(),
                step_ref_log_probs: None,
                step_weights: None,
                pred_velocity_or_eps: r_pred[r_off..r_off + rl].to_vec(),
                ref_velocity_or_eps: r_ref.map(|s| s[r_off..r_off + rl].to_vec()),
                target_velocity_or_eps: r_tgt[r_off..r_off + rl].to_vec(),
                final_sample: r_pred[r_off..r_off + rl].to_vec(),
                prompt_embedding: Vec::new(),
            };
            pairs.push(PreferencePair {
                prompt_id: pids[i],
                chosen,
                rejected,
            });
            c_off += cl;
            r_off += rl;
        }
        let summary = h.inner.train_step(&pairs).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            ["diffusion_dpo/margin", "diffusion_dpo/accuracy", "", ""],
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_refl_trainer_new(
    config: *const SynopRlReflConfig,
    policy_pred_fn: Option<SynopRlDenoisingVecFn>,
    policy_apply_step_fn: Option<SynopRlApplyStepFn>,
    diff_reward_fn: Option<SynopRlDiffRewardFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopReflTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let pred_cb = require_cb(policy_pred_fn, "policy_pred_fn")?;
        let step_cb = require_cb(policy_apply_step_fn, "policy_apply_step_fn")?;
        let dr_cb = require_cb(diff_reward_fn, "diff_reward_fn")?;

        let rust_cfg = ReflConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, 0),
            reward_scale: cfg.reward_scale,
            anchor_weight: cfg.anchor_weight,
            trunc_backprop_steps: cfg.trunc_backprop_steps as usize,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let policy = CxxDenoisingPolicyBackend {
            eval_fn: pred_cb,
            apply_step_fn: step_cb,
            mode: DenoisingEvalMode::PredVelocity,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let diff_reward: Arc<dyn DifferentiableReward> = Arc::new(CxxDiffReward {
            cb: dr_cb,
            owner: Arc::clone(&owner),
        });
        let trainer = ReflTrainer::new(rust_cfg, policy, diff_reward).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopReflTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_refl_trainer_free(handle: *mut SynopReflTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_refl_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_refl_trainer_step(
    handle: *mut SynopReflTrainerHandle,
    pred_flat: *const f32,
    ref_flat: *const f32,
    pred_lens: *const usize,
    final_sample_flat: *const f32,
    final_sample_lens: *const usize,
    prompt_emb_flat: *const f32,
    prompt_emb_lens: *const usize,
    traj_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let plens = require_slice(pred_lens, traj_count, "pred_lens")?;
        let slens = require_slice(final_sample_lens, traj_count, "final_sample_lens")?;
        let elens = require_slice(prompt_emb_lens, traj_count, "prompt_emb_lens")?;
        let p_total = checked_sum_lens(plens, "pred_lens")?;
        let s_total = checked_sum_lens(slens, "final_sample_lens")?;
        let e_total = checked_sum_lens(elens, "prompt_emb_lens")?;
        let p_flat = require_slice(pred_flat, p_total, "pred_flat")?;
        let r_flat = optional_f32_slice(ref_flat, p_total, "ref_flat")?;
        let s_flat = require_slice(final_sample_flat, s_total, "final_sample_flat")?;
        let e_flat = require_slice(prompt_emb_flat, e_total, "prompt_emb_flat")?;

        let mut trajs = Vec::with_capacity(traj_count);
        let mut p_off = 0usize;
        let mut s_off = 0usize;
        let mut e_off = 0usize;
        for i in 0..traj_count {
            let pl = plens[i];
            let sl = slens[i];
            let el = elens[i];
            trajs.push(DenoisingTrajectory {
                latent_shape: [1, 1, 1, 1, pl.max(1)],
                timesteps: vec![0.1],
                step_log_probs: Vec::new(),
                step_ref_log_probs: None,
                step_weights: None,
                pred_velocity_or_eps: p_flat[p_off..p_off + pl].to_vec(),
                ref_velocity_or_eps: r_flat.map(|rf| rf[p_off..p_off + pl].to_vec()),
                target_velocity_or_eps: Vec::new(),
                final_sample: s_flat[s_off..s_off + sl].to_vec(),
                prompt_embedding: e_flat[e_off..e_off + el].to_vec(),
            });
            p_off += pl;
            s_off += sl;
            e_off += el;
        }
        let summary = h.inner.train_step(&trajs).map_err(map_rl_err)?;
        *out = step_summary_to_pod(&summary, ["refl/reward_mean", "refl/trunc_steps", "", ""]);
        Ok(())
    })
}

// ============================================================================
// 3. Video RL & Causal Self-Forcing Trainers (2): VideoGRPO, SelfForcingVideo
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_video_grpo_trainer_new(
    config: *const SynopRlVideoGrpoConfig,
    policy_log_probs_fn: Option<SynopRlVideoVecFn>,
    policy_apply_step_fn: Option<SynopRlApplyStepFn>,
    rollout_fn: Option<SynopRlVideoRolloutFn>,
    reward_fn: Option<SynopRlVideoRewardFn>,
    ref_log_probs_fn: Option<SynopRlVideoVecFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopVideoGrpoTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lp_cb = require_cb(policy_log_probs_fn, "policy_log_probs_fn")?;
        let step_cb = require_cb(policy_apply_step_fn, "policy_apply_step_fn")?;
        let roll_cb = require_cb(rollout_fn, "rollout_fn")?;
        let rew_cb = require_cb(reward_fn, "reward_fn")?;

        let kl_estimator = parse_kl_kind(cfg.kl_kind)?;
        let advantage_kind = parse_advantage_kind(cfg.advantage_kind)?;
        let max_chunks = resolve_cap(cfg.max_chunks, DEFAULT_MAX_CHUNKS, "max_chunks")?;
        let max_frames = resolve_cap(cfg.max_frames, DEFAULT_MAX_FRAMES, "max_frames")?;
        let frame_latent_dim = resolve_cap(
            cfg.frame_latent_dim,
            DEFAULT_FRAME_LATENT_DIM,
            "frame_latent_dim",
        )?;

        let rust_cfg = VideoGrpoConfig {
            train: make_train_config(
                cfg.learning_rate,
                cfg.max_grad_norm,
                cfg.weight_sync_every,
            ),
            group_size: cfg.group_size as usize,
            ppo_epochs: cfg.ppo_epochs as usize,
            clip_low: cfg.clip_low,
            clip_high: cfg.clip_high,
            kl_beta: cfg.kl_beta,
            kl_estimator,
            advantage_kind,
            temporal_smoothness_penalty: cfg.temporal_smoothness_penalty,
            flicker_penalty: cfg.flicker_penalty,
            early_chunk_weight: cfg.early_chunk_weight,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let policy = CxxVideoPolicyBackend {
            log_probs_fn: lp_cb,
            apply_step_fn: step_cb,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let rollout: Arc<dyn RolloutBackend> = Arc::new(CxxVideoRolloutBackend {
            rollout_fn: roll_cb,
            max_chunks,
            max_frames,
            frame_latent_dim,
            owner: Arc::clone(&owner),
            next_sample_id: AtomicU64::new(1),
        });
        let reward = make_cxx_video_reward_fn(
            "cxx_video_grpo_reward".to_owned(),
            rew_cb,
            Arc::clone(&owner),
        );
        let mut trainer =
            VideoGrpoTrainer::new(rust_cfg, policy, rollout, reward).map_err(map_rl_err)?;
        if let Some(rf) = ref_log_probs_fn {
            trainer = trainer.with_ref_policy(Arc::new(CxxVideoRefPolicy {
                ref_fn: rf,
                owner: Arc::clone(&owner),
            }));
        } else if cfg.use_cached_ref != 0 {
            trainer = trainer.with_ref_policy(Arc::new(CachedRefPolicy));
        }
        if cfg.weight_sync_every > 0 {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopVideoGrpoTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_video_grpo_trainer_free(handle: *mut SynopVideoGrpoTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_video_grpo_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_video_grpo_trainer_step(
    handle: *mut SynopVideoGrpoTrainerHandle,
    prompt_ids: *const u64,
    conds_flat: *const f32,
    cond_lens: *const usize,
    prompt_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let prompts = build_cond_prompts_from_flat(prompt_ids, conds_flat, cond_lens, prompt_count)?;
        let summary = h.inner.train_step(&prompts).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            [
                "video_grpo/kl",
                "video_grpo/clip_fraction",
                "video_grpo/raw_reward_mean",
                "video_grpo/temporal_penalty_mean",
            ],
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_self_forcing_video_trainer_new(
    config: *const SynopRlSelfForcingConfig,
    generator_fn: Option<SynopRlGeneratorFn>,
    generator_apply_step_fn: Option<SynopRlGeneratorApplyStepFn>,
    real_score_fn: Option<SynopRlGeneratorFn>,
    fake_score_fn: Option<SynopRlGeneratorFn>,
    update_fake_score_fn: Option<SynopRlScoreCriticUpdateFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopSelfForcingVideoTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let gen_cb = require_cb(generator_fn, "generator_fn")?;
        let gen_step_cb = require_cb(generator_apply_step_fn, "generator_apply_step_fn")?;
        let real_cb = require_cb(real_score_fn, "real_score_fn")?;
        let fake_cb = require_cb(fake_score_fn, "fake_score_fn")?;
        let upd_fake_cb = require_cb(update_fake_score_fn, "update_fake_score_fn")?;

        let rust_cfg = SelfForcingConfig {
            train: make_train_config(
                cfg.learning_rate,
                cfg.max_grad_norm,
                cfg.weight_sync_every,
            ),
            fake_score_lr: cfg.fake_score_lr,
            fake_score_steps_per_gen_step: cfg.fake_score_steps_per_gen_step as usize,
            normalize_dmd_grad: cfg.normalize_dmd_grad != 0,
            boundary_continuity_weight: cfg.boundary_continuity_weight,
            grad_horizon_chunks: if cfg.grad_horizon_chunks > 0 {
                Some(cfg.grad_horizon_chunks as usize)
            } else {
                None
            },
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let generator = CxxGeneratorBackend {
            generate_fn: gen_cb,
            apply_step_fn: gen_step_cb,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let score_critic = CxxScoreCriticBackend {
            real_score_fn: real_cb,
            fake_score_fn: fake_cb,
            update_fake_fn: upd_fake_cb,
            gan_logit_fn: None,
            update_gan_fn: None,
            owner: Arc::clone(&owner),
        };
        let mut trainer =
            SelfForcingVideoTrainer::new(rust_cfg, generator, score_critic).map_err(map_rl_err)?;
        if cfg.weight_sync_every > 0 {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopSelfForcingVideoTrainerHandle {
            inner: trainer,
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_self_forcing_video_trainer_free(
    handle: *mut SynopSelfForcingVideoTrainerHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_self_forcing_video_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_self_forcing_video_trainer_step(
    handle: *mut SynopSelfForcingVideoTrainerHandle,
    chunk_noises_flat: *const f32,
    chunk_diff_noises_flat: *const f32,
    chunk_timesteps_flat: *const f32,
    chunks_per_item: *const usize,
    chunk_latent_dim: usize,
    prompt_conds_flat: *const f32,
    prompt_cond_lens: *const usize,
    item_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        if chunk_latent_dim == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "chunk_latent_dim must be >= 1".to_owned(),
            ));
        }
        let k_lens = require_slice(chunks_per_item, item_count, "chunks_per_item")?;
        let c_lens = require_slice(prompt_cond_lens, item_count, "prompt_cond_lens")?;
        let total_chunks = checked_sum_lens(k_lens, "chunks_per_item")?;
        let total_latents = total_chunks.checked_mul(chunk_latent_dim).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "total_chunks * chunk_latent_dim overflow".to_owned(),
            )
        })?;
        let total_conds = checked_sum_lens(c_lens, "prompt_cond_lens")?;
        let noises = require_slice(chunk_noises_flat, total_latents, "chunk_noises_flat")?;
        let diff_noises = require_slice(
            chunk_diff_noises_flat,
            total_latents,
            "chunk_diff_noises_flat",
        )?;
        let ts = require_slice(chunk_timesteps_flat, total_chunks, "chunk_timesteps_flat")?;
        let conds = require_slice(prompt_conds_flat, total_conds, "prompt_conds_flat")?;

        let mut items = Vec::with_capacity(item_count);
        let mut chunk_off = 0usize;
        let mut cond_off = 0usize;
        for i in 0..item_count {
            let k = k_lens[i];
            let cl = c_lens[i];
            let mut cn = Vec::with_capacity(k);
            let mut cdn = Vec::with_capacity(k);
            for c in 0..k {
                let lo = (chunk_off + c) * chunk_latent_dim;
                let hi = lo + chunk_latent_dim;
                cn.push(noises[lo..hi].to_vec());
                cdn.push(diff_noises[lo..hi].to_vec());
            }
            items.push(SelfForcingVideoItem {
                chunk_noises: cn,
                chunk_diff_noises: cdn,
                chunk_timesteps: ts[chunk_off..chunk_off + k].to_vec(),
                prompt_conditioning: conds[cond_off..cond_off + cl].to_vec(),
            });
            chunk_off += k;
            cond_off += cl;
        }
        let summary = h.inner.train_step(&items).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            [
                "self_forcing/dmd_loss",
                "self_forcing/fake_critic_loss",
                "self_forcing/boundary_loss",
                "self_forcing/total_chunks",
            ],
        );
        Ok(())
    })
}

// ============================================================================
// 4. Audio LM Trainers (3): AudioLmGRPO, AudioLmDPO, AudioLmOPD
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_audio_lm_grpo_trainer_new(
    config: *const SynopRlAudioLmGrpoConfig,
    policy_log_probs_fn: Option<SynopRlAudioLmVecFn>,
    policy_apply_step_fn: Option<SynopRlApplyStepFn>,
    rollout_fn: Option<SynopRlAudioLmRolloutFn>,
    reward_fn: Option<SynopRlAudioLmRewardFn>,
    ref_log_probs_fn: Option<SynopRlAudioLmVecFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopAudioLmGrpoTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lp_cb = require_cb(policy_log_probs_fn, "policy_log_probs_fn")?;
        let step_cb = require_cb(policy_apply_step_fn, "policy_apply_step_fn")?;
        let roll_cb = require_cb(rollout_fn, "rollout_fn")?;
        let rew_cb = require_cb(reward_fn, "reward_fn")?;

        let kl_estimator = parse_kl_kind(cfg.kl_kind)?;
        let advantage_kind = parse_advantage_kind(cfg.advantage_kind)?;
        let (num_codebooks, codebook_weights) =
            validate_codebooks(cfg.num_codebooks, &cfg.codebook_weights)?;
        let max_text_len = resolve_cap(cfg.max_text_len, DEFAULT_MAX_TEXT_LEN, "max_text_len")?;
        let max_audio_frames = resolve_cap(
            cfg.max_audio_frames,
            DEFAULT_MAX_AUDIO_FRAMES,
            "max_audio_frames",
        )?;

        let rust_cfg = AudioLmGrpoConfig {
            train: make_train_config(
                cfg.learning_rate,
                cfg.max_grad_norm,
                cfg.weight_sync_every,
            ),
            group_size: cfg.group_size as usize,
            ppo_epochs: cfg.ppo_epochs as usize,
            clip_low: cfg.clip_low,
            clip_high: cfg.clip_high,
            kl_beta: cfg.kl_beta,
            kl_estimator,
            advantage_kind,
            text_weight: cfg.text_weight,
            codebook_weights,
            alignment_penalty_weight: cfg.alignment_penalty_weight,
            min_frames_per_tok: cfg.min_frames_per_tok,
            max_frames_per_tok: cfg.max_frames_per_tok,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let policy = CxxAudioLmPolicyBackend {
            log_probs_fn: lp_cb,
            apply_step_fn: step_cb,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let rollout: Arc<dyn RolloutBackend> = Arc::new(CxxAudioLmRolloutBackend {
            rollout_fn: roll_cb,
            num_codebooks,
            max_text_len,
            max_audio_frames,
            owner: Arc::clone(&owner),
            next_sample_id: AtomicU64::new(1),
        });
        let reward = make_cxx_audio_lm_reward_fn(
            "cxx_audio_lm_grpo_reward".to_owned(),
            rew_cb,
            Arc::clone(&owner),
        );
        let mut trainer =
            AudioLmGrpoTrainer::new(rust_cfg, policy, rollout, reward).map_err(map_rl_err)?;
        if let Some(rf) = ref_log_probs_fn {
            trainer = trainer.with_ref_policy(Arc::new(CxxAudioLmRefPolicy {
                ref_fn: rf,
                owner: Arc::clone(&owner),
            }));
        } else if cfg.use_cached_ref != 0 {
            trainer = trainer.with_ref_policy(Arc::new(CachedRefPolicy));
        }
        if cfg.weight_sync_every > 0 {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopAudioLmGrpoTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_audio_lm_grpo_trainer_free(handle: *mut SynopAudioLmGrpoTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_audio_lm_grpo_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_audio_lm_grpo_trainer_step(
    handle: *mut SynopAudioLmGrpoTrainerHandle,
    prompt_ids: *const u64,
    prompt_tokens_flat: *const u32,
    prompt_token_lens: *const usize,
    prompt_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let prompts = build_prompts_from_flat(
            prompt_ids,
            prompt_tokens_flat,
            prompt_token_lens,
            prompt_count,
        )?;
        let summary = h.inner.train_step(&prompts).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            [
                "audio_lm_grpo/kl",
                "audio_lm_grpo/clip_fraction",
                "audio_lm_grpo/raw_reward_mean",
                "audio_lm_grpo/alignment_penalty",
            ],
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_audio_lm_dpo_trainer_new(
    config: *const SynopRlAudioLmDpoConfig,
    policy_log_probs_fn: Option<SynopRlAudioLmVecFn>,
    policy_apply_step_fn: Option<SynopRlApplyStepFn>,
    ref_log_probs_fn: Option<SynopRlAudioLmVecFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopAudioLmDpoTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lp_cb = require_cb(policy_log_probs_fn, "policy_log_probs_fn")?;
        let step_cb = require_cb(policy_apply_step_fn, "policy_apply_step_fn")?;

        let loss_kind = parse_dpo_kind(cfg.dpo_kind, cfg.label_smoothing, cfg.simpo_gamma)?;
        let (num_codebooks, codebook_weights) =
            validate_codebooks(cfg.num_codebooks, &cfg.codebook_weights)?;
        let rust_cfg = AudioLmDpoConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, 0),
            beta: cfg.beta,
            loss_kind,
            text_weight: cfg.text_weight,
            codebook_weights,
            length_normalize: cfg.length_normalize != 0,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let policy = CxxAudioLmPolicyBackend {
            log_probs_fn: lp_cb,
            apply_step_fn: step_cb,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let ref_policy: Option<Arc<dyn ReferencePolicy>> = if let Some(rf) = ref_log_probs_fn {
            Some(Arc::new(CxxAudioLmRefPolicy {
                ref_fn: rf,
                owner: Arc::clone(&owner),
            }))
        } else if cfg.use_cached_ref != 0 {
            Some(Arc::new(CachedRefPolicy))
        } else {
            None
        };
        let trainer = AudioLmDpoTrainer::new(rust_cfg, policy, ref_policy).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopAudioLmDpoTrainerHandle {
            inner: trainer,
            num_codebooks,
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_audio_lm_dpo_trainer_free(handle: *mut SynopAudioLmDpoTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_audio_lm_dpo_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_audio_lm_dpo_trainer_step(
    handle: *mut SynopAudioLmDpoTrainerHandle,
    prompt_ids: *const u64,
    chosen_text_ids_flat: *const u32,
    chosen_text_lens: *const usize,
    chosen_cb_tokens_flat: *const u32,
    chosen_audio_frames: *const usize,
    rejected_text_ids_flat: *const u32,
    rejected_text_lens: *const usize,
    rejected_cb_tokens_flat: *const u32,
    rejected_audio_frames: *const usize,
    pair_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let q_cnt = h.num_codebooks;

        let pids = require_slice(prompt_ids, pair_count, "prompt_ids")?;
        let ct_lens = require_slice(chosen_text_lens, pair_count, "chosen_text_lens")?;
        let ca_lens = require_slice(chosen_audio_frames, pair_count, "chosen_audio_frames")?;
        let rt_lens = require_slice(rejected_text_lens, pair_count, "rejected_text_lens")?;
        let ra_lens = require_slice(rejected_audio_frames, pair_count, "rejected_audio_frames")?;

        let ct_total = checked_sum_lens(ct_lens, "chosen_text_lens")?;
        let ca_total = checked_sum_lens(ca_lens, "chosen_audio_frames")?
            .checked_mul(q_cnt)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "chosen audio token count overflow".to_owned()))?;
        let rt_total = checked_sum_lens(rt_lens, "rejected_text_lens")?;
        let ra_total = checked_sum_lens(ra_lens, "rejected_audio_frames")?
            .checked_mul(q_cnt)
            .ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    "rejected audio token count overflow".to_owned(),
                )
            })?;

        let ct_flat = require_slice(chosen_text_ids_flat, ct_total, "chosen_text_ids_flat")?;
        let ca_flat = require_slice(chosen_cb_tokens_flat, ca_total, "chosen_cb_tokens_flat")?;
        let rt_flat = require_slice(rejected_text_ids_flat, rt_total, "rejected_text_ids_flat")?;
        let ra_flat = require_slice(rejected_cb_tokens_flat, ra_total, "rejected_cb_tokens_flat")?;

        let mut pairs = Vec::with_capacity(pair_count);
        let mut ct_off = 0usize;
        let mut ca_off = 0usize;
        let mut rt_off = 0usize;
        let mut ra_off = 0usize;
        for i in 0..pair_count {
            let ctl = ct_lens[i];
            let caf = ca_lens[i];
            let rtl = rt_lens[i];
            let raf = ra_lens[i];
            let mut chosen_cbs = Vec::with_capacity(q_cnt);
            for q in 0..q_cnt {
                let lo = ca_off + q * caf;
                chosen_cbs.push(ca_flat[lo..lo + caf].to_vec());
            }
            let mut rejected_cbs = Vec::with_capacity(q_cnt);
            for q in 0..q_cnt {
                let lo = ra_off + q * raf;
                rejected_cbs.push(ra_flat[lo..lo + raf].to_vec());
            }
            pairs.push(PreferencePair {
                prompt_id: pids[i],
                chosen: AudioLmRollout {
                    text_ids: ct_flat[ct_off..ct_off + ctl].to_vec(),
                    text_old_log_probs: vec![0.0; ctl],
                    text_ref_log_probs: None,
                    codebook_tokens: chosen_cbs,
                    codebook_old_log_probs: vec![vec![0.0; caf]; q_cnt],
                    codebook_ref_log_probs: None,
                    alignment_spans: Vec::new(),
                    sample_rate_hz: 24_000,
                    frame_rate_hz: 25.0,
                    transcript: None,
                    speaker_embedding: Vec::new(),
                },
                rejected: AudioLmRollout {
                    text_ids: rt_flat[rt_off..rt_off + rtl].to_vec(),
                    text_old_log_probs: vec![0.0; rtl],
                    text_ref_log_probs: None,
                    codebook_tokens: rejected_cbs,
                    codebook_old_log_probs: vec![vec![0.0; raf]; q_cnt],
                    codebook_ref_log_probs: None,
                    alignment_spans: Vec::new(),
                    sample_rate_hz: 24_000,
                    frame_rate_hz: 25.0,
                    transcript: None,
                    speaker_embedding: Vec::new(),
                },
            });
            ct_off += ctl;
            ca_off += q_cnt * caf;
            rt_off += rtl;
            ra_off += q_cnt * raf;
        }
        let summary = h.inner.train_step(&pairs).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            ["audio_lm_dpo/accuracy", "audio_lm_dpo/margin", "", ""],
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_audio_lm_opd_trainer_new(
    config: *const SynopRlAudioLmOpdConfig,
    student_log_probs_fn: Option<SynopRlAudioLmVecFn>,
    student_apply_step_fn: Option<SynopRlApplyStepFn>,
    rollout_fn: Option<SynopRlAudioLmRolloutFn>,
    teacher_log_probs_fn: Option<SynopRlAudioLmVecFn>,
    acoustic_ref_log_probs_fn: Option<SynopRlAudioLmVecFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopAudioLmOpdTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lp_cb = require_cb(student_log_probs_fn, "student_log_probs_fn")?;
        let step_cb = require_cb(student_apply_step_fn, "student_apply_step_fn")?;
        let roll_cb = require_cb(rollout_fn, "rollout_fn")?;
        let tea_cb = require_cb(teacher_log_probs_fn, "teacher_log_probs_fn")?;

        let mode = match cfg.mode {
            SYNOP_RL_AUDIO_OPD_SPEECH_TO_SPEECH => AudioLmOpdMode::SpeechToSpeech,
            SYNOP_RL_AUDIO_OPD_TEXT_TO_AUDIO => AudioLmOpdMode::TextTeacherToAudioStudent,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown audio_lm_opd mode {other} (expected 0 or 1)"),
                ))
            }
        };
        let divergence = parse_opd_kind(cfg.opd_kind, cfg.jsd_beta, cfg.skew_alpha)?;
        let (num_codebooks, codebook_weights) =
            validate_codebooks(cfg.num_codebooks, &cfg.codebook_weights)?;
        let max_text_len = resolve_cap(cfg.max_text_len, DEFAULT_MAX_TEXT_LEN, "max_text_len")?;
        let max_audio_frames = resolve_cap(
            cfg.max_audio_frames,
            DEFAULT_MAX_AUDIO_FRAMES,
            "max_audio_frames",
        )?;

        let rust_cfg = AudioLmOpdConfig {
            train: make_train_config(
                cfg.learning_rate,
                cfg.max_grad_norm,
                cfg.weight_sync_every,
            ),
            group_size: cfg.group_size as usize,
            mode,
            divergence,
            text_weight: cfg.text_weight,
            codebook_weights,
            acoustic_anchor_weight: cfg.acoustic_anchor_weight,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let student = CxxAudioLmPolicyBackend {
            log_probs_fn: lp_cb,
            apply_step_fn: step_cb,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let rollout: Arc<dyn RolloutBackend> = Arc::new(CxxAudioLmRolloutBackend {
            rollout_fn: roll_cb,
            num_codebooks,
            max_text_len,
            max_audio_frames,
            owner: Arc::clone(&owner),
            next_sample_id: AtomicU64::new(1),
        });
        let teacher: Arc<dyn TeacherPolicy> = Arc::new(CxxAudioLmTeacherPolicy {
            teacher_fn: tea_cb,
            text_only: mode == AudioLmOpdMode::TextTeacherToAudioStudent,
            owner: Arc::clone(&owner),
        });
        let mut trainer =
            AudioLmOpdTrainer::new(rust_cfg, student, rollout, teacher).map_err(map_rl_err)?;
        if let Some(rf) = acoustic_ref_log_probs_fn {
            trainer = trainer.with_acoustic_ref(Arc::new(CxxAudioLmRefPolicy {
                ref_fn: rf,
                owner: Arc::clone(&owner),
            }));
        }
        if cfg.weight_sync_every > 0 {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopAudioLmOpdTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_audio_lm_opd_trainer_free(handle: *mut SynopAudioLmOpdTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_audio_lm_opd_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_audio_lm_opd_trainer_step(
    handle: *mut SynopAudioLmOpdTrainerHandle,
    prompt_ids: *const u64,
    prompt_tokens_flat: *const u32,
    prompt_token_lens: *const usize,
    prompt_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let prompts = build_prompts_from_flat(
            prompt_ids,
            prompt_tokens_flat,
            prompt_token_lens,
            prompt_count,
        )?;
        let summary = h.inner.train_step(&prompts).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            ["audio_lm_opd/text_loss", "audio_lm_opd/audio_loss", "", ""],
        );
        Ok(())
    })
}

// ============================================================================
// 5. Distillation Trainers (2): DMD / DMD2 & sCM
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_dmd_trainer_new(
    config: *const SynopRlDmdConfig,
    generator_fn: Option<SynopRlGeneratorFn>,
    generator_apply_step_fn: Option<SynopRlGeneratorApplyStepFn>,
    real_score_fn: Option<SynopRlGeneratorFn>,
    fake_score_fn: Option<SynopRlGeneratorFn>,
    update_fake_score_fn: Option<SynopRlScoreCriticUpdateFn>,
    gan_logit_fn: Option<SynopRlGanLogitFn>,
    update_gan_fn: Option<SynopRlGanUpdateFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopDmdTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let gen_cb = require_cb(generator_fn, "generator_fn")?;
        let gen_step_cb = require_cb(generator_apply_step_fn, "generator_apply_step_fn")?;
        let real_cb = require_cb(real_score_fn, "real_score_fn")?;
        let fake_cb = require_cb(fake_score_fn, "fake_score_fn")?;
        let upd_fake_cb = require_cb(update_fake_score_fn, "update_fake_score_fn")?;

        let rust_cfg = DmdConfig {
            train: make_train_config(
                cfg.learning_rate,
                cfg.max_grad_norm,
                cfg.weight_sync_every,
            ),
            fake_score_lr: cfg.fake_score_lr,
            fake_score_steps_per_gen_step: cfg.fake_score_steps_per_gen_step as usize,
            normalize_dmd_grad: cfg.normalize_dmd_grad != 0,
            gan_weight: cfg.gan_weight,
            regression_anchor_weight: cfg.regression_anchor_weight,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let generator = CxxGeneratorBackend {
            generate_fn: gen_cb,
            apply_step_fn: gen_step_cb,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let score_critic = CxxScoreCriticBackend {
            real_score_fn: real_cb,
            fake_score_fn: fake_cb,
            update_fake_fn: upd_fake_cb,
            gan_logit_fn,
            update_gan_fn,
            owner: Arc::clone(&owner),
        };
        let mut trainer = DmdTrainer::new(rust_cfg, generator, score_critic).map_err(map_rl_err)?;
        if cfg.weight_sync_every > 0 {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopDmdTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dmd_trainer_free(handle: *mut SynopDmdTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_dmd_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_dmd_trainer_step(
    handle: *mut SynopDmdTrainerHandle,
    noises_flat: *const f32,
    diff_noises_flat: *const f32,
    latent_lens: *const usize,
    conds_flat: *const f32,
    cond_lens: *const usize,
    timesteps: *const f32,
    real_samples_flat: *const f32,
    ode_anchors_flat: *const f32,
    batch_size: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let llens = require_slice(latent_lens, batch_size, "latent_lens")?;
        let clens = require_slice(cond_lens, batch_size, "cond_lens")?;
        let ts = require_slice(timesteps, batch_size, "timesteps")?;
        let l_total = checked_sum_lens(llens, "latent_lens")?;
        let c_total = checked_sum_lens(clens, "cond_lens")?;
        let noises = require_slice(noises_flat, l_total, "noises_flat")?;
        let diff_noises = require_slice(diff_noises_flat, l_total, "diff_noises_flat")?;
        let conds = require_slice(conds_flat, c_total, "conds_flat")?;
        let reals = optional_f32_slice(real_samples_flat, l_total, "real_samples_flat")?;
        let anchors = optional_f32_slice(ode_anchors_flat, l_total, "ode_anchors_flat")?;

        let mut items = Vec::with_capacity(batch_size);
        let mut l_off = 0usize;
        let mut c_off = 0usize;
        for i in 0..batch_size {
            let ll = llens[i];
            let cl = clens[i];
            items.push(DmdBatchItem {
                noise: noises[l_off..l_off + ll].to_vec(),
                conditioning: conds[c_off..c_off + cl].to_vec(),
                diffusion_noise: diff_noises[l_off..l_off + ll].to_vec(),
                timestep: ts[i],
                real_sample: reals.map(|r| r[l_off..l_off + ll].to_vec()),
                ode_anchor: anchors.map(|a| a[l_off..l_off + ll].to_vec()),
            });
            l_off += ll;
            c_off += cl;
        }
        let summary = h.inner.train_step(&items).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            [
                "dmd/score_matching_loss",
                "dmd/fake_critic_loss",
                "dmd/anchor_loss",
                "dmd/gan_critic_loss",
            ],
        );
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_scm_trainer_new(
    config: *const SynopRlScmConfig,
    generator_fn: Option<SynopRlGeneratorFn>,
    generator_apply_step_fn: Option<SynopRlGeneratorApplyStepFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopScmTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let gen_cb = require_cb(generator_fn, "generator_fn")?;
        let gen_step_cb = require_cb(generator_apply_step_fn, "generator_apply_step_fn")?;

        let rust_cfg = ScmConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, 0),
            huber_c: cfg.huber_c,
            tangent_warmup_steps: cfg.tangent_warmup_steps as usize,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let generator = CxxGeneratorBackend {
            generate_fn: gen_cb,
            apply_step_fn: gen_step_cb,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let trainer = ScmTrainer::new(rust_cfg, generator).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopScmTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_scm_trainer_free(handle: *mut SynopScmTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_scm_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_scm_trainer_step(
    handle: *mut SynopScmTrainerHandle,
    clean_samples_flat: *const f32,
    noises_flat: *const f32,
    latent_lens: *const usize,
    conds_flat: *const f32,
    cond_lens: *const usize,
    t_highs: *const f32,
    t_lows: *const f32,
    batch_size: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let llens = require_slice(latent_lens, batch_size, "latent_lens")?;
        let clens = require_slice(cond_lens, batch_size, "cond_lens")?;
        let th = require_slice(t_highs, batch_size, "t_highs")?;
        let tl = require_slice(t_lows, batch_size, "t_lows")?;
        let l_total = checked_sum_lens(llens, "latent_lens")?;
        let c_total = checked_sum_lens(clens, "cond_lens")?;
        let clean = require_slice(clean_samples_flat, l_total, "clean_samples_flat")?;
        let noises = require_slice(noises_flat, l_total, "noises_flat")?;
        let conds = require_slice(conds_flat, c_total, "conds_flat")?;

        let mut items = Vec::with_capacity(batch_size);
        let mut l_off = 0usize;
        let mut c_off = 0usize;
        for i in 0..batch_size {
            let ll = llens[i];
            let cl = clens[i];
            items.push(ScmBatchItem {
                clean_sample: clean[l_off..l_off + ll].to_vec(),
                noise: noises[l_off..l_off + ll].to_vec(),
                conditioning: conds[c_off..c_off + cl].to_vec(),
                t_high: th[i],
                t_low: tl[i],
            });
            l_off += ll;
            c_off += cl;
        }
        let summary = h.inner.train_step(&items).map_err(map_rl_err)?;
        *out = step_summary_to_pod(&summary, ["scm/warmup_scale", "", "", ""]);
        Ok(())
    })
}

// ============================================================================
// Rust Unit Tests for All 14 Callback-Bridged Trainers
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr;
    use std::sync::atomic::AtomicUsize;

    unsafe extern "C" fn test_drop_counter(ud: *mut c_void) {
        if !ud.is_null() {
            let c = &*(ud as *const AtomicUsize);
            c.fetch_add(1, Ordering::SeqCst);
        }
    }

    unsafe extern "C" fn env_reset_cb(
        _idx: usize,
        _has_seed: bool,
        _seed: u64,
        _ud: *mut c_void,
        out_obs: *mut f32,
        obs_dim: usize,
    ) -> SynopStatus {
        for i in 0..obs_dim {
            *out_obs.add(i) = 0.25 * (i as f32 + 1.0);
        }
        SYNOP_OK
    }

    unsafe extern "C" fn env_step_cb(
        _idx: usize,
        _act: *const f32,
        _act_dim: usize,
        _ud: *mut c_void,
        out_obs: *mut f32,
        obs_dim: usize,
        out_rew: *mut f32,
        out_term: *mut bool,
        out_trunc: *mut bool,
    ) -> SynopStatus {
        for i in 0..obs_dim {
            *out_obs.add(i) = 0.5;
        }
        *out_rew = 1.0;
        *out_term = false;
        *out_trunc = false;
        SYNOP_OK
    }

    unsafe extern "C" fn ctrl_act_cb(
        _obs: *const f32,
        _obs_dim: usize,
        _ud: *mut c_void,
        out_act: *mut f32,
        act_dim: usize,
        out_lp: *mut f32,
        out_v: *mut f32,
    ) -> SynopStatus {
        for i in 0..act_dim {
            *out_act.add(i) = 0.1;
        }
        *out_lp = -0.5;
        *out_v = 0.4;
        SYNOP_OK
    }

    unsafe extern "C" fn ctrl_val_cb(
        _obs: *const f32,
        _obs_dim: usize,
        _ud: *mut c_void,
        out_v: *mut f32,
    ) -> SynopStatus {
        *out_v = 0.4;
        SYNOP_OK
    }

    unsafe extern "C" fn ctrl_eval_cb(
        _obs: *const f32,
        _obs_dim: usize,
        _act: *const f32,
        _act_dim: usize,
        _ud: *mut c_void,
        out_lp: *mut f32,
        out_v: *mut f32,
        out_ent: *mut f32,
    ) -> SynopStatus {
        *out_lp = -0.45;
        *out_v = 0.5;
        *out_ent = 0.2;
        SYNOP_OK
    }

    unsafe extern "C" fn ctrl_upd_cb(
        _obs: *const f32,
        _obs_dim: usize,
        _act: *const f32,
        _stride: usize,
        _lpg: *const f32,
        _rets: *const f32,
        _cnt: usize,
        _vfc: f64,
        _lr: f64,
        _hc: bool,
        _c: f64,
        _ud: *mut c_void,
        out_gn: *mut f64,
        _gen: *mut u64,
    ) -> SynopStatus {
        *out_gn = 0.3;
        SYNOP_OK
    }

    #[test]
    fn env_ppo_ffi_live_step_and_drop() {
        let drops = AtomicUsize::new(0);
        let cfg = SynopRlEnvPpoConfig {
            learning_rate: 3e-4,
            max_grad_norm: 0.5,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_range: 0.2,
            vf_coef: 0.5,
            entropy_coef: 0.01,
            seed: 42,
            num_envs: 2,
            obs_dim: 4,
            action_dim: 2,
            rollout_steps: 4,
            ppo_epochs: 2,
            is_discrete: 0,
            _pad0: [0; 3],
        };
        let mut h: *mut SynopEnvPpoTrainerHandle = ptr::null_mut();
        let st = synop_rl_env_ppo_trainer_new(
            &cfg,
            Some(ctrl_act_cb),
            Some(ctrl_val_cb),
            Some(ctrl_eval_cb),
            Some(ctrl_upd_cb),
            Some(env_reset_cb),
            Some(env_step_cb),
            (&drops as *const AtomicUsize) as *mut c_void,
            Some(test_drop_counter),
            &mut h,
        );
        assert_eq!(st, SYNOP_OK);
        let mut sum = SynopRlStepSummary::default();
        assert_eq!(synop_rl_env_ppo_trainer_step(h, &mut sum), SYNOP_OK);
        assert_eq!(sum.step, 1);
        assert!(sum.loss.is_finite());
        assert!(sum.weight_generation >= 1);
        synop_rl_env_ppo_trainer_free(h);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn sac_dqn_dreamer_ffi_live_steps() {
        unsafe extern "C" fn sac_sample(
            _o: *const f32,
            _od: usize,
            _det: bool,
            _ud: *mut c_void,
            oa: *mut f32,
            ad: usize,
            olp: *mut f32,
        ) -> SynopStatus {
            for i in 0..ad {
                *oa.add(i) = 0.2;
            }
            *olp = -0.7;
            SYNOP_OK
        }
        unsafe extern "C" fn sac_q(
            _o: *const f32,
            _od: usize,
            _a: *const f32,
            _ad: usize,
            _ud: *mut c_void,
            q1: *mut f32,
            q2: *mut f32,
        ) -> SynopStatus {
            *q1 = 1.2;
            *q2 = 1.1;
            SYNOP_OK
        }
        unsafe extern "C" fn sac_uc(
            _o: *const f32,
            _od: usize,
            _a: *const f32,
            _ad: usize,
            _t: *const f32,
            _w: *const f32,
            _c: usize,
            _lr: f64,
            _ud: *mut c_void,
            gn: *mut f64,
            _gen: *mut u64,
        ) -> SynopStatus {
            *gn = 0.2;
            SYNOP_OK
        }
        unsafe extern "C" fn sac_ua(
            _o: *const f32,
            _od: usize,
            _c: usize,
            _al: f64,
            _lr: f64,
            _ud: *mut c_void,
            gn: *mut f64,
            _gen: *mut u64,
        ) -> SynopStatus {
            *gn = 0.15;
            SYNOP_OK
        }
        unsafe extern "C" fn soft_upd(_tau: f64, _ud: *mut c_void) -> SynopStatus {
            SYNOP_OK
        }

        let sac_cfg = SynopRlSacConfig {
            learning_rate: 3e-4,
            max_grad_norm: 1.0,
            gamma: 0.99,
            tau: 0.005,
            initial_alpha: 0.2,
            target_entropy: -2.0,
            alpha_lr: 3e-4,
            per_alpha: 0.6,
            per_beta: 0.4,
            seed: 7,
            obs_dim: 3,
            action_dim: 2,
            batch_size: 4,
            learning_starts: 4,
            replay_capacity: 64,
            auto_alpha: 1,
            use_prioritized_replay: 1,
            _pad0: [0; 2],
        };
        let mut sh: *mut SynopSacTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_sac_trainer_new(
                &sac_cfg,
                Some(sac_sample),
                Some(sac_q),
                Some(sac_q),
                Some(sac_uc),
                Some(sac_ua),
                Some(soft_upd),
                Some(env_reset_cb),
                Some(env_step_cb),
                ptr::null_mut(),
                None,
                &mut sh
            ),
            SYNOP_OK
        );
        let mut sum = SynopRlStepSummary::default();
        assert_eq!(synop_rl_sac_trainer_step(sh, 4, &mut sum), SYNOP_OK);
        assert_eq!(sum.step, 1);
        assert!(sum.loss.is_finite() && sum.weight_generation >= 1);
        synop_rl_sac_trainer_free(sh);

        unsafe extern "C" fn dqn_q(
            _o: *const f32,
            _od: usize,
            _ud: *mut c_void,
            oq: *mut f32,
            na: usize,
        ) -> SynopStatus {
            for i in 0..na {
                *oq.add(i) = 0.5 + 0.1 * (i as f32);
            }
            SYNOP_OK
        }
        unsafe extern "C" fn dqn_upd(
            _o: *const f32,
            _od: usize,
            _a: *const u32,
            _t: *const f32,
            _w: *const f32,
            _c: usize,
            _hd: f64,
            _lr: f64,
            _ud: *mut c_void,
            gn: *mut f64,
            _gen: *mut u64,
        ) -> SynopStatus {
            *gn = 0.25;
            SYNOP_OK
        }
        let dqn_cfg = SynopRlDqnConfig {
            learning_rate: 1e-3,
            max_grad_norm: 1.0,
            gamma: 0.99,
            target_tau: 1.0,
            huber_delta: 1.0,
            eps_start: 0.5,
            eps_end: 0.05,
            per_alpha: 0.6,
            per_beta: 0.4,
            seed: 9,
            obs_dim: 3,
            num_actions: 4,
            batch_size: 4,
            learning_starts: 4,
            target_update_every: 1,
            eps_decay_steps: 100,
            replay_capacity: 64,
            use_prioritized_replay: 0,
            _pad0: [0; 3],
        };
        let mut dh: *mut SynopDqnTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_dqn_trainer_new(
                &dqn_cfg,
                Some(dqn_q),
                Some(dqn_q),
                Some(dqn_upd),
                Some(soft_upd),
                Some(env_reset_cb),
                Some(env_step_cb),
                ptr::null_mut(),
                None,
                &mut dh
            ),
            SYNOP_OK
        );
        assert_eq!(synop_rl_dqn_trainer_step(dh, 4, &mut sum), SYNOP_OK);
        assert_eq!(sum.step, 1);
        assert!(sum.loss.is_finite() && sum.weight_generation >= 1);
        synop_rl_dqn_trainer_free(dh);

        unsafe extern "C" fn wm_upd(
            _o: *const f32,
            _od: usize,
            _a: *const f32,
            _ad: usize,
            _r: *const f32,
            _no: *const f32,
            _term: *const u8,
            _c: usize,
            _lr: f64,
            _ud: *mut c_void,
            out: *mut SynopRlWorldModelUpdateStats,
        ) -> SynopStatus {
            *out = SynopRlWorldModelUpdateStats {
                dynamics_kl: 0.1,
                recon_loss: 0.2,
                reward_loss: 0.05,
                continue_loss: 0.02,
                grad_norm: 0.4,
            };
            SYNOP_OK
        }
        unsafe extern "C" fn wm_img(
            _so: *const f32,
            b: usize,
            _od: usize,
            h: usize,
            ld: usize,
            ad: usize,
            _ud: *mut c_void,
            ol: *mut f32,
            oa: *mut f32,
            orw: *mut f32,
            oc: *mut f32,
            ov: *mut f32,
            olp: *mut f32,
        ) -> SynopStatus {
            for i in 0..(b * h * ld) {
                *ol.add(i) = 0.1;
            }
            for i in 0..(b * h * ad) {
                *oa.add(i) = 0.05;
            }
            for i in 0..(b * h) {
                *orw.add(i) = 0.5;
                *oc.add(i) = 0.99;
                *ov.add(i) = 1.0;
                *olp.add(i) = -0.3;
            }
            SYNOP_OK
        }
        unsafe extern "C" fn wm_ac(
            _l: *const f32,
            _r: *const f32,
            _a: *const f32,
            _b: usize,
            _h: usize,
            _ld: usize,
            _lr: f64,
            _ud: *mut c_void,
            oal: *mut f64,
            ocl: *mut f64,
            ogn: *mut f64,
            _gen: *mut u64,
        ) -> SynopStatus {
            *oal = 0.2;
            *ocl = 0.15;
            *ogn = 0.3;
            SYNOP_OK
        }
        let dr_cfg = SynopRlDreamerConfig {
            learning_rate: 3e-4,
            max_grad_norm: 1.0,
            world_model_lr: 3e-4,
            gamma: 0.99,
            gae_lambda: 0.95,
            per_alpha: 0.6,
            per_beta: 0.4,
            seed: 11,
            obs_dim: 3,
            action_dim: 2,
            latent_dim: 4,
            batch_size: 4,
            learning_starts: 4,
            imagination_horizon: 3,
            replay_capacity: 64,
            use_prioritized_replay: 0,
            _pad0: [0; 3],
        };
        let mut wrh: *mut SynopDreamerTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_dreamer_trainer_new(
                &dr_cfg,
                Some(wm_upd),
                Some(wm_img),
                Some(wm_ac),
                Some(ctrl_act_cb),
                Some(env_reset_cb),
                Some(env_step_cb),
                ptr::null_mut(),
                None,
                &mut wrh
            ),
            SYNOP_OK
        );
        assert_eq!(synop_rl_dreamer_trainer_step(wrh, 4, &mut sum), SYNOP_OK);
        assert_eq!(sum.step, 1);
        assert!(sum.loss.is_finite() && sum.weight_generation >= 1);
        synop_rl_dreamer_trainer_free(wrh);
    }

    #[test]
    fn generative_and_distill_ffi_live_steps() {
        unsafe extern "C" fn gen_fwd(
            inp: *const f32,
            ld: usize,
            _c: *const f32,
            _cd: usize,
            t: f32,
            _ud: *mut c_void,
            out: *mut f32,
            ol: usize,
        ) -> SynopStatus {
            for i in 0..ol.min(ld) {
                *out.add(i) = *inp.add(i) * (1.0 - 0.1 * t);
            }
            SYNOP_OK
        }
        unsafe extern "C" fn gen_step(
            _nf: *const f32,
            _nl: *const usize,
            _cf: *const f32,
            _cl: *const usize,
            _ts: *const f32,
            _gf: *const f32,
            _gl: *const usize,
            _b: usize,
            _lr: f64,
            _hc: bool,
            _c: f64,
            _ud: *mut c_void,
            gn: *mut f64,
            _gen: *mut u64,
        ) -> SynopStatus {
            *gn = 0.2;
            SYNOP_OK
        }
        unsafe extern "C" fn score_upd(
            _nf: *const f32,
            _nl: *const usize,
            _cf: *const f32,
            _cl: *const usize,
            _ts: *const f32,
            _tf: *const f32,
            _b: usize,
            _lr: f64,
            _ud: *mut c_void,
            gn: *mut f64,
        ) -> SynopStatus {
            *gn = 0.1;
            SYNOP_OK
        }

        // DMD
        let dmd_cfg = SynopRlDmdConfig {
            learning_rate: 1e-4,
            max_grad_norm: 1.0,
            fake_score_lr: 2e-4,
            gan_weight: 0.0,
            regression_anchor_weight: 0.1,
            fake_score_steps_per_gen_step: 2,
            weight_sync_every: 1,
            normalize_dmd_grad: 1,
            _pad0: [0; 7],
        };
        let mut dmd_h: *mut SynopDmdTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_dmd_trainer_new(
                &dmd_cfg,
                Some(gen_fwd),
                Some(gen_step),
                Some(gen_fwd),
                Some(gen_fwd),
                Some(score_upd),
                None,
                None,
                ptr::null_mut(),
                None,
                &mut dmd_h
            ),
            SYNOP_OK
        );
        let noises = [0.5f32, -0.3, 0.2, 0.1];
        let diff_n = [0.1f32, 0.2, -0.1, 0.05];
        let llens = [4usize];
        let conds = [1.0f32, 0.5];
        let clens = [2usize];
        let ts = [0.5f32];
        let anchor = [0.4f32, -0.2, 0.1, 0.0];
        let mut sum = SynopRlStepSummary::default();
        assert_eq!(
            synop_rl_dmd_trainer_step(
                dmd_h,
                noises.as_ptr(),
                diff_n.as_ptr(),
                llens.as_ptr(),
                conds.as_ptr(),
                clens.as_ptr(),
                ts.as_ptr(),
                ptr::null(),
                anchor.as_ptr(),
                1,
                &mut sum
            ),
            SYNOP_OK
        );
        assert_eq!(sum.step, 1);
        assert!(sum.loss.is_finite() && sum.weight_generation >= 1);
        synop_rl_dmd_trainer_free(dmd_h);

        // sCM
        let scm_cfg = SynopRlScmConfig {
            learning_rate: 1e-4,
            max_grad_norm: 1.0,
            huber_c: 0.05,
            tangent_warmup_steps: 4,
            _pad0: 0,
        };
        let mut scm_h: *mut SynopScmTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_scm_trainer_new(
                &scm_cfg,
                Some(gen_fwd),
                Some(gen_step),
                ptr::null_mut(),
                None,
                &mut scm_h
            ),
            SYNOP_OK
        );
        let th = [0.6f32];
        let tl = [0.4f32];
        assert_eq!(
            synop_rl_scm_trainer_step(
                scm_h,
                anchor.as_ptr(),
                noises.as_ptr(),
                llens.as_ptr(),
                conds.as_ptr(),
                clens.as_ptr(),
                th.as_ptr(),
                tl.as_ptr(),
                1,
                &mut sum
            ),
            SYNOP_OK
        );
        assert_eq!(sum.step, 1);
        assert!(sum.loss.is_finite() && sum.weight_generation >= 1);
        synop_rl_scm_trainer_free(scm_h);

        // SelfForcingVideo
        let sf_cfg = SynopRlSelfForcingConfig {
            learning_rate: 1e-4,
            max_grad_norm: 1.0,
            fake_score_lr: 2e-4,
            boundary_continuity_weight: 0.1,
            fake_score_steps_per_gen_step: 1,
            grad_horizon_chunks: 2,
            weight_sync_every: 1,
            normalize_dmd_grad: 1,
            _pad0: [0; 3],
        };
        let mut sf_h: *mut SynopSelfForcingVideoTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_self_forcing_video_trainer_new(
                &sf_cfg,
                Some(gen_fwd),
                Some(gen_step),
                Some(gen_fwd),
                Some(gen_fwd),
                Some(score_upd),
                ptr::null_mut(),
                None,
                &mut sf_h
            ),
            SYNOP_OK
        );
        let c_noises = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
        let c_diff = [0.05f32, -0.05, 0.1, -0.1, 0.05, 0.0];
        let c_ts = [0.4f32, 0.6];
        let c_per_item = [2usize];
        assert_eq!(
            synop_rl_self_forcing_video_trainer_step(
                sf_h,
                c_noises.as_ptr(),
                c_diff.as_ptr(),
                c_ts.as_ptr(),
                c_per_item.as_ptr(),
                3,
                conds.as_ptr(),
                clens.as_ptr(),
                1,
                &mut sum
            ),
            SYNOP_OK
        );
        assert_eq!(sum.step, 1);
        assert!(sum.loss.is_finite() && sum.weight_generation >= 1);
        synop_rl_self_forcing_video_trainer_free(sf_h);
    }
}
