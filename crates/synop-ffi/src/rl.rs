//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 6 Universal RL (`synop::rl` /
//! `synop-framework::rl`, 141/141 `pub use` parity + 100% `synop-node/src/rl.rs` parity).
//!
//! Note: `synop_rl_grpo_loss`, `synop_rl_opd_divergence_loss`, and `SynopGrpoLossResult`
//! are already exported by `crate` (`lib.rs` / `synop_c.h`). This module provides the
//! complete universal RL surface without colliding with those existing symbols:
//! - Advantages & returns: GRPO/Dr.GRPO, RLOO, GAE, Monte Carlo, n-step TD, Dreamer lambda-returns, symlog/symexp
//! - Policy/Preference/LLM/SFT/RM: KL K1/K2/K3, PPO-Clip, GRPO-Ex (full grads + KL kind),
//!   SFT masked CE, DPO/IPO/cDPO/SimPO, KTO, ORPO, Bradley-Terry
//! - On-Policy Distillation (OPD): OPD-Ex (Reverse/Forward/JSD/Skew KL + weights + grads), Hybrid RL+OPD advantage
//! - DMD / DMD2 & sCM: score matching grad, fake score denoising, GAN critic/gen, regression anchor, sCM consistency
//! - Diffusion / Flow / Video / Audio LM RL: DDPO/Flow-GRPO, Diffusion-DPO, ReFL, video temporal consistency,
//!   RVQ multi-codebook GRPO, audio-text alignment
//! - Classic Control / Offline / World Model RL: SAC (critic, actor, alpha), TD3, Double-DQN Huber,
//!   CQL conservative penalty, IQL expectile, World dynamics KL
//! - Opaque 8B RAII Replay Buffers: `UniformReplayBuffer`, `PrioritizedReplayBuffer`, `ReplayBatch`

use core::ffi::{c_char, c_void, CStr};
use core::ptr::NonNull;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use synop_framework::rl::{
    audio_text_alignment_loss, bradley_terry_reward_loss, cql_conservative_penalty,
    ddpo_flow_grpo_loss, diffusion_dpo_loss, dmd2_gan_critic_loss, dmd2_gan_generator_loss,
    dmd_regression_anchor_loss, dmd_score_matching_grad, double_dqn_huber_loss, dpo_loss,
    dreamer_lambda_returns, fake_score_denoising_loss, grpo_loss, iql_expectile_loss,
    kl_divergence, kto_loss, monte_carlo_returns, n_step_td_targets, opd_divergence_loss,
    opd_hybrid_advantage, orpo_loss, ppo_clip_loss, refl_direct_reward_loss,
    rvq_multi_codebook_grpo_loss, sac_actor_loss, sac_alpha_loss, sac_critic_loss,
    scm_consistency_loss, sft_masked_ce_loss, symexp, symlog, td3_actor_loss,
    video_temporal_consistency_loss, world_dynamics_kl_loss, Action, ActionSpace,
    ActorCriticAction, ActorCriticEval, AlignmentSpan, AudioLmDpoConfig, AudioLmDpoTrainer,
    AudioLmGrpoConfig, AudioLmGrpoTrainer, AudioLmOpdConfig, AudioLmOpdMode, AudioLmOpdTrainer,
    AudioLmRollout, CachedRefPolicy, CompositeReward, ControlActorCritic, DenoisingTrajectory,
    DifferentiableReward, DiffusionDpoConfig, DiffusionDpoTrainer, DmdBatchItem, DmdConfig,
    DmdTrainer, DpoConfig, DpoLossKind, DpoTrainer, DqnAgentBackend, DqnConfig, DqnTrainer,
    DreamerConfig, DreamerTrainer, Env, EnvPpoConfig, EnvPpoTrainer, EnvStep, EnvTransition,
    FlowGrpoConfig, FlowGrpoTrainer, FnReward, GaeEstimator, GaeOutput, GeneratorBackend,
    GrpoAdvantageKind, GrpoConfig, GrpoGroupNormalizer, GrpoTrainer, HotSwapWeightSync,
    KlEstimator, KtoSample, LocalServeRollout, LoraDisableRef, NoOpWeightSync, ObservationSpace,
    OpdConfig, OpdDivergenceKind, OpdLossOutput, OpdTrainer, PolicyBackend, PolicyLossOutput,
    PpoConfig, PpoTrainer, PreferenceAlgorithm, PreferenceLossOutput, PreferencePair,
    PrioritizedReplayBuffer, ReferencePolicy, ReflConfig, ReflTrainer, ReplayBatch, ReplayBuffer,
    RewardConfig, RewardFn, RewardOutcome, RewardTrainer, RlooEstimator, RolloutBackend,
    RolloutPrompt, RolloutSample, SacActorSample, SacAgentBackend, SacConfig, SacTrainer,
    SamplePayload, ScmBatchItem, ScmConfig, ScmTrainer, ScoreCriticBackend, SelfForcingConfig,
    SelfForcingVideoItem, SelfForcingVideoTrainer, SftConfig, SftSample, SftTrainer, SyncVecEnv,
    TeacherPolicy, TokenRollout, UniformReplayBuffer, VecEnv, VideoGrpoConfig, VideoGrpoTrainer,
    VideoTrajectory, WeightSyncPort, WeightSyncReceipt, WorldImaginationRollout, WorldModelBackend,
    WorldModelUpdateStats,
};
use synop_framework::{FrameworkError, FrameworkResult, StepSummary, TrainConfig};

use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut, FfiResult,
    SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER, SYNOP_ERR_RL,
    SYNOP_OK,
};

// ============================================================================
// Enum Tag Constants & Internal Helpers
// ============================================================================

pub const SYNOP_RL_KL_K1: u32 = 0;
pub const SYNOP_RL_KL_K2: u32 = 1;
pub const SYNOP_RL_KL_K3: u32 = 2;

pub const SYNOP_RL_DPO_SIGMOID: u32 = 0;
pub const SYNOP_RL_DPO_IPO: u32 = 1;
pub const SYNOP_RL_DPO_CDPO: u32 = 2;
pub const SYNOP_RL_DPO_SIMPO: u32 = 3;

pub const SYNOP_RL_OPD_REVERSE_KL: u32 = 0;
pub const SYNOP_RL_OPD_FORWARD_KL: u32 = 1;
pub const SYNOP_RL_OPD_JSD: u32 = 2;
pub const SYNOP_RL_OPD_SKEW_KL: u32 = 3;

pub const SYNOP_RL_GRPO_ADV_STANDARD: u32 = 0;
pub const SYNOP_RL_GRPO_ADV_DR_GRPO: u32 = 1;
pub const SYNOP_RL_GRPO_ADV_RLOO: u32 = 2;

pub const SYNOP_RL_PREF_ALGO_DPO_SIGMOID: u32 = 0;
pub const SYNOP_RL_PREF_ALGO_DPO_IPO: u32 = 1;
pub const SYNOP_RL_PREF_ALGO_DPO_CDPO: u32 = 2;
pub const SYNOP_RL_PREF_ALGO_DPO_SIMPO: u32 = 3;
pub const SYNOP_RL_PREF_ALGO_ORPO: u32 = 4;
pub const SYNOP_RL_PREF_ALGO_KTO: u32 = 5;

const DEFAULT_MAX_RESPONSE_LEN: usize = 256;
const HARD_MAX_RESPONSE_LEN: usize = 1_048_576;

/// Optional C99 destructor for caller-owned callback context.
pub type SynopRlDropFn = unsafe extern "C" fn(user_data: *mut c_void);

/// C99 callback scoring one token rollout sample (`*out_score`).
pub type SynopRlRewardSampleFn = unsafe extern "C" fn(
    sample_id: u64,
    group_id: u64,
    prompt_ids: *const u32,
    prompt_len: usize,
    response_ids: *const u32,
    response_len: usize,
    old_log_probs: *const f32,
    old_log_probs_len: usize,
    user_data: *mut c_void,
    out_score: *mut f32,
) -> SynopStatus;

/// C99 callback computing per-token log-probabilities or critic values for one token rollout.
pub type SynopRlSampleVecFn = unsafe extern "C" fn(
    sample_id: u64,
    group_id: u64,
    prompt_ids: *const u32,
    prompt_len: usize,
    response_ids: *const u32,
    response_len: usize,
    old_log_probs: *const f32,
    old_log_probs_len: usize,
    user_data: *mut c_void,
    out_values: *mut f32,
    out_len: usize,
) -> SynopStatus;

/// C99 callback applying one policy gradient step with flattened per-sample gradient signals.
pub type SynopRlApplyStepFn = unsafe extern "C" fn(
    grads_flat: *const f32,
    sample_grad_lens: *const usize,
    num_samples: usize,
    learning_rate: f64,
    has_max_grad_norm: bool,
    max_grad_norm: f64,
    user_data: *mut c_void,
    out_grad_norm: *mut f64,
    inout_weight_generation: *mut u64,
) -> SynopStatus;

/// C99 callback generating one token rollout for `(prompt_id, prompt_ids, group_member_idx)`.
pub type SynopRlRolloutSampleFn = unsafe extern "C" fn(
    prompt_id: u64,
    prompt_ids: *const u32,
    prompt_len: usize,
    group_member_idx: usize,
    user_data: *mut c_void,
    out_response_ids: *mut u32,
    out_old_log_probs: *mut f32,
    out_ref_log_probs: *mut f32,
    out_values: *mut f32,
    max_response_len: usize,
    out_response_len: *mut usize,
    out_has_ref_log_probs: *mut bool,
    out_has_values: *mut bool,
) -> SynopStatus;

/// C99 callback resetting environment instance `env_idx`.
pub type SynopRlEnvResetFn = unsafe extern "C" fn(
    env_idx: usize,
    has_seed: bool,
    seed: u64,
    user_data: *mut c_void,
    out_obs: *mut f32,
    obs_dim: usize,
) -> SynopStatus;

/// C99 callback stepping environment instance `env_idx` with continuous action.
pub type SynopRlEnvStepFn = unsafe extern "C" fn(
    env_idx: usize,
    action: *const f32,
    action_dim: usize,
    user_data: *mut c_void,
    out_obs: *mut f32,
    obs_dim: usize,
    out_reward: *mut f32,
    out_terminated: *mut bool,
    out_truncated: *mut bool,
) -> SynopStatus;

#[inline]
pub(crate) fn map_rl_err(e: FrameworkError) -> (SynopStatus, String) {
    let code = match &e {
        FrameworkError::InvalidConfig(_)
        | FrameworkError::ShapeMismatch { .. }
        | FrameworkError::EmptyBatch(_) => SYNOP_ERR_INVALID_ARG,
        FrameworkError::NumericalError(_) => SYNOP_ERR_NON_FINITE,
        _ => SYNOP_ERR_RL,
    };
    (code, format!("{e}"))
}

#[inline]
pub(crate) fn parse_kl_kind(kind: u32) -> FfiResult<KlEstimator> {
    match kind {
        SYNOP_RL_KL_K1 => Ok(KlEstimator::K1),
        SYNOP_RL_KL_K2 => Ok(KlEstimator::K2),
        SYNOP_RL_KL_K3 => Ok(KlEstimator::K3),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown kl_kind {other} (expected 0=K1, 1=K2, 2=K3)"),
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

#[inline]
fn write_optional_f32_slice(dst: *mut f32, src: &[f32], name: &str) -> FfiResult<()> {
    if !dst.is_null() {
        let out = require_slice_mut(dst, src.len(), name)?;
        out.copy_from_slice(src);
    }
    Ok(())
}

#[inline]
fn u8_flags_to_bools(ptr: *const u8, len: usize, name: &str) -> FfiResult<Vec<bool>> {
    let raw = require_slice(ptr, len, name)?;
    Ok(raw.iter().map(|&b| b != 0).collect())
}

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD scalar summary of `PolicyLossOutput` (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlPolicyLossSummary {
    pub total_loss: f64,
    pub policy_loss: f64,
    pub kl_loss: f64,
    pub entropy_bonus: f64,
    pub clip_fraction: f64,
    pub approx_kl: f64,
}

/// C99 POD scalar summary of `PreferenceLossOutput` (`40` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlPreferenceLossSummary {
    pub loss: f64,
    pub chosen_reward_mean: f64,
    pub rejected_reward_mean: f64,
    pub margin_mean: f64,
    pub accuracy: f64,
}

/// C99 POD scalar summary of `OpdLossOutput` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlOpdLossSummary {
    pub loss: f64,
    pub mean_log_ratio: f64,
}

/// C99 POD scalar summary of `diffusion_dpo_loss` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlDiffusionDpoSummary {
    pub loss: f64,
    pub implicit_margin: f64,
}

/// C99 POD scalar summary of `sac_alpha_loss` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlSacAlphaSummary {
    pub loss: f64,
    pub grad_log_alpha: f64,
}

/// C99 POD duplex audio-text alignment span (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlAlignmentSpan {
    pub text_start: u64,
    pub text_end: u64,
    pub audio_frame_start: u64,
    pub audio_frame_end: u64,
}

/// C99 POD metadata for one sampled replay transition (`40` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlReplayTransitionInfo {
    pub index: u64,
    pub weight: f32,
    pub reward: f32,
    pub log_prob: f32,
    pub value: f32,
    pub obs_len: u32,
    pub action_len: u32,
    pub next_obs_len: u32,
    pub terminated: u8,
    pub truncated: u8,
    pub done: u8,
    pub _pad0: u8,
}

/// C99 POD catalog anchoring all 141 `synop_framework::rl` `pub use` items (`32` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlCatalog {
    pub rl_pub_use_symbol_count: u32,
    pub loss_kernel_count: u32,
    pub advantage_estimator_count: u32,
    pub trainer_family_count: u32,
    pub replay_buffer_count: u32,
    pub adapter_count: u32,
    pub kl_estimator_count: u32,
    pub opd_divergence_count: u32,
}

/// C99 POD receipt returned by `NoOpWeightSync::sync_weights` (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlWeightSyncReceipt {
    pub generation: u64,
    pub synced_tensors: u64,
    pub backend_tag: [c_char; 32],
}

/// C99 POD step output metadata from `SyncVecEnv::step_all` (`16` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlEnvStepInfo {
    pub reward: f32,
    pub obs_len: u32,
    pub terminated: u8,
    pub truncated: u8,
    pub done: u8,
    pub episode_done: u8,
    pub _pad0: [u8; 4],
}

/// C99 POD trainer step summary (`64` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlStepSummary {
    pub step: u64,
    pub loss: f64,
    pub grad_norm: f64,
    pub weight_generation: u64,
    pub aux_metrics: [f64; 4],
}

/// C99 POD configuration for `GrpoTrainer` (`72` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlGrpoConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub clip_low: f64,
    pub clip_high: f64,
    pub kl_beta: f64,
    pub group_size: u32,
    pub ppo_epochs: u32,
    pub kl_kind: u32,
    pub advantage_kind: u32,
    pub max_response_len: u32,
    pub weight_sync_every: u32,
    pub use_cached_ref: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD configuration for `PpoTrainer` (`88` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlPpoConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub gamma: f64,
    pub gae_lambda: f64,
    pub clip_range: f64,
    pub vf_coef: f64,
    pub entropy_coef: f64,
    pub kl_coef: f64,
    pub ppo_epochs: u32,
    pub kl_kind: u32,
    pub max_response_len: u32,
    pub weight_sync_every: u32,
    pub use_cached_ref: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD configuration for `DpoTrainer` (`72` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlDpoConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub beta: f64,
    pub label_smoothing: f64,
    pub simpo_gamma: f64,
    pub orpo_lambda: f64,
    pub kto_desirable_w: f64,
    pub kto_undesirable_w: f64,
    pub algorithm: u32,
    pub length_normalize: u8,
    pub use_cached_ref: u8,
    pub _pad0: [u8; 2],
}

/// C99 POD configuration for `SftTrainer` (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlSftConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub completion_only: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD configuration for `OpdTrainer` (`72` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlOpdConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub distill_weight: f64,
    pub rl_weight: f64,
    pub clip_range: f64,
    pub jsd_beta: f64,
    pub skew_alpha: f64,
    pub group_size: u32,
    pub opd_kind: u32,
    pub max_response_len: u32,
    pub weight_sync_every: u32,
}

/// C99 POD configuration for `RewardTrainer` (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopRlRewardConfig {
    pub learning_rate: f64,
    pub max_grad_norm: f64,
    pub margin: f64,
}

const _: () = {
    assert!(core::mem::size_of::<SynopRlPolicyLossSummary>() == 48);
    assert!(core::mem::size_of::<SynopRlPreferenceLossSummary>() == 40);
    assert!(core::mem::size_of::<SynopRlOpdLossSummary>() == 16);
    assert!(core::mem::size_of::<SynopRlDiffusionDpoSummary>() == 16);
    assert!(core::mem::size_of::<SynopRlSacAlphaSummary>() == 16);
    assert!(core::mem::size_of::<SynopRlAlignmentSpan>() == 32);
    assert!(core::mem::size_of::<SynopRlReplayTransitionInfo>() == 40);
    assert!(core::mem::size_of::<SynopRlCatalog>() == 32);
    assert!(core::mem::size_of::<SynopRlWeightSyncReceipt>() == 48);
    assert!(core::mem::size_of::<SynopRlEnvStepInfo>() == 16);
    assert!(core::mem::size_of::<SynopRlStepSummary>() == 64);
    assert!(core::mem::size_of::<SynopRlGrpoConfig>() == 72);
    assert!(core::mem::size_of::<SynopRlPpoConfig>() == 88);
    assert!(core::mem::size_of::<SynopRlDpoConfig>() == 72);
    assert!(core::mem::size_of::<SynopRlSftConfig>() == 24);
    assert!(core::mem::size_of::<SynopRlOpdConfig>() == 72);
    assert!(core::mem::size_of::<SynopRlRewardConfig>() == 24);
};

fn policy_to_summary(out: &PolicyLossOutput) -> SynopRlPolicyLossSummary {
    SynopRlPolicyLossSummary {
        total_loss: out.total_loss,
        policy_loss: out.policy_loss,
        kl_loss: out.kl_loss,
        entropy_bonus: out.entropy_bonus,
        clip_fraction: out.clip_fraction,
        approx_kl: out.approx_kl,
    }
}

fn pref_to_summary(out: &PreferenceLossOutput) -> SynopRlPreferenceLossSummary {
    SynopRlPreferenceLossSummary {
        loss: out.loss,
        chosen_reward_mean: out.chosen_reward_mean,
        rejected_reward_mean: out.rejected_reward_mean,
        margin_mean: out.margin_mean,
        accuracy: out.accuracy,
    }
}

// ============================================================================
// Opaque 8-Byte RAII Handles (Replay Buffers & Batches)
// ============================================================================

pub struct SynopUniformReplayBufferHandle {
    pub(crate) inner: UniformReplayBuffer,
}

pub struct SynopPrioritizedReplayBufferHandle {
    pub(crate) inner: PrioritizedReplayBuffer,
}

pub struct SynopReplayBatchHandle {
    inner: ReplayBatch,
}

// ============================================================================
// Opaque 8-Byte RAII Handles (Live Estimators, Adapters & Callback Trainers)
// ============================================================================

pub struct SynopGrpoNormalizerHandle {
    inner: GrpoGroupNormalizer,
}

pub struct SynopRlooEstimatorHandle {
    inner: RlooEstimator,
}

pub struct SynopGaeEstimatorHandle {
    inner: GaeEstimator,
}

pub struct SynopNoOpWeightSyncHandle {
    inner: NoOpWeightSync,
}

pub struct SynopCachedRefPolicyHandle {
    inner: CachedRefPolicy,
    cache: BTreeMap<u64, RolloutSample>,
}

pub struct SynopCompositeRewardHandle {
    inner: CompositeReward,
}

pub struct SynopSyncVecEnvHandle {
    pub(crate) inner: SyncVecEnv,
    obs_dim: usize,
    action_dim: usize,
}

pub struct SynopGrpoTrainerHandle {
    inner: GrpoTrainer<CxxPolicyBackend>,
}

pub struct SynopPpoTrainerHandle {
    inner: PpoTrainer<CxxPolicyBackend>,
}

pub struct SynopDpoTrainerHandle {
    inner: DpoTrainer<CxxPolicyBackend>,
}

pub struct SynopSftTrainerHandle {
    inner: SftTrainer<CxxPolicyBackend>,
}

pub struct SynopOpdTrainerHandle {
    inner: OpdTrainer<CxxPolicyBackend>,
}

pub struct SynopRewardTrainerHandle {
    inner: RewardTrainer<CxxPolicyBackend>,
}

// ============================================================================
// 1. Advantages & Returns
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_rl_grpo_advantages(
    group_ids: *const u64,
    rewards: *const f32,
    len: usize,
    scale_by_std: bool,
    eps: f64,
    out_advantages: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let gids = require_slice(group_ids, len, "group_ids")?;
        let rews = require_slice(rewards, len, "rewards")?;
        let out = require_slice_mut(out_advantages, len, "out_advantages")?;
        let adv = GrpoGroupNormalizer { scale_by_std, eps }
            .compute(gids, rews)
            .map_err(map_rl_err)?;
        out.copy_from_slice(&adv);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_rloo_advantages(
    group_ids: *const u64,
    rewards: *const f32,
    len: usize,
    out_advantages: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let gids = require_slice(group_ids, len, "group_ids")?;
        let rews = require_slice(rewards, len, "rewards")?;
        let out = require_slice_mut(out_advantages, len, "out_advantages")?;
        let adv = RlooEstimator.compute(gids, rews).map_err(map_rl_err)?;
        out.copy_from_slice(&adv);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_gae_advantages(
    rewards: *const f32,
    values: *const f32,
    dones: *const u8,
    len: usize,
    last_value: f32,
    gamma: f64,
    gae_lambda: f64,
    normalize: bool,
    out_advantages: *mut f32,
    out_returns: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let rews = require_slice(rewards, len, "rewards")?;
        let vals = require_slice(values, len, "values")?;
        let done_flags = u8_flags_to_bools(dones, len, "dones")?;
        let res = GaeEstimator {
            gamma,
            lambda: gae_lambda,
            normalize,
        }
        .compute(rews, vals, &done_flags, last_value)
        .map_err(map_rl_err)?;
        write_optional_f32_slice(out_advantages, &res.advantages, "out_advantages")?;
        write_optional_f32_slice(out_returns, &res.returns, "out_returns")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_monte_carlo_returns(
    rewards: *const f32,
    dones: *const u8,
    len: usize,
    gamma: f64,
    out_returns: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let rews = require_slice(rewards, len, "rewards")?;
        let done_flags = u8_flags_to_bools(dones, len, "dones")?;
        let out = require_slice_mut(out_returns, len, "out_returns")?;
        let ret = monte_carlo_returns(rews, &done_flags, gamma).map_err(map_rl_err)?;
        out.copy_from_slice(&ret);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_n_step_td_targets(
    rewards: *const f32,
    dones: *const u8,
    bootstrap_values: *const f32,
    len: usize,
    gamma: f64,
    n_step: usize,
    out_targets: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let rews = require_slice(rewards, len, "rewards")?;
        let done_flags = u8_flags_to_bools(dones, len, "dones")?;
        let boot = require_slice(bootstrap_values, len, "bootstrap_values")?;
        let out = require_slice_mut(out_targets, len, "out_targets")?;
        let targets =
            n_step_td_targets(rews, &done_flags, boot, gamma, n_step).map_err(map_rl_err)?;
        out.copy_from_slice(&targets);
        Ok(())
    })
}

// ============================================================================
// 2. Policy / Preference / LLM / SFT / Reward Modeling
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_rl_kl_divergence(
    log_pi: f64,
    log_ref: f64,
    kl_kind: u32,
    out_kl: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_kl, "out_kl")?;
        if !log_pi.is_finite() || !log_ref.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite KL inputs: log_pi={log_pi}, log_ref={log_ref}"),
            ));
        }
        let kind = parse_kl_kind(kl_kind)?;
        *out = kl_divergence(log_pi, log_ref, kind);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_ppo_clip_loss(
    new_log_probs: *const f32,
    old_log_probs: *const f32,
    advantages: *const f32,
    len: usize,
    clip_low: f64,
    clip_high: f64,
    entropy_coef: f64,
    ref_log_probs: *const f32,
    kl_coef: f64,
    kl_kind: u32,
    out_summary: *mut SynopRlPolicyLossSummary,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let new_lp = require_slice(new_log_probs, len, "new_log_probs")?;
        let old_lp = require_slice(old_log_probs, len, "old_log_probs")?;
        let adv = require_slice(advantages, len, "advantages")?;
        let ref_lp = optional_f32_slice(ref_log_probs, len, "ref_log_probs")?;
        let kl = parse_kl_kind(kl_kind)?;
        let res = ppo_clip_loss(
            new_lp,
            old_lp,
            adv,
            clip_low,
            clip_high,
            entropy_coef,
            ref_lp,
            kl_coef,
            kl,
        )
        .map_err(map_rl_err)?;
        *out_sum = policy_to_summary(&res);
        write_optional_f32_slice(out_grads, &res.log_prob_grads, "out_grads")?;
        Ok(())
    })
}

/// Extended GRPO loss returning full `SynopRlPolicyLossSummary` + optional analytical gradients
/// and configurable `kl_kind` (complements `synop_rl_grpo_loss` in `synop_c.h`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_grpo_loss_ex(
    new_log_probs: *const f32,
    old_log_probs: *const f32,
    ref_log_probs: *const f32,
    advantages: *const f32,
    len: usize,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: u32,
    out_summary: *mut SynopRlPolicyLossSummary,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let new_lp = require_slice(new_log_probs, len, "new_log_probs")?;
        let old_lp = require_slice(old_log_probs, len, "old_log_probs")?;
        let ref_lp = optional_f32_slice(ref_log_probs, len, "ref_log_probs")?;
        let adv = require_slice(advantages, len, "advantages")?;
        let kl = parse_kl_kind(kl_kind)?;
        let res = grpo_loss(new_lp, old_lp, ref_lp, adv, clip_low, clip_high, kl_beta, kl)
            .map_err(map_rl_err)?;
        *out_sum = policy_to_summary(&res);
        write_optional_f32_slice(out_grads, &res.log_prob_grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sft_masked_ce_loss(
    token_log_probs: *const f32,
    loss_mask: *const u8,
    len: usize,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let lp = require_slice(token_log_probs, len, "token_log_probs")?;
        let mask = u8_flags_to_bools(loss_mask, len, "loss_mask")?;
        let (loss, grads) = sft_masked_ce_loss(lp, &mask).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_dpo_loss(
    policy_chosen_logp: *const f32,
    policy_rejected_logp: *const f32,
    ref_chosen_logp: *const f32,
    ref_rejected_logp: *const f32,
    len: usize,
    beta: f64,
    dpo_kind: u32,
    label_smoothing: f64,
    simpo_gamma: f64,
    out_summary: *mut SynopRlPreferenceLossSummary,
    out_chosen_grads: *mut f32,
    out_rejected_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let pc = require_slice(policy_chosen_logp, len, "policy_chosen_logp")?;
        let pr = require_slice(policy_rejected_logp, len, "policy_rejected_logp")?;
        let rc = optional_f32_slice(ref_chosen_logp, len, "ref_chosen_logp")?;
        let rr = optional_f32_slice(ref_rejected_logp, len, "ref_rejected_logp")?;
        let kind = match dpo_kind {
            SYNOP_RL_DPO_SIGMOID => DpoLossKind::Sigmoid,
            SYNOP_RL_DPO_IPO => DpoLossKind::Ipo,
            SYNOP_RL_DPO_CDPO => DpoLossKind::Cdpo { label_smoothing },
            SYNOP_RL_DPO_SIMPO => DpoLossKind::SimPo { gamma: simpo_gamma },
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown dpo_kind {other} (expected 0=Sigmoid, 1=IPO, 2=cDPO, 3=SimPO)"),
                ))
            }
        };
        let res = dpo_loss(pc, pr, rc, rr, beta, kind).map_err(map_rl_err)?;
        *out_sum = pref_to_summary(&res);
        write_optional_f32_slice(out_chosen_grads, &res.chosen_grads, "out_chosen_grads")?;
        write_optional_f32_slice(
            out_rejected_grads,
            &res.rejected_grads,
            "out_rejected_grads",
        )?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_kto_loss(
    policy_logp: *const f32,
    ref_logp: *const f32,
    desirable: *const u8,
    len: usize,
    beta: f64,
    desirable_weight: f64,
    undesirable_weight: f64,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let p = require_slice(policy_logp, len, "policy_logp")?;
        let r = require_slice(ref_logp, len, "ref_logp")?;
        let des = u8_flags_to_bools(desirable, len, "desirable")?;
        let (loss, grads) =
            kto_loss(p, r, &des, beta, desirable_weight, undesirable_weight).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_orpo_loss(
    chosen_avg_logp: *const f32,
    rejected_avg_logp: *const f32,
    len: usize,
    lam: f64,
    out_summary: *mut SynopRlPreferenceLossSummary,
    out_chosen_grads: *mut f32,
    out_rejected_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let c = require_slice(chosen_avg_logp, len, "chosen_avg_logp")?;
        let r = require_slice(rejected_avg_logp, len, "rejected_avg_logp")?;
        let res = orpo_loss(c, r, lam).map_err(map_rl_err)?;
        *out_sum = pref_to_summary(&res);
        write_optional_f32_slice(out_chosen_grads, &res.chosen_grads, "out_chosen_grads")?;
        write_optional_f32_slice(
            out_rejected_grads,
            &res.rejected_grads,
            "out_rejected_grads",
        )?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_bradley_terry_reward_loss(
    chosen_scores: *const f32,
    rejected_scores: *const f32,
    len: usize,
    margin: f64,
    out_summary: *mut SynopRlPreferenceLossSummary,
    out_chosen_grads: *mut f32,
    out_rejected_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let c = require_slice(chosen_scores, len, "chosen_scores")?;
        let r = require_slice(rejected_scores, len, "rejected_scores")?;
        let res = bradley_terry_reward_loss(c, r, margin).map_err(map_rl_err)?;
        *out_sum = pref_to_summary(&res);
        write_optional_f32_slice(out_chosen_grads, &res.chosen_grads, "out_chosen_grads")?;
        write_optional_f32_slice(
            out_rejected_grads,
            &res.rejected_grads,
            "out_rejected_grads",
        )?;
        Ok(())
    })
}

// ============================================================================
// 3. On-Policy Distillation (OPD / GKD)
// ============================================================================

/// Extended OPD divergence loss with optional weights, JSD `beta` / Skew-KL `alpha`,
/// `mean_log_ratio`, and analytical `out_grads` (complements `synop_rl_opd_divergence_loss`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_opd_divergence_loss_ex(
    student_log_probs: *const f32,
    teacher_log_probs: *const f32,
    weights: *const f32,
    len: usize,
    opd_kind: u32,
    beta: f64,
    alpha: f64,
    out_summary: *mut SynopRlOpdLossSummary,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let s = require_slice(student_log_probs, len, "student_log_probs")?;
        let t = require_slice(teacher_log_probs, len, "teacher_log_probs")?;
        let w = optional_f32_slice(weights, len, "weights")?;
        let kind = match opd_kind {
            SYNOP_RL_OPD_REVERSE_KL => OpdDivergenceKind::ReverseKl,
            SYNOP_RL_OPD_FORWARD_KL => OpdDivergenceKind::ForwardKl,
            SYNOP_RL_OPD_JSD => OpdDivergenceKind::GeneralizedJsd { beta },
            SYNOP_RL_OPD_SKEW_KL => OpdDivergenceKind::SkewKl { alpha },
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown opd_kind {other} (expected 0=ReverseKl, 1=ForwardKl, 2=JSD, 3=SkewKl)"),
                ))
            }
        };
        let res = opd_divergence_loss(s, t, w, kind).map_err(map_rl_err)?;
        *out_sum = SynopRlOpdLossSummary {
            loss: res.loss,
            mean_log_ratio: res.mean_log_ratio,
        };
        write_optional_f32_slice(out_grads, &res.student_log_prob_grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_opd_hybrid_advantage(
    student_log_probs: *const f32,
    teacher_log_probs: *const f32,
    len: usize,
    rl_advantage: f32,
    rl_weight: f64,
    opd_weight: f64,
    out_advantages: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_slice(student_log_probs, len, "student_log_probs")?;
        let t = require_slice(teacher_log_probs, len, "teacher_log_probs")?;
        let out = require_slice_mut(out_advantages, len, "out_advantages")?;
        let adv = opd_hybrid_advantage(s, t, rl_advantage, rl_weight, opd_weight)
            .map_err(map_rl_err)?;
        out.copy_from_slice(&adv);
        Ok(())
    })
}

// ============================================================================
// 4. Distribution Matching Distillation (DMD / DMD2) & Consistency (sCM)
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_dmd_score_matching_grad(
    x_fake: *const f32,
    real_score_pred: *const f32,
    fake_score_pred: *const f32,
    len: usize,
    timestep_weight: f64,
    normalize: bool,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let xf = require_slice(x_fake, len, "x_fake")?;
        let rs = require_slice(real_score_pred, len, "real_score_pred")?;
        let fs = require_slice(fake_score_pred, len, "fake_score_pred")?;
        let (loss, grads) =
            dmd_score_matching_grad(xf, rs, fs, timestep_weight, normalize).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_fake_score_denoising_loss(
    fake_score_pred: *const f32,
    target: *const f32,
    len: usize,
    weight: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let fs = require_slice(fake_score_pred, len, "fake_score_pred")?;
        let tgt = require_slice(target, len, "target")?;
        *out_l = fake_score_denoising_loss(fs, tgt, weight).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dmd2_gan_critic_loss(
    real_logits: *const f32,
    fake_logits: *const f32,
    len: usize,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let r = require_slice(real_logits, len, "real_logits")?;
        let f = require_slice(fake_logits, len, "fake_logits")?;
        *out_l = dmd2_gan_critic_loss(r, f).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dmd2_gan_generator_loss(
    fake_logits: *const f32,
    len: usize,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let f = require_slice(fake_logits, len, "fake_logits")?;
        *out_l = dmd2_gan_generator_loss(f).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dmd_regression_anchor_loss(
    x_fake: *const f32,
    x_anchor: *const f32,
    len: usize,
    weight: f64,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let xf = require_slice(x_fake, len, "x_fake")?;
        let xa = require_slice(x_anchor, len, "x_anchor")?;
        let (loss, grads) = dmd_regression_anchor_loss(xf, xa, weight).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_scm_consistency_loss(
    pred_t: *const f32,
    target_t_minus_dt: *const f32,
    len: usize,
    huber_c: f64,
    weight: f64,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let pt = require_slice(pred_t, len, "pred_t")?;
        let tgt = require_slice(target_t_minus_dt, len, "target_t_minus_dt")?;
        let (loss, grads) = scm_consistency_loss(pt, tgt, huber_c, weight).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

// ============================================================================
// 5. Image / Video Diffusion & Flow RL + Audio LM RL
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_ddpo_flow_grpo_loss(
    new_step_log_probs: *const f32,
    old_step_log_probs: *const f32,
    ref_step_log_probs: *const f32,
    step_weights: *const f32,
    len: usize,
    advantage: f32,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: u32,
    out_summary: *mut SynopRlPolicyLossSummary,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let nlp = require_slice(new_step_log_probs, len, "new_step_log_probs")?;
        let olp = require_slice(old_step_log_probs, len, "old_step_log_probs")?;
        let rlp = optional_f32_slice(ref_step_log_probs, len, "ref_step_log_probs")?;
        let sw = optional_f32_slice(step_weights, len, "step_weights")?;
        let kl = parse_kl_kind(kl_kind)?;
        let res = ddpo_flow_grpo_loss(
            nlp, olp, rlp, sw, advantage, clip_low, clip_high, kl_beta, kl,
        )
        .map_err(map_rl_err)?;
        *out_sum = policy_to_summary(&res);
        write_optional_f32_slice(out_grads, &res.log_prob_grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_diffusion_dpo_loss(
    model_pred_w: *const f32,
    target_w: *const f32,
    ref_pred_w: *const f32,
    model_pred_l: *const f32,
    target_l: *const f32,
    ref_pred_l: *const f32,
    len: usize,
    beta: f64,
    out_summary: *mut SynopRlDiffusionDpoSummary,
    out_winner_grads: *mut f32,
    out_loser_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let mpw = require_slice(model_pred_w, len, "model_pred_w")?;
        let tw = require_slice(target_w, len, "target_w")?;
        let rpw = require_slice(ref_pred_w, len, "ref_pred_w")?;
        let mpl = require_slice(model_pred_l, len, "model_pred_l")?;
        let tl = require_slice(target_l, len, "target_l")?;
        let rpl = require_slice(ref_pred_l, len, "ref_pred_l")?;
        let (loss, implicit_margin, wg, lg) =
            diffusion_dpo_loss(mpw, tw, rpw, mpl, tl, rpl, beta).map_err(map_rl_err)?;
        *out_sum = SynopRlDiffusionDpoSummary {
            loss,
            implicit_margin,
        };
        write_optional_f32_slice(out_winner_grads, &wg, "out_winner_grads")?;
        write_optional_f32_slice(out_loser_grads, &lg, "out_loser_grads")?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_refl_direct_reward_loss(
    reward_score: f32,
    reward_scale: f64,
    model_pred: *const f32,
    anchor_pred: *const f32,
    len: usize,
    anchor_weight: f64,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let mp = require_slice(model_pred, len, "model_pred")?;
        let ap = optional_f32_slice(anchor_pred, len, "anchor_pred")?;
        let (loss, grads) =
            refl_direct_reward_loss(reward_score, reward_scale, mp, ap, anchor_weight)
                .map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_video_temporal_consistency_loss(
    flat_frame_latents: *const f32,
    num_frames: usize,
    frame_dim: usize,
    first_order_weight: f64,
    flicker_weight: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let total = num_frames
            .checked_mul(frame_dim)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "num_frames * frame_dim overflow".to_string()))?;
        let flat = require_slice(flat_frame_latents, total, "flat_frame_latents")?;
        let mut frames = Vec::with_capacity(num_frames);
        for f in 0..num_frames {
            let start = f * frame_dim;
            frames.push(flat[start..start + frame_dim].to_vec());
        }
        *out_l = video_temporal_consistency_loss(&frames, first_order_weight, flicker_weight)
            .map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_rvq_multi_codebook_grpo_loss(
    new_text_lp: *const f32,
    old_text_lp: *const f32,
    ref_text_lp: *const f32,
    text_len: usize,
    new_cb_flat: *const f32,
    old_cb_flat: *const f32,
    ref_cb_flat: *const f32,
    cb_lens: *const usize,
    num_codebooks: usize,
    text_weight: f64,
    codebook_weights: *const f64,
    advantage: f32,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: u32,
    out_summary: *mut SynopRlPolicyLossSummary,
    out_grads: *mut f32,
    out_grads_cap: usize,
    out_grads_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let nt = require_slice(new_text_lp, text_len, "new_text_lp")?;
        let ot = require_slice(old_text_lp, text_len, "old_text_lp")?;
        let rt = optional_f32_slice(ref_text_lp, text_len, "ref_text_lp")?;
        let lens = require_slice(cb_lens, num_codebooks, "cb_lens")?;
        let cb_w = require_slice(codebook_weights, num_codebooks, "codebook_weights")?;
        let cb_total: usize = lens
            .iter()
            .try_fold(0usize, |acc, &l| acc.checked_add(l))
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "codebook lengths overflow".to_string()))?;
        let ncb_flat = require_slice(new_cb_flat, cb_total, "new_cb_flat")?;
        let ocb_flat = require_slice(old_cb_flat, cb_total, "old_cb_flat")?;
        let rcb_flat = optional_f32_slice(ref_cb_flat, cb_total, "ref_cb_flat")?;

        let mut ncb = Vec::with_capacity(num_codebooks);
        let mut ocb = Vec::with_capacity(num_codebooks);
        let mut rcb = rcb_flat.map(|_| Vec::with_capacity(num_codebooks));
        let mut offset = 0usize;
        for &l in lens {
            ncb.push(ncb_flat[offset..offset + l].to_vec());
            ocb.push(ocb_flat[offset..offset + l].to_vec());
            if let (Some(rf), Some(rv)) = (rcb_flat, rcb.as_mut()) {
                rv.push(rf[offset..offset + l].to_vec());
            }
            offset += l;
        }

        let kl = parse_kl_kind(kl_kind)?;
        let res = rvq_multi_codebook_grpo_loss(
            nt,
            ot,
            rt,
            &ncb,
            &ocb,
            rcb.as_deref(),
            text_weight,
            cb_w,
            advantage,
            clip_low,
            clip_high,
            kl_beta,
            kl,
        )
        .map_err(map_rl_err)?;
        *out_sum = policy_to_summary(&res);
        if let Some(ol) = NonNull::new(out_grads_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = res.log_prob_grads.len();
            }
        }
        if !out_grads.is_null() {
            if out_grads_cap < res.log_prob_grads.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "out_grads_cap {out_grads_cap} < required {}",
                        res.log_prob_grads.len()
                    ),
                ));
            }
            let dst = require_slice_mut(out_grads, res.log_prob_grads.len(), "out_grads")?;
            dst.copy_from_slice(&res.log_prob_grads);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_audio_text_alignment_loss(
    spans: *const SynopRlAlignmentSpan,
    span_count: usize,
    min_frames_per_tok: f64,
    max_frames_per_tok: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        if !min_frames_per_tok.is_finite() || !max_frames_per_tok.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "non-finite frames_per_tok bounds".to_string(),
            ));
        }
        let raw = require_slice(spans, span_count, "spans")?;
        let rs: Vec<AlignmentSpan> = raw
            .iter()
            .map(|s| AlignmentSpan {
                text_start: s.text_start as usize,
                text_end: s.text_end as usize,
                audio_frame_start: s.audio_frame_start as usize,
                audio_frame_end: s.audio_frame_end as usize,
            })
            .collect();
        *out_l = audio_text_alignment_loss(&rs, min_frames_per_tok, max_frames_per_tok);
        Ok(())
    })
}

// ============================================================================
// 6. Classic Control / Offline / World Model (DreamerV3) RL
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_rl_sac_critic_loss(
    q_pred: *const f32,
    q_target: *const f32,
    is_weights: *const f32,
    len: usize,
    out_loss: *mut f64,
    out_td_errors: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let qp = require_slice(q_pred, len, "q_pred")?;
        let qt = require_slice(q_target, len, "q_target")?;
        let iw = optional_f32_slice(is_weights, len, "is_weights")?;
        let (loss, td) = sac_critic_loss(qp, qt, iw).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_td_errors, &td, "out_td_errors")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sac_actor_loss(
    log_probs: *const f32,
    min_q_values: *const f32,
    len: usize,
    alpha: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let lp = require_slice(log_probs, len, "log_probs")?;
        let mq = require_slice(min_q_values, len, "min_q_values")?;
        *out_l = sac_actor_loss(lp, mq, alpha).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sac_alpha_loss(
    log_alpha: f64,
    log_probs: *const f32,
    len: usize,
    target_entropy: f64,
    out_summary: *mut SynopRlSacAlphaSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let lp = require_slice(log_probs, len, "log_probs")?;
        let (loss, grad_log_alpha) =
            sac_alpha_loss(log_alpha, lp, target_entropy).map_err(map_rl_err)?;
        *out_sum = SynopRlSacAlphaSummary {
            loss,
            grad_log_alpha,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_td3_actor_loss(
    q1_values: *const f32,
    len: usize,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let q1 = require_slice(q1_values, len, "q1_values")?;
        *out_l = td3_actor_loss(q1).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_double_dqn_huber_loss(
    q_taken: *const f32,
    targets: *const f32,
    is_weights: *const f32,
    len: usize,
    delta: f64,
    out_loss: *mut f64,
    out_td_errors: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let qt = require_slice(q_taken, len, "q_taken")?;
        let tgt = require_slice(targets, len, "targets")?;
        let iw = optional_f32_slice(is_weights, len, "is_weights")?;
        let (loss, td) = double_dqn_huber_loss(qt, tgt, delta, iw).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_td_errors, &td, "out_td_errors")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_cql_conservative_penalty(
    flat_q_all_actions: *const f32,
    num_samples: usize,
    num_actions: usize,
    q_dataset: *const f32,
    cql_alpha: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let total = num_samples.checked_mul(num_actions).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "num_samples * num_actions overflow".to_string(),
            )
        })?;
        let flat = require_slice(flat_q_all_actions, total, "flat_q_all_actions")?;
        let qd = require_slice(q_dataset, num_samples, "q_dataset")?;
        let mut rows = Vec::with_capacity(num_samples);
        for i in 0..num_samples {
            let start = i * num_actions;
            rows.push(flat[start..start + num_actions].to_vec());
        }
        *out_l = cql_conservative_penalty(&rows, qd, cql_alpha).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_iql_expectile_loss(
    q_values: *const f32,
    v_values: *const f32,
    len: usize,
    tau: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let q = require_slice(q_values, len, "q_values")?;
        let v = require_slice(v_values, len, "v_values")?;
        *out_l = iql_expectile_loss(q, v, tau).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dreamer_lambda_returns(
    rewards: *const f32,
    values: *const f32,
    continues: *const f32,
    len: usize,
    gamma: f64,
    gae_lambda: f64,
    out_returns: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let r = require_slice(rewards, len, "rewards")?;
        let v = require_slice(values, len, "values")?;
        let c = require_slice(continues, len, "continues")?;
        let out = require_slice_mut(out_returns, len, "out_returns")?;
        let ret = dreamer_lambda_returns(r, v, c, gamma, gae_lambda).map_err(map_rl_err)?;
        out.copy_from_slice(&ret);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_world_dynamics_kl_loss(
    post_log_probs: *const f32,
    prior_log_probs: *const f32,
    len: usize,
    free_bits: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let post = require_slice(post_log_probs, len, "post_log_probs")?;
        let prior = require_slice(prior_log_probs, len, "prior_log_probs")?;
        *out_l = world_dynamics_kl_loss(post, prior, free_bits).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_symlog(x: f64) -> f64 {
    symlog(x)
}

#[no_mangle]
pub extern "C" fn synop_rl_symexp(x: f64) -> f64 {
    symexp(x)
}

// ============================================================================
// 7. Replay Buffers (`UniformReplayBuffer`, `PrioritizedReplayBuffer`, `ReplayBatch`)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_rl_uniform_replay_new(
    capacity: usize,
    seed: u64,
    out_handle: *mut *mut SynopUniformReplayBufferHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = UniformReplayBuffer::new(capacity, seed).map_err(map_rl_err)?;
        *out_slot = Box::into_raw(Box::new(SynopUniformReplayBufferHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_uniform_replay_free(handle: *mut SynopUniformReplayBufferHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_uniform_replay_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_uniform_replay_capacity(
    handle: *const SynopUniformReplayBufferHandle,
    out_cap: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_cap, "out_cap")?;
        *out = h.inner.capacity();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_uniform_replay_len(
    handle: *const SynopUniformReplayBufferHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.len();
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_uniform_replay_push(
    handle: *mut SynopUniformReplayBufferHandle,
    obs: *const f32,
    obs_len: usize,
    action: *const f32,
    action_len: usize,
    reward: f32,
    next_obs: *const f32,
    next_obs_len: usize,
    terminated: bool,
    truncated: bool,
    log_prob: f32,
    value: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let o = require_slice(obs, obs_len, "obs")?;
        let a = require_slice(action, action_len, "action")?;
        let no = require_slice(next_obs, next_obs_len, "next_obs")?;
        h.inner.push(EnvTransition {
            obs: o.to_vec(),
            action: Action::Continuous(a.to_vec()),
            reward,
            next_obs: no.to_vec(),
            terminated,
            truncated,
            log_prob,
            value,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_uniform_replay_sample(
    handle: *mut SynopUniformReplayBufferHandle,
    batch_size: usize,
    out_batch: *mut *mut SynopReplayBatchHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_slot = require_non_null_mut(out_batch, "out_batch")?;
        let batch = h.inner.sample(batch_size).map_err(map_rl_err)?;
        *out_slot = Box::into_raw(Box::new(SynopReplayBatchHandle { inner: batch }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_new(
    capacity: usize,
    alpha: f64,
    beta: f64,
    seed: u64,
    out_handle: *mut *mut SynopPrioritizedReplayBufferHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner =
            PrioritizedReplayBuffer::new(capacity, alpha, beta, seed).map_err(map_rl_err)?;
        *out_slot = Box::into_raw(Box::new(SynopPrioritizedReplayBufferHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_free(
    handle: *mut SynopPrioritizedReplayBufferHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_prioritized_replay_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_capacity(
    handle: *const SynopPrioritizedReplayBufferHandle,
    out_cap: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_cap, "out_cap")?;
        *out = h.inner.capacity();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_len(
    handle: *const SynopPrioritizedReplayBufferHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_set_beta(
    handle: *mut SynopPrioritizedReplayBufferHandle,
    beta: f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        if !beta.is_finite() {
            return Err((SYNOP_ERR_NON_FINITE, format!("non-finite PER beta: {beta}")));
        }
        h.inner.set_beta(beta);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_prioritized_replay_push(
    handle: *mut SynopPrioritizedReplayBufferHandle,
    obs: *const f32,
    obs_len: usize,
    action: *const f32,
    action_len: usize,
    reward: f32,
    next_obs: *const f32,
    next_obs_len: usize,
    terminated: bool,
    truncated: bool,
    log_prob: f32,
    value: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let o = require_slice(obs, obs_len, "obs")?;
        let a = require_slice(action, action_len, "action")?;
        let no = require_slice(next_obs, next_obs_len, "next_obs")?;
        h.inner.push(EnvTransition {
            obs: o.to_vec(),
            action: Action::Continuous(a.to_vec()),
            reward,
            next_obs: no.to_vec(),
            terminated,
            truncated,
            log_prob,
            value,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_sample(
    handle: *mut SynopPrioritizedReplayBufferHandle,
    batch_size: usize,
    out_batch: *mut *mut SynopReplayBatchHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_slot = require_non_null_mut(out_batch, "out_batch")?;
        let batch = h.inner.sample(batch_size).map_err(map_rl_err)?;
        *out_slot = Box::into_raw(Box::new(SynopReplayBatchHandle { inner: batch }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_prioritized_replay_update_priorities(
    handle: *mut SynopPrioritizedReplayBufferHandle,
    indices: *const u64,
    td_errors: *const f32,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let idx_u64 = require_slice(indices, count, "indices")?;
        let tds = require_slice(td_errors, count, "td_errors")?;
        let idx: Vec<usize> = idx_u64.iter().map(|&i| i as usize).collect();
        h.inner.update_priorities(&idx, tds).map_err(map_rl_err)
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_free(handle: *mut SynopReplayBatchHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_*_replay_sample`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_len(
    handle: *const SynopReplayBatchHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.transitions.len();
        Ok(())
    })
}

fn action_to_f32_vec(a: &Action) -> Vec<f32> {
    match a {
        Action::Discrete(v) => vec![*v as f32],
        Action::Continuous(vs) => vs.clone(),
        Action::Tokens(ids) => ids.iter().map(|&x| x as f32).collect(),
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_item_info(
    handle: *const SynopReplayBatchHandle,
    index: usize,
    out_info: *mut SynopRlReplayTransitionInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let tr = h.inner.transitions.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "batch item index {index} out of range (len={})",
                    h.inner.transitions.len()
                ),
            )
        })?;
        let act_len = match &tr.action {
            Action::Discrete(_) => 1,
            Action::Continuous(v) => v.len(),
            Action::Tokens(t) => t.len(),
        };
        *out = SynopRlReplayTransitionInfo {
            index: h.inner.indices.get(index).copied().unwrap_or(0) as u64,
            weight: h.inner.weights.get(index).copied().unwrap_or(1.0),
            reward: tr.reward,
            log_prob: tr.log_prob,
            value: tr.value,
            obs_len: tr.obs.len() as u32,
            action_len: act_len as u32,
            next_obs_len: tr.next_obs.len() as u32,
            terminated: u8::from(tr.terminated),
            truncated: u8::from(tr.truncated),
            done: u8::from(tr.done()),
            _pad0: 0,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_copy_obs(
    handle: *const SynopReplayBatchHandle,
    index: usize,
    out_buf: *mut f32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tr = h.inner.transitions.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "batch item index {index} out of range (len={})",
                    h.inner.transitions.len()
                ),
            )
        })?;
        let dst = require_slice_mut(out_buf, cap, "out_buf")?;
        if cap < tr.obs.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {cap} < obs len {}", tr.obs.len()),
            ));
        }
        dst[..tr.obs.len()].copy_from_slice(&tr.obs);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_copy_action(
    handle: *const SynopReplayBatchHandle,
    index: usize,
    out_buf: *mut f32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tr = h.inner.transitions.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "batch item index {index} out of range (len={})",
                    h.inner.transitions.len()
                ),
            )
        })?;
        let act = action_to_f32_vec(&tr.action);
        let dst = require_slice_mut(out_buf, cap, "out_buf")?;
        if cap < act.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {cap} < action len {}", act.len()),
            ));
        }
        dst[..act.len()].copy_from_slice(&act);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_replay_batch_copy_next_obs(
    handle: *const SynopReplayBatchHandle,
    index: usize,
    out_buf: *mut f32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tr = h.inner.transitions.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "batch item index {index} out of range (len={})",
                    h.inner.transitions.len()
                ),
            )
        })?;
        let dst = require_slice_mut(out_buf, cap, "out_buf")?;
        if cap < tr.next_obs.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {cap} < next_obs len {}", tr.next_obs.len()),
            ));
        }
        dst[..tr.next_obs.len()].copy_from_slice(&tr.next_obs);
        Ok(())
    })
}

// ============================================================================
// 8. Full 141-Symbol `synop_framework::rl` Parity Catalog
// ============================================================================

#[allow(dead_code, clippy::type_complexity)]
fn _anchor_generic_rl_trainers<
    P: PolicyBackend,
    G: GeneratorBackend,
    S: ScoreCriticBackend,
    W: WorldModelBackend,
    E: Env,
    VE: VecEnv,
    B: ReplayBuffer,
    AC: ControlActorCritic,
    DA: DqnAgentBackend,
    SA: SacAgentBackend,
>() {
    let _: Option<(
        AudioLmDpoTrainer<P>,
        AudioLmGrpoTrainer<P>,
        AudioLmOpdTrainer<P>,
        DiffusionDpoTrainer<P>,
        DmdTrainer<G, S>,
        DpoTrainer<P>,
        DqnTrainer<DA, E, B>,
        DreamerTrainer<W, E, B>,
        EnvPpoTrainer<AC, VE>,
        FlowGrpoTrainer<P>,
        GrpoTrainer<P>,
        OpdTrainer<P>,
        PpoTrainer<P>,
        ReflTrainer<P>,
        RewardTrainer<P>,
        SacTrainer<SA, E, B>,
        ScmTrainer<G>,
        SelfForcingVideoTrainer<G, S>,
        SftTrainer<P>,
        VideoGrpoTrainer<P>,
    )> = None;
}

/// Returns `SynopRlCatalog` and compile-time anchors all 141 `pub use` items in `synop_framework::rl`.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_rl_catalog(out_catalog: *mut SynopRlCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_catalog, "out_catalog")?;
        // Compile-time witness anchoring adapters, advantage, losses, space, spi, and trainers:
        type FnRewardWitness = FnReward<fn(&[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>>>;
        type LoraRefWitness = LoraDisableRef<
            fn(&synop_model::WeightBank, &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>>,
        >;
        let _: Option<(
            // adapters (6)
            CachedRefPolicy,
            FnRewardWitness,
            HotSwapWeightSync,
            LocalServeRollout,
            LoraRefWitness,
            NoOpWeightSync,
            // advantage structs (4; 2 fns already called above)
            GaeEstimator,
            GaeOutput,
            GrpoGroupNormalizer,
            RlooEstimator,
            // loss structs/enums (6; 33 fns already called above)
            DpoLossKind,
            KlEstimator,
            OpdDivergenceKind,
            OpdLossOutput,
            PolicyLossOutput,
            PreferenceLossOutput,
            // space (16)
            Action,
            ActionSpace,
            AlignmentSpan,
            AudioLmRollout,
            DenoisingTrajectory,
            EnvTransition,
            KtoSample<TokenRollout>,
            ObservationSpace,
            PreferencePair<TokenRollout>,
            RolloutPrompt,
            RolloutSample,
            SamplePayload,
            SftSample,
            TokenRollout,
            VideoTrajectory,
            WorldImaginationRollout,
        )> = None;
        let _: Option<(
            // spi (21)
            CompositeReward,
            Box<dyn Env>,
            EnvStep,
            Box<dyn GeneratorBackend>,
            Box<dyn PolicyBackend>,
            PrioritizedReplayBuffer,
            Box<dyn ReferencePolicy>,
            ReplayBatch,
            Box<dyn ReplayBuffer>,
            Box<dyn RewardFn>,
            RewardOutcome,
            Box<dyn RolloutBackend>,
            Box<dyn ScoreCriticBackend>,
            SyncVecEnv,
            Box<dyn TeacherPolicy>,
            UniformReplayBuffer,
            Box<dyn VecEnv>,
            Box<dyn WeightSyncPort>,
            WeightSyncReceipt,
            Box<dyn WorldModelBackend>,
            WorldModelUpdateStats,
        )> = None;
        let _: Option<(
            // trainer configs, enums, traits & batch items (33; 20 generic trainers anchored above)
            ActorCriticAction,
            ActorCriticEval,
            AudioLmDpoConfig,
            AudioLmGrpoConfig,
            AudioLmOpdConfig,
            AudioLmOpdMode,
            Box<dyn ControlActorCritic>,
            Box<dyn DifferentiableReward>,
            DiffusionDpoConfig,
            DmdBatchItem,
            DmdConfig,
            DpoConfig,
            Box<dyn DqnAgentBackend>,
            DqnConfig,
            DreamerConfig,
            EnvPpoConfig,
            FlowGrpoConfig,
            GrpoAdvantageKind,
            GrpoConfig,
            OpdConfig,
            PpoConfig,
            PreferenceAlgorithm,
            ReflConfig,
            RewardConfig,
            SacActorSample,
            Box<dyn SacAgentBackend>,
            SacConfig,
            ScmBatchItem,
            ScmConfig,
            SelfForcingConfig,
            SelfForcingVideoItem,
            SftConfig,
            VideoGrpoConfig,
        )> = None;
        *out = SynopRlCatalog {
            rl_pub_use_symbol_count: 141,
            loss_kernel_count: 33,
            advantage_estimator_count: 4,
            trainer_family_count: 20,
            replay_buffer_count: 2,
            adapter_count: 6,
            kl_estimator_count: 3,
            opd_divergence_count: 4,
        };
        Ok(())
    })
}

// ============================================================================
// C99 Callback Bridge Implementations (`PolicyBackend`, `RolloutBackend`,
// `ReferencePolicy`, `TeacherPolicy`, `RewardFn`/`FnReward`, `Env`)
// ============================================================================

#[inline]
fn require_cb<F>(cb: Option<F>, name: &str) -> FfiResult<F> {
    cb.ok_or_else(|| {
        (
            SYNOP_ERR_NULL_POINTER,
            format!("null callback pointer: {name}"),
        )
    })
}

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn copy_tag_bytes<const N: usize>(src: &str) -> [c_char; N] {
    let mut buf = [0 as c_char; N];
    let bytes = src.as_bytes();
    let copy_len = bytes.len().min(N.saturating_sub(1));
    for (dst, &b) in buf[..copy_len].iter_mut().zip(bytes[..copy_len].iter()) {
        *dst = b as c_char;
    }
    buf
}

#[inline]
pub(crate) fn cb_status_to_framework_err(st: SynopStatus, ctx: &str) -> FrameworkError {
    match st {
        SYNOP_ERR_INVALID_ARG => {
            FrameworkError::InvalidConfig(format!("{ctx}: C callback returned INVALID_ARG ({st})"))
        }
        SYNOP_ERR_NON_FINITE => {
            FrameworkError::NumericalError(format!("{ctx}: C callback returned NON_FINITE ({st})"))
        }
        _ => FrameworkError::ExternalServiceError(format!(
            "{ctx}: C callback failed with status {st}"
        )),
    }
}

#[inline]
pub(crate) fn resolve_max_response_len(raw: u32) -> FfiResult<usize> {
    let v = if raw == 0 {
        DEFAULT_MAX_RESPONSE_LEN
    } else {
        raw as usize
    };
    if v > HARD_MAX_RESPONSE_LEN {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("max_response_len {v} exceeds limit {HARD_MAX_RESPONSE_LEN}"),
        ));
    }
    Ok(v)
}

#[inline]
pub(crate) fn make_train_config(learning_rate: f64, max_grad_norm: f64, weight_sync_every: u32) -> TrainConfig {
    let mut tc = TrainConfig {
        learning_rate,
        max_grad_norm: if max_grad_norm > 0.0 {
            Some(max_grad_norm)
        } else {
            None
        },
        weight_sync_every: if weight_sync_every > 0 {
            Some(weight_sync_every as usize)
        } else {
            None
        },
        ..TrainConfig::default()
    };
    if !max_grad_norm.is_finite() {
        tc.max_grad_norm = Some(max_grad_norm);
    }
    tc
}

#[inline]
pub(crate) fn checked_sum_lens(lens: &[usize], name: &str) -> FfiResult<usize> {
    lens.iter().try_fold(0usize, |acc, &l| {
        acc.checked_add(l)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, format!("{name} length sum overflow")))
    })
}

pub(crate) fn step_summary_to_pod(s: &StepSummary, keys: [&str; 4]) -> SynopRlStepSummary {
    SynopRlStepSummary {
        step: s.step as u64,
        loss: s.loss,
        grad_norm: s.grad_norm,
        weight_generation: s.weight_generation,
        aux_metrics: [
            if keys[0].is_empty() {
                0.0
            } else {
                s.metrics.get(keys[0]).unwrap_or(0.0)
            },
            if keys[1].is_empty() {
                0.0
            } else {
                s.metrics.get(keys[1]).unwrap_or(0.0)
            },
            if keys[2].is_empty() {
                0.0
            } else {
                s.metrics.get(keys[2]).unwrap_or(0.0)
            },
            if keys[3].is_empty() {
                0.0
            } else {
                s.metrics.get(keys[3]).unwrap_or(0.0)
            },
        ],
    }
}

/// Shared lifetime guard for a C/C++ callback context (`user_data` + optional `drop_fn`).
/// Starts disarmed and is armed only once constructor succeeds so failed constructors never
/// double-free caller-owned context.
pub(crate) struct CxxCallbackOwner {
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    armed: AtomicBool,
}

// SAFETY: C/C++ caller guarantees `user_data` and callbacks operating on it remain valid for
// the lifetime of the Rust handle and are safe to invoke from the handle's execution thread.
unsafe impl Send for CxxCallbackOwner {}
// SAFETY: Same C/C++ FFI callback contract; trainers invoke callbacks synchronously per step.
unsafe impl Sync for CxxCallbackOwner {}

impl CxxCallbackOwner {
    pub(crate) fn new(user_data: *mut c_void, drop_fn: Option<SynopRlDropFn>) -> Self {
        Self {
            user_data,
            drop_fn,
            armed: AtomicBool::new(false),
        }
    }

    pub(crate) fn arm(&self) {
        self.armed.store(true, Ordering::Release);
    }

    pub(crate) fn ptr(&self) -> *mut c_void {
        self.user_data
    }
}

impl Drop for CxxCallbackOwner {
    fn drop(&mut self) {
        if self.armed.load(Ordering::Acquire) {
            if let Some(df) = self.drop_fn {
                // SAFETY: `armed` is set only after successful handle construction; `df` and
                // `user_data` were provided by the caller for single cleanup on drop.
                unsafe {
                    df(self.user_data);
                }
            }
        }
    }
}

fn eval_sample_vec_cb(
    cb: SynopRlSampleVecFn,
    user_data: *mut c_void,
    samples: &[RolloutSample],
    ctx: &str,
) -> FrameworkResult<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(samples.len());
    for s in samples {
        let tok = s.as_tokens().ok_or_else(|| {
            FrameworkError::InvalidConfig(format!("{ctx}: expected TokenRollout sample"))
        })?;
        let target_len = if !tok.response_ids.is_empty() {
            tok.response_ids.len()
        } else {
            tok.old_log_probs.len()
        };
        if target_len == 0 {
            out.push(Vec::new());
            continue;
        }
        let mut buf = vec![0.0f32; target_len];
        // SAFETY: All slice pointers and `buf` are valid for their respective lengths; `cb`
        // obeys the `SynopRlSampleVecFn` C99 ABI contract.
        let st = unsafe {
            cb(
                s.sample_id,
                s.group_id,
                tok.prompt_ids.as_ptr(),
                tok.prompt_ids.len(),
                tok.response_ids.as_ptr(),
                tok.response_ids.len(),
                tok.old_log_probs.as_ptr(),
                tok.old_log_probs.len(),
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

/// Real `PolicyBackend` bridged to C99/C++20 callbacks.
pub(crate) struct CxxPolicyBackend {
    pub(crate) log_probs_fn: SynopRlSampleVecFn,
    pub(crate) values_fn: Option<SynopRlSampleVecFn>,
    pub(crate) apply_step_fn: SynopRlApplyStepFn,
    pub(crate) owner: Arc<CxxCallbackOwner>,
    pub(crate) weight_gen: u64,
}

impl PolicyBackend for CxxPolicyBackend {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_sample_vec_cb(
            self.log_probs_fn,
            self.owner.ptr(),
            samples,
            "CxxPolicyBackend::compute_log_probs",
        )
    }

    fn compute_values(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        match self.values_fn {
            Some(vf) => eval_sample_vec_cb(
                vf,
                self.owner.ptr(),
                samples,
                "CxxPolicyBackend::compute_values",
            ),
            None => Ok(samples.iter().map(|_| Vec::new()).collect()),
        }
    }

    fn apply_step(
        &mut self,
        _samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let total: usize = sample_grad_signals.iter().map(Vec::len).sum();
        let mut flat = Vec::with_capacity(total);
        let mut lens = Vec::with_capacity(sample_grad_signals.len());
        for g in sample_grad_signals {
            lens.push(g.len());
            flat.extend_from_slice(g);
        }
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        let (has_clip, clip_val) = match max_grad_norm {
            Some(v) => (true, v),
            None => (false, 0.0),
        };
        // SAFETY: `flat`, `lens`, `grad_norm`, and `next_gen` are valid for the duration of the call.
        let st = unsafe {
            (self.apply_step_fn)(
                flat.as_ptr(),
                lens.as_ptr(),
                lens.len(),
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
                "CxxPolicyBackend::apply_step",
            ));
        }
        if !grad_norm.is_finite() {
            return Err(FrameworkError::NumericalError(format!(
                "CxxPolicyBackend::apply_step returned non-finite grad_norm {grad_norm}"
            )));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

/// Real `ReferencePolicy` bridged to a C99/C++20 callback.
pub(crate) struct CxxReferencePolicy {
    pub(crate) ref_fn: SynopRlSampleVecFn,
    pub(crate) owner: Arc<CxxCallbackOwner>,
}

impl ReferencePolicy for CxxReferencePolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_sample_vec_cb(
            self.ref_fn,
            self.owner.ptr(),
            samples,
            "CxxReferencePolicy::ref_log_probs",
        )
    }
}

/// Real `TeacherPolicy` bridged to a C99/C++20 callback.
pub(crate) struct CxxTeacherPolicy {
    pub(crate) teacher_fn: SynopRlSampleVecFn,
    pub(crate) owner: Arc<CxxCallbackOwner>,
}

impl TeacherPolicy for CxxTeacherPolicy {
    fn teacher_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_sample_vec_cb(
            self.teacher_fn,
            self.owner.ptr(),
            samples,
            "CxxTeacherPolicy::teacher_log_probs",
        )
    }
}

/// Real `RolloutBackend` bridged to a C99/C++20 per-sample rollout generator callback.
pub(crate) struct CxxRolloutBackend {
    pub(crate) rollout_fn: SynopRlRolloutSampleFn,
    pub(crate) max_response_len: usize,
    pub(crate) owner: Arc<CxxCallbackOwner>,
    pub(crate) next_sample_id: AtomicU64,
}

impl RolloutBackend for CxxRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        if prompts.is_empty() || group_size == 0 {
            return Err(FrameworkError::EmptyBatch("CxxRolloutBackend::generate"));
        }
        let cap = self.max_response_len;
        let mut samples = Vec::with_capacity(prompts.len() * group_size);
        for prompt in prompts {
            for g in 0..group_size {
                let mut resp_ids = vec![0u32; cap];
                let mut old_lps = vec![0.0f32; cap];
                let mut ref_lps = vec![0.0f32; cap];
                let mut vals = vec![0.0f32; cap];
                let mut out_len = 0usize;
                let mut has_ref = false;
                let mut has_vals = false;
                // SAFETY: All pre-allocated buffers have capacity `cap` and out pointers are valid.
                let st = unsafe {
                    (self.rollout_fn)(
                        prompt.prompt_id,
                        prompt.token_ids.as_ptr(),
                        prompt.token_ids.len(),
                        g,
                        self.owner.ptr(),
                        resp_ids.as_mut_ptr(),
                        old_lps.as_mut_ptr(),
                        ref_lps.as_mut_ptr(),
                        vals.as_mut_ptr(),
                        cap,
                        &mut out_len,
                        &mut has_ref,
                        &mut has_vals,
                    )
                };
                if st != SYNOP_OK {
                    return Err(cb_status_to_framework_err(
                        st,
                        "CxxRolloutBackend::generate",
                    ));
                }
                if out_len == 0 || out_len > cap {
                    return Err(FrameworkError::RolloutError(format!(
                        "rollout callback returned invalid response_len {out_len} (max {cap})"
                    )));
                }
                resp_ids.truncate(out_len);
                old_lps.truncate(out_len);
                let ref_opt = if has_ref {
                    ref_lps.truncate(out_len);
                    Some(ref_lps)
                } else {
                    None
                };
                let val_opt = if has_vals {
                    vals.truncate(out_len);
                    Some(vals)
                } else {
                    None
                };
                let sid = self.next_sample_id.fetch_add(1, Ordering::Relaxed);
                samples.push(RolloutSample::tokens(
                    sid,
                    prompt.prompt_id,
                    TokenRollout {
                        prompt_ids: prompt.token_ids.clone(),
                        response_ids: resp_ids,
                        old_log_probs: old_lps,
                        ref_log_probs: ref_opt,
                        values: val_opt,
                        finish_reason: "stop".to_owned(),
                    },
                ));
            }
        }
        Ok(samples)
    }
}

/// Wraps a C99 `SynopRlRewardSampleFn` inside real `synop_framework::rl::FnReward`.
pub(crate) fn make_cxx_reward_fn(
    name: String,
    cb: SynopRlRewardSampleFn,
    owner: Arc<CxxCallbackOwner>,
) -> Arc<dyn RewardFn> {
    Arc::new(FnReward::new(name, move |samples: &[RolloutSample]| {
        let mut outcomes = Vec::with_capacity(samples.len());
        for s in samples {
            let tok = s.as_tokens().ok_or_else(|| {
                FrameworkError::RewardError("CxxRewardFn expected TokenRollout sample".to_owned())
            })?;
            let mut score = 0.0f32;
            // SAFETY: All slice pointers and `&mut score` are valid for the duration of the call.
            let st = unsafe {
                cb(
                    s.sample_id,
                    s.group_id,
                    tok.prompt_ids.as_ptr(),
                    tok.prompt_ids.len(),
                    tok.response_ids.as_ptr(),
                    tok.response_ids.len(),
                    tok.old_log_probs.as_ptr(),
                    tok.old_log_probs.len(),
                    owner.ptr(),
                    &mut score,
                )
            };
            if st != SYNOP_OK {
                return Err(cb_status_to_framework_err(st, "CxxRewardFn::score"));
            }
            outcomes.push(RewardOutcome::scalar(score));
        }
        Ok(outcomes)
    }))
}

/// Real `Env` bridged to C99/C++20 callbacks for `SyncVecEnv`.
pub(crate) struct CxxEnv {
    pub(crate) env_idx: usize,
    pub(crate) obs_dim: usize,
    pub(crate) action_dim: usize,
    pub(crate) reset_fn: SynopRlEnvResetFn,
    pub(crate) step_fn: SynopRlEnvStepFn,
    pub(crate) owner: Arc<CxxCallbackOwner>,
}

impl Env for CxxEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(self.obs_dim)
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Box {
            low: vec![-1e6; self.action_dim],
            high: vec![1e6; self.action_dim],
        }
    }

    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        let mut obs = vec![0.0f32; self.obs_dim];
        let (has_seed, seed_val) = match seed {
            Some(s) => (true, s),
            None => (false, 0),
        };
        // SAFETY: `obs` has length `self.obs_dim` and `reset_fn` obeys `SynopRlEnvResetFn`.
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
            return Err(cb_status_to_framework_err(st, "CxxEnv::reset"));
        }
        Ok(obs)
    }

    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let act_vec = action_to_f32_vec(action);
        if act_vec.len() != self.action_dim {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} action dims", self.action_dim),
                actual: format!("{} action dims", act_vec.len()),
            });
        }
        let mut obs = vec![0.0f32; self.obs_dim];
        let mut reward = 0.0f32;
        let mut terminated = false;
        let mut truncated = false;
        // SAFETY: `act_vec` has length `action_dim`, `obs` has length `obs_dim`, and out ptrs are valid.
        let st = unsafe {
            (self.step_fn)(
                self.env_idx,
                act_vec.as_ptr(),
                self.action_dim,
                self.owner.ptr(),
                obs.as_mut_ptr(),
                self.obs_dim,
                &mut reward,
                &mut terminated,
                &mut truncated,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, "CxxEnv::step"));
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

pub(crate) fn build_prompts_from_flat(
    prompt_ids: *const u64,
    prompt_tokens_flat: *const u32,
    prompt_token_lens: *const usize,
    prompt_count: usize,
) -> FfiResult<Vec<RolloutPrompt>> {
    let pids = require_slice(prompt_ids, prompt_count, "prompt_ids")?;
    let plens = require_slice(prompt_token_lens, prompt_count, "prompt_token_lens")?;
    let total_toks = checked_sum_lens(plens, "prompt_token_lens")?;
    let flat = require_slice(prompt_tokens_flat, total_toks, "prompt_tokens_flat")?;
    let mut out = Vec::with_capacity(prompt_count);
    let mut off = 0usize;
    for i in 0..prompt_count {
        let l = plens[i];
        out.push(RolloutPrompt::from_tokens(
            pids[i],
            flat[off..off + l].to_vec(),
        ));
        off += l;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pref_pairs_from_flat(
    prompt_ids: *const u64,
    prompt_tokens_flat: *const u32,
    prompt_token_lens: *const usize,
    chosen_ids_flat: *const u32,
    chosen_ref_lps_flat: *const f32,
    chosen_lens: *const usize,
    rejected_ids_flat: *const u32,
    rejected_ref_lps_flat: *const f32,
    rejected_lens: *const usize,
    pair_count: usize,
) -> FfiResult<Vec<PreferencePair<TokenRollout>>> {
    let pids = require_slice(prompt_ids, pair_count, "prompt_ids")?;
    let plens = require_slice(prompt_token_lens, pair_count, "prompt_token_lens")?;
    let clens = require_slice(chosen_lens, pair_count, "chosen_lens")?;
    let rlens = require_slice(rejected_lens, pair_count, "rejected_lens")?;
    let p_total = checked_sum_lens(plens, "prompt_token_lens")?;
    let c_total = checked_sum_lens(clens, "chosen_lens")?;
    let r_total = checked_sum_lens(rlens, "rejected_lens")?;
    let p_flat = require_slice(prompt_tokens_flat, p_total, "prompt_tokens_flat")?;
    let c_flat = require_slice(chosen_ids_flat, c_total, "chosen_ids_flat")?;
    let r_flat = require_slice(rejected_ids_flat, r_total, "rejected_ids_flat")?;
    let c_ref = optional_f32_slice(chosen_ref_lps_flat, c_total, "chosen_ref_lps_flat")?;
    let r_ref = optional_f32_slice(rejected_ref_lps_flat, r_total, "rejected_ref_lps_flat")?;

    let mut pairs = Vec::with_capacity(pair_count);
    let mut p_off = 0usize;
    let mut c_off = 0usize;
    let mut r_off = 0usize;
    for i in 0..pair_count {
        let pl = plens[i];
        let cl = clens[i];
        let rl = rlens[i];
        let prompt_vec = p_flat[p_off..p_off + pl].to_vec();
        let chosen = TokenRollout {
            prompt_ids: prompt_vec.clone(),
            response_ids: c_flat[c_off..c_off + cl].to_vec(),
            old_log_probs: vec![0.0; cl],
            ref_log_probs: c_ref.map(|s| s[c_off..c_off + cl].to_vec()),
            values: None,
            finish_reason: "stop".to_owned(),
        };
        let rejected = TokenRollout {
            prompt_ids: prompt_vec,
            response_ids: r_flat[r_off..r_off + rl].to_vec(),
            old_log_probs: vec![0.0; rl],
            ref_log_probs: r_ref.map(|s| s[r_off..r_off + rl].to_vec()),
            values: None,
            finish_reason: "stop".to_owned(),
        };
        pairs.push(PreferencePair {
            prompt_id: pids[i],
            chosen,
            rejected,
        });
        p_off += pl;
        c_off += cl;
        r_off += rl;
    }
    Ok(pairs)
}

// ============================================================================
// 9. Live Estimators & Adapters (`GrpoGroupNormalizer`, `RlooEstimator`,
//    `GaeEstimator`, `NoOpWeightSync`, `CachedRefPolicy`, `CompositeReward`,
//    `SyncVecEnv`)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_rl_grpo_normalizer_new(
    scale_by_std: bool,
    eps: f64,
    out_handle: *mut *mut SynopGrpoNormalizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !eps.is_finite() || eps < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("GrpoGroupNormalizer eps must be finite and >= 0, got {eps}"),
            ));
        }
        let inner = GrpoGroupNormalizer { scale_by_std, eps };
        *out_slot = Box::into_raw(Box::new(SynopGrpoNormalizerHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_grpo_normalizer_free(handle: *mut SynopGrpoNormalizerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_grpo_normalizer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_grpo_normalizer_compute(
    handle: *const SynopGrpoNormalizerHandle,
    group_ids: *const u64,
    rewards: *const f32,
    len: usize,
    out_advantages: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let gids = require_slice(group_ids, len, "group_ids")?;
        let rews = require_slice(rewards, len, "rewards")?;
        let out = require_slice_mut(out_advantages, len, "out_advantages")?;
        let adv = h.inner.compute(gids, rews).map_err(map_rl_err)?;
        out.copy_from_slice(&adv);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_rloo_estimator_new(
    out_handle: *mut *mut SynopRlooEstimatorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopRlooEstimatorHandle {
            inner: RlooEstimator,
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_rloo_estimator_free(handle: *mut SynopRlooEstimatorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_rloo_estimator_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_rloo_estimator_compute(
    handle: *const SynopRlooEstimatorHandle,
    group_ids: *const u64,
    rewards: *const f32,
    len: usize,
    out_advantages: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let gids = require_slice(group_ids, len, "group_ids")?;
        let rews = require_slice(rewards, len, "rewards")?;
        let out = require_slice_mut(out_advantages, len, "out_advantages")?;
        let adv = h.inner.compute(gids, rews).map_err(map_rl_err)?;
        out.copy_from_slice(&adv);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_gae_estimator_new(
    gamma: f64,
    gae_lambda: f64,
    normalize: bool,
    out_handle: *mut *mut SynopGaeEstimatorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !gamma.is_finite() || !gae_lambda.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("GaeEstimator gamma/lambda must be finite: {gamma}, {gae_lambda}"),
            ));
        }
        let inner = GaeEstimator {
            gamma,
            lambda: gae_lambda,
            normalize,
        };
        *out_slot = Box::into_raw(Box::new(SynopGaeEstimatorHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_gae_estimator_free(handle: *mut SynopGaeEstimatorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_gae_estimator_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_gae_estimator_compute(
    handle: *const SynopGaeEstimatorHandle,
    rewards: *const f32,
    values: *const f32,
    dones: *const u8,
    len: usize,
    last_value: f32,
    out_advantages: *mut f32,
    out_returns: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rews = require_slice(rewards, len, "rewards")?;
        let vals = require_slice(values, len, "values")?;
        let done_flags = u8_flags_to_bools(dones, len, "dones")?;
        let res = h
            .inner
            .compute(rews, vals, &done_flags, last_value)
            .map_err(map_rl_err)?;
        write_optional_f32_slice(out_advantages, &res.advantages, "out_advantages")?;
        write_optional_f32_slice(out_returns, &res.returns, "out_returns")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_noop_weight_sync_new(
    out_handle: *mut *mut SynopNoOpWeightSyncHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopNoOpWeightSyncHandle {
            inner: NoOpWeightSync,
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_noop_weight_sync_free(handle: *mut SynopNoOpWeightSyncHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_noop_weight_sync_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_noop_weight_sync_sync(
    handle: *const SynopNoOpWeightSyncHandle,
    generation: u64,
    param_names: *const *const c_char,
    param_count: usize,
    out_receipt: *mut SynopRlWeightSyncReceipt,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_receipt, "out_receipt")?;
        if param_count > 1_000_000 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("param_count {param_count} exceeds 1_000_000 limit"),
            ));
        }
        let mut params = BTreeMap::new();
        if !param_names.is_null() {
            let ptrs = require_slice(param_names, param_count, "param_names")?;
            for &p in ptrs {
                let name = require_cstr(p, "param_names[i]")?;
                params.insert(name.to_owned(), Vec::new());
            }
        } else {
            for i in 0..param_count {
                params.insert(format!("p_{i}"), Vec::new());
            }
        }
        let receipt = h
            .inner
            .sync_weights(generation, &params)
            .map_err(map_rl_err)?;
        *out = SynopRlWeightSyncReceipt {
            generation: receipt.generation,
            synced_tensors: receipt.synced_tensors as u64,
            backend_tag: copy_tag_bytes::<32>(&receipt.backend_tag),
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_cached_ref_policy_new(
    out_handle: *mut *mut SynopCachedRefPolicyHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopCachedRefPolicyHandle {
            inner: CachedRefPolicy,
            cache: BTreeMap::new(),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_cached_ref_policy_free(handle: *mut SynopCachedRefPolicyHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_cached_ref_policy_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_cached_ref_policy_insert_token_sample(
    handle: *mut SynopCachedRefPolicyHandle,
    sample_id: u64,
    group_id: u64,
    prompt_ids: *const u32,
    prompt_len: usize,
    response_ids: *const u32,
    response_len: usize,
    old_log_probs: *const f32,
    ref_log_probs: *const f32,
    log_prob_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let pids = require_slice(prompt_ids, prompt_len, "prompt_ids")?;
        let rids = require_slice(response_ids, response_len, "response_ids")?;
        let old_lp = require_slice(old_log_probs, log_prob_len, "old_log_probs")?;
        let ref_lp = optional_f32_slice(ref_log_probs, log_prob_len, "ref_log_probs")?;
        let sample = RolloutSample::tokens(
            sample_id,
            group_id,
            TokenRollout {
                prompt_ids: pids.to_vec(),
                response_ids: rids.to_vec(),
                old_log_probs: old_lp.to_vec(),
                ref_log_probs: ref_lp.map(|s| s.to_vec()),
                values: None,
                finish_reason: "stop".to_owned(),
            },
        );
        h.cache.insert(sample_id, sample);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_cached_ref_policy_len(
    handle: *const SynopCachedRefPolicyHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.cache.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_cached_ref_policy_lookup(
    handle: *const SynopCachedRefPolicyHandle,
    sample_id: u64,
    out_log_probs: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sample = h.cache.get(&sample_id).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("sample_id {sample_id} not found in CachedRefPolicy"),
            )
        })?;
        let lps = h
            .inner
            .ref_log_probs(core::slice::from_ref(sample))
            .map_err(map_rl_err)?;
        let vec = lps.first().map(Vec::as_slice).unwrap_or(&[]);
        if let Some(ol) = NonNull::new(out_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = vec.len();
            }
        }
        if !out_log_probs.is_null() {
            if cap < vec.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("out_log_probs capacity {cap} < required {}", vec.len()),
                ));
            }
            let dst = require_slice_mut(out_log_probs, vec.len(), "out_log_probs")?;
            dst.copy_from_slice(vec);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_composite_reward_new(
    out_handle: *mut *mut SynopCompositeRewardHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopCompositeRewardHandle {
            inner: CompositeReward::new(),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_composite_reward_free(handle: *mut SynopCompositeRewardHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_composite_reward_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_composite_reward_len(
    handle: *const SynopCompositeRewardHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_composite_reward_add_fn(
    handle: *mut SynopCompositeRewardHandle,
    name_cstr: *const c_char,
    weight: f32,
    cb: Option<SynopRlRewardSampleFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let name = require_cstr(name_cstr, "name_cstr")?.to_owned();
        let cb_fn = require_cb(cb, "cb")?;
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let rf = make_cxx_reward_fn(name, cb_fn, Arc::clone(&owner));
        h.inner.add(weight, rf).map_err(map_rl_err)?;
        owner.arm();
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_composite_reward_score_tokens(
    handle: *const SynopCompositeRewardHandle,
    sample_ids: *const u64,
    group_ids: *const u64,
    prompt_ids_flat: *const u32,
    prompt_lens: *const usize,
    response_ids_flat: *const u32,
    response_lens: *const usize,
    old_log_probs_flat: *const f32,
    old_log_prob_lens: *const usize,
    sample_count: usize,
    out_scores: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sids = require_slice(sample_ids, sample_count, "sample_ids")?;
        let gids = require_slice(group_ids, sample_count, "group_ids")?;
        let plens = require_slice(prompt_lens, sample_count, "prompt_lens")?;
        let rlens = require_slice(response_lens, sample_count, "response_lens")?;
        let p_total = checked_sum_lens(plens, "prompt_lens")?;
        let r_total = checked_sum_lens(rlens, "response_lens")?;
        let p_flat = require_slice(prompt_ids_flat, p_total, "prompt_ids_flat")?;
        let r_flat = require_slice(response_ids_flat, r_total, "response_ids_flat")?;
        let out = require_slice_mut(out_scores, sample_count, "out_scores")?;

        let (olp_flat_opt, olp_lens_opt) = if !old_log_probs_flat.is_null() {
            let ll = require_slice(old_log_prob_lens, sample_count, "old_log_prob_lens")?;
            let lt = checked_sum_lens(ll, "old_log_prob_lens")?;
            let lf = require_slice(old_log_probs_flat, lt, "old_log_probs_flat")?;
            (Some(lf), Some(ll))
        } else {
            (None, None)
        };

        let mut samples = Vec::with_capacity(sample_count);
        let mut p_off = 0usize;
        let mut r_off = 0usize;
        let mut o_off = 0usize;
        for i in 0..sample_count {
            let pl = plens[i];
            let rl = rlens[i];
            let old_lps = match (olp_flat_opt, olp_lens_opt) {
                (Some(lf), Some(ll)) => {
                    let ol = ll[i];
                    let v = lf[o_off..o_off + ol].to_vec();
                    o_off += ol;
                    v
                }
                _ => vec![0.0; rl],
            };
            samples.push(RolloutSample::tokens(
                sids[i],
                gids[i],
                TokenRollout {
                    prompt_ids: p_flat[p_off..p_off + pl].to_vec(),
                    response_ids: r_flat[r_off..r_off + rl].to_vec(),
                    old_log_probs: old_lps,
                    ref_log_probs: None,
                    values: None,
                    finish_reason: "stop".to_owned(),
                },
            ));
            p_off += pl;
            r_off += rl;
        }
        let outcomes = h.inner.score(&samples).map_err(map_rl_err)?;
        for (dst, o) in out.iter_mut().zip(outcomes.iter()) {
            *dst = o.score;
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_sync_vec_env_new(
    num_envs: usize,
    obs_dim: usize,
    action_dim: usize,
    reset_fn: Option<SynopRlEnvResetFn>,
    step_fn: Option<SynopRlEnvStepFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopSyncVecEnvHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if num_envs == 0 || obs_dim == 0 || action_dim == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "SyncVecEnv requires num_envs/obs_dim/action_dim >= 1 (got {num_envs}, {obs_dim}, {action_dim})"
                ),
            ));
        }
        let rfn = require_cb(reset_fn, "reset_fn")?;
        let sfn = require_cb(step_fn, "step_fn")?;
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let mut envs: Vec<Box<dyn Env>> = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            envs.push(Box::new(CxxEnv {
                env_idx: i,
                obs_dim,
                action_dim,
                reset_fn: rfn,
                step_fn: sfn,
                owner: Arc::clone(&owner),
            }));
        }
        let inner = SyncVecEnv::new(envs).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopSyncVecEnvHandle {
            inner,
            obs_dim,
            action_dim,
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sync_vec_env_free(handle: *mut SynopSyncVecEnvHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_sync_vec_env_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_sync_vec_env_num_envs(
    handle: *const SynopSyncVecEnvHandle,
    out_num_envs: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_num_envs, "out_num_envs")?;
        *out = h.inner.num_envs();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sync_vec_env_obs_dim(
    handle: *const SynopSyncVecEnvHandle,
    out_obs_dim: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_obs_dim, "out_obs_dim")?;
        *out = h.obs_dim;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sync_vec_env_action_dim(
    handle: *const SynopSyncVecEnvHandle,
    out_action_dim: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_action_dim, "out_action_dim")?;
        *out = h.action_dim;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sync_vec_env_reset_all(
    handle: *mut SynopSyncVecEnvHandle,
    has_seed: bool,
    seed: u64,
    out_obs_flat: *mut f32,
    out_obs_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let n = h.inner.num_envs();
        let expected = n
            .checked_mul(h.obs_dim)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "num_envs * obs_dim overflow".to_string()))?;
        if out_obs_len < expected {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_obs_len {out_obs_len} < required {expected}"),
            ));
        }
        let out = require_slice_mut(out_obs_flat, expected, "out_obs_flat")?;
        let obs_list = h
            .inner
            .reset_all(if has_seed { Some(seed) } else { None })
            .map_err(map_rl_err)?;
        for (i, o) in obs_list.iter().enumerate() {
            if o.len() != h.obs_dim {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("env {i} reset obs len {} != obs_dim {}", o.len(), h.obs_dim),
                ));
            }
            let start = i * h.obs_dim;
            out[start..start + h.obs_dim].copy_from_slice(o);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sync_vec_env_step_all(
    handle: *mut SynopSyncVecEnvHandle,
    actions_flat: *const f32,
    actions_len: usize,
    out_obs_flat: *mut f32,
    out_obs_len: usize,
    out_steps: *mut SynopRlEnvStepInfo,
    steps_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let n = h.inner.num_envs();
        let expected_act = n.checked_mul(h.action_dim).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "num_envs * action_dim overflow".to_string(),
            )
        })?;
        let expected_obs = n
            .checked_mul(h.obs_dim)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "num_envs * obs_dim overflow".to_string()))?;
        if actions_len != expected_act {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("actions_len {actions_len} != expected {expected_act}"),
            ));
        }
        if out_obs_len < expected_obs {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_obs_len {out_obs_len} < required {expected_obs}"),
            ));
        }
        if steps_len < n {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("steps_len {steps_len} < num_envs {n}"),
            ));
        }
        let acts_slice = require_slice(actions_flat, expected_act, "actions_flat")?;
        let obs_dst = require_slice_mut(out_obs_flat, expected_obs, "out_obs_flat")?;
        let step_dst = require_slice_mut(out_steps, n, "out_steps")?;
        let mut actions = Vec::with_capacity(n);
        for i in 0..n {
            let start = i * h.action_dim;
            actions.push(Action::Continuous(
                acts_slice[start..start + h.action_dim].to_vec(),
            ));
        }
        let steps = h.inner.step_all(&actions).map_err(map_rl_err)?;
        for (i, st) in steps.iter().enumerate() {
            if st.obs.len() != h.obs_dim {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("env {i} step obs len {} != obs_dim {}", st.obs.len(), h.obs_dim),
                ));
            }
            let start = i * h.obs_dim;
            obs_dst[start..start + h.obs_dim].copy_from_slice(&st.obs);
            step_dst[i] = SynopRlEnvStepInfo {
                reward: st.reward,
                obs_len: st.obs.len() as u32,
                terminated: u8::from(st.terminated),
                truncated: u8::from(st.truncated),
                done: u8::from(st.done()),
                episode_done: u8::from(st.info.get("episode_done").unwrap_or(0.0) > 0.5),
                _pad0: [0; 4],
            };
        }
        Ok(())
    })
}

// ============================================================================
// 10. Live Callback-Bridged RL Trainers (`GrpoTrainer`, `PpoTrainer`,
//     `DpoTrainer`, `SftTrainer`, `OpdTrainer`, `RewardTrainer`)
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_grpo_trainer_new(
    config: *const SynopRlGrpoConfig,
    policy_log_probs_fn: Option<SynopRlSampleVecFn>,
    policy_apply_step_fn: Option<SynopRlApplyStepFn>,
    rollout_fn: Option<SynopRlRolloutSampleFn>,
    reward_fn: Option<SynopRlRewardSampleFn>,
    ref_log_probs_fn: Option<SynopRlSampleVecFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopGrpoTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lp_fn = require_cb(policy_log_probs_fn, "policy_log_probs_fn")?;
        let step_fn = require_cb(policy_apply_step_fn, "policy_apply_step_fn")?;
        let r_fn = require_cb(rollout_fn, "rollout_fn")?;
        let rew_fn = require_cb(reward_fn, "reward_fn")?;

        let kl_estimator = parse_kl_kind(cfg.kl_kind)?;
        let advantage_kind = match cfg.advantage_kind {
            SYNOP_RL_GRPO_ADV_STANDARD => GrpoAdvantageKind::StandardGrpo,
            SYNOP_RL_GRPO_ADV_DR_GRPO => GrpoAdvantageKind::DrGrpo,
            SYNOP_RL_GRPO_ADV_RLOO => GrpoAdvantageKind::Rloo,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "unknown advantage_kind {other} (expected 0=StandardGrpo, 1=DrGrpo, 2=Rloo)"
                    ),
                ))
            }
        };
        let max_resp = resolve_max_response_len(cfg.max_response_len)?;
        let rust_cfg = GrpoConfig {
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
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let policy = CxxPolicyBackend {
            log_probs_fn: lp_fn,
            values_fn: None,
            apply_step_fn: step_fn,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let rollout: Arc<dyn RolloutBackend> = Arc::new(CxxRolloutBackend {
            rollout_fn: r_fn,
            max_response_len: max_resp,
            owner: Arc::clone(&owner),
            next_sample_id: AtomicU64::new(1),
        });
        let reward = make_cxx_reward_fn("cxx_grpo_reward".to_owned(), rew_fn, Arc::clone(&owner));

        let mut trainer =
            GrpoTrainer::new(rust_cfg, policy, rollout, reward).map_err(map_rl_err)?;
        if let Some(rf) = ref_log_probs_fn {
            trainer = trainer.with_ref_policy(Arc::new(CxxReferencePolicy {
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
        *out_slot = Box::into_raw(Box::new(SynopGrpoTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_grpo_trainer_free(handle: *mut SynopGrpoTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_grpo_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_grpo_trainer_step(
    handle: *mut SynopGrpoTrainerHandle,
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
            ["grpo/kl", "grpo/clip_fraction", "grpo/reward_mean", ""],
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_ppo_trainer_new(
    config: *const SynopRlPpoConfig,
    policy_log_probs_fn: Option<SynopRlSampleVecFn>,
    policy_values_fn: Option<SynopRlSampleVecFn>,
    policy_apply_step_fn: Option<SynopRlApplyStepFn>,
    rollout_fn: Option<SynopRlRolloutSampleFn>,
    reward_fn: Option<SynopRlRewardSampleFn>,
    ref_log_probs_fn: Option<SynopRlSampleVecFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopPpoTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lp_fn = require_cb(policy_log_probs_fn, "policy_log_probs_fn")?;
        let step_fn = require_cb(policy_apply_step_fn, "policy_apply_step_fn")?;
        let r_fn = require_cb(rollout_fn, "rollout_fn")?;
        let rew_fn = require_cb(reward_fn, "reward_fn")?;

        let kl_estimator = parse_kl_kind(cfg.kl_kind)?;
        let max_resp = resolve_max_response_len(cfg.max_response_len)?;
        let rust_cfg = PpoConfig {
            train: make_train_config(
                cfg.learning_rate,
                cfg.max_grad_norm,
                cfg.weight_sync_every,
            ),
            ppo_epochs: cfg.ppo_epochs as usize,
            gamma: cfg.gamma,
            gae_lambda: cfg.gae_lambda,
            clip_range: cfg.clip_range,
            vf_coef: cfg.vf_coef,
            entropy_coef: cfg.entropy_coef,
            kl_coef: cfg.kl_coef,
            kl_estimator,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let policy = CxxPolicyBackend {
            log_probs_fn: lp_fn,
            values_fn: policy_values_fn,
            apply_step_fn: step_fn,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let rollout: Arc<dyn RolloutBackend> = Arc::new(CxxRolloutBackend {
            rollout_fn: r_fn,
            max_response_len: max_resp,
            owner: Arc::clone(&owner),
            next_sample_id: AtomicU64::new(1),
        });
        let reward = make_cxx_reward_fn("cxx_ppo_reward".to_owned(), rew_fn, Arc::clone(&owner));

        let mut trainer =
            PpoTrainer::new(rust_cfg, policy, rollout, reward).map_err(map_rl_err)?;
        if let Some(rf) = ref_log_probs_fn {
            trainer = trainer.with_ref_policy(Arc::new(CxxReferencePolicy {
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
        *out_slot = Box::into_raw(Box::new(SynopPpoTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_ppo_trainer_free(handle: *mut SynopPpoTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_ppo_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_ppo_trainer_step(
    handle: *mut SynopPpoTrainerHandle,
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
            ["ppo/value_loss", "ppo/clip_fraction", "ppo/reward_mean", ""],
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_dpo_trainer_new(
    config: *const SynopRlDpoConfig,
    policy_log_probs_fn: Option<SynopRlSampleVecFn>,
    policy_apply_step_fn: Option<SynopRlApplyStepFn>,
    ref_log_probs_fn: Option<SynopRlSampleVecFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopDpoTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lp_fn = require_cb(policy_log_probs_fn, "policy_log_probs_fn")?;
        let step_fn = require_cb(policy_apply_step_fn, "policy_apply_step_fn")?;

        let algorithm = match cfg.algorithm {
            SYNOP_RL_PREF_ALGO_DPO_SIGMOID => PreferenceAlgorithm::Dpo(DpoLossKind::Sigmoid),
            SYNOP_RL_PREF_ALGO_DPO_IPO => PreferenceAlgorithm::Dpo(DpoLossKind::Ipo),
            SYNOP_RL_PREF_ALGO_DPO_CDPO => PreferenceAlgorithm::Dpo(DpoLossKind::Cdpo {
                label_smoothing: cfg.label_smoothing,
            }),
            SYNOP_RL_PREF_ALGO_DPO_SIMPO => PreferenceAlgorithm::Dpo(DpoLossKind::SimPo {
                gamma: cfg.simpo_gamma,
            }),
            SYNOP_RL_PREF_ALGO_ORPO => PreferenceAlgorithm::Orpo {
                lambda: cfg.orpo_lambda,
            },
            SYNOP_RL_PREF_ALGO_KTO => PreferenceAlgorithm::Kto {
                desirable_weight: cfg.kto_desirable_w,
                undesirable_weight: cfg.kto_undesirable_w,
            },
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown DpoConfig algorithm {other} (expected 0..=5)"),
                ))
            }
        };
        let rust_cfg = DpoConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, 0),
            beta: cfg.beta,
            algorithm,
            length_normalize: cfg.length_normalize != 0,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let policy = CxxPolicyBackend {
            log_probs_fn: lp_fn,
            values_fn: None,
            apply_step_fn: step_fn,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let ref_policy: Option<Arc<dyn ReferencePolicy>> = if let Some(rf) = ref_log_probs_fn {
            Some(Arc::new(CxxReferencePolicy {
                ref_fn: rf,
                owner: Arc::clone(&owner),
            }))
        } else if cfg.use_cached_ref != 0 {
            Some(Arc::new(CachedRefPolicy))
        } else {
            None
        };
        let trainer = DpoTrainer::new(rust_cfg, policy, ref_policy).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopDpoTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dpo_trainer_free(handle: *mut SynopDpoTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_dpo_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_dpo_trainer_step(
    handle: *mut SynopDpoTrainerHandle,
    prompt_ids: *const u64,
    prompt_tokens_flat: *const u32,
    prompt_token_lens: *const usize,
    chosen_ids_flat: *const u32,
    chosen_ref_lps_flat: *const f32,
    chosen_lens: *const usize,
    rejected_ids_flat: *const u32,
    rejected_ref_lps_flat: *const f32,
    rejected_lens: *const usize,
    pair_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let pairs = build_pref_pairs_from_flat(
            prompt_ids,
            prompt_tokens_flat,
            prompt_token_lens,
            chosen_ids_flat,
            chosen_ref_lps_flat,
            chosen_lens,
            rejected_ids_flat,
            rejected_ref_lps_flat,
            rejected_lens,
            pair_count,
        )?;
        let summary = h.inner.train_step(&pairs).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            [
                "dpo/accuracy",
                "dpo/margin",
                "dpo/chosen_reward",
                "dpo/rejected_reward",
            ],
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_dpo_trainer_kto_step(
    handle: *mut SynopDpoTrainerHandle,
    prompt_ids: *const u64,
    prompt_tokens_flat: *const u32,
    prompt_token_lens: *const usize,
    response_ids_flat: *const u32,
    ref_lps_flat: *const f32,
    response_lens: *const usize,
    desirable: *const u8,
    sample_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let pids = require_slice(prompt_ids, sample_count, "prompt_ids")?;
        let plens = require_slice(prompt_token_lens, sample_count, "prompt_token_lens")?;
        let rlens = require_slice(response_lens, sample_count, "response_lens")?;
        let des = u8_flags_to_bools(desirable, sample_count, "desirable")?;
        let p_total = checked_sum_lens(plens, "prompt_token_lens")?;
        let r_total = checked_sum_lens(rlens, "response_lens")?;
        let p_flat = require_slice(prompt_tokens_flat, p_total, "prompt_tokens_flat")?;
        let r_flat = require_slice(response_ids_flat, r_total, "response_ids_flat")?;
        let r_ref = optional_f32_slice(ref_lps_flat, r_total, "ref_lps_flat")?;

        let mut batch = Vec::with_capacity(sample_count);
        let mut p_off = 0usize;
        let mut r_off = 0usize;
        for i in 0..sample_count {
            let pl = plens[i];
            let rl = rlens[i];
            batch.push(KtoSample {
                prompt_id: pids[i],
                sample: TokenRollout {
                    prompt_ids: p_flat[p_off..p_off + pl].to_vec(),
                    response_ids: r_flat[r_off..r_off + rl].to_vec(),
                    old_log_probs: vec![0.0; rl],
                    ref_log_probs: r_ref.map(|s| s[r_off..r_off + rl].to_vec()),
                    values: None,
                    finish_reason: "stop".to_owned(),
                },
                desirable: des[i],
            });
            p_off += pl;
            r_off += rl;
        }
        let summary = h.inner.train_kto_step(&batch).map_err(map_rl_err)?;
        *out = step_summary_to_pod(&summary, ["", "", "", ""]);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sft_trainer_new(
    config: *const SynopRlSftConfig,
    policy_log_probs_fn: Option<SynopRlSampleVecFn>,
    policy_apply_step_fn: Option<SynopRlApplyStepFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopSftTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lp_fn = require_cb(policy_log_probs_fn, "policy_log_probs_fn")?;
        let step_fn = require_cb(policy_apply_step_fn, "policy_apply_step_fn")?;

        let rust_cfg = SftConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, 0),
            completion_only: cfg.completion_only != 0,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let policy = CxxPolicyBackend {
            log_probs_fn: lp_fn,
            values_fn: None,
            apply_step_fn: step_fn,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let trainer = SftTrainer::new(rust_cfg, policy).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopSftTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sft_trainer_free(handle: *mut SynopSftTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_sft_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_sft_trainer_step(
    handle: *mut SynopSftTrainerHandle,
    input_ids_flat: *const u32,
    input_lens: *const usize,
    target_ids_flat: *const u32,
    loss_masks_flat: *const u8,
    target_lens: *const usize,
    sample_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let ilens = require_slice(input_lens, sample_count, "input_lens")?;
        let tlens = require_slice(target_lens, sample_count, "target_lens")?;
        let i_total = checked_sum_lens(ilens, "input_lens")?;
        let t_total = checked_sum_lens(tlens, "target_lens")?;
        let i_flat = require_slice(input_ids_flat, i_total, "input_ids_flat")?;
        let t_flat = require_slice(target_ids_flat, t_total, "target_ids_flat")?;
        let m_flat = u8_flags_to_bools(loss_masks_flat, t_total, "loss_masks_flat")?;

        let mut batch = Vec::with_capacity(sample_count);
        let mut i_off = 0usize;
        let mut t_off = 0usize;
        for idx in 0..sample_count {
            let il = ilens[idx];
            let tl = tlens[idx];
            batch.push(SftSample {
                input_ids: i_flat[i_off..i_off + il].to_vec(),
                target_ids: t_flat[t_off..t_off + tl].to_vec(),
                loss_mask: m_flat[t_off..t_off + tl].to_vec(),
            });
            i_off += il;
            t_off += tl;
        }
        let summary = h.inner.train_step(&batch).map_err(map_rl_err)?;
        *out = step_summary_to_pod(&summary, ["sft/perplexity", "sft/active_tokens", "", ""]);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_opd_trainer_new(
    config: *const SynopRlOpdConfig,
    student_log_probs_fn: Option<SynopRlSampleVecFn>,
    student_apply_step_fn: Option<SynopRlApplyStepFn>,
    rollout_fn: Option<SynopRlRolloutSampleFn>,
    teacher_log_probs_fn: Option<SynopRlSampleVecFn>,
    reward_fn: Option<SynopRlRewardSampleFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopOpdTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lp_fn = require_cb(student_log_probs_fn, "student_log_probs_fn")?;
        let step_fn = require_cb(student_apply_step_fn, "student_apply_step_fn")?;
        let r_fn = require_cb(rollout_fn, "rollout_fn")?;
        let t_fn = require_cb(teacher_log_probs_fn, "teacher_log_probs_fn")?;

        let divergence = match cfg.opd_kind {
            SYNOP_RL_OPD_REVERSE_KL => OpdDivergenceKind::ReverseKl,
            SYNOP_RL_OPD_FORWARD_KL => OpdDivergenceKind::ForwardKl,
            SYNOP_RL_OPD_JSD => OpdDivergenceKind::GeneralizedJsd { beta: cfg.jsd_beta },
            SYNOP_RL_OPD_SKEW_KL => OpdDivergenceKind::SkewKl {
                alpha: cfg.skew_alpha,
            },
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "unknown opd_kind {other} (expected 0=ReverseKl, 1=ForwardKl, 2=JSD, 3=SkewKl)"
                    ),
                ))
            }
        };
        let max_resp = resolve_max_response_len(cfg.max_response_len)?;
        let rust_cfg = OpdConfig {
            train: make_train_config(
                cfg.learning_rate,
                cfg.max_grad_norm,
                cfg.weight_sync_every,
            ),
            group_size: cfg.group_size as usize,
            divergence,
            distill_weight: cfg.distill_weight,
            rl_weight: cfg.rl_weight,
            clip_range: cfg.clip_range,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let student = CxxPolicyBackend {
            log_probs_fn: lp_fn,
            values_fn: None,
            apply_step_fn: step_fn,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let rollout: Arc<dyn RolloutBackend> = Arc::new(CxxRolloutBackend {
            rollout_fn: r_fn,
            max_response_len: max_resp,
            owner: Arc::clone(&owner),
            next_sample_id: AtomicU64::new(1),
        });
        let teacher: Arc<dyn TeacherPolicy> = Arc::new(CxxTeacherPolicy {
            teacher_fn: t_fn,
            owner: Arc::clone(&owner),
        });

        let mut trainer =
            OpdTrainer::new(rust_cfg, student, rollout, teacher).map_err(map_rl_err)?;
        if let Some(rf) = reward_fn {
            trainer = trainer.with_reward_fn(make_cxx_reward_fn(
                "cxx_opd_reward".to_owned(),
                rf,
                Arc::clone(&owner),
            ));
        }
        if cfg.weight_sync_every > 0 {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopOpdTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_opd_trainer_free(handle: *mut SynopOpdTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_opd_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_rl_opd_trainer_step(
    handle: *mut SynopOpdTrainerHandle,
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
                "opd/distill_loss",
                "opd/rl_loss",
                "opd/mean_log_ratio",
                "opd/reward_mean",
            ],
        );
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_reward_trainer_new(
    config: *const SynopRlRewardConfig,
    model_log_probs_fn: Option<SynopRlSampleVecFn>,
    model_values_fn: Option<SynopRlSampleVecFn>,
    model_apply_step_fn: Option<SynopRlApplyStepFn>,
    user_data: *mut c_void,
    drop_fn: Option<SynopRlDropFn>,
    out_handle: *mut *mut SynopRewardTrainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_non_null(config, "config")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lp_fn = require_cb(model_log_probs_fn, "model_log_probs_fn")?;
        let step_fn = require_cb(model_apply_step_fn, "model_apply_step_fn")?;

        let rust_cfg = RewardConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, 0),
            margin: cfg.margin,
        };
        let owner = Arc::new(CxxCallbackOwner::new(user_data, drop_fn));
        let model = CxxPolicyBackend {
            log_probs_fn: lp_fn,
            values_fn: model_values_fn,
            apply_step_fn: step_fn,
            owner: Arc::clone(&owner),
            weight_gen: 0,
        };
        let trainer = RewardTrainer::new(rust_cfg, model).map_err(map_rl_err)?;
        owner.arm();
        *out_slot = Box::into_raw(Box::new(SynopRewardTrainerHandle { inner: trainer }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_reward_trainer_free(handle: *mut SynopRewardTrainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_rl_reward_trainer_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_reward_trainer_step(
    handle: *mut SynopRewardTrainerHandle,
    prompt_ids: *const u64,
    prompt_tokens_flat: *const u32,
    prompt_token_lens: *const usize,
    chosen_ids_flat: *const u32,
    chosen_lens: *const usize,
    rejected_ids_flat: *const u32,
    rejected_lens: *const usize,
    pair_count: usize,
    out_summary: *mut SynopRlStepSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_summary, "out_summary")?;
        let pairs = build_pref_pairs_from_flat(
            prompt_ids,
            prompt_tokens_flat,
            prompt_token_lens,
            chosen_ids_flat,
            core::ptr::null(),
            chosen_lens,
            rejected_ids_flat,
            core::ptr::null(),
            rejected_lens,
            pair_count,
        )?;
        let summary = h.inner.train_step(&pairs).map_err(map_rl_err)?;
        *out = step_summary_to_pod(
            &summary,
            [
                "rm/accuracy",
                "rm/margin",
                "rm/chosen_mean",
                "rm/rejected_mean",
            ],
        );
        Ok(())
    })
}

#[cfg(test)]
mod live_bridge_tests {
    use super::*;
    use core::ptr;
    use std::ffi::CString;

    struct ToyPolicyState {
        bias: f32,
        step_calls: usize,
        fail_next: bool,
    }

    unsafe extern "C" fn toy_log_probs(
        sample_id: u64,
        _group_id: u64,
        _prompt_ids: *const u32,
        _prompt_len: usize,
        response_ids: *const u32,
        response_len: usize,
        _old_lps: *const f32,
        _old_lps_len: usize,
        ud: *mut c_void,
        out_values: *mut f32,
        out_len: usize,
    ) -> SynopStatus {
        // SAFETY: Test passes valid `ToyPolicyState` and pre-allocated slices.
        let st = unsafe { &*(ud as *const ToyPolicyState) };
        if st.fail_next {
            return SYNOP_ERR_INVALID_ARG;
        }
        // SAFETY: Test buffers are valid for `response_len` and `out_len`.
        let rids = unsafe { core::slice::from_raw_parts(response_ids, response_len) };
        let out = unsafe { core::slice::from_raw_parts_mut(out_values, out_len) };
        for (i, dst) in out.iter_mut().enumerate() {
            let tok = rids.get(i).copied().unwrap_or(1) as f32;
            *dst = -0.5 + st.bias + 0.01 * ((sample_id % 3) as f32) - 0.005 * tok;
        }
        SYNOP_OK
    }

    unsafe extern "C" fn toy_values(
        sample_id: u64,
        _group_id: u64,
        _prompt_ids: *const u32,
        _prompt_len: usize,
        _response_ids: *const u32,
        _response_len: usize,
        _old_lps: *const f32,
        _old_lps_len: usize,
        _ud: *mut c_void,
        out_values: *mut f32,
        out_len: usize,
    ) -> SynopStatus {
        // SAFETY: Pre-allocated slice of length `out_len`.
        let out = unsafe { core::slice::from_raw_parts_mut(out_values, out_len) };
        let base = if sample_id % 2 == 0 { 1.2f32 } else { -0.4f32 };
        for dst in out.iter_mut() {
            *dst = base;
        }
        SYNOP_OK
    }

    unsafe extern "C" fn toy_ref_or_teacher(
        _sample_id: u64,
        _group_id: u64,
        _prompt_ids: *const u32,
        _prompt_len: usize,
        _response_ids: *const u32,
        _response_len: usize,
        _old_lps: *const f32,
        _old_lps_len: usize,
        _ud: *mut c_void,
        out_values: *mut f32,
        out_len: usize,
    ) -> SynopStatus {
        // SAFETY: Pre-allocated slice of length `out_len`.
        let out = unsafe { core::slice::from_raw_parts_mut(out_values, out_len) };
        for dst in out.iter_mut() {
            *dst = -0.6;
        }
        SYNOP_OK
    }

    unsafe extern "C" fn toy_apply_step(
        grads_flat: *const f32,
        sample_grad_lens: *const usize,
        num_samples: usize,
        learning_rate: f64,
        _has_clip: bool,
        _max_clip: f64,
        ud: *mut c_void,
        out_grad_norm: *mut f64,
        _inout_gen: *mut u64,
    ) -> SynopStatus {
        // SAFETY: Test state and slices are valid.
        let st = unsafe { &mut *(ud as *mut ToyPolicyState) };
        let lens = unsafe { core::slice::from_raw_parts(sample_grad_lens, num_samples) };
        let total: usize = lens.iter().sum();
        let grads = unsafe { core::slice::from_raw_parts(grads_flat, total) };
        let sq: f64 = grads.iter().map(|&g| (g as f64) * (g as f64)).sum();
        let norm = sq.sqrt();
        let mean_g = if total > 0 {
            grads.iter().sum::<f32>() / (total as f32)
        } else {
            0.0
        };
        st.bias -= (learning_rate as f32) * mean_g;
        st.step_calls += 1;
        // SAFETY: `out_grad_norm` is a valid writable pointer from `CxxPolicyBackend::apply_step`.
        unsafe {
            *out_grad_norm = norm;
        }
        SYNOP_OK
    }

    unsafe extern "C" fn toy_rollout(
        _prompt_id: u64,
        _prompt_ids: *const u32,
        _prompt_len: usize,
        group_member_idx: usize,
        _ud: *mut c_void,
        out_response_ids: *mut u32,
        out_old_log_probs: *mut f32,
        out_ref_log_probs: *mut f32,
        out_values: *mut f32,
        max_response_len: usize,
        out_response_len: *mut usize,
        out_has_ref: *mut bool,
        out_has_values: *mut bool,
    ) -> SynopStatus {
        let len = 4.min(max_response_len);
        // SAFETY: Pre-allocated output buffers have capacity `max_response_len`.
        let rids = unsafe { core::slice::from_raw_parts_mut(out_response_ids, len) };
        let olps = unsafe { core::slice::from_raw_parts_mut(out_old_log_probs, len) };
        let rlps = unsafe { core::slice::from_raw_parts_mut(out_ref_log_probs, len) };
        let vals = unsafe { core::slice::from_raw_parts_mut(out_values, len) };
        for i in 0..len {
            rids[i] = (10 + group_member_idx * 5 + i) as u32;
            olps[i] = -0.55 - 0.02 * (group_member_idx as f32);
            rlps[i] = -0.60;
            vals[i] = 0.25;
        }
        // SAFETY: Output pointers are valid writable references from `CxxRolloutBackend::generate`.
        unsafe {
            *out_response_len = len;
            *out_has_ref = true;
            *out_has_values = true;
        }
        SYNOP_OK
    }

    unsafe extern "C" fn toy_reward(
        sample_id: u64,
        _group_id: u64,
        _prompt_ids: *const u32,
        _prompt_len: usize,
        response_ids: *const u32,
        response_len: usize,
        _old_lps: *const f32,
        _old_lps_len: usize,
        _ud: *mut c_void,
        out_score: *mut f32,
    ) -> SynopStatus {
        // SAFETY: Valid test slices and out pointer.
        let rids = unsafe { core::slice::from_raw_parts(response_ids, response_len) };
        let score = if (sample_id + (rids.first().copied().unwrap_or(0) as u64)) % 2 == 0 {
            1.0f32
        } else {
            0.0f32
        };
        // SAFETY: `out_score` is a valid writable pointer from `make_cxx_reward_fn`.
        unsafe {
            *out_score = score;
        }
        SYNOP_OK
    }

    struct ToyVecEnvState {
        steps: [u32; 2],
    }

    unsafe extern "C" fn toy_env_reset(
        env_idx: usize,
        _has_seed: bool,
        seed: u64,
        ud: *mut c_void,
        out_obs: *mut f32,
        obs_dim: usize,
    ) -> SynopStatus {
        // SAFETY: Valid test state and pre-allocated obs buffer.
        let st = unsafe { &mut *(ud as *mut ToyVecEnvState) };
        st.steps[env_idx] = 0;
        let obs = unsafe { core::slice::from_raw_parts_mut(out_obs, obs_dim) };
        for (i, v) in obs.iter_mut().enumerate() {
            *v = (seed as f32) * 0.01 + (env_idx as f32) + (i as f32);
        }
        SYNOP_OK
    }

    unsafe extern "C" fn toy_env_step(
        env_idx: usize,
        action: *const f32,
        action_dim: usize,
        ud: *mut c_void,
        out_obs: *mut f32,
        obs_dim: usize,
        out_reward: *mut f32,
        out_terminated: *mut bool,
        out_truncated: *mut bool,
    ) -> SynopStatus {
        // SAFETY: Valid test state and slices.
        let st = unsafe { &mut *(ud as *mut ToyVecEnvState) };
        let act = unsafe { core::slice::from_raw_parts(action, action_dim) };
        let obs = unsafe { core::slice::from_raw_parts_mut(out_obs, obs_dim) };
        st.steps[env_idx] += 1;
        for (i, v) in obs.iter_mut().enumerate() {
            *v = act[i % action_dim] + (st.steps[env_idx] as f32);
        }
        // SAFETY: Output pointers are valid writable references from `CxxEnv::step`.
        unsafe {
            *out_reward = act.iter().sum();
            *out_terminated = st.steps[env_idx] >= 2;
            *out_truncated = false;
        }
        SYNOP_OK
    }

    #[test]
    fn live_estimators_and_adapters_roundtrip() {
        // GrpoGroupNormalizer
        let mut norm: *mut SynopGrpoNormalizerHandle = ptr::null_mut();
        assert_eq!(synop_rl_grpo_normalizer_new(true, 1e-6, &mut norm), SYNOP_OK);
        let gids = [1u64, 1, 2, 2];
        let rews = [1.0f32, 3.0, 2.0, 2.0];
        let mut adv = [0.0f32; 4];
        assert_eq!(
            synop_rl_grpo_normalizer_compute(norm, gids.as_ptr(), rews.as_ptr(), 4, adv.as_mut_ptr()),
            SYNOP_OK
        );
        assert!(adv[0] < 0.0 && adv[1] > 0.0 && adv[2].abs() < 1e-5);
        synop_rl_grpo_normalizer_free(norm);

        // RlooEstimator
        let mut rloo: *mut SynopRlooEstimatorHandle = ptr::null_mut();
        assert_eq!(synop_rl_rloo_estimator_new(&mut rloo), SYNOP_OK);
        assert_eq!(
            synop_rl_rloo_estimator_compute(rloo, gids.as_ptr(), rews.as_ptr(), 4, adv.as_mut_ptr()),
            SYNOP_OK
        );
        assert!((adv[0] + 2.0).abs() < 1e-5 && (adv[1] - 2.0).abs() < 1e-5);
        synop_rl_rloo_estimator_free(rloo);

        // GaeEstimator
        let mut gae: *mut SynopGaeEstimatorHandle = ptr::null_mut();
        assert_eq!(synop_rl_gae_estimator_new(0.99, 0.95, true, &mut gae), SYNOP_OK);
        let vals = [0.5f32, 0.5, 0.5, 0.5];
        let dones = [0u8, 0, 0, 1];
        let mut rets = [0.0f32; 4];
        assert_eq!(
            synop_rl_gae_estimator_compute(
                gae,
                rews.as_ptr(),
                vals.as_ptr(),
                dones.as_ptr(),
                4,
                0.0,
                adv.as_mut_ptr(),
                rets.as_mut_ptr()
            ),
            SYNOP_OK
        );
        assert!(rets[0].is_finite());
        synop_rl_gae_estimator_free(gae);

        // NoOpWeightSync
        let mut sync_h: *mut SynopNoOpWeightSyncHandle = ptr::null_mut();
        assert_eq!(synop_rl_noop_weight_sync_new(&mut sync_h), SYNOP_OK);
        let p0 = CString::new("layer0.weight").unwrap();
        let p1 = CString::new("layer1.weight").unwrap();
        let names = [p0.as_ptr(), p1.as_ptr()];
        let mut receipt = SynopRlWeightSyncReceipt {
            generation: 0,
            synced_tensors: 0,
            backend_tag: [0; 32],
        };
        assert_eq!(
            synop_rl_noop_weight_sync_sync(sync_h, 7, names.as_ptr(), 2, &mut receipt),
            SYNOP_OK
        );
        assert_eq!(receipt.generation, 7);
        assert_eq!(receipt.synced_tensors, 2);
        synop_rl_noop_weight_sync_free(sync_h);

        // CachedRefPolicy
        let mut cref: *mut SynopCachedRefPolicyHandle = ptr::null_mut();
        assert_eq!(synop_rl_cached_ref_policy_new(&mut cref), SYNOP_OK);
        let prompt = [1u32, 2];
        let resp = [3u32, 4];
        let old_lp = [-0.5f32, -0.6];
        let ref_lp = [-0.7f32, -0.8];
        assert_eq!(
            synop_rl_cached_ref_policy_insert_token_sample(
                cref, 42, 1, prompt.as_ptr(), 2, resp.as_ptr(), 2, old_lp.as_ptr(), ref_lp.as_ptr(), 2
            ),
            SYNOP_OK
        );
        let mut cached_len = 0usize;
        assert_eq!(synop_rl_cached_ref_policy_len(cref, &mut cached_len), SYNOP_OK);
        assert_eq!(cached_len, 1);
        let mut out_lp = [0.0f32; 2];
        let mut out_n = 0usize;
        assert_eq!(
            synop_rl_cached_ref_policy_lookup(cref, 42, out_lp.as_mut_ptr(), 2, &mut out_n),
            SYNOP_OK
        );
        assert_eq!(out_n, 2);
        assert!((out_lp[0] + 0.7).abs() < 1e-6);
        synop_rl_cached_ref_policy_free(cref);

        // CompositeReward
        let mut comp: *mut SynopCompositeRewardHandle = ptr::null_mut();
        assert_eq!(synop_rl_composite_reward_new(&mut comp), SYNOP_OK);
        let rname = CString::new("parity").unwrap();
        assert_eq!(
            synop_rl_composite_reward_add_fn(comp, rname.as_ptr(), 2.5, Some(toy_reward), ptr::null_mut(), None),
            SYNOP_OK
        );
        let mut rlen = 0usize;
        assert_eq!(synop_rl_composite_reward_len(comp, &mut rlen), SYNOP_OK);
        assert_eq!(rlen, 1);
        let sids = [2u64, 3];
        let cgids = [1u64, 1];
        let pflat = [1u32, 2, 1, 2];
        let plens = [2usize, 2];
        let rflat = [4u32, 5, 4, 5];
        let rlens = [2usize, 2];
        let mut scores = [0.0f32; 2];
        assert_eq!(
            synop_rl_composite_reward_score_tokens(
                comp,
                sids.as_ptr(),
                cgids.as_ptr(),
                pflat.as_ptr(),
                plens.as_ptr(),
                rflat.as_ptr(),
                rlens.as_ptr(),
                ptr::null(),
                ptr::null(),
                2,
                scores.as_mut_ptr()
            ),
            SYNOP_OK
        );
        assert!((scores[0] - 2.5).abs() < 1e-5 && scores[1].abs() < 1e-5);
        synop_rl_composite_reward_free(comp);

        // SyncVecEnv
        let mut env_state = ToyVecEnvState { steps: [0; 2] };
        let mut venv: *mut SynopSyncVecEnvHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_sync_vec_env_new(
                2,
                3,
                2,
                Some(toy_env_reset),
                Some(toy_env_step),
                &mut env_state as *mut _ as *mut c_void,
                None,
                &mut venv
            ),
            SYNOP_OK
        );
        let mut obs_buf = [0.0f32; 6];
        assert_eq!(
            synop_rl_sync_vec_env_reset_all(venv, true, 10, obs_buf.as_mut_ptr(), 6),
            SYNOP_OK
        );
        let acts = [1.0f32, 2.0, -1.0, 0.5];
        let mut step_infos = [SynopRlEnvStepInfo::default(); 2];
        assert_eq!(
            synop_rl_sync_vec_env_step_all(
                venv,
                acts.as_ptr(),
                4,
                obs_buf.as_mut_ptr(),
                6,
                step_infos.as_mut_ptr(),
                2
            ),
            SYNOP_OK
        );
        assert!((step_infos[0].reward - 3.0).abs() < 1e-5);
        assert_eq!(step_infos[0].done, 0);
        // Second step triggers auto-reset inside real SyncVecEnv!
        assert_eq!(
            synop_rl_sync_vec_env_step_all(
                venv,
                acts.as_ptr(),
                4,
                obs_buf.as_mut_ptr(),
                6,
                step_infos.as_mut_ptr(),
                2
            ),
            SYNOP_OK
        );
        assert_eq!(step_infos[0].done, 1);
        assert_eq!(step_infos[0].episode_done, 1);
        assert_eq!(env_state.steps[0], 0);
        synop_rl_sync_vec_env_free(venv);
    }

    #[test]
    fn live_six_rl_trainers_and_error_propagation() {
        let mut state = ToyPolicyState {
            bias: 0.0,
            step_calls: 0,
            fail_next: false,
        };
        let ud = &mut state as *mut _ as *mut c_void;
        let pids = [100u64, 101];
        let ptoks = [1u32, 2, 3, 4];
        let plens = [2usize, 2];

        // 1. GrpoTrainer
        let grpo_cfg = SynopRlGrpoConfig {
            learning_rate: 1e-3,
            max_grad_norm: 1.0,
            clip_low: 0.2,
            clip_high: 0.2,
            kl_beta: 0.04,
            group_size: 2,
            ppo_epochs: 1,
            kl_kind: SYNOP_RL_KL_K3,
            advantage_kind: SYNOP_RL_GRPO_ADV_STANDARD,
            max_response_len: 16,
            weight_sync_every: 1,
            use_cached_ref: 1,
            _pad0: [0; 7],
        };
        let mut grpo_h: *mut SynopGrpoTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_grpo_trainer_new(
                &grpo_cfg,
                Some(toy_log_probs),
                Some(toy_apply_step),
                Some(toy_rollout),
                Some(toy_reward),
                None,
                ud,
                None,
                &mut grpo_h
            ),
            SYNOP_OK
        );
        let mut sum = SynopRlStepSummary::default();
        assert_eq!(
            synop_rl_grpo_trainer_step(grpo_h, pids.as_ptr(), ptoks.as_ptr(), plens.as_ptr(), 2, &mut sum),
            SYNOP_OK
        );
        assert_eq!(sum.step, 1);
        assert_eq!(sum.weight_generation, 1);
        assert!(sum.loss.is_finite());

        // Error propagation check (zero panics)
        state.fail_next = true;
        assert_eq!(
            synop_rl_grpo_trainer_step(grpo_h, pids.as_ptr(), ptoks.as_ptr(), plens.as_ptr(), 2, &mut sum),
            SYNOP_ERR_INVALID_ARG
        );
        state.fail_next = false;
        synop_rl_grpo_trainer_free(grpo_h);

        // 2. PpoTrainer
        let ppo_cfg = SynopRlPpoConfig {
            learning_rate: 1e-3,
            max_grad_norm: 1.0,
            gamma: 1.0,
            gae_lambda: 0.95,
            clip_range: 0.2,
            vf_coef: 0.5,
            entropy_coef: 0.01,
            kl_coef: 0.05,
            ppo_epochs: 1,
            kl_kind: SYNOP_RL_KL_K3,
            max_response_len: 16,
            weight_sync_every: 1,
            use_cached_ref: 0,
            _pad0: [0; 7],
        };
        let mut ppo_h: *mut SynopPpoTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_ppo_trainer_new(
                &ppo_cfg,
                Some(toy_log_probs),
                Some(toy_values),
                Some(toy_apply_step),
                Some(toy_rollout),
                Some(toy_reward),
                Some(toy_ref_or_teacher),
                ud,
                None,
                &mut ppo_h
            ),
            SYNOP_OK
        );
        assert_eq!(
            synop_rl_ppo_trainer_step(ppo_h, pids.as_ptr(), ptoks.as_ptr(), plens.as_ptr(), 2, &mut sum),
            SYNOP_OK
        );
        assert_eq!(sum.step, 1);
        assert!(sum.loss.is_finite());
        synop_rl_ppo_trainer_free(ppo_h);

        // 3. DpoTrainer (paired + KTO)
        let dpo_cfg = SynopRlDpoConfig {
            learning_rate: 1e-3,
            max_grad_norm: 1.0,
            beta: 0.1,
            label_smoothing: 0.0,
            simpo_gamma: 0.5,
            orpo_lambda: 0.1,
            kto_desirable_w: 1.0,
            kto_undesirable_w: 1.0,
            algorithm: SYNOP_RL_PREF_ALGO_DPO_SIGMOID,
            length_normalize: 0,
            use_cached_ref: 0,
            _pad0: [0; 2],
        };
        let mut dpo_h: *mut SynopDpoTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_dpo_trainer_new(
                &dpo_cfg,
                Some(toy_log_probs),
                Some(toy_apply_step),
                Some(toy_ref_or_teacher),
                ud,
                None,
                &mut dpo_h
            ),
            SYNOP_OK
        );
        let chosen = [10u32, 11, 12, 13];
        let rejected = [20u32, 21, 22, 23];
        let clens = [2usize, 2];
        let rlens = [2usize, 2];
        assert_eq!(
            synop_rl_dpo_trainer_step(
                dpo_h,
                pids.as_ptr(),
                ptoks.as_ptr(),
                plens.as_ptr(),
                chosen.as_ptr(),
                ptr::null(),
                clens.as_ptr(),
                rejected.as_ptr(),
                ptr::null(),
                rlens.as_ptr(),
                2,
                &mut sum
            ),
            SYNOP_OK
        );
        assert_eq!(sum.step, 1);
        let des = [1u8, 0];
        assert_eq!(
            synop_rl_dpo_trainer_kto_step(
                dpo_h,
                pids.as_ptr(),
                ptoks.as_ptr(),
                plens.as_ptr(),
                chosen.as_ptr(),
                ptr::null(),
                clens.as_ptr(),
                des.as_ptr(),
                2,
                &mut sum
            ),
            SYNOP_OK
        );
        assert_eq!(sum.step, 2);
        synop_rl_dpo_trainer_free(dpo_h);

        // 4. SftTrainer
        let sft_cfg = SynopRlSftConfig {
            learning_rate: 1e-3,
            max_grad_norm: 1.0,
            completion_only: 1,
            _pad0: [0; 7],
        };
        let mut sft_h: *mut SynopSftTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_sft_trainer_new(
                &sft_cfg,
                Some(toy_log_probs),
                Some(toy_apply_step),
                ud,
                None,
                &mut sft_h
            ),
            SYNOP_OK
        );
        let masks = [0u8, 1, 1, 1];
        assert_eq!(
            synop_rl_sft_trainer_step(
                sft_h,
                ptoks.as_ptr(),
                plens.as_ptr(),
                chosen.as_ptr(),
                masks.as_ptr(),
                clens.as_ptr(),
                2,
                &mut sum
            ),
            SYNOP_OK
        );
        assert_eq!(sum.step, 1);
        assert!(sum.aux_metrics[1] >= 3.0);
        synop_rl_sft_trainer_free(sft_h);

        // 5. OpdTrainer
        let opd_cfg = SynopRlOpdConfig {
            learning_rate: 1e-3,
            max_grad_norm: 1.0,
            distill_weight: 1.0,
            rl_weight: 0.2,
            clip_range: 0.2,
            jsd_beta: 0.5,
            skew_alpha: 0.1,
            group_size: 2,
            opd_kind: SYNOP_RL_OPD_REVERSE_KL,
            max_response_len: 16,
            weight_sync_every: 1,
        };
        let mut opd_h: *mut SynopOpdTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_opd_trainer_new(
                &opd_cfg,
                Some(toy_log_probs),
                Some(toy_apply_step),
                Some(toy_rollout),
                Some(toy_ref_or_teacher),
                Some(toy_reward),
                ud,
                None,
                &mut opd_h
            ),
            SYNOP_OK
        );
        assert_eq!(
            synop_rl_opd_trainer_step(opd_h, pids.as_ptr(), ptoks.as_ptr(), plens.as_ptr(), 2, &mut sum),
            SYNOP_OK
        );
        assert_eq!(sum.step, 1);
        assert!(sum.loss.is_finite());
        synop_rl_opd_trainer_free(opd_h);

        // 6. RewardTrainer
        let rm_cfg = SynopRlRewardConfig {
            learning_rate: 1e-3,
            max_grad_norm: 1.0,
            margin: 0.1,
        };
        let mut rm_h: *mut SynopRewardTrainerHandle = ptr::null_mut();
        assert_eq!(
            synop_rl_reward_trainer_new(
                &rm_cfg,
                Some(toy_log_probs),
                Some(toy_values),
                Some(toy_apply_step),
                ud,
                None,
                &mut rm_h
            ),
            SYNOP_OK
        );
        assert_eq!(
            synop_rl_reward_trainer_step(
                rm_h,
                pids.as_ptr(),
                ptoks.as_ptr(),
                plens.as_ptr(),
                chosen.as_ptr(),
                clens.as_ptr(),
                rejected.as_ptr(),
                rlens.as_ptr(),
                2,
                &mut sum
            ),
            SYNOP_OK
        );
        assert_eq!(sum.step, 1);
        assert!((sum.aux_metrics[0] - 1.0).abs() < 1e-5);
        synop_rl_reward_trainer_free(rm_h);
        assert!(state.step_calls >= 7);
    }
}
