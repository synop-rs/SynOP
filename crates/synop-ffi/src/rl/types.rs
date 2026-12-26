use core::ffi::{c_char, c_void};
use std::collections::BTreeMap;
use synop_framework::FrameworkError;
use synop_framework::runtime::{CachedRefPolicy, NoOpWeightSync};
use synop_framework::rl::{CompositeReward, GaeEstimator, GrpoGroupNormalizer, GrpoTrainer, KlEstimator, PolicyLossOutput, PpoTrainer, PrioritizedReplayBuffer, ProperScoringRule, ReplayBatch, RlooEstimator, RolloutSample, SyncVecEnv, UniformReplayBuffer};
use synop_framework::alignment::{DpoTrainer, PreferenceLossOutput, RewardTrainer};
use synop_framework::distill::OpdTrainer;
use synop_framework::supervised::SftTrainer;
use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_RL, SynopStatus,
    require_slice, require_slice_mut,
};

use super::callbacks::CxxPolicyBackend;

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

pub const SYNOP_RL_SCORING_LOG: u32 = 0;
pub const SYNOP_RL_SCORING_BRIER: u32 = 1;
pub const SYNOP_RL_SCORING_SPHERICAL: u32 = 2;
pub const SYNOP_RL_SCORING_HYBRID: u32 = 3;

pub const SYNOP_DISTILL_MODE_LADDER: u32 = 0;
pub const SYNOP_DISTILL_MODE_TOP_TEACHER: u32 = 1;

pub const SYNOP_DISTILL_DIV_FORWARD_KL: u32 = 0;
pub const SYNOP_DISTILL_DIV_REVERSE_KL: u32 = 1;
pub const SYNOP_DISTILL_DIV_JENSEN_SHANNON: u32 = 2;
pub const SYNOP_DISTILL_DIV_SKEW_KL: u32 = 3;

pub(super) const DEFAULT_MAX_RESPONSE_LEN: usize = 256;
pub(super) const HARD_MAX_RESPONSE_LEN: usize = 1_048_576;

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
pub(super) fn optional_f32_slice<'a>(ptr: *const f32, len: usize, name: &str) -> FfiResult<Option<&'a [f32]>> {
    if ptr.is_null() {
        Ok(None)
    } else {
        Ok(Some(require_slice(ptr, len, name)?))
    }
}

#[inline]
pub(super) fn write_optional_f32_slice(dst: *mut f32, src: &[f32], name: &str) -> FfiResult<()> {
    if !dst.is_null() {
        let out = require_slice_mut(dst, src.len(), name)?;
        out.copy_from_slice(src);
    }
    Ok(())
}

#[inline]
pub(super) fn u8_flags_to_bools(ptr: *const u8, len: usize, name: &str) -> FfiResult<Vec<bool>> {
    let raw = require_slice(ptr, len, name)?;
    Ok(raw.iter().map(|&b| b != 0).collect())
}

#[inline]
pub(super) fn parse_proper_scoring_rule(rule_tag: u32) -> FfiResult<ProperScoringRule> {
    match rule_tag {
        SYNOP_RL_SCORING_LOG => Ok(ProperScoringRule::LogScore),
        SYNOP_RL_SCORING_BRIER => Ok(ProperScoringRule::BrierScore),
        SYNOP_RL_SCORING_SPHERICAL => Ok(ProperScoringRule::SphericalScore),
        SYNOP_RL_SCORING_HYBRID => Ok(ProperScoringRule::CalibratedHybrid {
            log_weight: 0.5,
            brier_weight: 1.0,
            spherical_weight: 0.5,
            margin_weight: 0.25,
            margin: 1.0,
        }),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown rule_tag {other} (expected 0=Log, 1=Brier, 2=Spherical, 3=Hybrid)"),
        )),
    }
}

#[inline]
pub(super) fn f32_mask_to_u8(ptr: *const f32, len: usize, name: &str) -> FfiResult<Vec<u8>> {
    let raw = require_slice(ptr, len, name)?;
    let mut out = Vec::with_capacity(len);
    for (i, &m) in raw.iter().enumerate() {
        if !m.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite mask value at index {i} in {name}"),
            ));
        }
        if m < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("negative mask value {m} at index {i} in {name}"),
            ));
        }
        out.push(u8::from(m > 0.0));
    }
    Ok(out)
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

/// C99 POD catalog (`32` bytes, `align(4)`).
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

/// C99 POD output summary of `synop_rl_calibrated_decision_loss` (`80` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRlCalibratedLossResult {
    pub total_loss: f64,
    pub scoring_loss: f64,
    pub nll: f64,
    pub brier: f64,
    pub spherical: f64,
    pub margin_loss: f64,
    pub kl_anchor: f64,
    pub confidence: f64,
    pub predicted_class: u64,
    pub is_correct: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD output summary of `synop_distill_depth_step` (`56` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopDepthDistillationResult {
    pub kl_loss: f64,
    pub ce_loss: f64,
    pub anchor_kl_loss: f64,
    pub total_loss: f64,
    pub self_spec_accept_prob: f64,
    pub student_depth: u32,
    pub teacher_depth: u32,
    pub teacher_student_top1_match: u8,
    pub _pad: [u8; 7],
}

/// C99 POD output summary of `synop_mean_flow_step` (`64` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopMeanFlowResult {
    pub r: f64,
    pub t: f64,
    pub interval_span: f64,
    pub adaptive_weight: f64,
    pub mse_loss: f64,
    pub loss: f64,
    pub effective_potential_loss: f64,
    pub one_step_nfe_residual: f64,
}

/// C99 POD output summary of `synop_shortcut_scfm_step` (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopShortcutScfmResult {
    pub t: f64,
    pub step_size_d: f64,
    pub sc_loss: f64,
    pub fm_loss: f64,
    pub cumulative_loss: f64,
    pub total_loss: f64,
}

/// C99 POD configuration for `synop_grpo_guard_regulated_ratio` (`40` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopGrpoGuardConfig {
    pub target_std: f64,
    pub variance_eps: f64,
    pub eps_low: f64,
    pub eps_high: f64,
    pub center_log_ratios: u8,
    pub always_normalize: u8,
    pub _pad0: [u8; 6],
}

/// C99 POD output summary of `synop_grpo_guard_regulated_ratio` (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopGrpoGuardResult {
    pub raw_mean: f64,
    pub raw_std: f64,
    pub normalization_scale: f64,
    pub clip_fraction: f64,
}

/// C99 POD configuration for `synop_reinflow_step_loss` (`56` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopReinFlowConfig {
    pub clip_low: f64,
    pub clip_high: f64,
    pub entropy_coef: f64,
    pub kl_beta: f64,
    pub min_log_sigma: f64,
    pub max_log_sigma: f64,
    pub kl_kind: u32,
    pub use_dr_grpo: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD output summary of `synop_reinflow_step_loss` (`64` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopReinFlowResult {
    pub total_log_prob: f64,
    pub importance_ratio: f64,
    pub policy_loss: f64,
    pub entropy: f64,
    pub kl_loss: f64,
    pub approx_kl: f64,
    pub total_loss: f64,
    pub clipped: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD configuration for `synop_fql_step` (`40` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopFqlConfig {
    pub gamma: f64,
    pub alpha_distill: f64,
    pub bc_weight: f64,
    pub critic_weight: f64,
    pub actor_weight: f64,
}

/// C99 POD output summary of `synop_fql_step` (`64` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopFqlResult {
    pub bc_loss: f64,
    pub td_target: f64,
    pub td_error: f64,
    pub critic_loss: f64,
    pub distill_mse: f64,
    pub actor_loss: f64,
    pub total_loss: f64,
    pub d_q_pred: f64,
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
    assert!(core::mem::size_of::<SynopRlCalibratedLossResult>() == 80);
    assert!(core::mem::align_of::<SynopRlCalibratedLossResult>() == 8);
    assert!(!core::mem::needs_drop::<SynopRlCalibratedLossResult>());
    assert!(core::mem::size_of::<SynopDepthDistillationResult>() == 56);
    assert!(core::mem::align_of::<SynopDepthDistillationResult>() == 8);
    assert!(!core::mem::needs_drop::<SynopDepthDistillationResult>());
    assert!(core::mem::size_of::<SynopMeanFlowResult>() == 64);
    assert!(core::mem::align_of::<SynopMeanFlowResult>() == 8);
    assert!(!core::mem::needs_drop::<SynopMeanFlowResult>());
    assert!(core::mem::size_of::<SynopShortcutScfmResult>() == 48);
    assert!(core::mem::align_of::<SynopShortcutScfmResult>() == 8);
    assert!(!core::mem::needs_drop::<SynopShortcutScfmResult>());
    assert!(core::mem::size_of::<SynopGrpoGuardConfig>() == 40);
    assert!(core::mem::align_of::<SynopGrpoGuardConfig>() == 8);
    assert!(!core::mem::needs_drop::<SynopGrpoGuardConfig>());
    assert!(core::mem::size_of::<SynopGrpoGuardResult>() == 32);
    assert!(core::mem::align_of::<SynopGrpoGuardResult>() == 8);
    assert!(!core::mem::needs_drop::<SynopGrpoGuardResult>());
    assert!(core::mem::size_of::<SynopReinFlowConfig>() == 56);
    assert!(core::mem::align_of::<SynopReinFlowConfig>() == 8);
    assert!(!core::mem::needs_drop::<SynopReinFlowConfig>());
    assert!(core::mem::size_of::<SynopReinFlowResult>() == 64);
    assert!(core::mem::align_of::<SynopReinFlowResult>() == 8);
    assert!(!core::mem::needs_drop::<SynopReinFlowResult>());
    assert!(core::mem::size_of::<SynopFqlConfig>() == 40);
    assert!(core::mem::align_of::<SynopFqlConfig>() == 8);
    assert!(!core::mem::needs_drop::<SynopFqlConfig>());
    assert!(core::mem::size_of::<SynopFqlResult>() == 64);
    assert!(core::mem::align_of::<SynopFqlResult>() == 8);
    assert!(!core::mem::needs_drop::<SynopFqlResult>());
};

pub(super) fn policy_to_summary(out: &PolicyLossOutput) -> SynopRlPolicyLossSummary {
    SynopRlPolicyLossSummary {
        total_loss: out.total_loss,
        policy_loss: out.policy_loss,
        kl_loss: out.kl_loss,
        entropy_bonus: out.entropy_bonus,
        clip_fraction: out.clip_fraction,
        approx_kl: out.approx_kl,
    }
}

pub(super) fn pref_to_summary(out: &PreferenceLossOutput) -> SynopRlPreferenceLossSummary {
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
    pub(super) inner: ReplayBatch,
}

// ============================================================================
// Opaque 8-Byte RAII Handles (Live Estimators, Adapters & Callback Trainers)
// ============================================================================

pub struct SynopGrpoNormalizerHandle {
    pub(super) inner: GrpoGroupNormalizer,
}

pub struct SynopRlooEstimatorHandle {
    pub(super) inner: RlooEstimator,
}

pub struct SynopGaeEstimatorHandle {
    pub(super) inner: GaeEstimator,
}

pub struct SynopNoOpWeightSyncHandle {
    pub(super) inner: NoOpWeightSync,
}

pub struct SynopCachedRefPolicyHandle {
    pub(super) inner: CachedRefPolicy,
    pub(super) cache: BTreeMap<u64, RolloutSample>,
}

pub struct SynopCompositeRewardHandle {
    pub(super) inner: CompositeReward,
}

pub struct SynopSyncVecEnvHandle {
    pub(crate) inner: SyncVecEnv,
    pub(super) obs_dim: usize,
    pub(super) action_dim: usize,
}

pub struct SynopGrpoTrainerHandle {
    pub(super) inner: GrpoTrainer<CxxPolicyBackend>,
}

pub struct SynopPpoTrainerHandle {
    pub(super) inner: PpoTrainer<CxxPolicyBackend>,
}

pub struct SynopDpoTrainerHandle {
    pub(super) inner: DpoTrainer<CxxPolicyBackend>,
}

pub struct SynopSftTrainerHandle {
    pub(super) inner: SftTrainer<CxxPolicyBackend>,
}

pub struct SynopOpdTrainerHandle {
    pub(super) inner: OpdTrainer<CxxPolicyBackend>,
}

pub struct SynopRewardTrainerHandle {
    pub(super) inner: RewardTrainer<CxxPolicyBackend>,
}

