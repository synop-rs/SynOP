use core::ffi::c_void;
use crate::firewall::SynopStatus;

use super::types::SynopRlWorldModelUpdateStats;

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

