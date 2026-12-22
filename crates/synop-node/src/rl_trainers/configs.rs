use napi::bindgen_prelude::*;
use napi_derive::napi;

// --- Trainer Config Objects ---

#[napi(object)]
#[derive(Default)]
pub struct GrpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub clip_low: Option<f64>,
    pub clip_high: Option<f64>,
    pub kl_beta: Option<f64>,
    pub kl_kind: Option<String>,
    pub advantage_kind: Option<String>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct PpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub gamma: Option<f64>,
    pub gae_lambda: Option<f64>,
    pub clip_range: Option<f64>,
    pub vf_coef: Option<f64>,
    pub entropy_coef: Option<f64>,
    pub kl_coef: Option<f64>,
    pub kl_kind: Option<String>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct DpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub beta: Option<f64>,
    pub algorithm: Option<String>,
    pub label_smoothing: Option<f64>,
    pub simpo_gamma: Option<f64>,
    pub orpo_lambda: Option<f64>,
    pub kto_desirable_weight: Option<f64>,
    pub kto_undesirable_weight: Option<f64>,
    pub length_normalize: Option<bool>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct SftTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub completion_only: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct OpdTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub divergence: Option<String>,
    pub jsd_beta: Option<f64>,
    pub skew_alpha: Option<f64>,
    pub distill_weight: Option<f64>,
    pub rl_weight: Option<f64>,
    pub clip_range: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct RewardTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub margin: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct EnvPpoTrainerConfigObj {
    pub obs_dim: Option<u32>,
    pub action_dim: Option<u32>,
    pub is_discrete: Option<bool>,
    pub num_envs: Option<u32>,
    pub rollout_steps: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub gamma: Option<f64>,
    pub gae_lambda: Option<f64>,
    pub clip_range: Option<f64>,
    pub vf_coef: Option<f64>,
    pub entropy_coef: Option<f64>,
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
}

#[napi(object)]
#[derive(Default)]
pub struct SacTrainerConfigObj {
    pub obs_dim: Option<u32>,
    pub action_dim: Option<u32>,
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub gamma: Option<f64>,
    pub tau: Option<f64>,
    pub batch_size: Option<u32>,
    pub learning_starts: Option<u32>,
    pub initial_alpha: Option<f64>,
    pub auto_alpha: Option<bool>,
    pub target_entropy: Option<f64>,
    pub alpha_lr: Option<f64>,
    pub replay_capacity: Option<u32>,
    pub use_prioritized_replay: Option<bool>,
    pub per_alpha: Option<f64>,
    pub per_beta: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct DqnTrainerConfigObj {
    pub obs_dim: Option<u32>,
    pub num_actions: Option<u32>,
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub gamma: Option<f64>,
    pub batch_size: Option<u32>,
    pub learning_starts: Option<u32>,
    pub target_update_every: Option<u32>,
    pub target_tau: Option<f64>,
    pub huber_delta: Option<f64>,
    pub eps_start: Option<f64>,
    pub eps_end: Option<f64>,
    pub eps_decay_steps: Option<u32>,
    pub replay_capacity: Option<u32>,
    pub use_prioritized_replay: Option<bool>,
    pub per_alpha: Option<f64>,
    pub per_beta: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct DreamerTrainerConfigObj {
    pub obs_dim: Option<u32>,
    pub action_dim: Option<u32>,
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub world_model_lr: Option<f64>,
    pub batch_size: Option<u32>,
    pub learning_starts: Option<u32>,
    pub imagination_horizon: Option<u32>,
    pub gamma: Option<f64>,
    pub gae_lambda: Option<f64>,
    pub replay_capacity: Option<u32>,
    pub use_prioritized_replay: Option<bool>,
    pub per_alpha: Option<f64>,
    pub per_beta: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct FlowGrpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub clip_low: Option<f64>,
    pub clip_high: Option<f64>,
    pub kl_beta: Option<f64>,
    pub kl_kind: Option<String>,
    pub advantage_kind: Option<String>,
    pub video_early_step_boost: Option<f64>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct DiffusionDpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub beta: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct ReflTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub reward_scale: Option<f64>,
    pub anchor_weight: Option<f64>,
    pub trunc_backprop_steps: Option<u32>,
}

#[napi(object)]
#[derive(Default)]
pub struct VideoGrpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub clip_low: Option<f64>,
    pub clip_high: Option<f64>,
    pub kl_beta: Option<f64>,
    pub kl_kind: Option<String>,
    pub advantage_kind: Option<String>,
    pub temporal_smoothness_penalty: Option<f64>,
    pub flicker_penalty: Option<f64>,
    pub early_chunk_weight: Option<f64>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct SelfForcingTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub fake_score_lr: Option<f64>,
    pub fake_score_steps_per_gen_step: Option<u32>,
    pub normalize_dmd_grad: Option<bool>,
    pub boundary_continuity_weight: Option<f64>,
    pub grad_horizon_chunks: Option<u32>,
}

#[napi(object)]
#[derive(Default)]
pub struct AudioLmGrpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub ppo_epochs: Option<u32>,
    pub clip_low: Option<f64>,
    pub clip_high: Option<f64>,
    pub kl_beta: Option<f64>,
    pub kl_kind: Option<String>,
    pub advantage_kind: Option<String>,
    pub text_weight: Option<f64>,
    pub codebook_weights: Option<Vec<f64>>,
    pub alignment_penalty_weight: Option<f64>,
    pub min_frames_per_tok: Option<f64>,
    pub max_frames_per_tok: Option<f64>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct AudioLmDpoTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub beta: Option<f64>,
    pub loss_kind: Option<String>,
    pub label_smoothing: Option<f64>,
    pub simpo_gamma: Option<f64>,
    pub text_weight: Option<f64>,
    pub codebook_weights: Option<Vec<f64>>,
    pub length_normalize: Option<bool>,
    pub use_cached_ref: Option<bool>,
}

#[napi(object)]
#[derive(Default)]
pub struct AudioLmOpdTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub group_size: Option<u32>,
    pub mode: Option<String>,
    pub divergence: Option<String>,
    pub jsd_beta: Option<f64>,
    pub skew_alpha: Option<f64>,
    pub text_weight: Option<f64>,
    pub codebook_weights: Option<Vec<f64>>,
    pub acoustic_anchor_weight: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct DmdTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub weight_sync_every: Option<u32>,
    pub fake_score_lr: Option<f64>,
    pub fake_score_steps_per_gen_step: Option<u32>,
    pub normalize_dmd_grad: Option<bool>,
    pub gan_weight: Option<f64>,
    pub regression_anchor_weight: Option<f64>,
}

#[napi(object)]
#[derive(Default)]
pub struct ScmTrainerConfigObj {
    pub learning_rate: Option<f64>,
    pub max_grad_norm: Option<f64>,
    pub seed: Option<BigInt>,
    pub huber_c: Option<f64>,
    pub tangent_warmup_steps: Option<u32>,
}
