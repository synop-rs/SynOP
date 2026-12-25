use core::ffi::c_void;
use core::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use synop_framework::runtime::{CachedRefPolicy, NoOpWeightSync};
use synop_framework::rl::{DenoisingTrajectory, FlowGrpoConfig, FlowGrpoTrainer, RolloutBackend, VideoGrpoConfig, VideoGrpoTrainer};
use synop_framework::distill::{DifferentiableReward, ReflConfig, ReflTrainer, SelfForcingConfig, SelfForcingVideoItem, SelfForcingVideoTrainer};
use synop_framework::alignment::{DiffusionDpoConfig, DiffusionDpoTrainer, PreferencePair};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice,
};
use crate::rl::{
    CxxCallbackOwner, SynopRlApplyStepFn, SynopRlDropFn, SynopRlStepSummary, checked_sum_lens,
    make_train_config, map_rl_err, parse_kl_kind, step_summary_to_pod,
};

use super::audio_distill_bridges::{CxxGeneratorBackend, CxxScoreCriticBackend};
use super::callbacks::{
    SynopRlDenoisingRewardFn, SynopRlDenoisingRolloutFn, SynopRlDenoisingVecFn,
    SynopRlDiffRewardFn, SynopRlGeneratorApplyStepFn, SynopRlGeneratorFn,
    SynopRlScoreCriticUpdateFn, SynopRlVideoRewardFn, SynopRlVideoRolloutFn, SynopRlVideoVecFn,
};
use super::control_trainers::{
    SynopDiffusionDpoTrainerHandle, SynopFlowGrpoTrainerHandle, SynopReflTrainerHandle,
    SynopSelfForcingVideoTrainerHandle, SynopVideoGrpoTrainerHandle,
};
use super::diffusion_video_bridges::{
    CxxDenoisingPolicyBackend, CxxDenoisingRefPolicy, CxxDenoisingRolloutBackend, CxxDiffReward,
    CxxVideoPolicyBackend, CxxVideoRefPolicy, CxxVideoRolloutBackend, DenoisingEvalMode,
    make_cxx_denoising_reward_fn, make_cxx_video_reward_fn,
};
use super::types::{
    DEFAULT_FRAME_LATENT_DIM, DEFAULT_MAX_CHUNKS, DEFAULT_MAX_FRAMES, DEFAULT_MAX_SAMPLE_LEN,
    DEFAULT_MAX_STEPS, SynopRlDiffusionDpoConfig, SynopRlFlowGrpoConfig, SynopRlReflConfig,
    SynopRlSelfForcingConfig, SynopRlVideoGrpoConfig, build_cond_prompts_from_flat,
    optional_f32_slice, parse_advantage_kind, require_cb, resolve_cap,
};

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

