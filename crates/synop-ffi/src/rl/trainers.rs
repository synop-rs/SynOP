use core::ffi::c_void;
use core::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use synop_framework::runtime::{CachedRefPolicy, NoOpWeightSync};
use synop_framework::alignment::{DpoConfig, DpoLossKind, DpoTrainer, KtoSample, PreferenceAlgorithm, RewardConfig, RewardTrainer};
use synop_framework::rl::{GrpoAdvantageKind, GrpoConfig, GrpoTrainer, PpoConfig, PpoTrainer, ReferencePolicy, RolloutBackend, TeacherPolicy, TokenRollout};
use synop_framework::distill::{OpdConfig, OpdDivergenceKind, OpdTrainer};
use synop_framework::supervised::{SftConfig, SftSample, SftTrainer};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice,
};

use super::callbacks::{
    CxxCallbackOwner, CxxPolicyBackend, CxxReferencePolicy, CxxRolloutBackend, CxxTeacherPolicy,
    build_pref_pairs_from_flat, build_prompts_from_flat, checked_sum_lens, make_cxx_reward_fn,
    make_train_config, require_cb, resolve_max_response_len, step_summary_to_pod,
};
use super::types::{
    SYNOP_RL_GRPO_ADV_DR_GRPO, SYNOP_RL_GRPO_ADV_RLOO, SYNOP_RL_GRPO_ADV_STANDARD,
    SYNOP_RL_OPD_FORWARD_KL, SYNOP_RL_OPD_JSD, SYNOP_RL_OPD_REVERSE_KL, SYNOP_RL_OPD_SKEW_KL,
    SYNOP_RL_PREF_ALGO_DPO_CDPO, SYNOP_RL_PREF_ALGO_DPO_IPO, SYNOP_RL_PREF_ALGO_DPO_SIGMOID,
    SYNOP_RL_PREF_ALGO_DPO_SIMPO, SYNOP_RL_PREF_ALGO_KTO, SYNOP_RL_PREF_ALGO_ORPO,
    SynopDpoTrainerHandle, SynopGrpoTrainerHandle, SynopOpdTrainerHandle, SynopPpoTrainerHandle,
    SynopRewardTrainerHandle, SynopRlApplyStepFn, SynopRlDpoConfig, SynopRlDropFn,
    SynopRlGrpoConfig, SynopRlOpdConfig, SynopRlPpoConfig, SynopRlRewardConfig,
    SynopRlRewardSampleFn, SynopRlRolloutSampleFn, SynopRlSampleVecFn, SynopRlSftConfig,
    SynopRlStepSummary, SynopSftTrainerHandle, map_rl_err, optional_f32_slice, parse_kl_kind,
    u8_flags_to_bools,
};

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
            ..GrpoConfig::default()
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

