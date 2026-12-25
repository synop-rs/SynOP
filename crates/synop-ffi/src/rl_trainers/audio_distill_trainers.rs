use core::ffi::c_void;
use core::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use synop_framework::alignment::{AudioLmDpoConfig, AudioLmDpoTrainer, PreferencePair};
use synop_framework::rl::{AudioLmGrpoConfig, AudioLmGrpoTrainer, AudioLmRollout, ReferencePolicy, RolloutBackend, TeacherPolicy};
use synop_framework::distill::{AudioLmOpdConfig, AudioLmOpdMode, AudioLmOpdTrainer, DmdBatchItem, DmdConfig, DmdTrainer, ScmBatchItem, ScmConfig, ScmTrainer};
use synop_framework::runtime::{CachedRefPolicy, NoOpWeightSync};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice,
};
use crate::rl::{
    CxxCallbackOwner, SynopRlApplyStepFn, SynopRlDropFn, SynopRlStepSummary,
    build_prompts_from_flat, checked_sum_lens, make_train_config, map_rl_err, parse_kl_kind,
    step_summary_to_pod,
};

use super::audio_distill_bridges::{
    CxxAudioLmPolicyBackend, CxxAudioLmRefPolicy, CxxAudioLmRolloutBackend,
    CxxAudioLmTeacherPolicy, CxxGeneratorBackend, CxxScoreCriticBackend,
    make_cxx_audio_lm_reward_fn,
};
use super::callbacks::{
    SynopRlAudioLmRewardFn, SynopRlAudioLmRolloutFn, SynopRlAudioLmVecFn, SynopRlGanLogitFn,
    SynopRlGanUpdateFn, SynopRlGeneratorApplyStepFn, SynopRlGeneratorFn,
    SynopRlScoreCriticUpdateFn,
};
use super::control_trainers::{
    SynopAudioLmDpoTrainerHandle, SynopAudioLmGrpoTrainerHandle, SynopAudioLmOpdTrainerHandle,
    SynopDmdTrainerHandle, SynopScmTrainerHandle,
};
use super::types::{
    DEFAULT_MAX_AUDIO_FRAMES, DEFAULT_MAX_TEXT_LEN, SYNOP_RL_AUDIO_OPD_SPEECH_TO_SPEECH,
    SYNOP_RL_AUDIO_OPD_TEXT_TO_AUDIO, SynopRlAudioLmDpoConfig, SynopRlAudioLmGrpoConfig,
    SynopRlAudioLmOpdConfig, SynopRlDmdConfig, SynopRlScmConfig, optional_f32_slice,
    parse_advantage_kind, parse_dpo_kind, parse_opd_kind, require_cb, resolve_cap,
    validate_codebooks,
};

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

