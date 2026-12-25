use core::ffi::c_void;
use core::ptr::NonNull;
use std::sync::Arc;
use synop_framework::alignment::{AudioLmDpoTrainer, DiffusionDpoTrainer};
use synop_framework::rl::{AudioLmGrpoTrainer, DqnConfig, DqnTrainer, DreamerConfig, DreamerTrainer, Env, EnvPpoConfig, EnvPpoTrainer, FlowGrpoTrainer, SacConfig, SacTrainer, SyncVecEnv, VideoGrpoTrainer};
use synop_framework::distill::{AudioLmOpdTrainer, DmdTrainer, ReflTrainer, ScmTrainer, SelfForcingVideoTrainer};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
};
use crate::rl::{
    CxxCallbackOwner, CxxEnv, SynopRlDropFn, SynopRlEnvResetFn, SynopRlEnvStepFn,
    SynopRlStepSummary, make_train_config, map_rl_err, step_summary_to_pod,
};

use super::audio_distill_bridges::{
    CxxAudioLmPolicyBackend, CxxGeneratorBackend, CxxScoreCriticBackend,
};
use super::callbacks::{
    SynopRlControlActFn, SynopRlControlEvalFn, SynopRlControlUpdateFn, SynopRlControlValueFn,
    SynopRlDqnQValuesFn, SynopRlDqnUpdateFn, SynopRlSacEvalQFn, SynopRlSacSampleFn,
    SynopRlSacUpdateActorFn, SynopRlSacUpdateCriticsFn, SynopRlSoftTargetUpdateFn,
    SynopRlWorldImagineFn, SynopRlWorldUpdateAcFn, SynopRlWorldUpdateFn,
};
use super::control_bridges::{
    CxxControlActorCritic, CxxDiscreteEnv, CxxReplayBuffer, CxxSacAgentBackend,
};
use super::diffusion_video_bridges::{CxxDenoisingPolicyBackend, CxxVideoPolicyBackend};
use super::types::{
    SynopRlDqnConfig, SynopRlDreamerConfig, SynopRlEnvPpoConfig, SynopRlSacConfig, require_cb,
};
use super::world_bridges::{CxxDqnAgentBackend, CxxWorldModelBackend};

// ============================================================================
// Opaque 8-Byte RAII Trainer Handles (14 Trainers)
// ============================================================================

pub struct SynopEnvPpoTrainerHandle {
    pub(super) inner: EnvPpoTrainer<CxxControlActorCritic, SyncVecEnv>,
}

pub struct SynopSacTrainerHandle {
    pub(super) inner: SacTrainer<CxxSacAgentBackend, CxxEnv, CxxReplayBuffer>,
}

pub struct SynopDqnTrainerHandle {
    pub(super) inner: DqnTrainer<CxxDqnAgentBackend, CxxDiscreteEnv, CxxReplayBuffer>,
}

pub struct SynopDreamerTrainerHandle {
    pub(super) inner: DreamerTrainer<CxxWorldModelBackend, CxxEnv, CxxReplayBuffer>,
}

pub struct SynopFlowGrpoTrainerHandle {
    pub(super) inner: FlowGrpoTrainer<CxxDenoisingPolicyBackend>,
}

pub struct SynopDiffusionDpoTrainerHandle {
    pub(super) inner: DiffusionDpoTrainer<CxxDenoisingPolicyBackend>,
}

pub struct SynopReflTrainerHandle {
    pub(super) inner: ReflTrainer<CxxDenoisingPolicyBackend>,
}

pub struct SynopVideoGrpoTrainerHandle {
    pub(super) inner: VideoGrpoTrainer<CxxVideoPolicyBackend>,
}

pub struct SynopSelfForcingVideoTrainerHandle {
    pub(super) inner: SelfForcingVideoTrainer<CxxGeneratorBackend, CxxScoreCriticBackend>,
}

pub struct SynopAudioLmGrpoTrainerHandle {
    pub(super) inner: AudioLmGrpoTrainer<CxxAudioLmPolicyBackend>,
}

pub struct SynopAudioLmDpoTrainerHandle {
    pub(super) inner: AudioLmDpoTrainer<CxxAudioLmPolicyBackend>,
    pub(super) num_codebooks: usize,
}

pub struct SynopAudioLmOpdTrainerHandle {
    pub(super) inner: AudioLmOpdTrainer<CxxAudioLmPolicyBackend>,
}

pub struct SynopDmdTrainerHandle {
    pub(super) inner: DmdTrainer<CxxGeneratorBackend, CxxScoreCriticBackend>,
}

pub struct SynopScmTrainerHandle {
    pub(super) inner: ScmTrainer<CxxGeneratorBackend>,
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

