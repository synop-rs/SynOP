// ============================================================================
// Rust Unit Tests for All 14 Callback-Bridged Trainers
// ============================================================================

use super::*;
use core::ptr;
use std::sync::atomic::AtomicUsize;
use core::ffi::c_void;
use std::sync::atomic::Ordering;
use crate::firewall::{SYNOP_OK, SynopStatus};
use crate::rl::SynopRlStepSummary;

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
