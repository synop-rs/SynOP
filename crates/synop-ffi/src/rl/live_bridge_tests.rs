use super::*;
use core::ptr;
use std::ffi::CString;
use core::ffi::c_void;
use crate::firewall::{SYNOP_ERR_INVALID_ARG, SYNOP_OK, SynopStatus};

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
