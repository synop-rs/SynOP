use core::ffi::{c_char, c_void};
use core::ptr::NonNull;
use std::collections::BTreeMap;
use std::sync::Arc;
use synop_framework::rl::{Action, CompositeReward, Env, GaeEstimator, GrpoGroupNormalizer, ReferencePolicy, RewardFn, RlooEstimator, RolloutSample, SyncVecEnv, TokenRollout, VecEnv, WeightSyncPort};
use synop_framework::runtime::{CachedRefPolicy, NoOpWeightSync};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, require_non_null,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::callbacks::{
    CxxCallbackOwner, CxxEnv, checked_sum_lens, copy_tag_bytes, make_cxx_reward_fn, require_cb,
    require_cstr,
};
use super::types::{
    SynopCachedRefPolicyHandle, SynopCompositeRewardHandle, SynopGaeEstimatorHandle,
    SynopGrpoNormalizerHandle, SynopNoOpWeightSyncHandle, SynopRlDropFn, SynopRlEnvResetFn,
    SynopRlEnvStepFn, SynopRlEnvStepInfo, SynopRlRewardSampleFn, SynopRlWeightSyncReceipt,
    SynopRlooEstimatorHandle, SynopSyncVecEnvHandle, map_rl_err, optional_f32_slice,
    u8_flags_to_bools, write_optional_f32_slice,
};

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

