use core::ffi::{CStr, c_char, c_void};
use core::ptr::NonNull;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use synop_framework::{FrameworkError, FrameworkResult, StepSummary, TrainConfig};
use synop_framework::rl::{Action, ActionSpace, Env, EnvStep, FnReward, ObservationSpace, PolicyBackend, ReferencePolicy, RewardFn, RewardOutcome, RolloutBackend, RolloutPrompt, RolloutSample, TeacherPolicy, TokenRollout};
use synop_framework::alignment::PreferencePair;
use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER, SYNOP_OK,
    SynopStatus, require_slice,
};

use super::replay::action_to_f32_vec;
use super::types::{
    DEFAULT_MAX_RESPONSE_LEN, HARD_MAX_RESPONSE_LEN, SynopRlApplyStepFn, SynopRlDropFn,
    SynopRlEnvResetFn, SynopRlEnvStepFn, SynopRlRewardSampleFn, SynopRlRolloutSampleFn,
    SynopRlSampleVecFn, SynopRlStepSummary, optional_f32_slice,
};

// ============================================================================
// C99 Callback Bridge Implementations (`PolicyBackend`, `RolloutBackend`,
// `ReferencePolicy`, `TeacherPolicy`, `RewardFn`/`FnReward`, `Env`)
// ============================================================================

#[inline]
pub(super) fn require_cb<F>(cb: Option<F>, name: &str) -> FfiResult<F> {
    cb.ok_or_else(|| {
        (
            SYNOP_ERR_NULL_POINTER,
            format!("null callback pointer: {name}"),
        )
    })
}

#[inline]
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn copy_tag_bytes<const N: usize>(src: &str) -> [c_char; N] {
    let mut buf = [0 as c_char; N];
    let bytes = src.as_bytes();
    let copy_len = bytes.len().min(N.saturating_sub(1));
    for (dst, &b) in buf[..copy_len].iter_mut().zip(bytes[..copy_len].iter()) {
        *dst = b as c_char;
    }
    buf
}

#[inline]
pub(crate) fn cb_status_to_framework_err(st: SynopStatus, ctx: &str) -> FrameworkError {
    match st {
        SYNOP_ERR_INVALID_ARG => {
            FrameworkError::InvalidConfig(format!("{ctx}: C callback returned INVALID_ARG ({st})"))
        }
        SYNOP_ERR_NON_FINITE => {
            FrameworkError::NumericalError(format!("{ctx}: C callback returned NON_FINITE ({st})"))
        }
        _ => FrameworkError::ExternalServiceError(format!(
            "{ctx}: C callback failed with status {st}"
        )),
    }
}

#[inline]
pub(crate) fn resolve_max_response_len(raw: u32) -> FfiResult<usize> {
    let v = if raw == 0 {
        DEFAULT_MAX_RESPONSE_LEN
    } else {
        raw as usize
    };
    if v > HARD_MAX_RESPONSE_LEN {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("max_response_len {v} exceeds limit {HARD_MAX_RESPONSE_LEN}"),
        ));
    }
    Ok(v)
}

#[inline]
pub(crate) fn make_train_config(learning_rate: f64, max_grad_norm: f64, weight_sync_every: u32) -> TrainConfig {
    let mut tc = TrainConfig {
        learning_rate,
        max_grad_norm: if max_grad_norm > 0.0 {
            Some(max_grad_norm)
        } else {
            None
        },
        weight_sync_every: if weight_sync_every > 0 {
            Some(weight_sync_every as usize)
        } else {
            None
        },
        ..TrainConfig::default()
    };
    if !max_grad_norm.is_finite() {
        tc.max_grad_norm = Some(max_grad_norm);
    }
    tc
}

#[inline]
pub(crate) fn checked_sum_lens(lens: &[usize], name: &str) -> FfiResult<usize> {
    lens.iter().try_fold(0usize, |acc, &l| {
        acc.checked_add(l)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, format!("{name} length sum overflow")))
    })
}

pub(crate) fn step_summary_to_pod(s: &StepSummary, keys: [&str; 4]) -> SynopRlStepSummary {
    SynopRlStepSummary {
        step: s.step as u64,
        loss: s.loss,
        grad_norm: s.grad_norm,
        weight_generation: s.weight_generation,
        aux_metrics: [
            if keys[0].is_empty() {
                0.0
            } else {
                s.metrics.get(keys[0]).unwrap_or(0.0)
            },
            if keys[1].is_empty() {
                0.0
            } else {
                s.metrics.get(keys[1]).unwrap_or(0.0)
            },
            if keys[2].is_empty() {
                0.0
            } else {
                s.metrics.get(keys[2]).unwrap_or(0.0)
            },
            if keys[3].is_empty() {
                0.0
            } else {
                s.metrics.get(keys[3]).unwrap_or(0.0)
            },
        ],
    }
}

/// Shared lifetime guard for a C/C++ callback context (`user_data` + optional `drop_fn`).
/// Starts disarmed and is armed only once constructor succeeds so failed constructors never
/// double-free caller-owned context.
pub(crate) struct CxxCallbackOwner {
    pub(super) user_data: *mut c_void,
    pub(super) drop_fn: Option<SynopRlDropFn>,
    pub(super) armed: AtomicBool,
}

// SAFETY: C/C++ caller guarantees `user_data` and callbacks operating on it remain valid for
// the lifetime of the Rust handle and are safe to invoke from the handle's execution thread.
unsafe impl Send for CxxCallbackOwner {}
// SAFETY: Same C/C++ FFI callback contract; trainers invoke callbacks synchronously per step.
unsafe impl Sync for CxxCallbackOwner {}

impl CxxCallbackOwner {
    pub(crate) fn new(user_data: *mut c_void, drop_fn: Option<SynopRlDropFn>) -> Self {
        Self {
            user_data,
            drop_fn,
            armed: AtomicBool::new(false),
        }
    }

    pub(crate) fn arm(&self) {
        self.armed.store(true, Ordering::Release);
    }

    pub(crate) fn ptr(&self) -> *mut c_void {
        self.user_data
    }
}

impl Drop for CxxCallbackOwner {
    fn drop(&mut self) {
        if self.armed.load(Ordering::Acquire) {
            if let Some(df) = self.drop_fn {
                // SAFETY: `armed` is set only after successful handle construction; `df` and
                // `user_data` were provided by the caller for single cleanup on drop.
                unsafe {
                    df(self.user_data);
                }
            }
        }
    }
}

fn eval_sample_vec_cb(
    cb: SynopRlSampleVecFn,
    user_data: *mut c_void,
    samples: &[RolloutSample],
    ctx: &str,
) -> FrameworkResult<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(samples.len());
    for s in samples {
        let tok = s.as_tokens().ok_or_else(|| {
            FrameworkError::InvalidConfig(format!("{ctx}: expected TokenRollout sample"))
        })?;
        let target_len = if !tok.response_ids.is_empty() {
            tok.response_ids.len()
        } else {
            tok.old_log_probs.len()
        };
        if target_len == 0 {
            out.push(Vec::new());
            continue;
        }
        let mut buf = vec![0.0f32; target_len];
        // SAFETY: All slice pointers and `buf` are valid for their respective lengths; `cb`
        // obeys the `SynopRlSampleVecFn` C99 ABI contract.
        let st = unsafe {
            cb(
                s.sample_id,
                s.group_id,
                tok.prompt_ids.as_ptr(),
                tok.prompt_ids.len(),
                tok.response_ids.as_ptr(),
                tok.response_ids.len(),
                tok.old_log_probs.as_ptr(),
                tok.old_log_probs.len(),
                user_data,
                buf.as_mut_ptr(),
                target_len,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, ctx));
        }
        out.push(buf);
    }
    Ok(out)
}

/// Real `PolicyBackend` bridged to C99/C++20 callbacks.
pub(crate) struct CxxPolicyBackend {
    pub(crate) log_probs_fn: SynopRlSampleVecFn,
    pub(crate) values_fn: Option<SynopRlSampleVecFn>,
    pub(crate) apply_step_fn: SynopRlApplyStepFn,
    pub(crate) owner: Arc<CxxCallbackOwner>,
    pub(crate) weight_gen: u64,
}

impl PolicyBackend for CxxPolicyBackend {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_sample_vec_cb(
            self.log_probs_fn,
            self.owner.ptr(),
            samples,
            "CxxPolicyBackend::compute_log_probs",
        )
    }

    fn compute_values(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        match self.values_fn {
            Some(vf) => eval_sample_vec_cb(
                vf,
                self.owner.ptr(),
                samples,
                "CxxPolicyBackend::compute_values",
            ),
            None => Ok(samples.iter().map(|_| Vec::new()).collect()),
        }
    }

    fn apply_step(
        &mut self,
        _samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let total: usize = sample_grad_signals.iter().map(Vec::len).sum();
        let mut flat = Vec::with_capacity(total);
        let mut lens = Vec::with_capacity(sample_grad_signals.len());
        for g in sample_grad_signals {
            lens.push(g.len());
            flat.extend_from_slice(g);
        }
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        let (has_clip, clip_val) = match max_grad_norm {
            Some(v) => (true, v),
            None => (false, 0.0),
        };
        // SAFETY: `flat`, `lens`, `grad_norm`, and `next_gen` are valid for the duration of the call.
        let st = unsafe {
            (self.apply_step_fn)(
                flat.as_ptr(),
                lens.as_ptr(),
                lens.len(),
                learning_rate,
                has_clip,
                clip_val,
                self.owner.ptr(),
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxPolicyBackend::apply_step",
            ));
        }
        if !grad_norm.is_finite() {
            return Err(FrameworkError::NumericalError(format!(
                "CxxPolicyBackend::apply_step returned non-finite grad_norm {grad_norm}"
            )));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

/// Real `ReferencePolicy` bridged to a C99/C++20 callback.
pub(crate) struct CxxReferencePolicy {
    pub(crate) ref_fn: SynopRlSampleVecFn,
    pub(crate) owner: Arc<CxxCallbackOwner>,
}

impl ReferencePolicy for CxxReferencePolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_sample_vec_cb(
            self.ref_fn,
            self.owner.ptr(),
            samples,
            "CxxReferencePolicy::ref_log_probs",
        )
    }
}

/// Real `TeacherPolicy` bridged to a C99/C++20 callback.
pub(crate) struct CxxTeacherPolicy {
    pub(crate) teacher_fn: SynopRlSampleVecFn,
    pub(crate) owner: Arc<CxxCallbackOwner>,
}

impl TeacherPolicy for CxxTeacherPolicy {
    fn teacher_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_sample_vec_cb(
            self.teacher_fn,
            self.owner.ptr(),
            samples,
            "CxxTeacherPolicy::teacher_log_probs",
        )
    }
}

/// Real `RolloutBackend` bridged to a C99/C++20 per-sample rollout generator callback.
pub(crate) struct CxxRolloutBackend {
    pub(crate) rollout_fn: SynopRlRolloutSampleFn,
    pub(crate) max_response_len: usize,
    pub(crate) owner: Arc<CxxCallbackOwner>,
    pub(crate) next_sample_id: AtomicU64,
}

impl RolloutBackend for CxxRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        if prompts.is_empty() || group_size == 0 {
            return Err(FrameworkError::EmptyBatch("CxxRolloutBackend::generate"));
        }
        let cap = self.max_response_len;
        let mut samples = Vec::with_capacity(prompts.len() * group_size);
        for prompt in prompts {
            for g in 0..group_size {
                let mut resp_ids = vec![0u32; cap];
                let mut old_lps = vec![0.0f32; cap];
                let mut ref_lps = vec![0.0f32; cap];
                let mut vals = vec![0.0f32; cap];
                let mut out_len = 0usize;
                let mut has_ref = false;
                let mut has_vals = false;
                // SAFETY: All pre-allocated buffers have capacity `cap` and out pointers are valid.
                let st = unsafe {
                    (self.rollout_fn)(
                        prompt.prompt_id,
                        prompt.token_ids.as_ptr(),
                        prompt.token_ids.len(),
                        g,
                        self.owner.ptr(),
                        resp_ids.as_mut_ptr(),
                        old_lps.as_mut_ptr(),
                        ref_lps.as_mut_ptr(),
                        vals.as_mut_ptr(),
                        cap,
                        &mut out_len,
                        &mut has_ref,
                        &mut has_vals,
                    )
                };
                if st != SYNOP_OK {
                    return Err(cb_status_to_framework_err(
                        st,
                        "CxxRolloutBackend::generate",
                    ));
                }
                if out_len == 0 || out_len > cap {
                    return Err(FrameworkError::RolloutError(format!(
                        "rollout callback returned invalid response_len {out_len} (max {cap})"
                    )));
                }
                resp_ids.truncate(out_len);
                old_lps.truncate(out_len);
                let ref_opt = if has_ref {
                    ref_lps.truncate(out_len);
                    Some(ref_lps)
                } else {
                    None
                };
                let val_opt = if has_vals {
                    vals.truncate(out_len);
                    Some(vals)
                } else {
                    None
                };
                let sid = self.next_sample_id.fetch_add(1, Ordering::Relaxed);
                samples.push(RolloutSample::tokens(
                    sid,
                    prompt.prompt_id,
                    TokenRollout {
                        prompt_ids: prompt.token_ids.clone(),
                        response_ids: resp_ids,
                        old_log_probs: old_lps,
                        ref_log_probs: ref_opt,
                        values: val_opt,
                        finish_reason: "stop".to_owned(),
                    },
                ));
            }
        }
        Ok(samples)
    }
}

/// Wraps a C99 `SynopRlRewardSampleFn` inside real `synop_framework::rl::FnReward`.
pub(crate) fn make_cxx_reward_fn(
    name: String,
    cb: SynopRlRewardSampleFn,
    owner: Arc<CxxCallbackOwner>,
) -> Arc<dyn RewardFn> {
    Arc::new(FnReward::new(name, move |samples: &[RolloutSample]| {
        let mut outcomes = Vec::with_capacity(samples.len());
        for s in samples {
            let tok = s.as_tokens().ok_or_else(|| {
                FrameworkError::RewardError("CxxRewardFn expected TokenRollout sample".to_owned())
            })?;
            let mut score = 0.0f32;
            // SAFETY: All slice pointers and `&mut score` are valid for the duration of the call.
            let st = unsafe {
                cb(
                    s.sample_id,
                    s.group_id,
                    tok.prompt_ids.as_ptr(),
                    tok.prompt_ids.len(),
                    tok.response_ids.as_ptr(),
                    tok.response_ids.len(),
                    tok.old_log_probs.as_ptr(),
                    tok.old_log_probs.len(),
                    owner.ptr(),
                    &mut score,
                )
            };
            if st != SYNOP_OK {
                return Err(cb_status_to_framework_err(st, "CxxRewardFn::score"));
            }
            outcomes.push(RewardOutcome::scalar(score));
        }
        Ok(outcomes)
    }))
}

/// Real `Env` bridged to C99/C++20 callbacks for `SyncVecEnv`.
pub(crate) struct CxxEnv {
    pub(crate) env_idx: usize,
    pub(crate) obs_dim: usize,
    pub(crate) action_dim: usize,
    pub(crate) reset_fn: SynopRlEnvResetFn,
    pub(crate) step_fn: SynopRlEnvStepFn,
    pub(crate) owner: Arc<CxxCallbackOwner>,
}

impl Env for CxxEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(self.obs_dim)
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Box {
            low: vec![-1e6; self.action_dim],
            high: vec![1e6; self.action_dim],
        }
    }

    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        let mut obs = vec![0.0f32; self.obs_dim];
        let (has_seed, seed_val) = match seed {
            Some(s) => (true, s),
            None => (false, 0),
        };
        // SAFETY: `obs` has length `self.obs_dim` and `reset_fn` obeys `SynopRlEnvResetFn`.
        let st = unsafe {
            (self.reset_fn)(
                self.env_idx,
                has_seed,
                seed_val,
                self.owner.ptr(),
                obs.as_mut_ptr(),
                self.obs_dim,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, "CxxEnv::reset"));
        }
        Ok(obs)
    }

    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let act_vec = action_to_f32_vec(action);
        if act_vec.len() != self.action_dim {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} action dims", self.action_dim),
                actual: format!("{} action dims", act_vec.len()),
            });
        }
        let mut obs = vec![0.0f32; self.obs_dim];
        let mut reward = 0.0f32;
        let mut terminated = false;
        let mut truncated = false;
        // SAFETY: `act_vec` has length `action_dim`, `obs` has length `obs_dim`, and out ptrs are valid.
        let st = unsafe {
            (self.step_fn)(
                self.env_idx,
                act_vec.as_ptr(),
                self.action_dim,
                self.owner.ptr(),
                obs.as_mut_ptr(),
                self.obs_dim,
                &mut reward,
                &mut terminated,
                &mut truncated,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, "CxxEnv::step"));
        }
        Ok(EnvStep {
            obs,
            reward,
            terminated,
            truncated,
            info: Default::default(),
        })
    }
}

pub(crate) fn build_prompts_from_flat(
    prompt_ids: *const u64,
    prompt_tokens_flat: *const u32,
    prompt_token_lens: *const usize,
    prompt_count: usize,
) -> FfiResult<Vec<RolloutPrompt>> {
    let pids = require_slice(prompt_ids, prompt_count, "prompt_ids")?;
    let plens = require_slice(prompt_token_lens, prompt_count, "prompt_token_lens")?;
    let total_toks = checked_sum_lens(plens, "prompt_token_lens")?;
    let flat = require_slice(prompt_tokens_flat, total_toks, "prompt_tokens_flat")?;
    let mut out = Vec::with_capacity(prompt_count);
    let mut off = 0usize;
    for i in 0..prompt_count {
        let l = plens[i];
        out.push(RolloutPrompt::from_tokens(
            pids[i],
            flat[off..off + l].to_vec(),
        ));
        off += l;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pref_pairs_from_flat(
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
) -> FfiResult<Vec<PreferencePair<TokenRollout>>> {
    let pids = require_slice(prompt_ids, pair_count, "prompt_ids")?;
    let plens = require_slice(prompt_token_lens, pair_count, "prompt_token_lens")?;
    let clens = require_slice(chosen_lens, pair_count, "chosen_lens")?;
    let rlens = require_slice(rejected_lens, pair_count, "rejected_lens")?;
    let p_total = checked_sum_lens(plens, "prompt_token_lens")?;
    let c_total = checked_sum_lens(clens, "chosen_lens")?;
    let r_total = checked_sum_lens(rlens, "rejected_lens")?;
    let p_flat = require_slice(prompt_tokens_flat, p_total, "prompt_tokens_flat")?;
    let c_flat = require_slice(chosen_ids_flat, c_total, "chosen_ids_flat")?;
    let r_flat = require_slice(rejected_ids_flat, r_total, "rejected_ids_flat")?;
    let c_ref = optional_f32_slice(chosen_ref_lps_flat, c_total, "chosen_ref_lps_flat")?;
    let r_ref = optional_f32_slice(rejected_ref_lps_flat, r_total, "rejected_ref_lps_flat")?;

    let mut pairs = Vec::with_capacity(pair_count);
    let mut p_off = 0usize;
    let mut c_off = 0usize;
    let mut r_off = 0usize;
    for i in 0..pair_count {
        let pl = plens[i];
        let cl = clens[i];
        let rl = rlens[i];
        let prompt_vec = p_flat[p_off..p_off + pl].to_vec();
        let chosen = TokenRollout {
            prompt_ids: prompt_vec.clone(),
            response_ids: c_flat[c_off..c_off + cl].to_vec(),
            old_log_probs: vec![0.0; cl],
            ref_log_probs: c_ref.map(|s| s[c_off..c_off + cl].to_vec()),
            values: None,
            finish_reason: "stop".to_owned(),
        };
        let rejected = TokenRollout {
            prompt_ids: prompt_vec,
            response_ids: r_flat[r_off..r_off + rl].to_vec(),
            old_log_probs: vec![0.0; rl],
            ref_log_probs: r_ref.map(|s| s[r_off..r_off + rl].to_vec()),
            values: None,
            finish_reason: "stop".to_owned(),
        };
        pairs.push(PreferencePair {
            prompt_id: pids[i],
            chosen,
            rejected,
        });
        p_off += pl;
        c_off += cl;
        r_off += rl;
    }
    Ok(pairs)
}

