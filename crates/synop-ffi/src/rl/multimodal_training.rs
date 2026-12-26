use core::ffi::{CStr, c_char};
use core::ptr::NonNull;

use synop_framework::distill::{
    MeanFlowConfig, ShortcutScfmConfig, mean_flow_step as rust_mean_flow_step,
    shortcut_scfm_step as rust_shortcut_scfm_step,
};
use synop_framework::rl::{
    FlowQlearningConfig, FqlStepInput, GrpoGuardConfig, ReinFlowConfig,
    fql_step as rust_fql_step, grpo_guard_regulated_ratio as rust_grpo_guard_regulated_ratio,
    negative_wer_reward as rust_negative_wer_reward, reinflow_step_loss as rust_reinflow_step_loss,
};

use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::types::{
    SynopFqlConfig, SynopFqlResult, SynopGrpoGuardConfig, SynopGrpoGuardResult,
    SynopMeanFlowResult, SynopReinFlowConfig, SynopReinFlowResult, SynopShortcutScfmResult,
    map_rl_err, parse_kl_kind,
};

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was checked non-null above and caller guarantees a valid NUL-terminated C string.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn write_optional_f64_slice(dst: *mut f64, src: &[f64], name: &str) -> FfiResult<()> {
    if !dst.is_null() {
        let out = require_slice_mut(dst, src.len(), name)?;
        out.copy_from_slice(src);
    }
    Ok(())
}

// ============================================================================
// 13. Multimodal & Physical AI Distillation / RL Primitives
//     (MeanFlow, Shortcut/SCFM, GRPO-Guard, Negative-WER, ReinFlow, FQL)
// ============================================================================

/// Evaluates one MeanFlow average-velocity distillation step over interval `[r, t]`
/// (`0 <= r <= t <= 1`) with adaptive `p`-norm weighting and optional JVP norm clipping.
///
/// `out_u_target_or_null` and `out_d_u_pred_or_null` are optional writable buffers of length `dim`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_mean_flow_step(
    u_pred: *const f64,
    v_t: *const f64,
    jvp_du_dt: *const f64,
    dim: usize,
    r: f64,
    t: f64,
    adaptive_p: f64,
    adaptive_c: f64,
    has_jvp_clip_norm: u8,
    jvp_clip_norm: f64,
    out_u_target_or_null: *mut f64,
    out_d_u_pred_or_null: *mut f64,
    out_result: *mut SynopMeanFlowResult,
) -> SynopStatus {
    ffi_guard(|| {
        if u_pred.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: u_pred".to_string()));
        }
        if v_t.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: v_t".to_string()));
        }
        if jvp_du_dt.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: jvp_du_dt".to_string(),
            ));
        }
        let out_res = require_non_null_mut(out_result, "out_result")?;
        let up_s = require_slice(u_pred, dim, "u_pred")?;
        let vt_s = require_slice(v_t, dim, "v_t")?;
        let jvp_s = require_slice(jvp_du_dt, dim, "jvp_du_dt")?;

        let cfg = MeanFlowConfig {
            adaptive_p,
            adaptive_c,
            jvp_clip_norm: if has_jvp_clip_norm != 0 {
                Some(jvp_clip_norm)
            } else {
                None
            },
        };
        let out = rust_mean_flow_step(up_s, vt_s, jvp_s, r, t, &cfg).map_err(map_rl_err)?;

        write_optional_f64_slice(out_u_target_or_null, &out.u_target, "out_u_target_or_null")?;
        write_optional_f64_slice(out_d_u_pred_or_null, &out.d_u_pred, "out_d_u_pred_or_null")?;
        *out_res = SynopMeanFlowResult {
            r: out.r,
            t: out.t,
            interval_span: out.interval_span,
            adaptive_weight: out.adaptive_weight,
            mse_loss: out.mse_loss,
            loss: out.loss,
            effective_potential_loss: out.effective_potential_loss,
            one_step_nfe_residual: out.one_step_nfe_residual,
        };
        Ok(())
    })
}

/// Evaluates one Shortcut Models / SCFM velocity distillation step with optional Flow-Matching
/// anchor (`fm_s_base_or_null`, `fm_v_true_or_null`) and optional cumulative consistency target
/// (`cumulative_target_or_null`).
///
/// `out_s_target_or_null`, `out_d_s_2d_or_null`, and `out_d_s_base_or_null` are optional writable
/// buffers of length `dim`. When `fm_anchor` is absent and `out_d_s_base_or_null` is non-null,
/// `out_d_s_base_or_null` is zero-filled.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_shortcut_scfm_step(
    s_2d: *const f64,
    s_1: *const f64,
    s_2: *const f64,
    dim: usize,
    t: f64,
    step_size_d: f64,
    fm_s_base_or_null: *const f64,
    fm_v_true_or_null: *const f64,
    cumulative_target_or_null: *const f64,
    sc_weight: f64,
    fm_weight: f64,
    cumulative_weight: f64,
    out_s_target_or_null: *mut f64,
    out_d_s_2d_or_null: *mut f64,
    out_d_s_base_or_null: *mut f64,
    out_result: *mut SynopShortcutScfmResult,
) -> SynopStatus {
    ffi_guard(|| {
        if s_2d.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: s_2d".to_string()));
        }
        if s_1.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: s_1".to_string()));
        }
        if s_2.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: s_2".to_string()));
        }
        let out_res = require_non_null_mut(out_result, "out_result")?;
        let s2d_s = require_slice(s_2d, dim, "s_2d")?;
        let s1_s = require_slice(s_1, dim, "s_1")?;
        let s2_s = require_slice(s_2, dim, "s_2")?;

        let fm_anchor = match (fm_s_base_or_null.is_null(), fm_v_true_or_null.is_null()) {
            (true, true) => None,
            (false, false) => Some((
                require_slice(fm_s_base_or_null, dim, "fm_s_base_or_null")?,
                require_slice(fm_v_true_or_null, dim, "fm_v_true_or_null")?,
            )),
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    "shortcut_scfm_step: fm_s_base_or_null and fm_v_true_or_null must either both be NULL or both be non-NULL".to_string(),
                ));
            }
        };

        let cum_target = if cumulative_target_or_null.is_null() {
            None
        } else {
            Some(require_slice(
                cumulative_target_or_null,
                dim,
                "cumulative_target_or_null",
            )?)
        };

        let cfg = ShortcutScfmConfig {
            sc_weight,
            fm_weight,
            cumulative_weight,
        };
        let out = rust_shortcut_scfm_step(
            s2d_s,
            s1_s,
            s2_s,
            t,
            step_size_d,
            fm_anchor,
            cum_target,
            &cfg,
        )
        .map_err(map_rl_err)?;

        write_optional_f64_slice(out_s_target_or_null, &out.s_target, "out_s_target_or_null")?;
        write_optional_f64_slice(out_d_s_2d_or_null, &out.d_s_2d, "out_d_s_2d_or_null")?;
        if !out_d_s_base_or_null.is_null() {
            let dst = require_slice_mut(out_d_s_base_or_null, dim, "out_d_s_base_or_null")?;
            if let Some(ref grad_base) = out.d_s_base {
                dst.copy_from_slice(grad_base);
            } else {
                dst.fill(0.0);
            }
        }
        *out_res = SynopShortcutScfmResult {
            t: out.t,
            step_size_d: out.step_size_d,
            sc_loss: out.sc_loss,
            fm_loss: out.fm_loss,
            cumulative_loss: out.cumulative_loss,
            total_loss: out.total_loss,
        };
        Ok(())
    })
}

/// Normalizes per-timestep cross-group log-ratio variance and applies regulated asymmetric clipping
/// `[1 - eps_low, 1 + eps_high]` (GRPO-Guard).
///
/// Pass `config_or_null == NULL` to use `GrpoGuardConfig::default()`. The three per-member output
/// buffers (`out_normalized_log_ratios_or_null`, `out_unclipped_ratios_or_null`,
/// `out_regulated_ratios_or_null`) are optional writable buffers of length `group_size`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_grpo_guard_regulated_ratio(
    group_log_ratios: *const f64,
    group_size: usize,
    config_or_null: *const SynopGrpoGuardConfig,
    out_normalized_log_ratios_or_null: *mut f64,
    out_unclipped_ratios_or_null: *mut f64,
    out_regulated_ratios_or_null: *mut f64,
    out_result: *mut SynopGrpoGuardResult,
) -> SynopStatus {
    ffi_guard(|| {
        if group_log_ratios.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: group_log_ratios".to_string(),
            ));
        }
        let out_res = require_non_null_mut(out_result, "out_result")?;
        let ratios_s = require_slice(group_log_ratios, group_size, "group_log_ratios")?;

        let cfg = if let Some(cfg_nn) = NonNull::new(config_or_null as *mut SynopGrpoGuardConfig) {
            // SAFETY: `cfg_nn` is non-null and points to a valid `SynopGrpoGuardConfig`.
            let c = unsafe { cfg_nn.as_ref() };
            GrpoGuardConfig {
                target_std: c.target_std,
                variance_eps: c.variance_eps,
                eps_low: c.eps_low,
                eps_high: c.eps_high,
                center_log_ratios: c.center_log_ratios != 0,
                always_normalize: c.always_normalize != 0,
            }
        } else {
            GrpoGuardConfig::default()
        };

        let out = rust_grpo_guard_regulated_ratio(ratios_s, &cfg).map_err(map_rl_err)?;

        write_optional_f64_slice(
            out_normalized_log_ratios_or_null,
            &out.normalized_log_ratios,
            "out_normalized_log_ratios_or_null",
        )?;
        write_optional_f64_slice(
            out_unclipped_ratios_or_null,
            &out.unclipped_ratios,
            "out_unclipped_ratios_or_null",
        )?;
        write_optional_f64_slice(
            out_regulated_ratios_or_null,
            &out.regulated_ratios,
            "out_regulated_ratios_or_null",
        )?;
        *out_res = SynopGrpoGuardResult {
            raw_mean: out.raw_mean,
            raw_std: out.raw_std,
            normalization_scale: out.normalization_scale,
            clip_fraction: out.clip_fraction,
        };
        Ok(())
    })
}

/// Exact Levenshtein word edit distance reward `-WER` in `(-inf, 0.0]`.
///
/// Accepts arrays of NUL-terminated UTF-8 C strings (`reference_words[0..reference_count]` and
/// `hypothesis_words[0..hypothesis_count]`). When a count is `0`, its array pointer may be `NULL`.
#[no_mangle]
pub extern "C" fn synop_negative_wer_reward(
    reference_words: *const *const c_char,
    reference_count: usize,
    hypothesis_words: *const *const c_char,
    hypothesis_count: usize,
    out_reward: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_rew = require_non_null_mut(out_reward, "out_reward")?;
        let ref_ptrs = require_slice(reference_words, reference_count, "reference_words")?;
        let hyp_ptrs = require_slice(hypothesis_words, hypothesis_count, "hypothesis_words")?;

        let mut ref_strs = Vec::with_capacity(reference_count);
        for (i, &p) in ref_ptrs.iter().enumerate() {
            ref_strs.push(require_cstr(p, &format!("reference_words[{i}]"))?);
        }
        let mut hyp_strs = Vec::with_capacity(hypothesis_count);
        for (i, &p) in hyp_ptrs.iter().enumerate() {
            hyp_strs.push(require_cstr(p, &format!("hypothesis_words[{i}]"))?);
        }

        *out_rew = rust_negative_wer_reward(&ref_strs, &hyp_strs);
        Ok(())
    })
}

/// Evaluates the ReinFlow PPO/GRPO clipped SDE trajectory surrogate objective with Gaussian
/// entropy regularization and optional reference KL anchoring.
///
/// `mu_flat`, `log_sigma_flat`, and `next_actions_flat` are row-major flattened `[num_steps, action_dim]`
/// arrays. Pass `config_or_null == NULL` for `ReinFlowConfig::default()`. Optional writable buffers:
/// - `out_per_step_log_probs_or_null`: length `num_steps`
/// - `out_d_mu_flat_or_null`: length `num_steps * action_dim`
/// - `out_d_log_sigma_flat_or_null`: length `num_steps * action_dim`
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_reinflow_step_loss(
    mu_flat: *const f64,
    log_sigma_flat: *const f64,
    next_actions_flat: *const f64,
    num_steps: usize,
    action_dim: usize,
    old_log_prob: f64,
    advantage: f64,
    has_ref_log_prob: u8,
    ref_log_prob: f64,
    config_or_null: *const SynopReinFlowConfig,
    out_per_step_log_probs_or_null: *mut f64,
    out_d_mu_flat_or_null: *mut f64,
    out_d_log_sigma_flat_or_null: *mut f64,
    out_result: *mut SynopReinFlowResult,
) -> SynopStatus {
    ffi_guard(|| {
        if mu_flat.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: mu_flat".to_string()));
        }
        if log_sigma_flat.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: log_sigma_flat".to_string(),
            ));
        }
        if next_actions_flat.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: next_actions_flat".to_string(),
            ));
        }
        let out_res = require_non_null_mut(out_result, "out_result")?;
        if num_steps == 0 || action_dim == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "reinflow_step_loss requires num_steps > 0 and action_dim > 0".to_string(),
            ));
        }
        let total = num_steps.checked_mul(action_dim).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "reinflow_step_loss: num_steps * action_dim overflow".to_string(),
            )
        })?;
        let mu_s = require_slice(mu_flat, total, "mu_flat")?;
        let ls_s = require_slice(log_sigma_flat, total, "log_sigma_flat")?;
        let act_s = require_slice(next_actions_flat, total, "next_actions_flat")?;

        let cfg = if let Some(cfg_nn) = NonNull::new(config_or_null as *mut SynopReinFlowConfig) {
            // SAFETY: `cfg_nn` is non-null and points to a valid `SynopReinFlowConfig`.
            let c = unsafe { cfg_nn.as_ref() };
            ReinFlowConfig {
                clip_low: c.clip_low,
                clip_high: c.clip_high,
                entropy_coef: c.entropy_coef,
                kl_beta: c.kl_beta,
                kl_estimator: parse_kl_kind(c.kl_kind)?,
                min_log_sigma: c.min_log_sigma,
                max_log_sigma: c.max_log_sigma,
                use_dr_grpo: c.use_dr_grpo != 0,
            }
        } else {
            ReinFlowConfig::default()
        };

        let mut mu_rows = Vec::with_capacity(num_steps);
        let mut ls_rows = Vec::with_capacity(num_steps);
        let mut act_rows = Vec::with_capacity(num_steps);
        for k in 0..num_steps {
            let start = k * action_dim;
            let end = start + action_dim;
            mu_rows.push(&mu_s[start..end]);
            ls_rows.push(&ls_s[start..end]);
            act_rows.push(&act_s[start..end]);
        }

        let ref_lp = if has_ref_log_prob != 0 {
            Some(ref_log_prob)
        } else {
            None
        };
        let out = rust_reinflow_step_loss(
            &mu_rows,
            &ls_rows,
            &act_rows,
            old_log_prob,
            advantage,
            ref_lp,
            &cfg,
        )
        .map_err(map_rl_err)?;

        write_optional_f64_slice(
            out_per_step_log_probs_or_null,
            &out.per_step_log_probs,
            "out_per_step_log_probs_or_null",
        )?;
        if !out_d_mu_flat_or_null.is_null() {
            let dst = require_slice_mut(out_d_mu_flat_or_null, total, "out_d_mu_flat_or_null")?;
            for (k, row) in out.d_mu.iter().enumerate() {
                dst[k * action_dim..(k + 1) * action_dim].copy_from_slice(row);
            }
        }
        if !out_d_log_sigma_flat_or_null.is_null() {
            let dst = require_slice_mut(
                out_d_log_sigma_flat_or_null,
                total,
                "out_d_log_sigma_flat_or_null",
            )?;
            for (k, row) in out.d_log_sigma.iter().enumerate() {
                dst[k * action_dim..(k + 1) * action_dim].copy_from_slice(row);
            }
        }
        *out_res = SynopReinFlowResult {
            total_log_prob: out.total_log_prob,
            importance_ratio: out.importance_ratio,
            policy_loss: out.policy_loss,
            entropy: out.entropy,
            kl_loss: out.kl_loss,
            approx_kl: out.approx_kl,
            total_loss: out.total_loss,
            clipped: u8::from(out.clipped),
            _pad0: [0; 7],
        };
        Ok(())
    })
}

/// Evaluates one exact 3-term Flow Q-Learning (FQL) step (Flow BC + Bellman TD Critic + 1-Step
/// Distilled Actor without ODE BPTT) and writes exact analytical gradients.
///
/// Pass `config_or_null == NULL` for `FlowQlearningConfig::default()`. `out_d_v_pred_or_null` and
/// `out_d_a_1step_or_null` are optional writable buffers of length `action_dim`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_fql_step(
    v_pred: *const f64,
    a0_noise: *const f64,
    a1_data: *const f64,
    a_1step: *const f64,
    a_flow_sg: *const f64,
    d_q_da: *const f64,
    action_dim: usize,
    q_pred: f64,
    reward: f64,
    done: u8,
    next_target_q: f64,
    q_1step: f64,
    config_or_null: *const SynopFqlConfig,
    out_d_v_pred_or_null: *mut f64,
    out_d_a_1step_or_null: *mut f64,
    out_result: *mut SynopFqlResult,
) -> SynopStatus {
    ffi_guard(|| {
        if v_pred.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: v_pred".to_string()));
        }
        if a0_noise.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: a0_noise".to_string(),
            ));
        }
        if a1_data.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: a1_data".to_string()));
        }
        if a_1step.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: a_1step".to_string()));
        }
        if a_flow_sg.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: a_flow_sg".to_string(),
            ));
        }
        if d_q_da.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: d_q_da".to_string()));
        }
        let out_res = require_non_null_mut(out_result, "out_result")?;

        let vp_s = require_slice(v_pred, action_dim, "v_pred")?;
        let a0_s = require_slice(a0_noise, action_dim, "a0_noise")?;
        let a1_s = require_slice(a1_data, action_dim, "a1_data")?;
        let a1s_s = require_slice(a_1step, action_dim, "a_1step")?;
        let af_s = require_slice(a_flow_sg, action_dim, "a_flow_sg")?;
        let dq_s = require_slice(d_q_da, action_dim, "d_q_da")?;

        let cfg = if let Some(cfg_nn) = NonNull::new(config_or_null as *mut SynopFqlConfig) {
            // SAFETY: `cfg_nn` is non-null and points to a valid `SynopFqlConfig`.
            let c = unsafe { cfg_nn.as_ref() };
            FlowQlearningConfig {
                gamma: c.gamma,
                alpha_distill: c.alpha_distill,
                bc_weight: c.bc_weight,
                critic_weight: c.critic_weight,
                actor_weight: c.actor_weight,
            }
        } else {
            FlowQlearningConfig::default()
        };

        let input = FqlStepInput {
            v_pred: vp_s,
            a0_noise: a0_s,
            a1_data: a1_s,
            q_pred,
            reward,
            done: done != 0,
            next_target_q,
            a_1step: a1s_s,
            a_flow_sg: af_s,
            q_1step,
            d_q_da: dq_s,
        };
        let out = rust_fql_step(&input, &cfg).map_err(map_rl_err)?;

        write_optional_f64_slice(out_d_v_pred_or_null, &out.d_v_pred, "out_d_v_pred_or_null")?;
        write_optional_f64_slice(
            out_d_a_1step_or_null,
            &out.d_a_1step,
            "out_d_a_1step_or_null",
        )?;
        *out_res = SynopFqlResult {
            bc_loss: out.bc_loss,
            td_target: out.td_target,
            td_error: out.td_error,
            critic_loss: out.critic_loss,
            distill_mse: out.distill_mse,
            actor_loss: out.actor_loss,
            total_loss: out.total_loss,
            d_q_pred: out.d_q_pred,
        };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firewall::{SYNOP_ERR_NON_FINITE, SYNOP_OK};
    use crate::rl::SYNOP_RL_KL_K3;
    use core::ptr;
    use std::ffi::CString;

    #[test]
    fn mean_flow_step_fd_and_guards() {
        let up = [0.6, -0.4, 1.1, 0.2];
        let vt = [1.0, -0.1, 0.8, 0.5];
        let jvp = [0.2, 0.3, -0.5, 0.1];
        let mut res = SynopMeanFlowResult::default();
        assert_eq!(
            synop_mean_flow_step(
                ptr::null(),
                vt.as_ptr(),
                jvp.as_ptr(),
                4,
                0.2,
                0.8,
                1.0,
                1e-3,
                0,
                0.0,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_mean_flow_step(
                up.as_ptr(),
                vt.as_ptr(),
                jvp.as_ptr(),
                4,
                0.9,
                0.2, // r > t invalid
                1.0,
                1e-3,
                0,
                0.0,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_INVALID_ARG
        );

        let mut u_tgt = [0.0f64; 4];
        let mut d_up = [0.0f64; 4];
        assert_eq!(
            synop_mean_flow_step(
                up.as_ptr(),
                vt.as_ptr(),
                jvp.as_ptr(),
                4,
                0.25,
                0.75,
                1.0,
                1e-2,
                1,
                0.5,
                u_tgt.as_mut_ptr(),
                d_up.as_mut_ptr(),
                &mut res,
            ),
            SYNOP_OK
        );
        assert!((res.interval_span - 0.5).abs() < 1e-12);
        assert!(res.loss > 0.0 && res.adaptive_weight > 0.0);

        // Central finite-difference check on effective_potential_loss wrt u_pred
        let eps = 1e-6;
        for k in 0..4 {
            let mut up_p = up;
            let mut up_m = up;
            up_p[k] += eps;
            up_m[k] -= eps;
            let mut rp = SynopMeanFlowResult::default();
            let mut rm = SynopMeanFlowResult::default();
            assert_eq!(
                synop_mean_flow_step(
                    up_p.as_ptr(),
                    vt.as_ptr(),
                    jvp.as_ptr(),
                    4,
                    0.25,
                    0.75,
                    1.0,
                    1e-2,
                    1,
                    0.5,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut rp,
                ),
                SYNOP_OK
            );
            assert_eq!(
                synop_mean_flow_step(
                    up_m.as_ptr(),
                    vt.as_ptr(),
                    jvp.as_ptr(),
                    4,
                    0.25,
                    0.75,
                    1.0,
                    1e-2,
                    1,
                    0.5,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut rm,
                ),
                SYNOP_OK
            );
            let fd = (rp.effective_potential_loss - rm.effective_potential_loss) / (2.0 * eps);
            assert!((d_up[k] - fd).abs() < 1e-7);
        }
    }

    #[test]
    fn shortcut_scfm_step_fd_and_guards() {
        let s2d = [0.7, -0.3, 0.5];
        let s1 = [0.4, -0.2, 0.6];
        let s2 = [0.8, -0.6, 0.2];
        let s_base = [0.5, -0.1, 0.9];
        let v_true = [0.3, 0.2, 0.4];
        let s_cum = [0.65, -0.35, 0.45];
        let mut res = SynopShortcutScfmResult::default();

        assert_eq!(
            synop_shortcut_scfm_step(
                ptr::null(),
                s1.as_ptr(),
                s2.as_ptr(),
                3,
                0.25,
                0.25,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                1.0,
                0.25,
                0.1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        // Half-supplied fm_anchor rejected
        assert_eq!(
            synop_shortcut_scfm_step(
                s2d.as_ptr(),
                s1.as_ptr(),
                s2.as_ptr(),
                3,
                0.25,
                0.25,
                s_base.as_ptr(),
                ptr::null(),
                ptr::null(),
                1.0,
                0.25,
                0.1,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_INVALID_ARG
        );

        let mut s_tgt = [0.0f64; 3];
        let mut d_s2d = [0.0f64; 3];
        let mut d_base = [0.0f64; 3];
        assert_eq!(
            synop_shortcut_scfm_step(
                s2d.as_ptr(),
                s1.as_ptr(),
                s2.as_ptr(),
                3,
                0.25,
                0.25,
                s_base.as_ptr(),
                v_true.as_ptr(),
                s_cum.as_ptr(),
                1.0,
                0.25,
                0.1,
                s_tgt.as_mut_ptr(),
                d_s2d.as_mut_ptr(),
                d_base.as_mut_ptr(),
                &mut res,
            ),
            SYNOP_OK
        );
        for i in 0..3 {
            assert!((s_tgt[i] - 0.5 * (s1[i] + s2[i])).abs() < 1e-12);
        }

        let eps = 1e-6;
        for k in 0..3 {
            let mut p = s2d;
            let mut m = s2d;
            p[k] += eps;
            m[k] -= eps;
            let mut rp = SynopShortcutScfmResult::default();
            let mut rm = SynopShortcutScfmResult::default();
            assert_eq!(
                synop_shortcut_scfm_step(
                    p.as_ptr(),
                    s1.as_ptr(),
                    s2.as_ptr(),
                    3,
                    0.25,
                    0.25,
                    s_base.as_ptr(),
                    v_true.as_ptr(),
                    s_cum.as_ptr(),
                    1.0,
                    0.25,
                    0.1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut rp,
                ),
                SYNOP_OK
            );
            assert_eq!(
                synop_shortcut_scfm_step(
                    m.as_ptr(),
                    s1.as_ptr(),
                    s2.as_ptr(),
                    3,
                    0.25,
                    0.25,
                    s_base.as_ptr(),
                    v_true.as_ptr(),
                    s_cum.as_ptr(),
                    1.0,
                    0.25,
                    0.1,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut rm,
                ),
                SYNOP_OK
            );
            let fd = (rp.total_loss - rm.total_loss) / (2.0 * eps);
            assert!((d_s2d[k] - fd).abs() < 1e-7);
        }
    }

    #[test]
    fn grpo_guard_and_negative_wer_reward_tests() {
        let noisy = [-2.0, -0.5, 0.5, 2.0];
        let mut norm_lr = [0.0f64; 4];
        let mut unclipped = [0.0f64; 4];
        let mut reg = [0.0f64; 4];
        let mut res = SynopGrpoGuardResult::default();

        assert_eq!(
            synop_grpo_guard_regulated_ratio(
                ptr::null(),
                4,
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_grpo_guard_regulated_ratio(
                noisy.as_ptr(),
                4,
                ptr::null(),
                norm_lr.as_mut_ptr(),
                unclipped.as_mut_ptr(),
                reg.as_mut_ptr(),
                &mut res,
            ),
            SYNOP_OK
        );
        assert!(res.normalization_scale > 1.0);
        for &r in &reg {
            assert!((0.8 - 1e-12..=1.28 + 1e-12).contains(&r));
        }

        // Negative WER reward
        let w_hello = CString::new("hello").unwrap();
        let w_world = CString::new("world").unwrap();
        let w_rust = CString::new("rust").unwrap();
        let ref_ptrs = [w_hello.as_ptr(), w_world.as_ptr()];
        let hyp_exact = [w_hello.as_ptr(), w_world.as_ptr()];
        let hyp_sub = [w_hello.as_ptr(), w_rust.as_ptr()];

        let mut rew = 0.0f64;
        assert_eq!(
            synop_negative_wer_reward(
                ref_ptrs.as_ptr(),
                2,
                hyp_exact.as_ptr(),
                2,
                ptr::null_mut(),
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_negative_wer_reward(ref_ptrs.as_ptr(), 2, hyp_exact.as_ptr(), 2, &mut rew),
            SYNOP_OK
        );
        assert!((rew - 0.0).abs() < 1e-12);
        assert_eq!(
            synop_negative_wer_reward(ref_ptrs.as_ptr(), 2, hyp_sub.as_ptr(), 2, &mut rew),
            SYNOP_OK
        );
        assert!((rew - (-0.5)).abs() < 1e-12);
        // Empty ref + empty hyp == 0.0 with NULL pointers allowed when count == 0
        assert_eq!(
            synop_negative_wer_reward(ptr::null(), 0, ptr::null(), 0, &mut rew),
            SYNOP_OK
        );
        assert!((rew - 0.0).abs() < 1e-12);
    }

    #[test]
    fn reinflow_and_fql_step_fd_and_guards() {
        // ReinFlow: K=2, D=2
        let mu = [0.1, -0.2, 0.3, 0.4];
        let ls = [-0.5, -0.3, -0.4, -0.2];
        let act = [0.2, -0.1, 0.25, 0.55];
        let cfg = SynopReinFlowConfig {
            clip_low: 0.2,
            clip_high: 0.2,
            entropy_coef: 0.05,
            kl_beta: 0.1,
            min_log_sigma: -10.0,
            max_log_sigma: 2.0,
            kl_kind: SYNOP_RL_KL_K3,
            use_dr_grpo: 0,
            _pad0: [0; 3],
        };
        let mut step_lps = [0.0f64; 2];
        let mut d_mu = [0.0f64; 4];
        let mut d_ls = [0.0f64; 4];
        let mut rf_res = SynopReinFlowResult::default();

        assert_eq!(
            synop_reinflow_step_loss(
                ptr::null(),
                ls.as_ptr(),
                act.as_ptr(),
                2,
                2,
                -2.0,
                1.0,
                0,
                0.0,
                &cfg,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut rf_res,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_reinflow_step_loss(
                mu.as_ptr(),
                ls.as_ptr(),
                act.as_ptr(),
                2,
                2,
                -2.1,
                0.8,
                1,
                -2.3,
                &cfg,
                step_lps.as_mut_ptr(),
                d_mu.as_mut_ptr(),
                d_ls.as_mut_ptr(),
                &mut rf_res,
            ),
            SYNOP_OK
        );
        assert!((step_lps[0] + step_lps[1] - rf_res.total_log_prob).abs() < 1e-12);

        // Central finite-difference check wrt mu & log_sigma
        let eps = 1e-6;
        for idx in 0..4 {
            let mut mp = mu;
            let mut mm = mu;
            mp[idx] += eps;
            mm[idx] -= eps;
            let mut rp = SynopReinFlowResult::default();
            let mut rm = SynopReinFlowResult::default();
            assert_eq!(
                synop_reinflow_step_loss(
                    mp.as_ptr(),
                    ls.as_ptr(),
                    act.as_ptr(),
                    2,
                    2,
                    -2.1,
                    0.8,
                    1,
                    -2.3,
                    &cfg,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut rp,
                ),
                SYNOP_OK
            );
            assert_eq!(
                synop_reinflow_step_loss(
                    mm.as_ptr(),
                    ls.as_ptr(),
                    act.as_ptr(),
                    2,
                    2,
                    -2.1,
                    0.8,
                    1,
                    -2.3,
                    &cfg,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut rm,
                ),
                SYNOP_OK
            );
            let fd_mu = (rp.total_loss - rm.total_loss) / (2.0 * eps);
            assert!((d_mu[idx] - fd_mu).abs() < 1e-6);

            let mut lp = ls;
            let mut lm = ls;
            lp[idx] += eps;
            lm[idx] -= eps;
            assert_eq!(
                synop_reinflow_step_loss(
                    mu.as_ptr(),
                    lp.as_ptr(),
                    act.as_ptr(),
                    2,
                    2,
                    -2.1,
                    0.8,
                    1,
                    -2.3,
                    &cfg,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut rp,
                ),
                SYNOP_OK
            );
            assert_eq!(
                synop_reinflow_step_loss(
                    mu.as_ptr(),
                    lm.as_ptr(),
                    act.as_ptr(),
                    2,
                    2,
                    -2.1,
                    0.8,
                    1,
                    -2.3,
                    &cfg,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut rm,
                ),
                SYNOP_OK
            );
            let fd_ls = (rp.total_loss - rm.total_loss) / (2.0 * eps);
            assert!((d_ls[idx] - fd_ls).abs() < 1e-6);
        }

        // FQL step
        let v_pred = [0.6, -0.2, 0.9];
        let a0 = [0.1, 0.2, -0.3];
        let a1 = [0.8, -0.1, 0.5];
        let a_1step = [0.5, 0.0, 0.4];
        let a_flow_sg = [0.7, -0.1, 0.45];
        let d_q_da = [0.3, -0.4, 0.2];
        let fql_cfg = SynopFqlConfig {
            gamma: 0.99,
            alpha_distill: 4.0,
            bc_weight: 1.0,
            critic_weight: 0.5,
            actor_weight: 1.2,
        };
        let mut d_vp = [0.0f64; 3];
        let mut d_a1s = [0.0f64; 3];
        let mut fql_res = SynopFqlResult::default();
        assert_eq!(
            synop_fql_step(
                ptr::null(),
                a0.as_ptr(),
                a1.as_ptr(),
                a_1step.as_ptr(),
                a_flow_sg.as_ptr(),
                d_q_da.as_ptr(),
                3,
                1.5,
                1.0,
                0,
                2.0,
                1.8,
                &fql_cfg,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut fql_res,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_fql_step(
                v_pred.as_ptr(),
                a0.as_ptr(),
                a1.as_ptr(),
                a_1step.as_ptr(),
                a_flow_sg.as_ptr(),
                d_q_da.as_ptr(),
                3,
                f64::NAN,
                1.0,
                0,
                2.0,
                1.8,
                &fql_cfg,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut fql_res,
            ),
            SYNOP_ERR_NON_FINITE
        );
        assert_eq!(
            synop_fql_step(
                v_pred.as_ptr(),
                a0.as_ptr(),
                a1.as_ptr(),
                a_1step.as_ptr(),
                a_flow_sg.as_ptr(),
                d_q_da.as_ptr(),
                3,
                1.5,
                1.0,
                0,
                2.0,
                1.8,
                &fql_cfg,
                d_vp.as_mut_ptr(),
                d_a1s.as_mut_ptr(),
                &mut fql_res,
            ),
            SYNOP_OK
        );
        assert!((fql_res.td_target - (1.0 + 0.99 * 2.0)).abs() < 1e-12);
        assert!(d_vp.iter().all(|x| x.is_finite()));
        assert!(d_a1s.iter().all(|x| x.is_finite()));
        // Verify exact d_a_1step formula: actor_weight * (-d_q_da[i] + alpha * 2/D * (a_1step[i] - a_flow_sg[i]))
        for i in 0..3 {
            let expected = 1.2 * (-d_q_da[i] + 4.0 * (2.0 / 3.0) * (a_1step[i] - a_flow_sg[i]));
            assert!((d_a1s[i] - expected).abs() < 1e-12);
        }
    }
}
