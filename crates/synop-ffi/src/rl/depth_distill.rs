use synop_framework::distill::{
    DepthDistillationConfig, DepthDistillationMode, OpdDivergenceKind, depth_distillation_step,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::types::{
    SYNOP_DISTILL_DIV_FORWARD_KL, SYNOP_DISTILL_DIV_JENSEN_SHANNON, SYNOP_DISTILL_DIV_REVERSE_KL,
    SYNOP_DISTILL_DIV_SKEW_KL, SYNOP_DISTILL_MODE_LADDER, SYNOP_DISTILL_MODE_TOP_TEACHER,
    SynopDepthDistillationResult, map_rl_err,
};

// ============================================================================
// 12. Model-Agnostic Elastic Depth Distillation (`synop_distill_depth_step`)
// ============================================================================

/// Evaluates one elastic depth distillation step between `student_logits[0..vocab_size]` at
/// `student_depth` and frozen `teacher_logits[0..vocab_size]` at `teacher_depth`, with optional
/// frozen `anchor_logits_or_null` and optional ground-truth `target_token_or_neg1` (`-1` = none).
///
/// - `mode_tag`: `0 = Ladder`, `1 = TopTeacher`
/// - `divergence_tag`: `0 = ForwardKl`, `1 = ReverseKl`, `2 = JensenShannon (beta = 0.5)`,
///   `3 = SkewKl (alpha = 0.5)`
/// - `out_d_student_logits_or_null`: optional writable buffer of length `vocab_size` receiving
///   exact analytical gradient `d(total_loss) / d(student_logits)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_distill_depth_step(
    student_logits: *const f64,
    teacher_logits: *const f64,
    anchor_logits_or_null: *const f64,
    vocab_size: usize,
    target_token_or_neg1: i64,
    student_depth: u32,
    teacher_depth: u32,
    max_loops: u32,
    temperature: f64,
    mode_tag: u32,
    divergence_tag: u32,
    kl_weight: f64,
    ce_weight: f64,
    anchor_kl_weight: f64,
    out_d_student_logits_or_null: *mut f64,
    out_result: *mut SynopDepthDistillationResult,
) -> SynopStatus {
    ffi_guard(|| {
        if student_logits.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: student_logits".to_string(),
            ));
        }
        if teacher_logits.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: teacher_logits".to_string(),
            ));
        }
        let out_res = require_non_null_mut(out_result, "out_result")?;
        if vocab_size == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "depth_distill_step requires vocab_size > 0".to_string(),
            ));
        }
        let student_s = require_slice(student_logits, vocab_size, "student_logits")?;
        let teacher_s = require_slice(teacher_logits, vocab_size, "teacher_logits")?;
        let anchor_s = if anchor_logits_or_null.is_null() {
            None
        } else {
            Some(require_slice(
                anchor_logits_or_null,
                vocab_size,
                "anchor_logits_or_null",
            )?)
        };

        let target_token = if target_token_or_neg1 == -1 {
            None
        } else if target_token_or_neg1 < -1 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "depth_distill_step: target_token_or_neg1 must be -1 or >= 0, got {target_token_or_neg1}"
                ),
            ));
        } else {
            let idx = usize::try_from(target_token_or_neg1).map_err(|_| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "depth_distill_step: target_token_or_neg1 out of range: {target_token_or_neg1}"
                    ),
                )
            })?;
            Some(idx)
        };

        let mode = match mode_tag {
            SYNOP_DISTILL_MODE_LADDER => DepthDistillationMode::Ladder,
            SYNOP_DISTILL_MODE_TOP_TEACHER => DepthDistillationMode::TopTeacher,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown DepthDistillationMode tag {other} (expected 0=Ladder, 1=TopTeacher)"),
                ));
            }
        };

        let divergence = match divergence_tag {
            SYNOP_DISTILL_DIV_FORWARD_KL => OpdDivergenceKind::ForwardKl,
            SYNOP_DISTILL_DIV_REVERSE_KL => OpdDivergenceKind::ReverseKl,
            SYNOP_DISTILL_DIV_JENSEN_SHANNON => OpdDivergenceKind::GeneralizedJsd { beta: 0.5 },
            SYNOP_DISTILL_DIV_SKEW_KL => OpdDivergenceKind::SkewKl { alpha: 0.5 },
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "unknown divergence_tag {other} (expected 0=ForwardKl, 1=ReverseKl, 2=JensenShannon, 3=SkewKl)"
                    ),
                ));
            }
        };

        let cfg = DepthDistillationConfig {
            max_loops: max_loops as usize,
            temperature,
            mode,
            divergence,
            kl_weight,
            ce_weight,
            anchor_kl_weight,
        };

        let out = depth_distillation_step(
            student_s,
            teacher_s,
            anchor_s,
            target_token,
            student_depth as usize,
            teacher_depth as usize,
            &cfg,
        )
        .map_err(map_rl_err)?;

        if !out_d_student_logits_or_null.is_null() {
            let dst = require_slice_mut(
                out_d_student_logits_or_null,
                vocab_size,
                "out_d_student_logits_or_null",
            )?;
            if out.d_student_logits.len() != dst.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "depth_distill_step gradient length mismatch: {} != {}",
                        out.d_student_logits.len(),
                        dst.len()
                    ),
                ));
            }
            dst.copy_from_slice(&out.d_student_logits);
        }

        *out_res = SynopDepthDistillationResult {
            kl_loss: out.kl_loss,
            ce_loss: out.ce_loss,
            anchor_kl_loss: out.anchor_kl_loss,
            total_loss: out.total_loss,
            self_spec_accept_prob: out.self_spec_accept_prob,
            student_depth: out.student_depth as u32,
            teacher_depth: out.teacher_depth as u32,
            teacher_student_top1_match: u8::from(out.teacher_student_top1_match),
            _pad: [0; 7],
        };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firewall::{SYNOP_ERR_NON_FINITE, SYNOP_OK};
    use core::ptr;

    #[test]
    fn depth_distill_pod_layout_and_validation() {
        assert_eq!(core::mem::size_of::<SynopDepthDistillationResult>(), 56);
        assert_eq!(core::mem::align_of::<SynopDepthDistillationResult>(), 8);

        let s = [1.2, -0.4, 0.7, -1.1];
        let t = [0.9, 0.3, -0.2, -0.8];
        let mut res = SynopDepthDistillationResult::default();

        assert_eq!(
            synop_distill_depth_step(
                ptr::null(),
                t.as_ptr(),
                ptr::null(),
                4,
                -1,
                1,
                2,
                4,
                1.0,
                SYNOP_DISTILL_MODE_LADDER,
                SYNOP_DISTILL_DIV_FORWARD_KL,
                1.0,
                0.0,
                0.0,
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_distill_depth_step(
                s.as_ptr(),
                ptr::null(),
                ptr::null(),
                4,
                -1,
                1,
                2,
                4,
                1.0,
                SYNOP_DISTILL_MODE_LADDER,
                SYNOP_DISTILL_DIV_FORWARD_KL,
                1.0,
                0.0,
                0.0,
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_distill_depth_step(
                s.as_ptr(),
                t.as_ptr(),
                ptr::null(),
                4,
                -1,
                1,
                2,
                4,
                1.0,
                SYNOP_DISTILL_MODE_LADDER,
                SYNOP_DISTILL_DIV_FORWARD_KL,
                1.0,
                0.0,
                0.0,
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_distill_depth_step(
                s.as_ptr(),
                t.as_ptr(),
                ptr::null(),
                4,
                -1,
                1,
                2,
                4,
                1.0,
                99,
                SYNOP_DISTILL_DIV_FORWARD_KL,
                1.0,
                0.0,
                0.0,
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_INVALID_ARG
        );
        assert_eq!(
            synop_distill_depth_step(
                s.as_ptr(),
                t.as_ptr(),
                ptr::null(),
                4,
                -1,
                1,
                2,
                4,
                1.0,
                SYNOP_DISTILL_MODE_LADDER,
                99,
                1.0,
                0.0,
                0.0,
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_INVALID_ARG
        );
        assert_eq!(
            synop_distill_depth_step(
                s.as_ptr(),
                t.as_ptr(),
                ptr::null(),
                4,
                -2,
                1,
                2,
                4,
                1.0,
                SYNOP_DISTILL_MODE_LADDER,
                SYNOP_DISTILL_DIV_FORWARD_KL,
                1.0,
                0.0,
                0.0,
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_INVALID_ARG
        );
        let bad_s = [f64::NAN, 0.0, 1.0, -1.0];
        assert_eq!(
            synop_distill_depth_step(
                bad_s.as_ptr(),
                t.as_ptr(),
                ptr::null(),
                4,
                -1,
                1,
                2,
                4,
                1.0,
                SYNOP_DISTILL_MODE_LADDER,
                SYNOP_DISTILL_DIV_FORWARD_KL,
                1.0,
                0.0,
                0.0,
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_NON_FINITE
        );
    }

    #[test]
    fn depth_distill_identical_and_finite_diff_all_divergences() {
        let s = [1.3, -0.5, 0.8, -0.9];
        let t = [0.6, 0.9, -0.4, -0.2];
        let a = [0.2, 0.1, 0.4, -0.3];

        // Identical student & teacher -> kl_loss == 0, self_spec_accept_prob == 1.0, top1 match == 1
        let mut id_res = SynopDepthDistillationResult::default();
        assert_eq!(
            synop_distill_depth_step(
                s.as_ptr(),
                s.as_ptr(),
                ptr::null(),
                4,
                -1,
                1,
                2,
                4,
                1.5,
                SYNOP_DISTILL_MODE_LADDER,
                SYNOP_DISTILL_DIV_FORWARD_KL,
                1.0,
                0.0,
                0.0,
                ptr::null_mut(),
                &mut id_res,
            ),
            SYNOP_OK
        );
        assert!(id_res.kl_loss.abs() < 1e-12);
        assert!((id_res.self_spec_accept_prob - 1.0).abs() < 1e-12);
        assert_eq!(id_res.teacher_student_top1_match, 1);
        assert_eq!(id_res.student_depth, 1);
        assert_eq!(id_res.teacher_depth, 2);

        // Verify analytical gradient via central finite difference across all 4 divergences
        let eps = 1e-6;
        for div_tag in [
            SYNOP_DISTILL_DIV_FORWARD_KL,
            SYNOP_DISTILL_DIV_REVERSE_KL,
            SYNOP_DISTILL_DIV_JENSEN_SHANNON,
            SYNOP_DISTILL_DIV_SKEW_KL,
        ] {
            let mut grads = [0.0f64; 4];
            let mut out = SynopDepthDistillationResult::default();
            assert_eq!(
                synop_distill_depth_step(
                    s.as_ptr(),
                    t.as_ptr(),
                    a.as_ptr(),
                    4,
                    2,
                    2,
                    4,
                    4,
                    1.25,
                    SYNOP_DISTILL_MODE_TOP_TEACHER,
                    div_tag,
                    1.0,
                    0.3,
                    0.2,
                    grads.as_mut_ptr(),
                    &mut out,
                ),
                SYNOP_OK
            );
            assert_eq!(out.student_depth, 2);
            assert_eq!(out.teacher_depth, 4);
            assert_eq!(out.teacher_student_top1_match, 0);
            assert!(out.self_spec_accept_prob > 0.0 && out.self_spec_accept_prob < 1.0);
            assert!(
                (out.total_loss - (1.0 * out.kl_loss + 0.3 * out.ce_loss + 0.2 * out.anchor_kl_loss))
                    .abs()
                    < 1e-12
            );

            for k in 0..4 {
                let mut sp = s;
                let mut sm = s;
                sp[k] += eps;
                sm[k] -= eps;
                let mut rp = SynopDepthDistillationResult::default();
                let mut rm = SynopDepthDistillationResult::default();
                assert_eq!(
                    synop_distill_depth_step(
                        sp.as_ptr(),
                        t.as_ptr(),
                        a.as_ptr(),
                        4,
                        2,
                        2,
                        4,
                        4,
                        1.25,
                        SYNOP_DISTILL_MODE_TOP_TEACHER,
                        div_tag,
                        1.0,
                        0.3,
                        0.2,
                        ptr::null_mut(),
                        &mut rp,
                    ),
                    SYNOP_OK
                );
                assert_eq!(
                    synop_distill_depth_step(
                        sm.as_ptr(),
                        t.as_ptr(),
                        a.as_ptr(),
                        4,
                        2,
                        2,
                        4,
                        4,
                        1.25,
                        SYNOP_DISTILL_MODE_TOP_TEACHER,
                        div_tag,
                        1.0,
                        0.3,
                        0.2,
                        ptr::null_mut(),
                        &mut rm,
                    ),
                    SYNOP_OK
                );
                let fd = (rp.total_loss - rm.total_loss) / (2.0 * eps);
                assert!(
                    (grads[k] - fd).abs() < 1e-6,
                    "div_tag={div_tag} k={k}: analytic={} fd={fd}",
                    grads[k]
                );
            }
        }
    }
}
