use synop_serve::{
    ChoiceDecision, DecisionOutput, DecisionPrimitive, EscalationDecision, EscalationPolicy,
    EscalationReason, TemperatureScaler, compute_calibration_metrics,
    evaluate_from_candidate_log_scores,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::types::{
    SYNOP_SERVE_ESCALATE_HIGH_ENTROPY, SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION,
    SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE, SYNOP_SERVE_ESCALATE_NARROW_MARGIN,
    SynopServeCalibrationMetrics, SynopServeDecisionSummary, SynopServeEscalationResult,
    map_serve_err,
};

// ============================================================================
// 8. Calibrated Decision Scoring, Statistical Calibration & Escalation Gate
// ============================================================================

/// Scores `num_candidates` decision candidates from `raw_log_scores` at `temperature > 0`.
/// If `ordinal_levels` is non-null, evaluates an `OrdinalScore` primitive and writes
/// `expected_score = sum_k level[k] * prob[k]`; otherwise evaluates a `Choice` primitive with
/// `expected_score = 0.0`. Writes normalized probabilities into `out_probs[0..num_candidates]`.
#[no_mangle]
pub extern "C" fn synop_serve_score_decision_candidates(
    raw_log_scores: *const f64,
    num_candidates: usize,
    temperature: f64,
    ordinal_levels: *const f64,
    out_probs: *mut f64,
    out_summary: *mut SynopServeDecisionSummary,
) -> SynopStatus {
    ffi_guard(|| {
        if raw_log_scores.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: raw_log_scores".to_string(),
            ));
        }
        if out_probs.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: out_probs".to_string()));
        }
        let summary_slot = require_non_null_mut(out_summary, "out_summary")?;
        if num_candidates < 2 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("score_decision_candidates requires num_candidates >= 2, got {num_candidates}"),
            ));
        }
        let scores = require_slice(raw_log_scores, num_candidates, "raw_log_scores")?;
        let probs_dst = require_slice_mut(out_probs, num_candidates, "out_probs")?;

        let labels: Vec<String> = (0..num_candidates).map(|i| i.to_string()).collect();
        let candidate_tokens: Vec<Vec<u32>> = (0..num_candidates).map(|i| vec![i as u32]).collect();

        let primitive = if ordinal_levels.is_null() {
            DecisionPrimitive::Choice {
                labels,
                candidate_tokens,
            }
        } else {
            let levels = require_slice(ordinal_levels, num_candidates, "ordinal_levels")?;
            DecisionPrimitive::OrdinalScore {
                levels: levels.to_vec(),
                labels,
                candidate_tokens,
            }
        };

        let output =
            evaluate_from_candidate_log_scores(&primitive, scores, temperature).map_err(map_serve_err)?;

        match output {
            DecisionOutput::Choice(d) => {
                probs_dst.copy_from_slice(&d.probabilities);
                *summary_slot = SynopServeDecisionSummary {
                    best_index: d.best_index as u64,
                    confidence: d.confidence,
                    margin: d.margin,
                    entropy: d.entropy,
                    normalized_entropy: d.normalized_entropy,
                    expected_score: 0.0,
                };
            }
            DecisionOutput::OrdinalScore(d) => {
                probs_dst.copy_from_slice(&d.level_probabilities);
                *summary_slot = SynopServeDecisionSummary {
                    best_index: d.best_index as u64,
                    confidence: d.confidence,
                    margin: d.margin,
                    entropy: d.entropy,
                    normalized_entropy: d.normalized_entropy,
                    expected_score: d.expected_score,
                };
            }
            DecisionOutput::Binary(d) => {
                probs_dst.copy_from_slice(&d.probabilities);
                *summary_slot = SynopServeDecisionSummary {
                    best_index: if d.verdict { 0 } else { 1 },
                    confidence: d.confidence,
                    margin: d.margin,
                    entropy: d.entropy,
                    normalized_entropy: d.normalized_entropy,
                    expected_score: 0.0,
                };
            }
        }
        Ok(())
    })
}

/// Computes exact multi-class calibration metrics (`accuracy`, `mean_confidence`, `ECE`, `MCE`,
/// `Brier score`, `NLL`) over row-major `probs_flat[num_samples * num_classes]`.
#[no_mangle]
pub extern "C" fn synop_serve_compute_calibration_metrics(
    probs_flat: *const f64,
    num_samples: usize,
    num_classes: usize,
    targets: *const usize,
    num_bins: usize,
    out_metrics: *mut SynopServeCalibrationMetrics,
) -> SynopStatus {
    ffi_guard(|| {
        if probs_flat.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: probs_flat".to_string()));
        }
        if targets.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: targets".to_string()));
        }
        let metrics_slot = require_non_null_mut(out_metrics, "out_metrics")?;
        if num_samples == 0 || num_classes == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "compute_calibration_metrics requires num_samples > 0 and num_classes > 0 (got {num_samples}x{num_classes})"
                ),
            ));
        }
        let total = num_samples.checked_mul(num_classes).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "compute_calibration_metrics: num_samples * num_classes overflow".to_string(),
            )
        })?;
        let flat = require_slice(probs_flat, total, "probs_flat")?;
        let tgts = require_slice(targets, num_samples, "targets")?;
        let probs_batch: Vec<Vec<f64>> = flat
            .chunks_exact(num_classes)
            .map(|row| row.to_vec())
            .collect();

        let m = compute_calibration_metrics(&probs_batch, tgts, num_bins).map_err(map_serve_err)?;
        *metrics_slot = SynopServeCalibrationMetrics {
            sample_count: m.sample_count as u64,
            accuracy: m.accuracy,
            mean_confidence: m.mean_confidence,
            ece: m.ece,
            mce: m.mce,
            brier_score: m.brier_score,
            nll: m.nll,
        };
        Ok(())
    })
}

/// Fits optimal positive temperature `T > 0` minimizing exact multi-class NLL via damped
/// Newton-Raphson with Armijo backtracking over row-major `logits_flat[num_samples * num_classes]`.
#[no_mangle]
pub extern "C" fn synop_serve_fit_temperature_newton(
    logits_flat: *const f64,
    num_samples: usize,
    num_classes: usize,
    targets: *const usize,
    max_iters: usize,
    out_temperature: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        if logits_flat.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: logits_flat".to_string()));
        }
        if targets.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: targets".to_string()));
        }
        let temp_slot = require_non_null_mut(out_temperature, "out_temperature")?;
        if num_samples == 0 || num_classes < 2 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "fit_temperature_newton requires num_samples > 0 and num_classes >= 2 (got {num_samples}x{num_classes})"
                ),
            ));
        }
        let total = num_samples.checked_mul(num_classes).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "fit_temperature_newton: num_samples * num_classes overflow".to_string(),
            )
        })?;
        let flat = require_slice(logits_flat, total, "logits_flat")?;
        let tgts = require_slice(targets, num_samples, "targets")?;
        let logits_batch: Vec<Vec<f64>> = flat
            .chunks_exact(num_classes)
            .map(|row| row.to_vec())
            .collect();

        let scaler =
            TemperatureScaler::fit_from_logits(&logits_batch, tgts, max_iters).map_err(map_serve_err)?;
        *temp_slot = scaler.temperature;
        Ok(())
    })
}

/// Evaluates the System-1 -> System-2 confidence-bounded escalation gate on a categorical
/// probability vector `probs[0..num_classes]`.
#[no_mangle]
pub extern "C" fn synop_serve_evaluate_escalation_gate(
    probs: *const f64,
    num_classes: usize,
    min_confidence: f64,
    min_margin: f64,
    max_normalized_entropy: f64,
    out_result: *mut SynopServeEscalationResult,
) -> SynopStatus {
    ffi_guard(|| {
        if probs.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: probs".to_string()));
        }
        let res_slot = require_non_null_mut(out_result, "out_result")?;
        if num_classes == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "evaluate_escalation_gate requires num_classes >= 1".to_string(),
            ));
        }
        let probs_s = require_slice(probs, num_classes, "probs")?;

        let mut prob_sum = 0.0_f64;
        for (i, &p) in probs_s.iter().enumerate() {
            if !p.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    format!("evaluate_escalation_gate: non-finite prob at index {i}"),
                ));
            }
            if !(0.0..=1.0 + 1e-6).contains(&p) {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("evaluate_escalation_gate: prob[{i}]={p} outside [0, 1]"),
                ));
            }
            prob_sum += p;
        }
        if (prob_sum - 1.0).abs() > 1e-3 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("evaluate_escalation_gate: probs must sum to 1.0, got {prob_sum}"),
            ));
        }

        let policy = EscalationPolicy {
            min_confidence,
            min_margin,
            max_normalized_entropy,
            max_ordinal_std: None,
        };
        policy.validate().map_err(map_serve_err)?;

        let mut best_index = 0usize;
        let mut best_prob = probs_s[0];
        for (idx, &p) in probs_s.iter().enumerate().skip(1) {
            if p > best_prob {
                best_prob = p;
                best_index = idx;
            }
        }
        let margin = if num_classes == 1 {
            1.0
        } else {
            let mut second_prob = 0.0_f64;
            for (idx, &p) in probs_s.iter().enumerate() {
                if idx != best_index && p > second_prob {
                    second_prob = p;
                }
            }
            (best_prob - second_prob).max(0.0)
        };
        let mut entropy = 0.0_f64;
        for &p in probs_s {
            if p > 0.0 {
                entropy -= p * p.ln();
            }
        }
        if entropy < 0.0 {
            entropy = 0.0;
        }
        let normalized_entropy = if num_classes <= 1 {
            0.0
        } else {
            (entropy / (num_classes as f64).ln()).clamp(0.0, 1.0)
        };

        let decision = DecisionOutput::Choice(ChoiceDecision {
            labels: Vec::new(),
            best_index,
            best_label: String::new(),
            probabilities: probs_s.to_vec(),
            confidence: best_prob,
            margin,
            entropy,
            normalized_entropy,
        });

        match policy.evaluate(&decision) {
            EscalationDecision::FastAccept {
                confidence,
                margin,
                normalized_entropy,
            } => {
                *res_slot = SynopServeEscalationResult {
                    fast_accepted: 1,
                    reason_bits: 0,
                    _pad: [0; 6],
                    confidence,
                    margin,
                    normalized_entropy,
                };
            }
            EscalationDecision::EscalateSystem2 {
                reasons,
                confidence,
                margin,
                normalized_entropy,
            } => {
                let mut reason_bits = 0u8;
                for reason in reasons {
                    match reason {
                        EscalationReason::LowConfidence { .. } => {
                            reason_bits |= SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE;
                        }
                        EscalationReason::NarrowMargin { .. } => {
                            reason_bits |= SYNOP_SERVE_ESCALATE_NARROW_MARGIN;
                        }
                        EscalationReason::HighEntropy { .. } => {
                            reason_bits |= SYNOP_SERVE_ESCALATE_HIGH_ENTROPY;
                        }
                        EscalationReason::HighOrdinalDispersion { .. } => {
                            reason_bits |= SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION;
                        }
                    }
                }
                *res_slot = SynopServeEscalationResult {
                    fast_accepted: 0,
                    reason_bits,
                    _pad: [0; 6],
                    confidence,
                    margin,
                    normalized_entropy,
                };
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firewall::{SYNOP_ERR_NULL_POINTER, SYNOP_OK};
    use core::ptr;

    #[test]
    fn decision_calibration_newton_and_escalation_ffi() {
        let mut summary = SynopServeDecisionSummary::default();
        let mut probs = [0.0f64; 3];
        assert_eq!(
            synop_serve_score_decision_candidates(ptr::null(), 3, 1.0, ptr::null(), probs.as_mut_ptr(), &mut summary),
            SYNOP_ERR_NULL_POINTER
        );

        let log_scores = [0.2, 2.5, -0.5];
        let levels = [1.0, 3.0, 5.0];
        assert_eq!(
            synop_serve_score_decision_candidates(
                log_scores.as_ptr(),
                3,
                1.0,
                levels.as_ptr(),
                probs.as_mut_ptr(),
                &mut summary,
            ),
            SYNOP_OK
        );
        assert_eq!(summary.best_index, 1);
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(summary.expected_score > 2.5 && summary.expected_score < 3.5);

        // Newton temperature scaling on overconfident logits -> T > 1.0
        let logits_flat = [
            4.0, 0.0, 0.0, // correct (0)
            0.0, 4.0, 0.0, // correct (1)
            4.0, 0.0, 0.0, // wrong (target=2)
            0.0, 0.0, 4.0, // correct (2)
        ];
        let targets = [0usize, 1, 2, 2];
        let mut fitted_t = 0.0f64;
        assert_eq!(
            synop_serve_fit_temperature_newton(
                logits_flat.as_ptr(),
                4,
                3,
                targets.as_ptr(),
                64,
                &mut fitted_t,
            ),
            SYNOP_OK
        );
        assert!(fitted_t > 1.0 && fitted_t.is_finite());

        // Calibration metrics
        let probs_flat = [
            0.9, 0.05, 0.05,
            0.1, 0.8, 0.1,
            0.2, 0.2, 0.6,
        ];
        let cal_targets = [0usize, 1, 2];
        let mut metrics = SynopServeCalibrationMetrics::default();
        assert_eq!(
            synop_serve_compute_calibration_metrics(
                probs_flat.as_ptr(),
                3,
                3,
                cal_targets.as_ptr(),
                5,
                &mut metrics,
            ),
            SYNOP_OK
        );
        assert_eq!(metrics.sample_count, 3);
        assert!((metrics.accuracy - 1.0).abs() < 1e-12);

        // Escalation gate fast-accept vs escalate
        let sharp = [0.92, 0.05, 0.03];
        let mut esc = SynopServeEscalationResult::default();
        assert_eq!(
            synop_serve_evaluate_escalation_gate(sharp.as_ptr(), 3, 0.75, 0.20, 0.60, &mut esc),
            SYNOP_OK
        );
        assert_eq!(esc.fast_accepted, 1);
        assert_eq!(esc.reason_bits, 0);

        let flat = [0.36, 0.34, 0.30];
        assert_eq!(
            synop_serve_evaluate_escalation_gate(flat.as_ptr(), 3, 0.75, 0.20, 0.60, &mut esc),
            SYNOP_OK
        );
        assert_eq!(esc.fast_accepted, 0);
        assert_eq!(
            esc.reason_bits,
            SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE
                | SYNOP_SERVE_ESCALATE_NARROW_MARGIN
                | SYNOP_SERVE_ESCALATE_HIGH_ENTROPY
        );
    }
}
