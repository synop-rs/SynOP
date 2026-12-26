//! Layer 5 (`synop-serve::exec::decision`) calibrated decision scoring, statistical calibration
//! diagnostics, Newton-Raphson temperature scaling, and System-1 -> System-2 escalation gate bindings.

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_serve::{
    compute_calibration_metrics, evaluate_from_candidate_log_scores, ChoiceDecision,
    DecisionOutput, DecisionPrimitive, EscalationDecision, EscalationPolicy, EscalationReason,
    TemperatureScaler,
};

use super::sampling::serve_err;

#[napi(object)]
pub struct DecisionScoreInfo {
    pub best_index: u32,
    pub probabilities: Vec<f64>,
    pub confidence: f64,
    pub margin: f64,
    pub entropy: f64,
    pub normalized_entropy: f64,
    pub expected_score: Option<f64>,
}

#[napi(object)]
pub struct CalibrationMetricsInfo {
    pub sample_count: u32,
    pub accuracy: f64,
    pub mean_confidence: f64,
    pub ece: f64,
    pub mce: f64,
    pub brier_score: f64,
    pub nll: f64,
}

#[napi(object)]
pub struct EscalationGateResult {
    pub fast_accepted: bool,
    pub reasons: Vec<String>,
    pub confidence: f64,
    pub margin: f64,
    pub normalized_entropy: f64,
}

fn escalation_reason_name(reason: EscalationReason) -> &'static str {
    match reason {
        EscalationReason::LowConfidence { .. } => "low_confidence",
        EscalationReason::NarrowMargin { .. } => "narrow_margin",
        EscalationReason::HighEntropy { .. } => "high_entropy",
        EscalationReason::HighOrdinalDispersion { .. } => "high_ordinal_dispersion",
    }
}

fn reshape_flat_rows(
    flat: &[f64],
    num_samples: u32,
    num_classes: u32,
    label: &str,
) -> Result<Vec<Vec<f64>>> {
    let n = num_samples as usize;
    let c = num_classes as usize;
    if c == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{label}: numClasses must be greater than zero"),
        ));
    }
    let expected = n.checked_mul(c).ok_or_else(|| {
        Error::new(
            Status::InvalidArg,
            format!("{label}: numSamples * numClasses overflow"),
        )
    })?;
    if flat.len() != expected {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "{label}: expected flat length {expected} ({n} x {c}), got {}",
                flat.len()
            ),
        ));
    }
    Ok(flat.chunks_exact(c).map(|row| row.to_vec()).collect())
}

/// Scores candidate raw log-scores at `temperature` into calibrated choice or ordinal-score metrics.
#[napi(js_name = "serveScoreDecisionCandidates")]
pub fn serve_score_decision_candidates(
    raw_log_scores: Vec<f64>,
    temperature: f64,
    ordinal_levels: Option<Vec<f64>>,
) -> Result<DecisionScoreInfo> {
    let k = raw_log_scores.len();
    let labels: Vec<String> = (0..k).map(|i| i.to_string()).collect();
    let candidate_tokens: Vec<Vec<u32>> = (0..k).map(|i| vec![i as u32]).collect();

    let primitive = match ordinal_levels {
        Some(levels) => DecisionPrimitive::OrdinalScore {
            levels,
            labels,
            candidate_tokens,
        },
        None => DecisionPrimitive::Choice {
            labels,
            candidate_tokens,
        },
    };

    let output =
        evaluate_from_candidate_log_scores(&primitive, &raw_log_scores, temperature)
            .map_err(serve_err)?;

    match output {
        DecisionOutput::Choice(d) => Ok(DecisionScoreInfo {
            best_index: d.best_index as u32,
            probabilities: d.probabilities,
            confidence: d.confidence,
            margin: d.margin,
            entropy: d.entropy,
            normalized_entropy: d.normalized_entropy,
            expected_score: None,
        }),
        DecisionOutput::OrdinalScore(d) => Ok(DecisionScoreInfo {
            best_index: d.best_index as u32,
            probabilities: d.level_probabilities,
            confidence: d.confidence,
            margin: d.margin,
            entropy: d.entropy,
            normalized_entropy: d.normalized_entropy,
            expected_score: Some(d.expected_score),
        }),
        DecisionOutput::Binary(d) => Ok(DecisionScoreInfo {
            best_index: if d.verdict { 0 } else { 1 },
            probabilities: d.probabilities,
            confidence: d.confidence,
            margin: d.margin,
            entropy: d.entropy,
            normalized_entropy: d.normalized_entropy,
            expected_score: None,
        }),
    }
}

/// Computes multi-class ECE, MCE, Brier score, NLL, accuracy, and mean confidence from flat
/// `[numSamples, numClasses]` probabilities.
#[napi(js_name = "serveComputeCalibrationMetrics")]
pub fn serve_compute_calibration_metrics(
    probs_flat: Vec<f64>,
    num_samples: u32,
    num_classes: u32,
    targets: Vec<u32>,
    num_bins: u32,
) -> Result<CalibrationMetricsInfo> {
    let probs_batch =
        reshape_flat_rows(&probs_flat, num_samples, num_classes, "probsFlat")?;
    let targets_usize: Vec<usize> = targets.into_iter().map(|t| t as usize).collect();
    let metrics = compute_calibration_metrics(&probs_batch, &targets_usize, num_bins as usize)
        .map_err(serve_err)?;
    Ok(CalibrationMetricsInfo {
        sample_count: metrics.sample_count as u32,
        accuracy: metrics.accuracy,
        mean_confidence: metrics.mean_confidence,
        ece: metrics.ece,
        mce: metrics.mce,
        brier_score: metrics.brier_score,
        nll: metrics.nll,
    })
}

/// Fits the NLL-optimal positive scalar temperature `T > 0` via damped Newton-Raphson with
/// Armijo backtracking on flat `[numSamples, numClasses]` logits.
#[napi(js_name = "serveFitTemperatureNewton")]
pub fn serve_fit_temperature_newton(
    logits_flat: Vec<f64>,
    num_samples: u32,
    num_classes: u32,
    targets: Vec<u32>,
    max_iters: Option<u32>,
) -> Result<f64> {
    let logits_batch =
        reshape_flat_rows(&logits_flat, num_samples, num_classes, "logitsFlat")?;
    let targets_usize: Vec<usize> = targets.into_iter().map(|t| t as usize).collect();
    let scaler = TemperatureScaler::fit_from_logits(
        &logits_batch,
        &targets_usize,
        max_iters.unwrap_or(50) as usize,
    )
    .map_err(serve_err)?;
    Ok(scaler.temperature)
}

/// Evaluates the System-1 fast-accept vs System-2 escalation gate over a calibrated candidate
/// probability vector `probs`.
#[napi(js_name = "serveEvaluateEscalationGate")]
pub fn serve_evaluate_escalation_gate(
    probs: Vec<f64>,
    min_confidence: f64,
    min_margin: f64,
    max_normalized_entropy: f64,
) -> Result<EscalationGateResult> {
    if probs.is_empty() {
        return Err(Error::new(
            Status::InvalidArg,
            "probs must be non-empty",
        ));
    }
    let mut sum = 0.0_f64;
    for &p in &probs {
        if !p.is_finite() || p < 0.0 || p > 1.0 + 1e-6 {
            return Err(Error::new(
                Status::InvalidArg,
                "probs must be finite values in [0, 1]",
            ));
        }
        sum += p;
    }
    if (sum - 1.0).abs() > 1e-3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("probs must sum to 1.0, got {sum}"),
        ));
    }

    let mut best_index = 0usize;
    let mut best_prob = probs[0];
    for (idx, &p) in probs.iter().enumerate().skip(1) {
        if p > best_prob {
            best_prob = p;
            best_index = idx;
        }
    }
    let margin = if probs.len() == 1 {
        1.0
    } else {
        let mut second_prob = 0.0_f64;
        for (idx, &p) in probs.iter().enumerate() {
            if idx != best_index && p > second_prob {
                second_prob = p;
            }
        }
        (best_prob - second_prob).max(0.0)
    };
    let mut entropy = 0.0_f64;
    for &p in &probs {
        if p > 0.0 {
            entropy -= p * p.ln();
        }
    }
    if entropy < 0.0 {
        entropy = 0.0;
    }
    let normalized_entropy = if probs.len() <= 1 {
        0.0
    } else {
        (entropy / (probs.len() as f64).ln()).clamp(0.0, 1.0)
    };

    let labels: Vec<String> = (0..probs.len()).map(|i| i.to_string()).collect();
    let best_label = labels[best_index].clone();
    let output = DecisionOutput::Choice(ChoiceDecision {
        labels,
        best_index,
        best_label,
        probabilities: probs,
        confidence: best_prob,
        margin,
        entropy,
        normalized_entropy,
    });

    let policy = EscalationPolicy {
        min_confidence,
        min_margin,
        max_normalized_entropy,
        max_ordinal_std: None,
    };
    policy.validate().map_err(serve_err)?;

    match policy.evaluate(&output) {
        EscalationDecision::FastAccept {
            confidence,
            margin,
            normalized_entropy,
        } => Ok(EscalationGateResult {
            fast_accepted: true,
            reasons: Vec::new(),
            confidence,
            margin,
            normalized_entropy,
        }),
        EscalationDecision::EscalateSystem2 {
            reasons,
            confidence,
            margin,
            normalized_entropy,
        } => Ok(EscalationGateResult {
            fast_accepted: false,
            reasons: reasons
                .into_iter()
                .map(|r| escalation_reason_name(r).to_string())
                .collect(),
            confidence,
            margin,
            normalized_entropy,
        }),
    }
}
