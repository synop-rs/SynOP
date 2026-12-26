//! Layer 5 Calibrated Decision, Temperature Scaling & Escalation Gate PyO3 bindings
//! (`synop._core.serve`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_serve::{
    ChoiceDecision, DecisionOutput, DecisionPrimitive, EscalationDecision, EscalationPolicy,
    EscalationReason, TemperatureScaler, compute_calibration_metrics as rust_compute_calibration_metrics,
    evaluate_from_candidate_log_scores,
};

use super::serve_err;

fn escalation_reason_name(reason: &EscalationReason) -> &'static str {
    match reason {
        EscalationReason::LowConfidence { .. } => "low_confidence",
        EscalationReason::NarrowMargin { .. } => "narrow_margin",
        EscalationReason::HighEntropy { .. } => "high_entropy",
        EscalationReason::HighOrdinalDispersion { .. } => "high_ordinal_dispersion",
    }
}

#[pyfunction]
#[pyo3(signature = (raw_log_scores, temperature=1.0, ordinal_levels=None))]
pub(super) fn score_decision_candidates<'py>(
    py: Python<'py>,
    raw_log_scores: Vec<f64>,
    temperature: f64,
    ordinal_levels: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let primitive = match ordinal_levels {
        Some(levels) => {
            let k = levels.len();
            DecisionPrimitive::OrdinalScore {
                levels,
                labels: (0..k).map(|i| format!("level_{i}")).collect(),
                candidate_tokens: (0..k).map(|i| vec![i as u32]).collect(),
            }
        }
        None => {
            let k = raw_log_scores.len();
            DecisionPrimitive::Choice {
                labels: (0..k).map(|i| format!("candidate_{i}")).collect(),
                candidate_tokens: (0..k).map(|i| vec![i as u32]).collect(),
            }
        }
    };

    let output = evaluate_from_candidate_log_scores(&primitive, &raw_log_scores, temperature)
        .map_err(serve_err)?;

    let d = PyDict::new(py);
    match output {
        DecisionOutput::Choice(c) => {
            d.set_item("kind", "choice")?;
            d.set_item("probabilities", c.probabilities)?;
            d.set_item("best_index", c.best_index)?;
            d.set_item("confidence", c.confidence)?;
            d.set_item("margin", c.margin)?;
            d.set_item("entropy", c.entropy)?;
            d.set_item("normalized_entropy", c.normalized_entropy)?;
            d.set_item("temperature", temperature)?;
        }
        DecisionOutput::OrdinalScore(o) => {
            d.set_item("kind", "ordinal_score")?;
            d.set_item("probabilities", o.level_probabilities)?;
            d.set_item("best_index", o.best_index)?;
            d.set_item("confidence", o.confidence)?;
            d.set_item("margin", o.margin)?;
            d.set_item("entropy", o.entropy)?;
            d.set_item("normalized_entropy", o.normalized_entropy)?;
            d.set_item("temperature", temperature)?;
            d.set_item("levels", o.levels)?;
            d.set_item("best_level", o.best_level)?;
            d.set_item("expected_score", o.expected_score)?;
            d.set_item("score_variance", o.score_variance)?;
            d.set_item("score_std", o.score_std)?;
        }
        DecisionOutput::Binary(b) => {
            d.set_item("kind", "binary")?;
            d.set_item("probabilities", b.probabilities)?;
            d.set_item("best_index", usize::from(!b.verdict))?;
            d.set_item("confidence", b.confidence)?;
            d.set_item("margin", b.margin)?;
            d.set_item("entropy", b.entropy)?;
            d.set_item("normalized_entropy", b.normalized_entropy)?;
            d.set_item("temperature", temperature)?;
        }
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (probs_batch, targets, num_bins=15))]
pub(super) fn compute_calibration_metrics<'py>(
    py: Python<'py>,
    probs_batch: Vec<Vec<f64>>,
    targets: Vec<usize>,
    num_bins: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let m = rust_compute_calibration_metrics(&probs_batch, &targets, num_bins).map_err(serve_err)?;
    let d = PyDict::new(py);
    d.set_item("sample_count", m.sample_count)?;
    d.set_item("accuracy", m.accuracy)?;
    d.set_item("mean_confidence", m.mean_confidence)?;
    d.set_item("ece", m.ece)?;
    d.set_item("mce", m.mce)?;
    d.set_item("brier_score", m.brier_score)?;
    d.set_item("nll", m.nll)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (logits_batch, targets, max_iters=50))]
pub(super) fn fit_temperature_newton(
    logits_batch: Vec<Vec<f64>>,
    targets: Vec<usize>,
    max_iters: usize,
) -> PyResult<f64> {
    let scaler =
        TemperatureScaler::fit_from_logits(&logits_batch, &targets, max_iters).map_err(serve_err)?;
    Ok(scaler.temperature)
}

#[pyfunction]
#[pyo3(signature = (probs, min_confidence=0.70, min_margin=0.15, max_normalized_entropy=0.65))]
pub(super) fn evaluate_escalation_gate<'py>(
    py: Python<'py>,
    probs: Vec<f64>,
    min_confidence: f64,
    min_margin: f64,
    max_normalized_entropy: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let policy = EscalationPolicy {
        min_confidence,
        min_margin,
        max_normalized_entropy,
        max_ordinal_std: None,
    };
    policy.validate().map_err(serve_err)?;

    if probs.is_empty() {
        return Err(PyValueError::new_err("probs must be non-empty"));
    }
    let mut sum = 0.0_f64;
    for &p in &probs {
        if !p.is_finite() || p < 0.0 || p > 1.0 + 1e-6 {
            return Err(PyValueError::new_err(
                "probabilities must be finite and in [0.0, 1.0]",
            ));
        }
        sum += p;
    }
    if (sum - 1.0).abs() > 1e-3 {
        return Err(PyValueError::new_err("probabilities must sum to 1.0"));
    }

    let decision_output = if probs.len() == 1 {
        DecisionOutput::Choice(ChoiceDecision {
            labels: vec!["candidate_0".to_owned()],
            best_index: 0,
            best_label: "candidate_0".to_owned(),
            probabilities: vec![1.0],
            confidence: 1.0,
            margin: 1.0,
            entropy: 0.0,
            normalized_entropy: 0.0,
        })
    } else {
        let k = probs.len();
        let primitive = DecisionPrimitive::Choice {
            labels: (0..k).map(|i| format!("candidate_{i}")).collect(),
            candidate_tokens: (0..k).map(|i| vec![i as u32]).collect(),
        };
        let log_probs: Vec<f64> = probs
            .iter()
            .map(|&p| if p > 0.0 { p.ln() } else { f64::NEG_INFINITY })
            .collect();
        evaluate_from_candidate_log_scores(&primitive, &log_probs, 1.0).map_err(serve_err)?
    };

    let verdict = policy.evaluate(&decision_output);
    let d = PyDict::new(py);
    match verdict {
        EscalationDecision::FastAccept {
            confidence,
            margin,
            normalized_entropy,
        } => {
            d.set_item("fast_accepted", true)?;
            d.set_item("reasons", Vec::<&str>::new())?;
            d.set_item("confidence", confidence)?;
            d.set_item("margin", margin)?;
            d.set_item("normalized_entropy", normalized_entropy)?;
        }
        EscalationDecision::EscalateSystem2 {
            reasons,
            confidence,
            margin,
            normalized_entropy,
        } => {
            let names: Vec<&'static str> = reasons.iter().map(escalation_reason_name).collect();
            d.set_item("fast_accepted", false)?;
            d.set_item("reasons", names)?;
            d.set_item("confidence", confidence)?;
            d.set_item("margin", margin)?;
            d.set_item("normalized_entropy", normalized_entropy)?;
        }
    }
    Ok(d)
}
