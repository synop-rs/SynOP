use std::collections::BTreeMap;

use synop_dtype::{PhiloxRng, RngDomain};
use synop_inspect::{
    FiniteDiffMethod, GradCheckConfig, GradientChecker, InspectError, LayerNormInput, NormChecker,
};

use crate::ir::{LayerKind, SynopCanonicalModel, TranslateError, TranslateResult};

use super::exec::{execute_canonical_f32, execute_canonical_f64};
use super::init::{init_deterministic_params, sample_normal_f64};
use super::{EquivalenceReport, HubCertificationReport};

const ORACLE_INPUT_PROBE_TAG: u64 = 0x4F52_4143_4C45_494E;
const MAX_GRAD_CHECK_COORDS: usize = 64;

// ============================================================================
// Numerical Equivalence Verification
// ============================================================================

/// Verifies numerical equivalence between `source_out` and `target_out` using elementwise
/// `|s - t| <= atol + rtol * max(|s|, |t|)`, strict finiteness enforcement, and cosine similarity.
pub fn verify_numerical_equivalence(
    source_out: &[f32],
    target_out: &[f32],
    rtol: f64,
    atol: f64,
) -> TranslateResult<EquivalenceReport> {
    if !rtol.is_finite() || rtol < 0.0 {
        return Err(TranslateError::InvalidArgument(format!(
            "verify_numerical_equivalence requires finite rtol >= 0.0, got {rtol}"
        )));
    }
    if !atol.is_finite() || atol < 0.0 {
        return Err(TranslateError::InvalidArgument(format!(
            "verify_numerical_equivalence requires finite atol >= 0.0, got {atol}"
        )));
    }
    if source_out.len() != target_out.len() {
        return Err(TranslateError::WeightMismatch(format!(
            "verify_numerical_equivalence length mismatch: source={} vs target={}",
            source_out.len(),
            target_out.len()
        )));
    }
    if source_out.is_empty() {
        return Err(TranslateError::InvalidArgument(
            "verify_numerical_equivalence requires non-empty output slices".to_owned(),
        ));
    }

    let mut non_finite_count = 0usize;
    let mut max_abs_err = 0.0f64;
    let mut max_rel_err = 0.0f64;
    let mut all_close = true;
    let mut dot = 0.0f64;
    let mut norm_s_sq = 0.0f64;
    let mut norm_t_sq = 0.0f64;

    for (&s32, &t32) in source_out.iter().zip(target_out.iter()) {
        if !s32.is_finite() || !t32.is_finite() {
            non_finite_count += 1;
            all_close = false;
            continue;
        }
        let s = s32 as f64;
        let t = t32 as f64;
        let abs_err = (s - t).abs();
        let sa = s.abs();
        let ta = t.abs();
        let scale = if sa.total_cmp(&ta).is_gt() { sa } else { ta };
        let denom = if scale.total_cmp(&1e-12).is_gt() {
            scale
        } else {
            1e-12
        };
        let rel_err = if abs_err == 0.0 {
            0.0
        } else {
            abs_err / denom
        };

        if abs_err.total_cmp(&max_abs_err).is_gt() {
            max_abs_err = abs_err;
        }
        if rel_err.total_cmp(&max_rel_err).is_gt() {
            max_rel_err = rel_err;
        }

        let tol = atol + rtol * scale;
        if abs_err.total_cmp(&tol).is_gt() {
            all_close = false;
        }

        dot += s * t;
        norm_s_sq += s * s;
        norm_t_sq += t * t;
    }

    if non_finite_count > 0 {
        return Ok(EquivalenceReport {
            passed: false,
            num_elements: source_out.len(),
            max_abs_err: f64::INFINITY,
            max_rel_err: f64::INFINITY,
            cosine_similarity: 0.0,
            non_finite_count,
        });
    }

    let cosine_similarity = if norm_s_sq == 0.0 && norm_t_sq == 0.0 {
        1.0
    } else if norm_s_sq == 0.0 || norm_t_sq == 0.0 {
        0.0
    } else {
        let raw = dot / (norm_s_sq.sqrt() * norm_t_sq.sqrt());
        if raw.total_cmp(&1.0).is_gt() {
            1.0
        } else if raw.total_cmp(&-1.0).is_lt() {
            -1.0
        } else {
            raw
        }
    };

    Ok(EquivalenceReport {
        passed: all_close,
        num_elements: source_out.len(),
        max_abs_err,
        max_rel_err,
        cosine_similarity,
        non_finite_count: 0,
    })
}

// ============================================================================
// Multi-Batch Hub Certification (NormChecker + GradientChecker)
// ============================================================================

/// Certifies a canonical SynOP model across every batch size in `batch_dims` (e.g. `&[1, 2, 4]`),
/// checking:
/// 1. Multi-batch forward execution finiteness & L2 output stability (`execute_canonical_f32`),
/// 2. Parameter & activation norm health via `synop_inspect::NormChecker`,
/// 3. Richardson 4th-order vs Central 2nd-order finite-difference gradient consistency of
///    $L(x) = \sum y(x)^2$ on the live canonical oracle via `synop_inspect::GradientChecker`.
pub fn certify_model_hub(
    model: &SynopCanonicalModel,
    batch_dims: &[usize],
    seed: u64,
) -> TranslateResult<HubCertificationReport> {
    if batch_dims.is_empty() {
        return Err(TranslateError::InvalidArgument(
            "certify_model_hub requires at least one batch dimension".to_owned(),
        ));
    }
    for &b in batch_dims {
        if b == 0 {
            return Err(TranslateError::InvalidArgument(
                "certify_model_hub batch dimensions must all be > 0".to_owned(),
            ));
        }
    }

    let trailing_elems = infer_trailing_input_elems(model)?;
    let params = init_deterministic_params(model, seed);

    let mut all_finite = true;
    let mut dims_tested = Vec::with_capacity(batch_dims.len());
    let mut output_l2_by_dim = Vec::with_capacity(batch_dims.len());
    let mut last_output: Vec<f32> = Vec::new();
    let mut probe_batch = batch_dims[0];
    let mut probe_input_f64: Vec<f64> = Vec::new();

    let input_base_rng = PhiloxRng::from_seed(seed, RngDomain::TELEMETRY).fork(ORACLE_INPUT_PROBE_TAG);

    for (idx, &batch) in batch_dims.iter().enumerate() {
        let total_in = batch.checked_mul(trailing_elems).ok_or_else(|| {
            TranslateError::InvalidArgument(format!(
                "certify_model_hub input size overflow for batch={batch}, trailing={trailing_elems}"
            ))
        })?;
        let mut rng = input_base_rng.fork(batch as u64);
        let inp_f64 = sample_normal_f64(&mut rng, total_in, 0.5);
        let inp_f32: Vec<f32> = inp_f64.iter().map(|&v| v as f32).collect();

        let out = execute_canonical_f32(model, &params, &inp_f32, batch)?;
        let mut sum_sq = 0.0f64;
        for &v in &out {
            if !v.is_finite() {
                all_finite = false;
            } else {
                let vf = v as f64;
                sum_sq += vf * vf;
            }
        }
        let l2 = sum_sq.sqrt();
        if !l2.is_finite() {
            all_finite = false;
        }
        dims_tested.push(batch);
        output_l2_by_dim.push((batch, l2));
        if idx == 0 {
            probe_batch = batch;
            probe_input_f64 = inp_f64;
        }
        last_output = out;
    }

    // 2. NormChecker over all canonical parameters & final output activations
    let mut param_shapes: BTreeMap<&str, Option<(usize, usize)>> = BTreeMap::new();
    for spec in &model.params {
        let mat_shape = if spec.shape.len() == 2 && spec.shape[0] > 0 && spec.shape[1] > 0 {
            Some((spec.shape[0] as usize, spec.shape[1] as usize))
        } else {
            None
        };
        param_shapes.insert(spec.name.as_str(), mat_shape);
    }

    let mut norm_inputs: Vec<LayerNormInput<'_>> = Vec::with_capacity(params.len().max(1));
    let param_count = params.len();
    for (idx, (name, data)) in params.iter().enumerate() {
        let mut entry = LayerNormInput::new(idx as u32, name.as_str(), data.as_slice());
        if let Some(Some((r, c))) = param_shapes.get(name.as_str()) {
            entry = entry.with_weight_shape(*r, *c);
        }
        if idx + 1 == param_count && !last_output.is_empty() {
            entry = entry.with_activations(last_output.as_slice());
        }
        norm_inputs.push(entry);
    }
    if norm_inputs.is_empty() && !last_output.is_empty() {
        norm_inputs.push(
            LayerNormInput::new(0, "oracle_output", last_output.as_slice())
                .with_activations(last_output.as_slice()),
        );
    }

    let mut norm_checker = NormChecker::default();
    let norm_report = norm_checker
        .observe_step(0, &norm_inputs, None)
        .map_err(|e| TranslateError::VerificationFailed(format!("NormChecker failed: {e}")))?;

    for lh in &norm_report.layers {
        if lh.weight_norms.has_non_finite() {
            all_finite = false;
        }
        if let Some(ref act) = lh.activation_norms {
            if act.has_non_finite() {
                all_finite = false;
            }
        }
    }
    let norm_has_critical = norm_report.inspect_report.has_critical();

    // 3. GradientChecker: Richardson 4th finite-diff vs Central 2nd consistency on L(x) = sum y(x)^2
    let active_coords = probe_input_f64.len().min(MAX_GRAD_CHECK_COORDS);
    let sub_x = &probe_input_f64[..active_coords];
    let base_tail = &probe_input_f64[active_coords..];

    let loss_fn = |x_sub: &[f64]| -> Result<f64, InspectError> {
        let mut full_x = Vec::with_capacity(x_sub.len() + base_tail.len());
        full_x.extend_from_slice(x_sub);
        full_x.extend_from_slice(base_tail);
        let y = execute_canonical_f64(model, &params, &full_x, probe_batch)
            .map_err(|e| InspectError::Compute(e.to_string()))?;
        let mut loss = 0.0f64;
        for &v in &y {
            loss += v * v;
        }
        Ok(loss)
    };

    let central_checker =
        GradientChecker::new(GradCheckConfig::for_method(FiniteDiffMethod::Central2nd));
    let central_grad = central_checker
        .numerical_scalar_grad(sub_x, &loss_fn)
        .map_err(|e| {
            TranslateError::VerificationFailed(format!("Central2nd gradient check failed: {e}"))
        })?;

    let richardson_checker =
        GradientChecker::new(GradCheckConfig::for_method(FiniteDiffMethod::Richardson4th));
    let grad_report = richardson_checker
        .check_scalar_grad(sub_x, &central_grad, &loss_fn)
        .map_err(|e| {
            TranslateError::VerificationFailed(format!("Richardson4th gradient check failed: {e}"))
        })?;

    if grad_report.non_finite_count > 0 {
        all_finite = false;
    }

    Ok(HubCertificationReport {
        model_name: model.name.clone(),
        dims_tested,
        all_finite,
        grad_check_passed: grad_report.passed,
        grad_max_rel_err: grad_report.max_rel_err,
        norm_has_critical,
        output_l2_by_dim,
    })
}

fn infer_trailing_input_elems(model: &SynopCanonicalModel) -> TranslateResult<usize> {
    if let Some(port) = model.inputs.first() {
        if port.shape.len() >= 2 && port.shape[1..].iter().all(|&d| d > 0) {
            let mut prod = 1usize;
            for &d in &port.shape[1..] {
                prod = prod.checked_mul(d as usize).ok_or_else(|| {
                    TranslateError::InvalidArgument(
                        "input port trailing dimensions overflow usize".to_owned(),
                    )
                })?;
            }
            return Ok(prod);
        }
        if port.shape.len() == 1 && port.shape[0] > 0 {
            return Ok(port.shape[0] as usize);
        }
    }
    if let Some(first_layer) = model.layers.first() {
        let inferred = match &first_layer.kind {
            LayerKind::Linear { in_features, .. } => Some(*in_features),
            LayerKind::RmsNorm { dim, .. } | LayerKind::LayerNorm { dim, .. } => Some(*dim),
            LayerKind::SwiGluMlp { hidden_size, .. } | LayerKind::GeluMlp { hidden_size, .. } => {
                Some(*hidden_size)
            }
            _ => None,
        };
        if let Some(d) = inferred.filter(|&d| d > 0) {
            return Ok(d);
        }
    }
    Err(TranslateError::InvalidArgument(
        "cannot infer input feature dimension from model inputs or first layer".to_owned(),
    ))
}
