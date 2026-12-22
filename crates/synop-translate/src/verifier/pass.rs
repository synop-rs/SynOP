use std::collections::{BTreeMap, BTreeSet};

use synop_inspect::{InspectReport, SeverityLevel};

use crate::ir::{
    GraphOp, LayerKind, RewriteRecord, SynopCanonicalModel, TranslateError, TranslateResult,
};

use super::hyperparams::{purify_inplace_op, validate_layer_hyperparams};

/// Structured certification report returned by [`DialectVerifier::purify_and_verify`].
#[derive(Debug, Clone)]
pub struct VerificationReport {
    pub passed: bool,
    pub known_op_count: usize,
    pub custom_op_count: usize,
    pub coverage_pct: f64,
    pub rewrites_applied: usize,
    pub inspect_report: InspectReport,
}

impl VerificationReport {
    /// Number of `SeverityLevel::Critical` findings recorded during verification.
    pub fn critical_count(&self) -> usize {
        self.inspect_report
            .count_by_severity(SeverityLevel::Critical)
    }

    /// Number of `SeverityLevel::Warn` findings recorded during verification.
    pub fn warn_count(&self) -> usize {
        self.inspect_report.count_by_severity(SeverityLevel::Warn)
    }

    /// Number of `SeverityLevel::Info` findings recorded during verification.
    pub fn info_count(&self) -> usize {
        self.inspect_report.count_by_severity(SeverityLevel::Info)
    }
}

/// Canonical IR verifier and automatic functional-SSA purifier.
#[derive(Debug, Clone, Copy, Default)]
pub struct DialectVerifier;

impl DialectVerifier {
    /// Creates a new `DialectVerifier` instance.
    pub fn new() -> Self {
        Self
    }

    /// Instance convenience wrapper around [`Self::purify_and_verify`].
    pub fn verify(&self, model: &mut SynopCanonicalModel) -> TranslateResult<VerificationReport> {
        Self::purify_and_verify(model)
    }

    /// Purifies impure ops and verifies all canonical SSA, hyperparameter, MaskSafe,
    /// parameter-tying, and custom-op coverage invariants on `model`.
    pub fn purify_and_verify(
        model: &mut SynopCanonicalModel,
    ) -> TranslateResult<VerificationReport> {
        let mut inspect_report = InspectReport::new(0);
        let mut rewrites_applied: usize = 0;

        // --------------------------------------------------------------------
        // Pass 1 & 2: Auto-purify in-place ops and lift stateful RNG keys
        // --------------------------------------------------------------------
        for (idx, node) in model.nodes.iter_mut().enumerate() {
            let path_id = idx as u32;
            match &mut node.op {
                GraphOp::InPlaceFlagged { original_op } => {
                    let orig = original_op.clone();
                    if let Some((pure_op, pure_label)) = purify_inplace_op(&orig) {
                        node.op = pure_op;
                        let detail = format!(
                            "purified in-place op `{orig}` on node `{}` to pure SSA `{pure_label}`",
                            node.id
                        );
                        model.rewrites.push(RewriteRecord {
                            kind: "inplace_to_ssa".to_owned(),
                            location: format!("node:{}", node.id),
                            detail: detail.clone(),
                        });
                        inspect_report.push_finding(
                            SeverityLevel::Info,
                            "inplace_to_ssa",
                            path_id,
                            detail,
                        );
                        rewrites_applied += 1;
                    } else {
                        inspect_report.push_finding(
                            SeverityLevel::Critical,
                            "inplace_unpurifiable",
                            path_id,
                            format!(
                                "node `{}` contains unpurifiable in-place op `{orig}`",
                                node.id
                            ),
                        );
                    }
                }
                GraphOp::RandomNormal { prng_key, shape } => {
                    if prng_key.trim().is_empty() {
                        let lifted_key = format!("synop_philox_key_{idx}");
                        *prng_key = lifted_key.clone();
                        let detail = format!(
                            "lifted stateful RNG on node `{}` to deterministic Philox key `{lifted_key}`",
                            node.id
                        );
                        model.rewrites.push(RewriteRecord {
                            kind: "stateful_rng_to_philox".to_owned(),
                            location: format!("node:{}", node.id),
                            detail: detail.clone(),
                        });
                        inspect_report.push_finding(
                            SeverityLevel::Info,
                            "stateful_rng_to_philox",
                            path_id,
                            detail,
                        );
                        rewrites_applied += 1;
                    }
                    if shape.iter().any(|&d| d == 0 || d < -1) {
                        inspect_report.push_finding(
                            SeverityLevel::Critical,
                            "invalid_op_attr",
                            path_id,
                            format!(
                                "RandomNormal node `{}` has invalid shape `{shape:?}` (dims must be > 0 or -1)",
                                node.id
                            ),
                        );
                    }
                }
                GraphOp::Scale { factor } => {
                    if !factor.is_finite() {
                        inspect_report.push_finding(
                            SeverityLevel::Critical,
                            "invalid_op_attr",
                            path_id,
                            format!(
                                "Scale node `{}` has non-finite scale factor `{factor}`",
                                node.id
                            ),
                        );
                    }
                }
                _ => {}
            }
        }

        // --------------------------------------------------------------------
        // Pass 3a & 4 & 7a: Validate layers (uniqueness, hyperparams, custom)
        // --------------------------------------------------------------------
        let mut declared_layers: BTreeSet<String> = BTreeSet::new();
        let mut known_op_count: usize = 0;
        let mut custom_op_count: usize = 0;

        for (idx, layer) in model.layers.iter().enumerate() {
            let path_id = idx as u32;
            if layer.name.trim().is_empty() {
                inspect_report.push_finding(
                    SeverityLevel::Critical,
                    "layer_invalid_name",
                    path_id,
                    format!("layer at index {idx} has an empty name"),
                );
            } else if !declared_layers.insert(layer.name.clone()) {
                inspect_report.push_finding(
                    SeverityLevel::Critical,
                    "layer_duplicate_name",
                    path_id,
                    format!("duplicate layer name `{}`", layer.name),
                );
            }

            if let LayerKind::Custom { op_name, .. } = &layer.kind {
                custom_op_count += 1;
                inspect_report.push_finding(
                    SeverityLevel::Warn,
                    "custom_layer",
                    path_id,
                    format!(
                        "layer `{}` uses unstandardized custom op `{op_name}`; manual lowering or plugin verification required",
                        layer.name
                    ),
                );
            } else {
                known_op_count += 1;
                validate_layer_hyperparams(&layer.name, &layer.kind, path_id, &mut inspect_report);
            }
        }

        // --------------------------------------------------------------------
        // Pass 3b, 5, 7b: Acyclic SSA validation, CallLayer resolution,
        // MaskSafe propagation, and node-level custom op coverage
        // --------------------------------------------------------------------
        let mut defined_values: BTreeSet<String> = BTreeSet::new();
        let mut mask_safe_map: BTreeMap<String, bool> = BTreeMap::new();

        for (idx, input_port) in model.inputs.iter().enumerate() {
            let path_id = idx as u32;
            if input_port.name.trim().is_empty() {
                inspect_report.push_finding(
                    SeverityLevel::Critical,
                    "ssa_invalid_input",
                    path_id,
                    format!("model input port at index {idx} has an empty name"),
                );
            } else if !defined_values.insert(input_port.name.clone()) {
                inspect_report.push_finding(
                    SeverityLevel::Critical,
                    "ssa_duplicate_input",
                    path_id,
                    format!("duplicate model input port `{}`", input_port.name),
                );
            } else {
                mask_safe_map.insert(input_port.name.clone(), false);
            }
        }

        for (idx, node) in model.nodes.iter_mut().enumerate() {
            let path_id = idx as u32;

            // Check node ID validity & uniqueness (before adding to defined_values so
            // self-referential inputs are also caught as dangling / cyclic).
            if node.id.trim().is_empty() {
                inspect_report.push_finding(
                    SeverityLevel::Critical,
                    "ssa_invalid_node_id",
                    path_id,
                    format!("SSA node at index {idx} has an empty id"),
                );
            } else if defined_values.contains(&node.id) {
                inspect_report.push_finding(
                    SeverityLevel::Critical,
                    "ssa_duplicate_node_id",
                    path_id,
                    format!(
                        "duplicate SSA value id `{}` (already defined as an input port or earlier node)",
                        node.id
                    ),
                );
            }

            // Def-before-use acyclic SSA check: every input must already be defined.
            for inp in &node.inputs {
                if !defined_values.contains(inp) {
                    inspect_report.push_finding(
                        SeverityLevel::Critical,
                        "ssa_dangling_ref",
                        path_id,
                        format!(
                            "node `{}` references undefined or cyclic SSA input `{inp}`",
                            node.id
                        ),
                    );
                }
            }

            // Op classification & CallLayer resolution
            match &node.op {
                GraphOp::CallLayer { layer_name } => {
                    known_op_count += 1;
                    if !declared_layers.contains(layer_name) {
                        inspect_report.push_finding(
                            SeverityLevel::Critical,
                            "layer_unresolved",
                            path_id,
                            format!(
                                "node `{}` calls undeclared layer `{layer_name}`",
                                node.id
                            ),
                        );
                    }
                }
                GraphOp::CustomOp { name, .. } => {
                    custom_op_count += 1;
                    inspect_report.push_finding(
                        SeverityLevel::Warn,
                        "custom_op",
                        path_id,
                        format!(
                            "node `{}` invokes custom graph op `{name}`; explicit lowering required",
                            node.id
                        ),
                    );
                }
                GraphOp::InPlaceFlagged { .. } => {
                    custom_op_count += 1;
                }
                _ => {
                    known_op_count += 1;
                }
            }

            // MaskSafe (-inf taint) propagation
            let any_input_masked = node
                .inputs
                .iter()
                .any(|inp| mask_safe_map.get(inp).copied().unwrap_or(false));

            let out_mask_safe = match &node.op {
                GraphOp::CausalMask => true,
                GraphOp::Add | GraphOp::Sub | GraphOp::ResidualAdd => any_input_masked,
                GraphOp::Softmax { .. } => {
                    if any_input_masked {
                        inspect_report.push_finding(
                            SeverityLevel::Info,
                            "mask_safe_purified",
                            path_id,
                            format!(
                                "Softmax node `{}` purified MaskSafe (-inf) logits back to finite probabilities",
                                node.id
                            ),
                        );
                    }
                    false
                }
                GraphOp::LogSoftmax { .. } => any_input_masked,
                GraphOp::Reshape { .. } | GraphOp::Transpose { .. } | GraphOp::Scale { .. } => {
                    any_input_masked
                }
                GraphOp::Mul | GraphOp::MatMul { .. } => {
                    if any_input_masked {
                        inspect_report.push_finding(
                            SeverityLevel::Warn,
                            "mask_safe_mul_hazard",
                            path_id,
                            format!(
                                "node `{}` multiplies an unpurified MaskSafe (-inf) tensor; risk of 0 * (-inf) = NaN",
                                node.id
                            ),
                        );
                    }
                    any_input_masked
                }
                GraphOp::RandomNormal { .. } => false,
                _ => any_input_masked,
            };

            node.mask_safe = out_mask_safe;
            if !node.id.trim().is_empty() {
                defined_values.insert(node.id.clone());
                mask_safe_map.insert(node.id.clone(), out_mask_safe);
            }
        }

        // --------------------------------------------------------------------
        // Pass 6: Synthesize canonical params if missing & verify `tied_to`
        // --------------------------------------------------------------------
        if model.params.is_empty() && !model.layers.is_empty() {
            model.synthesize_canonical_params();
        }

        let mut param_shapes: BTreeMap<String, Vec<i64>> = BTreeMap::new();
        for (idx, param) in model.params.iter().enumerate() {
            let path_id = idx as u32;
            if param.name.trim().is_empty() {
                inspect_report.push_finding(
                    SeverityLevel::Critical,
                    "param_invalid_name",
                    path_id,
                    format!("parameter at index {idx} has an empty name"),
                );
                continue;
            }
            if param.shape.is_empty() || param.shape.iter().any(|&d| d <= 0) {
                inspect_report.push_finding(
                    SeverityLevel::Critical,
                    "param_invalid_shape",
                    path_id,
                    format!(
                        "parameter `{}` has non-positive or empty shape `{:?}`",
                        param.name, param.shape
                    ),
                );
            }
            if param_shapes
                .insert(param.name.clone(), param.shape.clone())
                .is_some()
            {
                inspect_report.push_finding(
                    SeverityLevel::Critical,
                    "param_duplicate_name",
                    path_id,
                    format!("duplicate canonical parameter `{}`", param.name),
                );
            }
        }

        for (idx, param) in model.params.iter().enumerate() {
            let path_id = idx as u32;
            if let Some(target_name) = &param.tied_to {
                if target_name == &param.name {
                    inspect_report.push_finding(
                        SeverityLevel::Critical,
                        "param_tied_self",
                        path_id,
                        format!("parameter `{}` cannot be tied to itself", param.name),
                    );
                } else {
                    match param_shapes.get(target_name) {
                        None => {
                            inspect_report.push_finding(
                                SeverityLevel::Critical,
                                "param_tied_unresolved",
                                path_id,
                                format!(
                                    "parameter `{}` is tied to non-existent parameter `{target_name}`",
                                    param.name
                                ),
                            );
                        }
                        Some(target_shape) => {
                            if target_shape != &param.shape {
                                inspect_report.push_finding(
                                    SeverityLevel::Critical,
                                    "param_tied_shape_mismatch",
                                    path_id,
                                    format!(
                                        "parameter `{}` shape {:?} does not match tied target `{target_name}` shape {:?}",
                                        param.name, param.shape, target_shape
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }

        let total_ops = known_op_count + custom_op_count;
        let coverage_pct = if total_ops == 0 {
            100.0
        } else {
            (known_op_count as f64) * 100.0 / (total_ops as f64)
        };
        let passed = !inspect_report.has_critical();

        Ok(VerificationReport {
            passed,
            known_op_count,
            custom_op_count,
            coverage_pct,
            rewrites_applied,
            inspect_report,
        })
    }

    /// Convenience helper that runs [`Self::purify_and_verify`] and returns
    /// `Err(TranslateError::VerificationFailed)` if any `Critical` finding was emitted.
    pub fn require_verified(
        model: &mut SynopCanonicalModel,
    ) -> TranslateResult<VerificationReport> {
        let report = Self::purify_and_verify(model)?;
        if report.passed {
            Ok(report)
        } else {
            let summary = report
                .inspect_report
                .findings
                .iter()
                .filter(|f| f.severity == SeverityLevel::Critical)
                .map(|f| format!("[{}] {}", f.category, f.message))
                .collect::<Vec<_>>()
                .join("; ");
            Err(TranslateError::VerificationFailed(summary))
        }
    }
}
