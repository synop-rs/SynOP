//! SynOP Hub Dialect Verifier & Functional SSA Purifier (`DialectVerifier`).
//!
//! Enforces strict canonical invariants across all frameworks orbiting the SynOP hub:
//! 1. Auto-purifies `GraphOp::InPlaceFlagged` mutations into pure functional SSA ops.
//! 2. Auto-lifts empty/stateful `GraphOp::RandomNormal` PRNG keys into deterministic Philox keys.
//! 3. Validates acyclic SSA def-before-use, unique layer/node/input IDs, and `CallLayer` resolution.
//! 4. Validates all layer hyperparameters (`dim > 0`, finite `eps > 0`, GQA divisibility, dropout `0 <= p < 1`, etc.).
//! 5. Tracks `MaskSafe` (`-inf`) taint propagation and Softmax purification across graph nodes.
//! 6. Synthesizes canonical parameter specs when absent and validates every `ParamSpec::tied_to` target.
//! 7. Surfaces every `Custom` layer/op explicitly as `SeverityLevel::Warn` and reports op coverage.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()`/`.expect()` in production paths.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use synop_inspect::{InspectReport, SeverityLevel};

use crate::ir::{
    GraphOp, LayerKind, RewriteRecord, SynopCanonicalModel, TranslateError, TranslateResult,
};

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

/// Maps flagged in-place mutations (e.g. PyTorch `add_`, `relu_`, `+=`) to pure functional SSA ops.
fn purify_inplace_op(original_op: &str) -> Option<(GraphOp, &'static str)> {
    let trimmed = original_op.trim();
    let tail = trimmed.rsplit('.').next().unwrap_or(trimmed);
    let lowered = tail.to_ascii_lowercase();
    match lowered.as_str() {
        "add_" | "+=" => Some((GraphOp::Add, "Add")),
        "sub_" | "-=" => Some((GraphOp::Sub, "Sub")),
        "mul_" | "*=" => Some((GraphOp::Mul, "Mul")),
        "relu_" => Some((GraphOp::Relu, "Relu")),
        "silu_" => Some((GraphOp::Silu, "Silu")),
        "gelu_" => Some((GraphOp::Gelu, "Gelu")),
        "tanh_" => Some((GraphOp::Tanh, "Tanh")),
        "sigmoid_" => Some((GraphOp::Sigmoid, "Sigmoid")),
        _ => None,
    }
}

/// Validates mathematical and structural invariants for every canonical `LayerKind`.
fn validate_layer_hyperparams(
    name: &str,
    kind: &LayerKind,
    path_id: u32,
    report: &mut InspectReport,
) {
    match kind {
        LayerKind::Linear {
            in_features,
            out_features,
            ..
        } => {
            if *in_features == 0 || *out_features == 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "Linear layer `{name}` requires in_features > 0 and out_features > 0 (got {in_features}, {out_features})"
                    ),
                );
            }
        }
        LayerKind::Embedding {
            vocab_size,
            embed_dim,
        } => {
            if *vocab_size == 0 || *embed_dim == 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "Embedding layer `{name}` requires vocab_size > 0 and embed_dim > 0 (got {vocab_size}, {embed_dim})"
                    ),
                );
            }
        }
        LayerKind::RmsNorm { dim, eps } => {
            if *dim == 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!("RmsNorm layer `{name}` requires dim > 0"),
                );
            }
            if !eps.is_finite() || *eps <= 0.0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!("RmsNorm layer `{name}` requires finite eps > 0 (got {eps})"),
                );
            }
        }
        LayerKind::LayerNorm { dim, eps, .. } => {
            if *dim == 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!("LayerNorm layer `{name}` requires dim > 0"),
                );
            }
            if !eps.is_finite() || *eps <= 0.0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!("LayerNorm layer `{name}` requires finite eps > 0 (got {eps})"),
                );
            }
        }
        LayerKind::GroupNorm {
            num_groups,
            num_channels,
            eps,
        } => {
            if *num_groups == 0 || *num_channels == 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "GroupNorm layer `{name}` requires num_groups > 0 and num_channels > 0 (got {num_groups}, {num_channels})"
                    ),
                );
            } else if num_channels % num_groups != 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "GroupNorm layer `{name}` requires num_channels ({num_channels}) divisible by num_groups ({num_groups})"
                    ),
                );
            }
            if !eps.is_finite() || *eps <= 0.0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!("GroupNorm layer `{name}` requires finite eps > 0 (got {eps})"),
                );
            }
        }
        LayerKind::Conv2d {
            in_channels,
            out_channels,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            ..
        } => {
            if *in_channels == 0
                || *out_channels == 0
                || *kernel_h == 0
                || *kernel_w == 0
                || *stride_h == 0
                || *stride_w == 0
            {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "Conv2d layer `{name}` requires positive channels, kernel, and stride (got in={in_channels}, out={out_channels}, k=({kernel_h},{kernel_w}), s=({stride_h},{stride_w}))"
                    ),
                );
            }
        }
        LayerKind::MultiHeadAttention {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            ..
        } => {
            if *hidden_size == 0 || *num_heads == 0 || *num_kv_heads == 0 || *head_dim == 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "MultiHeadAttention layer `{name}` requires positive hidden_size/num_heads/num_kv_heads/head_dim"
                    ),
                );
            } else if num_heads % num_kv_heads != 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "MultiHeadAttention layer `{name}` requires num_heads ({num_heads}) divisible by num_kv_heads ({num_kv_heads})"
                    ),
                );
            }
            if !rope_theta.is_finite() || *rope_theta < 0.0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "MultiHeadAttention layer `{name}` requires finite rope_theta >= 0 (got {rope_theta})"
                    ),
                );
            }
        }
        LayerKind::MlaAttention {
            hidden_size,
            num_heads,
            kv_lora_rank,
            q_lora_rank,
            rope_head_dim,
        } => {
            if *hidden_size == 0
                || *num_heads == 0
                || *kv_lora_rank == 0
                || *q_lora_rank == 0
                || *rope_head_dim == 0
            {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "MlaAttention layer `{name}` requires all dimensions/ranks > 0 (got hidden={hidden_size}, heads={num_heads}, kv_lora={kv_lora_rank}, q_lora={q_lora_rank}, rope_dim={rope_head_dim})"
                    ),
                );
            }
        }
        LayerKind::SwiGluMlp {
            hidden_size,
            intermediate_size,
            ..
        } => {
            if *hidden_size == 0 || *intermediate_size == 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "SwiGluMlp layer `{name}` requires hidden_size > 0 and intermediate_size > 0"
                    ),
                );
            }
        }
        LayerKind::GeluMlp {
            hidden_size,
            intermediate_size,
            ..
        } => {
            if *hidden_size == 0 || *intermediate_size == 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "GeluMlp layer `{name}` requires hidden_size > 0 and intermediate_size > 0"
                    ),
                );
            }
        }
        LayerKind::MoeBlock {
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
        } => {
            if *hidden_size == 0
                || *intermediate_size == 0
                || *num_experts == 0
                || *top_k == 0
                || *top_k > *num_experts
            {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "MoeBlock layer `{name}` requires positive dims/experts and 1 <= top_k <= num_experts (got hidden={hidden_size}, inter={intermediate_size}, experts={num_experts}, top_k={top_k})"
                    ),
                );
            }
        }
        LayerKind::SsmMamba {
            hidden_size,
            state_size,
            conv_kernel,
        } => {
            if *hidden_size == 0 || *state_size == 0 || *conv_kernel == 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "SsmMamba layer `{name}` requires hidden_size > 0, state_size > 0, conv_kernel > 0"
                    ),
                );
            }
        }
        LayerKind::TransformerBlock {
            hidden_size,
            num_heads,
            num_kv_heads,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            ..
        } => {
            if *hidden_size == 0
                || *num_heads == 0
                || *num_kv_heads == 0
                || *intermediate_size == 0
            {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "TransformerBlock layer `{name}` requires positive hidden_size/num_heads/num_kv_heads/intermediate_size"
                    ),
                );
            } else if num_heads % num_kv_heads != 0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "TransformerBlock layer `{name}` requires num_heads ({num_heads}) divisible by num_kv_heads ({num_kv_heads})"
                    ),
                );
            }
            if !rms_norm_eps.is_finite() || *rms_norm_eps <= 0.0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "TransformerBlock layer `{name}` requires finite rms_norm_eps > 0 (got {rms_norm_eps})"
                    ),
                );
            }
            if !rope_theta.is_finite() || *rope_theta < 0.0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!(
                        "TransformerBlock layer `{name}` requires finite rope_theta >= 0 (got {rope_theta})"
                    ),
                );
            }
        }
        LayerKind::Dropout { p } => {
            if !p.is_finite() || *p < 0.0 || *p >= 1.0 {
                report.push_finding(
                    SeverityLevel::Critical,
                    "layer_hyperparam",
                    path_id,
                    format!("Dropout layer `{name}` requires finite 0.0 <= p < 1.0 (got {p})"),
                );
            }
        }
        LayerKind::Custom { .. } => {}
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::ir::{
        CanonicalDType, FrameworkDialect, IrNode, ParamRole, ParamSpec, TensorLayout,
    };

    fn minimal_linear_model() -> SynopCanonicalModel {
        let mut m = SynopCanonicalModel::new("TinyMlp", FrameworkDialect::PyTorch, "mlp");
        m.add_input("x", vec![1, 16], CanonicalDType::F32);
        m.add_layer(
            "fc1",
            LayerKind::Linear {
                in_features: 16,
                out_features: 32,
                bias: true,
            },
        );
        m.add_node(IrNode::new(
            "h1",
            GraphOp::CallLayer {
                layer_name: "fc1".to_owned(),
            },
            vec!["x".to_owned()],
        ));
        m.add_output("h1", vec![1, 32], CanonicalDType::F32);
        m
    }

    #[test]
    fn test_inplace_purification_all_variants() {
        let mut m = SynopCanonicalModel::new("InPlaceNet", FrameworkDialect::PyTorch, "custom");
        m.add_input("x", vec![1, 8], CanonicalDType::F32);
        m.add_input("y", vec![1, 8], CanonicalDType::F32);

        let cases = [
            ("n_add", "add_", vec!["x", "y"], GraphOp::Add),
            ("n_sub", "sub_", vec!["n_add", "y"], GraphOp::Sub),
            ("n_mul", "mul_", vec!["n_sub", "y"], GraphOp::Mul),
            ("n_relu", "relu_", vec!["n_mul"], GraphOp::Relu),
            ("n_silu", "silu_", vec!["n_relu"], GraphOp::Silu),
            ("n_gelu", "gelu_", vec!["n_silu"], GraphOp::Gelu),
            ("n_tanh", "tanh_", vec!["n_gelu"], GraphOp::Tanh),
            ("n_sig", "sigmoid_", vec!["n_tanh"], GraphOp::Sigmoid),
        ];

        for (id, orig, inps, _) in &cases {
            m.add_node(IrNode::new(
                *id,
                GraphOp::InPlaceFlagged {
                    original_op: (*orig).to_owned(),
                },
                inps.iter().map(|s| (*s).to_owned()).collect(),
            ));
        }

        let report = DialectVerifier::purify_and_verify(&mut m).expect("verify ok");
        assert!(report.passed);
        assert_eq!(report.rewrites_applied, 8);
        assert_eq!(m.rewrites.len(), 8);
        assert!(m.rewrites.iter().all(|r| r.kind == "inplace_to_ssa"));
        assert_eq!(report.info_count(), 8);
        assert_eq!(report.custom_op_count, 0);
        assert!((report.coverage_pct - 100.0).abs() < 1e-9);

        for (idx, (_, _, _, expected_op)) in cases.iter().enumerate() {
            assert_eq!(&m.nodes[idx].op, expected_op);
        }
    }

    #[test]
    fn test_stateful_rng_lifting_to_philox() {
        let mut m = SynopCanonicalModel::new("RngNet", FrameworkDialect::PyTorch, "diffusion");
        m.add_input("x", vec![1, 16], CanonicalDType::F32);
        m.add_node(IrNode::new(
            "eps",
            GraphOp::RandomNormal {
                prng_key: String::new(),
                shape: vec![1, 16],
            },
            vec![],
        ));
        m.add_node(IrNode::new(
            "noisy",
            GraphOp::Add,
            vec!["x".to_owned(), "eps".to_owned()],
        ));

        let report = DialectVerifier::purify_and_verify(&mut m).expect("verify ok");
        assert!(report.passed);
        assert_eq!(report.rewrites_applied, 1);
        assert_eq!(m.rewrites.len(), 1);
        assert_eq!(m.rewrites[0].kind, "stateful_rng_to_philox");
        match &m.nodes[0].op {
            GraphOp::RandomNormal { prng_key, .. } => {
                assert_eq!(prng_key, "synop_philox_key_0");
            }
            other => panic!("expected RandomNormal, got {other:?}"),
        }

        // Calling a second time must be idempotent (0 new rewrites).
        let report2 = DialectVerifier::purify_and_verify(&mut m).expect("re-verify ok");
        assert!(report2.passed);
        assert_eq!(report2.rewrites_applied, 0);
    }

    #[test]
    fn test_dangling_ssa_reference_and_cycle_rejected() {
        let mut m = minimal_linear_model();
        m.add_node(IrNode::new(
            "bad_ref",
            GraphOp::Add,
            vec!["h1".to_owned(), "future_node".to_owned()],
        ));
        m.add_node(IrNode::new(
            "future_node",
            GraphOp::Relu,
            vec!["h1".to_owned()],
        ));

        let report = DialectVerifier::purify_and_verify(&mut m).expect("verify returns report");
        assert!(!report.passed);
        assert!(report.critical_count() >= 1);
        assert!(report
            .inspect_report
            .findings
            .iter()
            .any(|f| f.category == "ssa_dangling_ref" && f.severity == SeverityLevel::Critical));
    }

    #[test]
    fn test_duplicate_layer_and_unresolved_call_layer_rejected() {
        let mut m = minimal_linear_model();
        m.add_layer(
            "fc1",
            LayerKind::Linear {
                in_features: 32,
                out_features: 16,
                bias: false,
            },
        );
        m.add_node(IrNode::new(
            "h2",
            GraphOp::CallLayer {
                layer_name: "ghost_layer".to_owned(),
            },
            vec!["h1".to_owned()],
        ));

        let report = DialectVerifier::purify_and_verify(&mut m).expect("verify ok");
        assert!(!report.passed);
        assert!(report
            .inspect_report
            .findings
            .iter()
            .any(|f| f.category == "layer_duplicate_name"));
        assert!(report
            .inspect_report
            .findings
            .iter()
            .any(|f| f.category == "layer_unresolved"));
    }

    #[test]
    fn test_layer_hyperparam_violations_emit_critical() {
        let mut m = SynopCanonicalModel::new("BrokenHypers", FrameworkDialect::SynopRust, "custom");
        m.add_input("x", vec![1, 16], CanonicalDType::F32);
        m.add_layer("bad_norm", LayerKind::RmsNorm { dim: 0, eps: -1e-5 });
        m.add_layer(
            "bad_gqa",
            LayerKind::MultiHeadAttention {
                hidden_size: 64,
                num_heads: 6,
                num_kv_heads: 4,
                head_dim: 16,
                rope_theta: 10000.0,
                causal: true,
                bias: false,
            },
        );
        m.add_layer("bad_drop", LayerKind::Dropout { p: 1.0 });

        let report = DialectVerifier::purify_and_verify(&mut m).expect("verify ok");
        assert!(!report.passed);
        assert!(report.critical_count() >= 4);
    }

    #[test]
    fn test_mask_safe_propagation_and_softmax_purification() {
        let mut m = SynopCanonicalModel::new("AttnMask", FrameworkDialect::SynopRust, "attention");
        m.add_input("scores", vec![1, 4, 8, 8], CanonicalDType::F32);

        m.add_node(IrNode::new("mask", GraphOp::CausalMask, vec![]));
        m.add_node(IrNode::new(
            "masked_scores",
            GraphOp::Add,
            vec!["scores".to_owned(), "mask".to_owned()],
        ));
        m.add_node(IrNode::new(
            "sub_masked",
            GraphOp::Sub,
            vec!["masked_scores".to_owned(), "scores".to_owned()],
        ));
        m.add_node(IrNode::new(
            "probs",
            GraphOp::Softmax { dim: -1 },
            vec!["masked_scores".to_owned()],
        ));
        m.add_node(IrNode::new(
            "log_probs",
            GraphOp::LogSoftmax { dim: -1 },
            vec!["masked_scores".to_owned()],
        ));

        let report = DialectVerifier::purify_and_verify(&mut m).expect("verify ok");
        assert!(report.passed);
        assert!(m.nodes[0].mask_safe, "CausalMask must be mask_safe");
        assert!(m.nodes[1].mask_safe, "Add with mask must be mask_safe");
        assert!(m.nodes[2].mask_safe, "Sub with mask must be mask_safe");
        assert!(!m.nodes[3].mask_safe, "Softmax must purify mask_safe -> false");
        assert!(m.nodes[4].mask_safe, "LogSoftmax must preserve mask_safe -> true");
    }

    #[test]
    fn test_param_synthesis_and_tied_to_validation() {
        let mut m = minimal_linear_model();
        assert!(m.params.is_empty());
        let report = DialectVerifier::purify_and_verify(&mut m).expect("verify ok");
        assert!(report.passed);
        assert_eq!(m.params.len(), 2); // fc1.weight + fc1.bias

        // Add a broken tied_to param
        m.params.push(ParamSpec {
            name: "lm_head.weight".to_owned(),
            shape: vec![32, 16],
            dtype: CanonicalDType::F32,
            role: ParamRole::TiedAlias,
            layout: TensorLayout::OutIn,
            tied_to: Some("missing_embed.weight".to_owned()),
        });
        let report2 = DialectVerifier::purify_and_verify(&mut m).expect("verify ok");
        assert!(!report2.passed);
        assert!(report2
            .inspect_report
            .findings
            .iter()
            .any(|f| f.category == "param_tied_unresolved"));
    }

    #[test]
    fn test_custom_ops_reported_as_warn_and_coverage_computed() {
        let mut m = minimal_linear_model();
        m.add_layer(
            "mystery",
            LayerKind::Custom {
                op_name: "FusedWeirdOp".to_owned(),
                attrs: BTreeMap::new(),
            },
        );
        m.add_node(IrNode::new(
            "c1",
            GraphOp::CustomOp {
                name: "FancyScatter".to_owned(),
                attrs: BTreeMap::new(),
            },
            vec!["h1".to_owned()],
        ));

        let report = DialectVerifier::purify_and_verify(&mut m).expect("verify ok");
        assert!(report.passed, "Custom ops are warnings, not critical errors");
        assert_eq!(report.known_op_count, 2); // fc1 layer + CallLayer node
        assert_eq!(report.custom_op_count, 2); // mystery layer + CustomOp node
        assert!((report.coverage_pct - 50.0).abs() < 1e-9);
        assert_eq!(report.warn_count(), 2);
    }
}
