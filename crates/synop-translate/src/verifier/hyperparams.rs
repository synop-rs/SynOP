use synop_inspect::{InspectReport, SeverityLevel};

use crate::ir::{GraphOp, LayerKind};

/// Maps flagged in-place mutations (e.g. PyTorch `add_`, `relu_`, `+=`) to pure functional SSA ops.
pub(super) fn purify_inplace_op(original_op: &str) -> Option<(GraphOp, &'static str)> {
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
pub(super) fn validate_layer_hyperparams(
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
