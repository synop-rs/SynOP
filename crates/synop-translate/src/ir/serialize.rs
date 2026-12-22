use core::fmt::Write as _;

use super::types::{
    GraphOp, IrNode, LayerKind, LayerSpec, ParamSpec, SynopCanonicalModel, TensorPort,
};

impl SynopCanonicalModel {
    /// Serializes this `SynopCanonicalModel` into strict RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(4096);
        let _ = write!(
            s,
            "{{\"schema_version\":{},\"name\":{},\"source_dialect\":{},\"architecture_family\":{},",
            self.schema_version,
            json_str(&self.name),
            json_str(self.source_dialect.as_str()),
            json_str(&self.architecture_family),
        );
        s.push_str("\"inputs\":[");
        for (i, p) in self.inputs.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_port(&mut s, p);
        }
        s.push_str("],\"outputs\":[");
        for (i, p) in self.outputs.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_port(&mut s, p);
        }
        s.push_str("],\"layers\":[");
        for (i, l) in self.layers.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_layer(&mut s, l);
        }
        s.push_str("],\"nodes\":[");
        for (i, n) in self.nodes.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_node(&mut s, n);
        }
        s.push_str("],\"params\":[");
        for (i, p) in self.params.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_param(&mut s, p);
        }
        s.push_str("],\"metadata\":{");
        for (i, (k, v)) in self.metadata.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{}:{}", json_str(k), json_str(v));
        }
        s.push_str("},\"rewrites\":[");
        for (i, r) in self.rewrites.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"kind\":{},\"location\":{},\"detail\":{}}}",
                json_str(&r.kind),
                json_str(&r.location),
                json_str(&r.detail)
            );
        }
        s.push_str("]}");
        s
    }
}

// ============================================================================
// Zero-Dependency JSON Writer & Recursive-Descent Parser Helpers
// ============================================================================

pub(crate) fn json_str(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(crate) fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".to_owned()
    }
}

fn write_i64_slice(out: &mut String, xs: &[i64]) {
    out.push('[');
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{x}");
    }
    out.push(']');
}

fn write_port(out: &mut String, p: &TensorPort) {
    let _ = write!(out, "{{\"name\":{},\"shape\":", json_str(&p.name));
    write_i64_slice(out, &p.shape);
    let _ = write!(out, ",\"dtype\":{}}}", json_str(p.dtype.as_str()));
}

fn write_param(out: &mut String, p: &ParamSpec) {
    let _ = write!(out, "{{\"name\":{},\"shape\":", json_str(&p.name));
    write_i64_slice(out, &p.shape);
    let _ = write!(
        out,
        ",\"dtype\":{},\"role\":{},\"layout\":{},\"tied_to\":",
        json_str(p.dtype.as_str()),
        json_str(p.role.as_str()),
        json_str(p.layout.as_str()),
    );
    match &p.tied_to {
        Some(t) => out.push_str(&json_str(t)),
        None => out.push_str("null"),
    }
    out.push('}');
}

fn write_layer(out: &mut String, l: &LayerSpec) {
    let _ = write!(out, "{{\"name\":{},", json_str(&l.name));
    match &l.kind {
        LayerKind::Linear {
            in_features,
            out_features,
            bias,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"linear\",\"in_features\":{in_features},\"out_features\":{out_features},\"bias\":{bias}"
            );
        }
        LayerKind::Embedding {
            vocab_size,
            embed_dim,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"embedding\",\"vocab_size\":{vocab_size},\"embed_dim\":{embed_dim}"
            );
        }
        LayerKind::RmsNorm { dim, eps } => {
            let _ = write!(
                out,
                "\"kind\":\"rmsnorm\",\"dim\":{dim},\"eps\":{}",
                json_f64(*eps)
            );
        }
        LayerKind::LayerNorm {
            dim,
            eps,
            elementwise_affine,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"layernorm\",\"dim\":{dim},\"eps\":{},\"elementwise_affine\":{elementwise_affine}",
                json_f64(*eps)
            );
        }
        LayerKind::GroupNorm {
            num_groups,
            num_channels,
            eps,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"groupnorm\",\"num_groups\":{num_groups},\"num_channels\":{num_channels},\"eps\":{}",
                json_f64(*eps)
            );
        }
        LayerKind::Conv2d {
            in_channels,
            out_channels,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            bias,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"conv2d\",\"in_channels\":{in_channels},\"out_channels\":{out_channels},\"kernel_h\":{kernel_h},\"kernel_w\":{kernel_w},\"stride_h\":{stride_h},\"stride_w\":{stride_w},\"pad_h\":{pad_h},\"pad_w\":{pad_w},\"bias\":{bias}"
            );
        }
        LayerKind::MultiHeadAttention {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal,
            bias,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"mha\",\"hidden_size\":{hidden_size},\"num_heads\":{num_heads},\"num_kv_heads\":{num_kv_heads},\"head_dim\":{head_dim},\"rope_theta\":{},\"causal\":{causal},\"bias\":{bias}",
                json_f64(*rope_theta)
            );
        }
        LayerKind::MlaAttention {
            hidden_size,
            num_heads,
            kv_lora_rank,
            q_lora_rank,
            rope_head_dim,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"mla\",\"hidden_size\":{hidden_size},\"num_heads\":{num_heads},\"kv_lora_rank\":{kv_lora_rank},\"q_lora_rank\":{q_lora_rank},\"rope_head_dim\":{rope_head_dim}"
            );
        }
        LayerKind::SwiGluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"swiglu_mlp\",\"hidden_size\":{hidden_size},\"intermediate_size\":{intermediate_size},\"bias\":{bias}"
            );
        }
        LayerKind::GeluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"gelu_mlp\",\"hidden_size\":{hidden_size},\"intermediate_size\":{intermediate_size},\"bias\":{bias}"
            );
        }
        LayerKind::MoeBlock {
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"moe\",\"hidden_size\":{hidden_size},\"intermediate_size\":{intermediate_size},\"num_experts\":{num_experts},\"top_k\":{top_k}"
            );
        }
        LayerKind::SsmMamba {
            hidden_size,
            state_size,
            conv_kernel,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"ssm_mamba\",\"hidden_size\":{hidden_size},\"state_size\":{state_size},\"conv_kernel\":{conv_kernel}"
            );
        }
        LayerKind::TransformerBlock {
            hidden_size,
            num_heads,
            num_kv_heads,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            pre_norm,
            swiglu,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"transformer_block\",\"hidden_size\":{hidden_size},\"num_heads\":{num_heads},\"num_kv_heads\":{num_kv_heads},\"intermediate_size\":{intermediate_size},\"rms_norm_eps\":{},\"rope_theta\":{},\"pre_norm\":{pre_norm},\"swiglu\":{swiglu}",
                json_f64(*rms_norm_eps),
                json_f64(*rope_theta)
            );
        }
        LayerKind::Dropout { p } => {
            let _ = write!(out, "\"kind\":\"dropout\",\"p\":{}", json_f64(*p));
        }
        LayerKind::Custom { op_name, attrs } => {
            let _ = write!(out, "\"kind\":\"custom\",\"op_name\":{},\"attrs\":{{", json_str(op_name));
            for (i, (k, v)) in attrs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}:{}", json_str(k), json_str(v));
            }
            out.push('}');
        }
    }
    out.push('}');
}

fn write_node(out: &mut String, n: &IrNode) {
    let _ = write!(out, "{{\"id\":{},\"inputs\":[", json_str(&n.id));
    for (i, inp) in n.inputs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_str(inp));
    }
    out.push_str("],\"output_shape\":");
    write_i64_slice(out, &n.output_shape);
    let _ = write!(
        out,
        ",\"output_dtype\":{},\"mask_safe\":{},",
        json_str(n.output_dtype.as_str()),
        n.mask_safe
    );
    match &n.op {
        GraphOp::CallLayer { layer_name } => {
            let _ = write!(out, "\"op\":\"call_layer\",\"layer_name\":{}", json_str(layer_name));
        }
        GraphOp::Add => out.push_str("\"op\":\"add\""),
        GraphOp::Sub => out.push_str("\"op\":\"sub\""),
        GraphOp::Mul => out.push_str("\"op\":\"mul\""),
        GraphOp::MatMul { transpose_b } => {
            let _ = write!(out, "\"op\":\"matmul\",\"transpose_b\":{transpose_b}");
        }
        GraphOp::Scale { factor } => {
            let _ = write!(out, "\"op\":\"scale\",\"factor\":{}", json_f64(*factor));
        }
        GraphOp::Silu => out.push_str("\"op\":\"silu\""),
        GraphOp::Gelu => out.push_str("\"op\":\"gelu\""),
        GraphOp::Relu => out.push_str("\"op\":\"relu\""),
        GraphOp::Tanh => out.push_str("\"op\":\"tanh\""),
        GraphOp::Sigmoid => out.push_str("\"op\":\"sigmoid\""),
        GraphOp::Softmax { dim } => {
            let _ = write!(out, "\"op\":\"softmax\",\"dim\":{dim}");
        }
        GraphOp::LogSoftmax { dim } => {
            let _ = write!(out, "\"op\":\"log_softmax\",\"dim\":{dim}");
        }
        GraphOp::Reshape { shape } => {
            out.push_str("\"op\":\"reshape\",\"shape\":");
            write_i64_slice(out, shape);
        }
        GraphOp::Transpose { dim0, dim1 } => {
            let _ = write!(out, "\"op\":\"transpose\",\"dim0\":{dim0},\"dim1\":{dim1}");
        }
        GraphOp::CausalMask => out.push_str("\"op\":\"causal_mask\""),
        GraphOp::ResidualAdd => out.push_str("\"op\":\"residual_add\""),
        GraphOp::RandomNormal { prng_key, shape } => {
            let _ = write!(out, "\"op\":\"random_normal\",\"prng_key\":{},\"shape\":", json_str(prng_key));
            write_i64_slice(out, shape);
        }
        GraphOp::InPlaceFlagged { original_op } => {
            let _ = write!(
                out,
                "\"op\":\"inplace_flagged\",\"original_op\":{}",
                json_str(original_op)
            );
        }
        GraphOp::CustomOp { name, attrs } => {
            let _ = write!(out, "\"op\":\"custom\",\"name\":{},\"attrs\":{{", json_str(name));
            for (i, (k, v)) in attrs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}:{}", json_str(k), json_str(v));
            }
            out.push('}');
        }
    }
    out.push('}');
}
