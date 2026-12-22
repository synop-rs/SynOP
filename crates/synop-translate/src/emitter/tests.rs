use super::*;
use crate::ir::{parse_json, CanonicalDType, GraphOp, IrNode, LayerKind};

fn build_rich_transformer_mlp_model() -> SynopCanonicalModel {
    let mut m = SynopCanonicalModel::new(
        "SynopMiniLlama",
        FrameworkDialect::PyTorch,
        "llama",
    );
    m.metadata.insert("vocab_size".to_owned(), "256".to_owned());
    m.metadata.insert("hidden_size".to_owned(), "32".to_owned());
    m.metadata
        .insert("intermediate_size".to_owned(), "64".to_owned());
    m.metadata
        .insert("num_attention_heads".to_owned(), "4".to_owned());
    m.metadata
        .insert("num_key_value_heads".to_owned(), "2".to_owned());
    m.metadata
        .insert("tie_word_embeddings".to_owned(), "true".to_owned());

    m.add_input("input_ids", vec![2, 8], CanonicalDType::I64);
    m.add_output("logits", vec![2, 8, 256], CanonicalDType::F32);

    m.add_layer(
        "embed_tokens",
        LayerKind::Embedding {
            vocab_size: 256,
            embed_dim: 32,
        },
    );
    m.add_layer("input_norm", LayerKind::RmsNorm { dim: 32, eps: 1e-6 });
    m.add_layer(
        "self_attn",
        LayerKind::MultiHeadAttention {
            hidden_size: 32,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            rope_theta: 10000.0,
            causal: true,
            bias: false,
        },
    );
    m.add_layer("post_norm", LayerKind::RmsNorm { dim: 32, eps: 1e-6 });
    m.add_layer(
        "mlp",
        LayerKind::SwiGluMlp {
            hidden_size: 32,
            intermediate_size: 64,
            bias: false,
        },
    );
    m.add_layer(
        "fc_proj",
        LayerKind::Linear {
            in_features: 32,
            out_features: 32,
            bias: true,
        },
    );
    m.add_layer("final_norm", LayerKind::RmsNorm { dim: 32, eps: 1e-6 });
    m.add_layer(
        "lm_head",
        LayerKind::Linear {
            in_features: 32,
            out_features: 256,
            bias: false,
        },
    );

    m.add_node(IrNode::new(
        "h0",
        GraphOp::CallLayer {
            layer_name: "embed_tokens".to_owned(),
        },
        vec!["input_ids".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n0",
        GraphOp::CallLayer {
            layer_name: "input_norm".to_owned(),
        },
        vec!["h0".to_owned()],
    ));
    m.add_node(IrNode::new(
        "a0",
        GraphOp::CallLayer {
            layer_name: "self_attn".to_owned(),
        },
        vec!["n0".to_owned()],
    ));
    m.add_node(IrNode::new(
        "r0",
        GraphOp::ResidualAdd,
        vec!["h0".to_owned(), "a0".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n1",
        GraphOp::CallLayer {
            layer_name: "post_norm".to_owned(),
        },
        vec!["r0".to_owned()],
    ));
    m.add_node(IrNode::new(
        "m0",
        GraphOp::CallLayer {
            layer_name: "mlp".to_owned(),
        },
        vec!["n1".to_owned()],
    ));
    m.add_node(IrNode::new(
        "r1",
        GraphOp::ResidualAdd,
        vec!["r0".to_owned(), "m0".to_owned()],
    ));
    m.add_node(IrNode::new(
        "p0",
        GraphOp::CallLayer {
            layer_name: "fc_proj".to_owned(),
        },
        vec!["r1".to_owned()],
    ));
    m.add_node(IrNode::new("s0", GraphOp::Silu, vec!["p0".to_owned()]));
    m.add_node(IrNode::new(
        "r2",
        GraphOp::Add,
        vec!["r1".to_owned(), "s0".to_owned()],
    ));
    m.add_node(IrNode::new(
        "fn0",
        GraphOp::CallLayer {
            layer_name: "final_norm".to_owned(),
        },
        vec!["r2".to_owned()],
    ));
    m.add_node(IrNode::new(
        "logits",
        GraphOp::CallLayer {
            layer_name: "lm_head".to_owned(),
        },
        vec!["fn0".to_owned()],
    ));

    m.synthesize_canonical_params();
    m
}

fn build_all_layers_and_ops_model() -> SynopCanonicalModel {
    let mut m = SynopCanonicalModel::new(
        "KitchenSinkNet",
        FrameworkDialect::SynopRust,
        "hybrid_frontier",
    );
    m.add_input("x", vec![2, 4, 16], CanonicalDType::F32);
    m.add_input("y", vec![2, 4, 16], CanonicalDType::F32);
    m.add_output("out_main", vec![2, 4, 16], CanonicalDType::F32);

    m.add_layer(
        "layers.0.linear",
        LayerKind::Linear {
            in_features: 16,
            out_features: 16,
            bias: true,
        },
    );
    m.add_layer(
        "emb",
        LayerKind::Embedding {
            vocab_size: 64,
            embed_dim: 16,
        },
    );
    m.add_layer("rms", LayerKind::RmsNorm { dim: 16, eps: 1e-6 });
    m.add_layer(
        "ln",
        LayerKind::LayerNorm {
            dim: 16,
            eps: 1e-5,
            elementwise_affine: true,
        },
    );
    m.add_layer(
        "gn",
        LayerKind::GroupNorm {
            num_groups: 4,
            num_channels: 16,
            eps: 1e-5,
        },
    );
    m.add_layer(
        "conv",
        LayerKind::Conv2d {
            in_channels: 4,
            out_channels: 4,
            kernel_h: 3,
            kernel_w: 3,
            stride_h: 1,
            stride_w: 1,
            pad_h: 1,
            pad_w: 1,
            bias: true,
        },
    );
    m.add_layer(
        "mha",
        LayerKind::MultiHeadAttention {
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            rope_theta: 10000.0,
            causal: true,
            bias: false,
        },
    );
    m.add_layer(
        "mla",
        LayerKind::MlaAttention {
            hidden_size: 16,
            num_heads: 4,
            kv_lora_rank: 8,
            q_lora_rank: 8,
            rope_head_dim: 4,
        },
    );
    m.add_layer(
        "swiglu",
        LayerKind::SwiGluMlp {
            hidden_size: 16,
            intermediate_size: 32,
            bias: false,
        },
    );
    m.add_layer(
        "gelu_mlp",
        LayerKind::GeluMlp {
            hidden_size: 16,
            intermediate_size: 32,
            bias: true,
        },
    );
    m.add_layer(
        "moe",
        LayerKind::MoeBlock {
            hidden_size: 16,
            intermediate_size: 32,
            num_experts: 4,
            top_k: 2,
        },
    );
    m.add_layer(
        "ssm",
        LayerKind::SsmMamba {
            hidden_size: 16,
            state_size: 8,
            conv_kernel: 4,
        },
    );
    m.add_layer(
        "tblock",
        LayerKind::TransformerBlock {
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            pre_norm: true,
            swiglu: true,
        },
    );
    m.add_layer("drop", LayerKind::Dropout { p: 0.1 });
    let mut custom_attrs = BTreeMap::new();
    custom_attrs.insert("mode".to_owned(), "fused_v2".to_owned());
    m.add_layer(
        "custom_ext",
        LayerKind::Custom {
            op_name: "MyCustomGate".to_owned(),
            attrs: custom_attrs.clone(),
        },
    );

    m.add_node(IrNode::new(
        "n_lin",
        GraphOp::CallLayer {
            layer_name: "layers.0.linear".to_owned(),
        },
        vec!["x".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_add",
        GraphOp::Add,
        vec!["n_lin".to_owned(), "y".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_sub",
        GraphOp::Sub,
        vec!["n_add".to_owned(), "y".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_mul",
        GraphOp::Mul,
        vec!["n_sub".to_owned(), "y".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_scale",
        GraphOp::Scale { factor: 0.5 },
        vec!["n_mul".to_owned()],
    ));
    m.add_node(IrNode::new("n_silu", GraphOp::Silu, vec!["n_scale".to_owned()]));
    m.add_node(IrNode::new("n_gelu", GraphOp::Gelu, vec!["n_silu".to_owned()]));
    m.add_node(IrNode::new("n_relu", GraphOp::Relu, vec!["n_gelu".to_owned()]));
    m.add_node(IrNode::new("n_tanh", GraphOp::Tanh, vec!["n_relu".to_owned()]));
    m.add_node(IrNode::new(
        "n_sig",
        GraphOp::Sigmoid,
        vec!["n_tanh".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_sm",
        GraphOp::Softmax { dim: -1 },
        vec!["n_sig".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_lsm",
        GraphOp::LogSoftmax { dim: -1 },
        vec!["n_sm".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_mm",
        GraphOp::MatMul { transpose_b: true },
        vec!["n_lsm".to_owned(), "y".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_mask",
        GraphOp::CausalMask,
        vec!["n_mm".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_tr",
        GraphOp::Transpose { dim0: 1, dim1: 2 },
        vec!["n_mask".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_rs",
        GraphOp::Reshape {
            shape: vec![2, 4, 4],
        },
        vec!["n_tr".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_rnd",
        GraphOp::RandomNormal {
            prng_key: "synop_key_0".to_owned(),
            shape: vec![2, 4, 16],
        },
        vec!["x".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_res",
        GraphOp::ResidualAdd,
        vec!["n_lin".to_owned(), "n_rnd".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_inp",
        GraphOp::InPlaceFlagged {
            original_op: "add_".to_owned(),
        },
        vec!["n_res".to_owned(), "y".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_cust_op",
        GraphOp::CustomOp {
            name: "FancyFusion".to_owned(),
            attrs: custom_attrs,
        },
        vec!["n_inp".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_blk",
        GraphOp::CallLayer {
            layer_name: "tblock".to_owned(),
        },
        vec!["n_cust_op".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_moe",
        GraphOp::CallLayer {
            layer_name: "moe".to_owned(),
        },
        vec!["n_blk".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_ssm",
        GraphOp::CallLayer {
            layer_name: "ssm".to_owned(),
        },
        vec!["n_moe".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_mla",
        GraphOp::CallLayer {
            layer_name: "mla".to_owned(),
        },
        vec!["n_ssm".to_owned()],
    ));
    m.add_node(IrNode::new(
        "n_drop",
        GraphOp::CallLayer {
            layer_name: "drop".to_owned(),
        },
        vec!["n_mla".to_owned()],
    ));
    m.add_node(IrNode::new(
        "out_main",
        GraphOp::CallLayer {
            layer_name: "custom_ext".to_owned(),
        },
        vec!["n_drop".to_owned()],
    ));
    m.synthesize_canonical_params();
    m
}

#[test]
fn emit_all_projects_all_seven_dialects_for_mlp_rmsnorm_swiglu_mha() {
    let model = build_rich_transformer_mlp_model();
    let artifacts = CodeEmitter::emit_all(&model).expect("emit_all should succeed");
    assert_eq!(artifacts.len(), 7);

    for dialect in ALL_TARGET_DIALECTS {
        let art = artifacts
            .get(&dialect)
            .expect("every dialect must be present");
        assert_eq!(art.model_name, "SynopMiniLlama");
        assert_eq!(art.source_dialect, FrameworkDialect::PyTorch);
        assert_eq!(art.target_dialect, dialect);
        assert!(!art.code.is_empty());
        assert!(
            !art.code.contains("\n        pass\n"),
            "target {dialect:?} emitted an empty pass stub"
        );
    }

    // SynopRust checks
    let rust = &artifacts[&FrameworkDialect::SynopRust];
    assert!(rust.code.contains("pub struct SynopMiniLlama"));
    assert!(rust.code.contains("pub fn new("));
    assert!(rust.code.contains("pub fn forward("));
    assert!(rust.code.contains("SynopMhaBlock"));
    assert!(rust.code.contains("SynopSwiGluMlp"));
    assert!(rust.code.contains("RmsNorm"));

    // SynopPython checks
    let synop_py = &artifacts[&FrameworkDialect::SynopPython];
    assert!(synop_py.code.contains("from synop import nn as snn"));
    assert!(synop_py.code.contains("class SynopMiniLlama:"));
    assert!(synop_py.code.contains("SynopSwiGluMlp"));
    assert!(synop_py.code.contains("SynopMultiHeadAttention"));

    // PyTorch checks
    let pt = &artifacts[&FrameworkDialect::PyTorch];
    assert!(pt.code.contains("class SynopMiniLlama(nn.Module):"));
    assert!(pt.code.contains("class SynopRmsNorm(nn.Module):"));
    assert!(pt.code.contains("class SynopSwiGluMlp(nn.Module):"));
    assert!(pt.code.contains("class SynopMultiHeadAttention(nn.Module):"));
    assert!(pt.code.contains("self.lm_head.weight = self.embed_tokens.weight"));

    // HuggingFace checks + config.json validation
    let hf = &artifacts[&FrameworkDialect::HuggingFace];
    assert!(hf.code.contains("class SynopMiniLlamaConfig(PretrainedConfig):"));
    assert!(hf.code.contains("class SynopMiniLlamaModel(PreTrainedModel):"));
    let cfg_raw = hf
        .extra_files
        .get("config.json")
        .expect("HuggingFace must emit config.json");
    let parsed = parse_json(cfg_raw).expect("config.json must be strict RFC 8259 JSON");
    let obj = parsed.as_obj().expect("config.json root must be object");
    assert_eq!(obj.get("vocab_size").and_then(|v| v.as_usize()), Some(256));
    assert_eq!(obj.get("hidden_size").and_then(|v| v.as_usize()), Some(32));
    assert_eq!(
        obj.get("tie_word_embeddings").and_then(|v| v.as_bool()),
        Some(true)
    );

    // JAX Flax Linen checks
    let linen = &artifacts[&FrameworkDialect::JaxFlaxLinen];
    assert!(linen.code.contains("import flax.linen as nn"));
    assert!(linen.code.contains("class SynopMiniLlama(nn.Module):"));
    assert!(linen.code.contains("def setup(self) -> None:"));
    assert!(linen.code.contains("class SynopRmsNorm(nn.Module):"));

    // JAX Flax NNX checks
    let nnx = &artifacts[&FrameworkDialect::JaxFlaxNnx];
    assert!(nnx.code.contains("from flax import nnx"));
    assert!(nnx.code.contains("class SynopMiniLlama(nnx.Module):"));
    assert!(nnx.code.contains("def __init__(self, *, rngs: nnx.Rngs) -> None:"));
    assert!(nnx.code.contains("nnx.Linear("));

    // JAX Pure checks
    let pure = &artifacts[&FrameworkDialect::JaxPure];
    assert!(pure.code.contains("def init_params(key: jax.Array)"));
    assert!(pure.code.contains("def apply(params: dict[str, Any],"));
    assert!(!pure.code.contains("import flax"));
    assert!(pure.code.contains("_rmsnorm_apply"));
    assert!(pure.code.contains("_swiglu_apply"));
    assert!(pure.code.contains("_mha_apply"));
}

#[test]
fn custom_layers_and_ops_emit_warnings_across_all_dialects() {
    let model = build_all_layers_and_ops_model();
    let artifacts = CodeEmitter::emit_all(&model).expect("kitchen sink model must emit");
    for (dialect, art) in &artifacts {
        assert!(
            art.warnings.iter().any(|w| w.contains("MyCustomGate")),
            "missing custom layer warning for {dialect:?}"
        );
        assert!(
            art.warnings.iter().any(|w| w.contains("FancyFusion")),
            "missing custom op warning for {dialect:?}"
        );
        assert!(
            art.warnings.iter().any(|w| w.contains("InPlaceFlagged")),
            "missing in-place purification warning for {dialect:?}"
        );
    }
}

#[test]
fn sequential_fallback_when_nodes_empty_never_emits_pass() {
    let mut m = SynopCanonicalModel::new(
        "SequentialFallback",
        FrameworkDialect::SynopRust,
        "mlp",
    );
    m.add_layer(
        "fc1",
        LayerKind::Linear {
            in_features: 8,
            out_features: 16,
            bias: true,
        },
    );
    m.add_layer(
        "fc2",
        LayerKind::Linear {
            in_features: 16,
            out_features: 4,
            bias: false,
        },
    );
    let artifacts = CodeEmitter::emit_all(&m).expect("sequential fallback must succeed");
    for (dialect, art) in &artifacts {
        assert!(
            art.code.contains("fc1") && art.code.contains("fc2"),
            "target {dialect:?} must wire both sequential layers"
        );
        assert!(
            art.code.lines().all(|l| l.trim() != "pass"),
            "target {dialect:?} must not emit pass stub"
        );
    }
}

#[test]
fn rejects_empty_model_name() {
    let m = SynopCanonicalModel::new("   ", FrameworkDialect::PyTorch, "mlp");
    let err = CodeEmitter::emit(&m, FrameworkDialect::PyTorch)
        .expect_err("empty name should fail");
    assert!(matches!(err, TranslateError::InvalidArgument(_)));
}

#[test]
fn handles_dotted_keyword_names_post_norm_gelu_and_multi_output() {
    let mut m = SynopCanonicalModel::new(
        "2026-PostNorm.Block",
        FrameworkDialect::JaxFlaxLinen,
        "transformer",
    );
    m.add_input("class", vec![2, 4, 16], CanonicalDType::F32);
    m.add_output("out_a", vec![2, 4, 16], CanonicalDType::F32);
    m.add_output("out_b", vec![2, 4, 16], CanonicalDType::F32);
    m.add_layer(
        "0.type.block",
        LayerKind::TransformerBlock {
            hidden_size: 16,
            num_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 0.0,
            pre_norm: false,
            swiglu: false,
        },
    );
    m.add_layer(
        "match",
        LayerKind::Custom {
            op_name: "Custom(v2)".to_owned(),
            attrs: BTreeMap::new(),
        },
    );
    m.add_node(IrNode::new(
        "out_a",
        GraphOp::CallLayer {
            layer_name: "0.type.block".to_owned(),
        },
        vec!["class".to_owned()],
    ));
    m.add_node(IrNode::new(
        "out_b",
        GraphOp::CallLayer {
            layer_name: "match".to_owned(),
        },
        vec!["out_a".to_owned()],
    ));

    let artifacts = CodeEmitter::emit_all(&m).expect("edge-case model must emit");
    assert_eq!(artifacts.len(), 7);
    for (dialect, art) in &artifacts {
        assert!(
            art.code.contains("Model2026PostNormBlock") || *dialect == FrameworkDialect::JaxPure,
            "class name should be sanitized for {dialect:?}"
        );
        assert!(
            art.warnings.iter().any(|w| w.contains("Custom(v2)")),
            "custom op warning missing for {dialect:?}"
        );
        if *dialect == FrameworkDialect::SynopRust {
            assert!(art.code.contains("ComputeResult<(DenseTensor, DenseTensor)>"));
        } else {
            assert!(art.code.contains("return (out_a, out_b)"));
        }
    }
}
