use super::*;
use crate::ir::{CanonicalDType, FrameworkDialect, GraphOp, IrNode, LayerKind};

fn build_rmsnorm_swiglu_mlp_model() -> SynopCanonicalModel {
    let mut m =
        SynopCanonicalModel::new("TinySwiGluBlock", FrameworkDialect::SynopRust, "mlp_block");
    m.add_input("x", vec![-1, 8], CanonicalDType::F32);
    m.add_output("out", vec![-1, 4], CanonicalDType::F32);

    m.add_layer("norm1", LayerKind::RmsNorm { dim: 8, eps: 1e-6 });
    m.add_layer(
        "mlp",
        LayerKind::SwiGluMlp {
            hidden_size: 8,
            intermediate_size: 16,
            bias: false,
        },
    );
    m.add_layer("drop", LayerKind::Dropout { p: 0.1 });
    m.add_layer(
        "norm2",
        LayerKind::LayerNorm {
            dim: 8,
            eps: 1e-5,
            elementwise_affine: true,
        },
    );
    m.add_layer(
        "head",
        LayerKind::Linear {
            in_features: 8,
            out_features: 4,
            bias: true,
        },
    );

    m.add_node(IrNode::new(
        "h1",
        GraphOp::CallLayer {
            layer_name: "norm1".to_owned(),
        },
        vec!["x".to_owned()],
    ));
    m.add_node(IrNode::new(
        "h2",
        GraphOp::CallLayer {
            layer_name: "mlp".to_owned(),
        },
        vec!["h1".to_owned()],
    ));
    m.add_node(IrNode::new(
        "h3",
        GraphOp::ResidualAdd,
        vec!["x".to_owned(), "h2".to_owned()],
    ));
    m.add_node(IrNode::new(
        "h4",
        GraphOp::CallLayer {
            layer_name: "drop".to_owned(),
        },
        vec!["h3".to_owned()],
    ));
    m.add_node(IrNode::new(
        "h5",
        GraphOp::CallLayer {
            layer_name: "norm2".to_owned(),
        },
        vec!["h4".to_owned()],
    ));
    m.add_node(IrNode::new(
        "out",
        GraphOp::CallLayer {
            layer_name: "head".to_owned(),
        },
        vec!["h5".to_owned()],
    ));

    m.synthesize_canonical_params();
    m
}

#[test]
fn test_deterministic_param_init_rules_and_tied_aliases() {
    let mut m = SynopCanonicalModel::new("TiedInit", FrameworkDialect::PyTorch, "lm");
    m.metadata
        .insert("tie_word_embeddings".to_owned(), "true".to_owned());
    m.add_layer(
        "embed_tokens",
        LayerKind::Embedding {
            vocab_size: 16,
            embed_dim: 8,
        },
    );
    m.add_layer("norm", LayerKind::RmsNorm { dim: 8, eps: 1e-6 });
    m.add_layer(
        "proj",
        LayerKind::Linear {
            in_features: 8,
            out_features: 8,
            bias: true,
        },
    );
    m.add_layer(
        "lm_head",
        LayerKind::Linear {
            in_features: 8,
            out_features: 16,
            bias: false,
        },
    );
    m.synthesize_canonical_params();

    let p1 = init_deterministic_params(&m, 42);
    let p2 = init_deterministic_params(&m, 42);
    assert_eq!(p1, p2);
    assert!(p1["norm.weight"].iter().all(|&v| v == 1.0));
    assert!(p1["proj.bias"].iter().all(|&v| v == 0.0));
    assert_eq!(p1["lm_head.weight"], p1["embed_tokens.weight"]);
    assert!(p1["proj.weight"].iter().all(|v| v.is_finite()));
}

#[test]
fn test_live_oracle_execution_and_hub_certification_across_dims() {
    let model = build_rmsnorm_swiglu_mlp_model();
    let params = init_deterministic_params(&model, 1337);

    let x = vec![0.25f32; 2 * 8];
    let y1 = execute_canonical_f32(&model, &params, &x, 2).expect("oracle forward");
    let y2 = execute_canonical_f32(&model, &params, &x, 2).expect("oracle deterministic");
    assert_eq!(y1.len(), 2 * 4);
    assert_eq!(y1, y2);
    assert!(y1.iter().all(|v| v.is_finite()));

    // Certify across batch_dims = [1, 2, 4] catching 0/1 specialization bugs
    let cert = certify_model_hub(&model, &[1, 2, 4], 1337).expect("certify_model_hub");
    assert_eq!(cert.model_name, "TinySwiGluBlock");
    assert_eq!(cert.dims_tested, vec![1, 2, 4]);
    assert!(cert.all_finite);
    assert!(cert.grad_check_passed);
    assert!(cert.grad_max_rel_err < 1e-4);
    assert!(!cert.norm_has_critical);
    assert!(cert.is_certified());
    assert_eq!(cert.output_l2_by_dim.len(), 3);
    assert!(cert.output_l2_by_dim.iter().all(|(_, l2)| *l2 > 0.0 && l2.is_finite()));

    let json = cert.to_json();
    assert!(json.contains("\"all_finite\":true"));
    assert!(json.contains("\"grad_check_passed\":true"));
}

#[test]
fn test_ssa_ops_and_gelu_mlp_oracle() {
    let mut m = SynopCanonicalModel::new("SsaOpsModel", FrameworkDialect::SynopRust, "ssa");
    m.add_input("x", vec![-1, 4], CanonicalDType::F32);
    m.add_output("probs", vec![-1, 4], CanonicalDType::F32);
    m.add_layer(
        "gmlp",
        LayerKind::GeluMlp {
            hidden_size: 4,
            intermediate_size: 8,
            bias: true,
        },
    );
    m.add_node(IrNode::new(
        "a",
        GraphOp::CallLayer {
            layer_name: "gmlp".to_owned(),
        },
        vec!["x".to_owned()],
    ));
    m.add_node(IrNode::new(
        "b",
        GraphOp::Scale { factor: 0.5 },
        vec!["a".to_owned()],
    ));
    m.add_node(IrNode::new("c", GraphOp::Tanh, vec!["b".to_owned()]));
    m.add_node(IrNode::new("d", GraphOp::Sigmoid, vec!["c".to_owned()]));
    m.add_node(IrNode::new(
        "e",
        GraphOp::Add,
        vec!["d".to_owned(), "x".to_owned()],
    ));
    m.add_node(IrNode::new(
        "probs",
        GraphOp::Softmax { dim: -1 },
        vec!["e".to_owned()],
    ));
    m.synthesize_canonical_params();

    let params = init_deterministic_params(&m, 99);
    let x = vec![0.1f32, -0.3, 0.7, 0.2, -0.5, 0.4, 0.9, -0.1];
    let probs = execute_canonical_f32(&m, &params, &x, 2).expect("ssa forward");
    assert_eq!(probs.len(), 8);
    let sum0: f32 = probs[0..4].iter().sum();
    let sum1: f32 = probs[4..8].iter().sum();
    assert!((sum0 - 1.0).abs() < 1e-5);
    assert!((sum1 - 1.0).abs() < 1e-5);

    let cert = certify_model_hub(&m, &[1, 2, 4], 99).expect("certify ssa");
    assert!(cert.is_certified());
}

#[test]
fn test_matmul_log_softmax_and_non_finite_rejection() {
    let mut m = SynopCanonicalModel::new("MatMulLogSm", FrameworkDialect::SynopRust, "attn");
    m.add_input("x", vec![-1, 4], CanonicalDType::F32);
    m.add_output("lsm", vec![-1, 2], CanonicalDType::F32);
    m.add_node(IrNode::new(
        "scores",
        GraphOp::MatMul { transpose_b: true },
        vec!["x".to_owned(), "x".to_owned()],
    ));
    m.add_node(IrNode::new(
        "lsm",
        GraphOp::LogSoftmax { dim: -1 },
        vec!["scores".to_owned()],
    ));

    let params = BTreeMap::new();
    let x = vec![1.0f32, 0.5, -0.5, 0.25, -0.2, 0.8, 0.3, -0.7];
    let out = execute_canonical_f32(&m, &params, &x, 2).expect("matmul + log_softmax");
    assert_eq!(out.len(), 4);
    // Each row's exp(log_softmax) sums to 1
    let s0 = out[0].exp() + out[1].exp();
    let s1 = out[2].exp() + out[3].exp();
    assert!((s0 - 1.0).abs() < 1e-5);
    assert!((s1 - 1.0).abs() < 1e-5);

    // NaN input must be rejected cleanly
    let bad_x = vec![f32::NAN, 0.0, 0.0, 0.0];
    assert!(execute_canonical_f32(&m, &params, &bad_x, 1).is_err());
}

#[test]
fn test_verify_numerical_equivalence_pass_fail_and_nan() {
    let a = [1.0f32, -2.0, 3.5, 0.25];
    let b_close = [1.00001f32, -1.99999, 3.50002, 0.250001];
    let rep = verify_numerical_equivalence(&a, &b_close, 1e-4, 1e-5).expect("equiv close");
    assert!(rep.passed);
    assert_eq!(rep.num_elements, 4);
    assert_eq!(rep.non_finite_count, 0);
    assert!(rep.cosine_similarity > 0.999999);

    let b_far = [1.5f32, -2.0, 3.5, 0.25];
    let rep_fail = verify_numerical_equivalence(&a, &b_far, 1e-4, 1e-5).expect("equiv far");
    assert!(!rep_fail.passed);
    assert!(rep_fail.max_abs_err > 0.49);

    let b_nan = [1.0f32, f32::NAN, 3.5, 0.25];
    let rep_nan = verify_numerical_equivalence(&a, &b_nan, 1e-2, 1e-2).expect("equiv nan");
    assert!(!rep_nan.passed);
    assert_eq!(rep_nan.non_finite_count, 1);

    assert!(verify_numerical_equivalence(&a, &[1.0, 2.0], 1e-4, 1e-5).is_err());
}

#[test]
fn test_sub_mul_silu_gelu_relu_and_sequential_layer_fallback() {
    let mut m = SynopCanonicalModel::new("SeqFallback", FrameworkDialect::SynopRust, "mlp");
    m.add_input("x", vec![-1, 6], CanonicalDType::F32);
    m.add_layer("norm", LayerKind::RmsNorm { dim: 6, eps: 1e-6 });
    m.add_layer(
        "fc",
        LayerKind::Linear {
            in_features: 6,
            out_features: 4,
            bias: true,
        },
    );
    m.synthesize_canonical_params();
    let cert = certify_model_hub(&m, &[1, 2, 4], 77).expect("certify sequential fallback");
    assert!(cert.is_certified());

    let mut g = SynopCanonicalModel::new("ElemOps", FrameworkDialect::SynopRust, "ops");
    g.add_input("x", vec![-1, 4], CanonicalDType::F32);
    g.add_node(IrNode::new("s", GraphOp::Silu, vec!["x".to_owned()]));
    g.add_node(IrNode::new("g", GraphOp::Gelu, vec!["x".to_owned()]));
    g.add_node(IrNode::new("r", GraphOp::Relu, vec!["x".to_owned()]));
    g.add_node(IrNode::new(
        "d",
        GraphOp::Sub,
        vec!["s".to_owned(), "g".to_owned()],
    ));
    g.add_node(IrNode::new(
        "out",
        GraphOp::Mul,
        vec!["d".to_owned(), "r".to_owned()],
    ));

    let y = execute_canonical_f32(&g, &BTreeMap::new(), &[0.5, -0.5, 1.0, 2.0], 1)
        .expect("elem ops");
    assert_eq!(y.len(), 4);
    assert_eq!(y[1], 0.0); // ReLU(-0.5) == 0 -> product == 0
    assert!(y.iter().all(|v| v.is_finite()));
}
