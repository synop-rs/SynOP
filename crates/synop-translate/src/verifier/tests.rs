use std::collections::BTreeMap;

use synop_inspect::SeverityLevel;

use super::*;
use crate::ir::{
    CanonicalDType, FrameworkDialect, GraphOp, IrNode, LayerKind, ParamRole, ParamSpec,
    SynopCanonicalModel, TensorLayout,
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
