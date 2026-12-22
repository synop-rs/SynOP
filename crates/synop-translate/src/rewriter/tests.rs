use super::*;
use crate::ir::FrameworkDialect;

#[test]
fn canonical_key_roundtrip_all_variants() {
    for &k in ALL_CANONICAL_REWRITE_OPS {
        assert_eq!(CanonicalOpKey::parse(k.as_str()), Some(k));
    }
    assert!(ALL_CANONICAL_REWRITE_OPS.len() >= 50);
}

#[test]
fn pytorch_to_jax_and_synop_via_canonical_hub() {
    let cat_jax = RewriteRegistry::translate_symbol(
        FrameworkDialect::PyTorch,
        "torch.cat",
        FrameworkDialect::JaxFlaxNnx,
    )
    .expect("cat");
    assert_eq!(cat_jax.canonical_op, CanonicalOpKey::OpConcat);
    assert_eq!(cat_jax.target_expr, "jnp.concatenate");

    let kw = RewriteRegistry::translate_kwarg(
        FrameworkDialect::PyTorch,
        CanonicalOpKey::OpConcat,
        "dim",
        FrameworkDialect::JaxFlaxNnx,
    );
    assert_eq!(kw.canonical_kwarg, "axis");
    assert_eq!(kw.target_kwarg.as_deref(), Some("axis"));

    let gelu_pt = RewriteRegistry::translate_symbol(
        FrameworkDialect::JaxFlaxNnx,
        "jax.nn.gelu",
        FrameworkDialect::PyTorch,
    )
    .expect("gelu");
    assert_eq!(gelu_pt.target_expr, "F.gelu");
    assert_eq!(
        gelu_pt.extra_kwargs.get("approximate").map(String::as_str),
        Some("\"tanh\"")
    );

    let silu_synop = RewriteRegistry::translate_symbol(
        FrameworkDialect::PyTorch,
        "F.silu",
        FrameworkDialect::SynopPython,
    )
    .expect("silu");
    assert_eq!(silu_synop.target_expr, "sc.activation");
    assert_eq!(silu_synop.call_style, CallStyle::SynopActivation);
    assert_eq!(silu_synop.style_tag.as_deref(), Some("silu"));
}

#[test]
fn inplace_and_rng_purification_rules() {
    let relu_rule = RewriteRegistry::translate_symbol(
        FrameworkDialect::PyTorch,
        "relu_",
        FrameworkDialect::JaxFlaxLinen,
    )
    .expect("relu_");
    assert!(relu_rule.purifies_inplace);
    assert_eq!(relu_rule.purified_op, CanonicalOpKey::OpRelu);
    assert_eq!(relu_rule.target_expr, "jnn.relu");

    let rng_rule = RewriteRegistry::translate_symbol(
        FrameworkDialect::PyTorch,
        "torch.randn",
        FrameworkDialect::JaxFlaxNnx,
    )
    .expect("randn");
    assert!(rng_rule.requires_rng_key);
    assert_eq!(rng_rule.call_style, CallStyle::RngSplit);
    assert_eq!(rng_rule.target_expr, "jax.random.normal");
}

#[test]
fn flax_linen_drops_in_features_and_maps_bias_and_eps() {
    let in_kw = RewriteRegistry::translate_kwarg(
        FrameworkDialect::PyTorch,
        CanonicalOpKey::LayerLinear,
        "in_features",
        FrameworkDialect::JaxFlaxLinen,
    );
    assert!(in_kw.dropped);

    let bias_kw = RewriteRegistry::translate_kwarg(
        FrameworkDialect::PyTorch,
        CanonicalOpKey::LayerLinear,
        "bias",
        FrameworkDialect::JaxFlaxLinen,
    );
    assert_eq!(bias_kw.target_kwarg.as_deref(), Some("use_bias"));

    let eps_kw = RewriteRegistry::translate_kwarg(
        FrameworkDialect::PyTorch,
        CanonicalOpKey::LayerRmsNorm,
        "eps",
        FrameworkDialect::JaxFlaxNnx,
    );
    assert_eq!(eps_kw.target_kwarg.as_deref(), Some("epsilon"));

    let rngs_drop = RewriteRegistry::translate_kwarg(
        FrameworkDialect::JaxFlaxNnx,
        CanonicalOpKey::LayerLinear,
        "rngs",
        FrameworkDialect::PyTorch,
    );
    assert!(rngs_drop.dropped);
}
