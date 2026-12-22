use core::fmt::Write as _;

use crate::ir::{GraphOp, IrNode, LayerKind, SynopCanonicalModel};

use super::helpers::{
    emit_py_return, fmt_f64, fnv1a_u64, format_attrs_inline, py_tuple_i64, sanitize_ident,
    EmitPlan, UsedHelpers,
};

pub(super) fn emit_jax_shared_helpers(s: &mut String, h: &UsedHelpers) {
    if h.causal_mask {
        s.push_str(
r#"def _synop_causal_mask(scores: jax.Array) -> jax.Array:
    seq_q, seq_k = scores.shape[-2], scores.shape[-1]
    mask = jnp.tril(jnp.ones((seq_q, seq_k), dtype=bool))
    return jnp.where(mask, scores, jnp.full_like(scores, -1.0e9))


"#,
        );
    }
    if h.rope {
        s.push_str(
r#"def _jax_apply_rope(
    q: jax.Array,
    k: jax.Array,
    rope_theta: float = 10000.0,
) -> tuple[jax.Array, jax.Array]:
    if rope_theta <= 0.0:
        return q, k
    seq_len = q.shape[-2]
    head_dim = q.shape[-1]
    half = head_dim // 2
    if half == 0:
        return q, k
    inv_freq = 1.0 / (rope_theta ** (jnp.arange(0, half, dtype=jnp.float32) / half))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(pos, inv_freq)
    cos = jnp.cos(freqs).astype(q.dtype)[None, None, :, :]
    sin = jnp.sin(freqs).astype(q.dtype)[None, None, :, :]

    def _rot(t: jax.Array) -> jax.Array:
        t1 = t[..., :half]
        t2 = t[..., half : half * 2]
        rotated = jnp.concatenate([t1 * cos - t2 * sin, t1 * sin + t2 * cos], axis=-1)
        if head_dim > half * 2:
            return jnp.concatenate([rotated, t[..., half * 2 :]], axis=-1)
        return rotated

    return _rot(q), _rot(k)


"#,
        );
    }
}

pub(super) fn emit_jax_module_forward_body(
    s: &mut String,
    model: &SynopCanonicalModel,
    plan: &EmitPlan<'_>,
    warnings: &mut Vec<String>,
) {
    let mut last_var = plan.first_input_var();
    if model.nodes.is_empty() {
        if !model.layers.is_empty() {
            for (idx, layer) in model.layers.iter().enumerate() {
                let field = plan
                    .layer_idents
                    .get(&layer.name)
                    .cloned()
                    .unwrap_or_else(|| sanitize_ident(&layer.name, false));
                let next_var = format!("h_{idx}");
                let call = jax_module_layer_call(&field, &layer.kind, &last_var);
                let _ = writeln!(s, "        {next_var} = {call}");
                last_var = next_var;
            }
        }
    } else {
        for node in &model.nodes {
            let lhs = plan.resolve_var(&node.id);
            let a = plan.resolve_arg(node, 0, &last_var);
            let b = plan.resolve_arg(node, 1, &a);
            match &node.op {
                GraphOp::CallLayer { layer_name } => {
                    if let (Some(field), Some(spec)) = (
                        plan.layer_idents.get(layer_name),
                        plan.layer_by_name.get(layer_name),
                    ) {
                        let call = jax_module_layer_call(field, &spec.kind, &a);
                        let _ = writeln!(s, "        {lhs} = {call}");
                    } else {
                        warnings.push(format!(
                            "node `{}` references undeclared layer `{layer_name}`; emitted identity fallback",
                            node.id
                        ));
                        let _ = writeln!(s, "        # WARNING: undeclared layer `{layer_name}`");
                        let _ = writeln!(s, "        {lhs} = {a}");
                    }
                }
                _ => emit_jax_graph_op(s, node, &lhs, &a, &b, warnings),
            }
            last_var = lhs;
        }
    }
    emit_py_return(s, &plan.output_vars(model, &last_var), "        ");
}

fn jax_module_layer_call(field: &str, kind: &LayerKind, arg: &str) -> String {
    match kind {
        LayerKind::Dropout { .. } => format!("self.{field}({arg}, deterministic=deterministic)"),
        _ => format!("self.{field}({arg})"),
    }
}

pub(super) fn emit_jax_graph_op(
    s: &mut String,
    node: &IrNode,
    lhs: &str,
    a: &str,
    b: &str,
    warnings: &mut Vec<String>,
) {
    match &node.op {
        GraphOp::CallLayer { .. } => {}
        GraphOp::Add | GraphOp::ResidualAdd => {
            let _ = writeln!(s, "        {lhs} = {a} + {b}");
        }
        GraphOp::Sub => {
            let _ = writeln!(s, "        {lhs} = {a} - {b}");
        }
        GraphOp::Mul => {
            let _ = writeln!(s, "        {lhs} = {a} * {b}");
        }
        GraphOp::MatMul { transpose_b } => {
            if *transpose_b {
                let _ = writeln!(s, "        {lhs} = jnp.matmul({a}, jnp.swapaxes({b}, -1, -2))");
            } else {
                let _ = writeln!(s, "        {lhs} = jnp.matmul({a}, {b})");
            }
        }
        GraphOp::Scale { factor } => {
            let _ = writeln!(s, "        {lhs} = {a} * {}", fmt_f64(*factor));
        }
        GraphOp::Silu => {
            let _ = writeln!(s, "        {lhs} = jnn.silu({a})");
        }
        GraphOp::Gelu => {
            let _ = writeln!(s, "        {lhs} = jnn.gelu({a})");
        }
        GraphOp::Relu => {
            let _ = writeln!(s, "        {lhs} = jnn.relu({a})");
        }
        GraphOp::Tanh => {
            let _ = writeln!(s, "        {lhs} = jnp.tanh({a})");
        }
        GraphOp::Sigmoid => {
            let _ = writeln!(s, "        {lhs} = jnn.sigmoid({a})");
        }
        GraphOp::Softmax { dim } => {
            let _ = writeln!(s, "        {lhs} = jnn.softmax({a}, axis={dim})");
        }
        GraphOp::LogSoftmax { dim } => {
            let _ = writeln!(s, "        {lhs} = jnn.log_softmax({a}, axis={dim})");
        }
        GraphOp::Reshape { shape } => {
            if shape.is_empty() {
                let _ = writeln!(s, "        {lhs} = {a}");
            } else {
                let _ = writeln!(s, "        {lhs} = jnp.reshape({a}, {})", py_tuple_i64(shape));
            }
        }
        GraphOp::Transpose { dim0, dim1 } => {
            let _ = writeln!(s, "        {lhs} = jnp.swapaxes({a}, {dim0}, {dim1})");
        }
        GraphOp::CausalMask => {
            let _ = writeln!(s, "        {lhs} = _synop_causal_mask({a})");
        }
        GraphOp::RandomNormal { prng_key, shape } => {
            let seed = (fnv1a_u64(prng_key) & 0xffff_ffff) as u32;
            let _ = writeln!(
                s,
                "        {lhs} = jax.random.normal(jax.random.PRNGKey({seed}), {})  # key={prng_key}",
                py_tuple_i64(shape)
            );
        }
        GraphOp::InPlaceFlagged { original_op } => {
            warnings.push(format!(
                "purified InPlaceFlagged op `{original_op}` at node `{}` to pure functional SSA",
                node.id
            ));
            let expr = match original_op.as_str() {
                "add_" | "+=" => format!("{a} + {b}"),
                "sub_" | "-=" => format!("{a} - {b}"),
                "mul_" | "*=" => format!("{a} * {b}"),
                "relu_" => format!("jnn.relu({a})"),
                "silu_" => format!("jnn.silu({a})"),
                "sigmoid_" => format!("jnn.sigmoid({a})"),
                "tanh_" => format!("jnp.tanh({a})"),
                _ => a.to_owned(),
            };
            let _ = writeln!(s, "        # Purified from in-place `{original_op}`");
            let _ = writeln!(s, "        {lhs} = {expr}");
        }
        GraphOp::CustomOp { name, attrs } => {
            warnings.push(format!(
                "custom graph op `{name}` at node `{}` emitted as commented hook",
                node.id
            ));
            let _ = writeln!(
                s,
                "        # HOOK: CustomOp `{name}` attrs={}",
                format_attrs_inline(attrs)
            );
            let _ = writeln!(s, "        {lhs} = {a}");
        }
    }
}
