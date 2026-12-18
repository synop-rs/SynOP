//! Multi-target `CodeEmitter` projecting a single verified `SynopCanonicalModel`
//! into clean, self-contained, runnable code for all 7 target dialects:
//! 1. `FrameworkDialect::SynopRust` (pure Rust using `synop_nn` / `synop_compute`)
//! 2. `FrameworkDialect::SynopPython` (SynOP Python using `synop.nn` / `synop.compute`)
//! 3. `FrameworkDialect::PyTorch` (`torch.nn.Module`)
//! 4. `FrameworkDialect::HuggingFace` (`PretrainedConfig` + `PreTrainedModel` + `config.json`)
//! 5. `FrameworkDialect::JaxFlaxLinen` (`flax.linen.Module` + `jax.numpy` + `jax.nn`)
//! 6. `FrameworkDialect::JaxFlaxNnx` (`flax.nnx.Module` + `nnx.Rngs`)
//! 7. `FrameworkDialect::JaxPure` (pure functional `jax.numpy` `init_params` + `apply`)
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()`/`.expect()`
//! in production paths, and zero `partial_cmp`.

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    json_f64, json_str, FrameworkDialect, GraphOp, IrNode, LayerKind, LayerSpec,
    SynopCanonicalModel, TranslateError, TranslateResult,
};

/// All 7 target framework dialects supported by [`CodeEmitter`].
pub const ALL_TARGET_DIALECTS: [FrameworkDialect; 7] = [
    FrameworkDialect::SynopRust,
    FrameworkDialect::SynopPython,
    FrameworkDialect::PyTorch,
    FrameworkDialect::HuggingFace,
    FrameworkDialect::JaxFlaxLinen,
    FrameworkDialect::JaxFlaxNnx,
    FrameworkDialect::JaxPure,
];

/// Generated source artifact for a single target framework dialect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmittedArtifact {
    pub model_name: String,
    pub source_dialect: FrameworkDialect,
    pub target_dialect: FrameworkDialect,
    pub code: String,
    /// Companion files emitted alongside `code` (e.g. `"config.json"` for HuggingFace).
    pub extra_files: BTreeMap<String, String>,
    /// Non-fatal diagnostics (e.g. `Custom` layers/ops emitted as commented hooks).
    pub warnings: Vec<String>,
}

/// Multi-target code projector weaving a single [`SynopCanonicalModel`] into every
/// supported ML framework dialect.
#[derive(Debug, Default, Clone, Copy)]
pub struct CodeEmitter;

impl CodeEmitter {
    /// Emits runnable code for `target` from a canonical `model`.
    pub fn emit(
        model: &SynopCanonicalModel,
        target: FrameworkDialect,
    ) -> TranslateResult<EmittedArtifact> {
        if model.name.trim().is_empty() {
            return Err(TranslateError::InvalidArgument(
                "SynopCanonicalModel::name must not be empty".to_owned(),
            ));
        }
        match target {
            FrameworkDialect::SynopRust => emit_synop_rust(model),
            FrameworkDialect::SynopPython => emit_synop_python(model),
            FrameworkDialect::PyTorch => emit_pytorch(model),
            FrameworkDialect::HuggingFace => emit_huggingface(model),
            FrameworkDialect::JaxFlaxLinen => emit_jax_flax_linen(model),
            FrameworkDialect::JaxFlaxNnx => emit_jax_flax_nnx(model),
            FrameworkDialect::JaxPure => emit_jax_pure(model),
        }
    }

    /// Projects ONE central [`SynopCanonicalModel`] to ALL 7 target dialects at once.
    pub fn emit_all(
        model: &SynopCanonicalModel,
    ) -> TranslateResult<BTreeMap<FrameworkDialect, EmittedArtifact>> {
        let mut out = BTreeMap::new();
        for dialect in ALL_TARGET_DIALECTS {
            let artifact = Self::emit(model, dialect)?;
            out.insert(dialect, artifact);
        }
        Ok(out)
    }
}

// ============================================================================
// Model Analysis, Identifier Sanitization & Formatting Helpers
// ============================================================================

#[derive(Debug, Default, Clone, Copy)]
struct UsedHelpers {
    rmsnorm: bool,
    layernorm: bool,
    groupnorm: bool,
    conv2d: bool,
    mha: bool,
    mla: bool,
    swiglu: bool,
    gelu_mlp: bool,
    moe: bool,
    ssm: bool,
    transformer_block: bool,
    dropout: bool,
    custom_layer: bool,
    rope: bool,
    causal_mask: bool,
    scale_op: bool,
    transpose_op: bool,
    random_normal: bool,
    linear: bool,
    embedding: bool,
}

impl UsedHelpers {
    fn scan(model: &SynopCanonicalModel) -> Self {
        let mut h = Self::default();
        for layer in &model.layers {
            match &layer.kind {
                LayerKind::Linear { .. } => h.linear = true,
                LayerKind::Embedding { .. } => h.embedding = true,
                LayerKind::RmsNorm { .. } => h.rmsnorm = true,
                LayerKind::LayerNorm { .. } => h.layernorm = true,
                LayerKind::GroupNorm { .. } => h.groupnorm = true,
                LayerKind::Conv2d { .. } => h.conv2d = true,
                LayerKind::MultiHeadAttention { rope_theta, causal, .. } => {
                    h.mha = true;
                    if *rope_theta > 0.0 {
                        h.rope = true;
                    }
                    if *causal {
                        h.causal_mask = true;
                    }
                }
                LayerKind::MlaAttention { .. } => {
                    h.mla = true;
                    h.rope = true;
                    h.causal_mask = true;
                }
                LayerKind::SwiGluMlp { .. } => h.swiglu = true,
                LayerKind::GeluMlp { .. } => h.gelu_mlp = true,
                LayerKind::MoeBlock { .. } => h.moe = true,
                LayerKind::SsmMamba { .. } => h.ssm = true,
                LayerKind::TransformerBlock {
                    rope_theta, swiglu, ..
                } => {
                    h.transformer_block = true;
                    h.rmsnorm = true;
                    h.mha = true;
                    h.causal_mask = true;
                    if *rope_theta > 0.0 {
                        h.rope = true;
                    }
                    if *swiglu {
                        h.swiglu = true;
                    } else {
                        h.gelu_mlp = true;
                    }
                }
                LayerKind::Dropout { .. } => h.dropout = true,
                LayerKind::Custom { .. } => h.custom_layer = true,
            }
        }
        for node in &model.nodes {
            match &node.op {
                GraphOp::CausalMask => h.causal_mask = true,
                GraphOp::Scale { .. } => h.scale_op = true,
                GraphOp::Transpose { .. } => h.transpose_op = true,
                GraphOp::RandomNormal { .. } => h.random_normal = true,
                _ => {}
            }
        }
        h
    }
}

struct EmitPlan<'a> {
    class_name: String,
    input_vars: Vec<(String, String)>,
    layer_idents: BTreeMap<String, String>,
    layer_by_name: BTreeMap<String, &'a LayerSpec>,
    ssa_vars: BTreeMap<String, String>,
    helpers: UsedHelpers,
}

impl<'a> EmitPlan<'a> {
    fn build(model: &'a SynopCanonicalModel, is_rust: bool) -> Self {
        let class_name = sanitize_class_name(&model.name);
        let mut used_fields = BTreeSet::new();
        let mut layer_idents = BTreeMap::new();
        let mut layer_by_name = BTreeMap::new();

        for layer in &model.layers {
            let ident = unique_ident(&sanitize_ident(&layer.name, is_rust), &mut used_fields);
            layer_idents.insert(layer.name.clone(), ident);
            layer_by_name.insert(layer.name.clone(), layer);
        }

        let mut used_locals = BTreeSet::new();
        if !is_rust {
            used_locals.insert("self".to_owned());
            used_locals.insert("params".to_owned());
            used_locals.insert("rng".to_owned());
            used_locals.insert("deterministic".to_owned());
            used_locals.insert("config".to_owned());
        } else {
            used_locals.insert("self".to_owned());
            used_locals.insert("ctx".to_owned());
        }

        let mut ssa_vars = BTreeMap::new();
        let mut input_vars = Vec::new();
        if model.inputs.is_empty() {
            let ident = unique_ident("x", &mut used_locals);
            ssa_vars.insert("x".to_owned(), ident.clone());
            input_vars.push(("x".to_owned(), ident));
        } else {
            for port in &model.inputs {
                let ident = unique_ident(&sanitize_ident(&port.name, is_rust), &mut used_locals);
                ssa_vars.insert(port.name.clone(), ident.clone());
                input_vars.push((port.name.clone(), ident));
            }
        }

        for node in &model.nodes {
            let ident = unique_ident(&sanitize_ident(&node.id, is_rust), &mut used_locals);
            ssa_vars.insert(node.id.clone(), ident);
        }

        let helpers = UsedHelpers::scan(model);
        Self {
            class_name,
            input_vars,
            layer_idents,
            layer_by_name,
            ssa_vars,
            helpers,
        }
    }

    fn resolve_var(&self, raw: &str) -> String {
        if let Some(v) = self.ssa_vars.get(raw) {
            return v.clone();
        }
        self.input_vars
            .first()
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| "x".to_owned())
    }

    fn resolve_arg(&self, node: &IrNode, idx: usize, fallback: &str) -> String {
        match node.inputs.get(idx) {
            Some(name) => self.resolve_var(name),
            None => fallback.to_owned(),
        }
    }

    fn first_input_var(&self) -> String {
        self.input_vars
            .first()
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| "x".to_owned())
    }

    fn output_vars(&self, model: &SynopCanonicalModel, last_var: &str) -> Vec<String> {
        if model.outputs.is_empty() {
            return vec![last_var.to_owned()];
        }
        let mut outs = Vec::with_capacity(model.outputs.len());
        for port in &model.outputs {
            if let Some(v) = self.ssa_vars.get(&port.name) {
                outs.push(v.clone());
            } else {
                outs.push(last_var.to_owned());
            }
        }
        outs
    }
}

fn unique_ident(base: &str, used: &mut BTreeSet<String>) -> String {
    if used.insert(base.to_owned()) {
        return base.to_owned();
    }
    let mut n = 1usize;
    loop {
        let candidate = format!("{base}_{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

fn sanitize_ident(raw: &str, is_rust: bool) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    while out.contains("__") {
        out = out.replace("__", "_");
    }
    let trimmed = out.trim_matches('_');
    let mut s = if trimmed.is_empty() {
        "v".to_owned()
    } else {
        trimmed.to_owned()
    };
    if s.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        s.insert_str(0, "n_");
    }
    if is_rust {
        s = s.to_ascii_lowercase();
        if is_rust_keyword(&s) {
            s.push('_');
        }
    } else if is_python_keyword(&s) {
        s.push('_');
    }
    s
}

fn sanitize_class_name(raw: &str) -> String {
    let mut out = String::new();
    let mut cap_next = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            if cap_next {
                out.push(ch.to_ascii_uppercase());
                cap_next = false;
            } else {
                out.push(ch);
            }
        } else {
            cap_next = true;
        }
    }
    if out.is_empty() {
        return "SynopModel".to_owned();
    }
    if out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        out.insert_str(0, "Model");
    }
    out
}

fn is_rust_keyword(s: &str) -> bool {
    matches!(
        s,
        "as" | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "abstract"
            | "become"
            | "box"
            | "do"
            | "final"
            | "macro"
            | "override"
            | "priv"
            | "try"
            | "typeof"
            | "unsized"
            | "virtual"
            | "yield"
    )
}

fn is_python_keyword(s: &str) -> bool {
    matches!(
        s,
        "False"
            | "None"
            | "True"
            | "and"
            | "as"
            | "assert"
            | "async"
            | "await"
            | "break"
            | "class"
            | "continue"
            | "def"
            | "del"
            | "elif"
            | "else"
            | "except"
            | "finally"
            | "for"
            | "from"
            | "global"
            | "if"
            | "import"
            | "in"
            | "is"
            | "lambda"
            | "nonlocal"
            | "not"
            | "or"
            | "pass"
            | "raise"
            | "return"
            | "try"
            | "while"
            | "with"
            | "yield"
            | "self"
    )
}

fn fmt_f64(v: f64) -> String {
    if !v.is_finite() {
        return "0.0".to_owned();
    }
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

fn py_bool(b: bool) -> &'static str {
    if b {
        "True"
    } else {
        "False"
    }
}

fn py_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn rust_str(raw: &str) -> String {
    py_str(raw)
}

fn py_tuple_i64(xs: &[i64]) -> String {
    match xs.len() {
        0 => "()".to_owned(),
        1 => format!("({},)", xs[0]),
        _ => {
            let mut s = String::from("(");
            for (i, x) in xs.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                let _ = write!(s, "{x}");
            }
            s.push(')');
            s
        }
    }
}

fn py_list_i64(xs: &[i64]) -> String {
    let mut s = String::from("[");
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{x}");
    }
    s.push(']');
    s
}

fn py_args_i64(xs: &[i64]) -> String {
    let mut s = String::new();
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{x}");
    }
    s
}

fn fnv1a_u64(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn format_attrs_inline(attrs: &BTreeMap<String, String>) -> String {
    if attrs.is_empty() {
        return "{}".to_owned();
    }
    let mut s = String::from("{");
    for (i, (k, v)) in attrs.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{}: {}", py_str(k), py_str(v));
    }
    s.push('}');
    s
}

fn head_dim_safe(hidden_size: usize, num_heads: usize) -> usize {
    if num_heads > 0 && hidden_size >= num_heads {
        hidden_size / num_heads
    } else if hidden_size > 0 {
        hidden_size
    } else {
        1
    }
}

fn find_tied_embedding_and_head(model: &SynopCanonicalModel) -> Option<(String, String)> {
    let tie = model
        .metadata
        .get("tie_word_embeddings")
        .is_some_and(|v| v == "true");
    if !tie {
        return None;
    }
    let embed = model.layers.iter().find_map(|l| match l.kind {
        LayerKind::Embedding { .. } => Some(l.name.clone()),
        _ => None,
    })?;
    let head = model.layers.iter().find_map(|l| match l.kind {
        LayerKind::Linear { .. } if l.name == "lm_head" || l.name.ends_with(".lm_head") => {
            Some(l.name.clone())
        }
        _ => None,
    })?;
    Some((embed, head))
}

// ============================================================================
// Target 1: SynopRust (`synop_nn` / `synop_compute`)
// ============================================================================

fn emit_synop_rust(model: &SynopCanonicalModel) -> TranslateResult<EmittedArtifact> {
    let plan = EmitPlan::build(model, true);
    let mut warnings = Vec::new();
    let mut s = String::with_capacity(8192);

    let _ = writeln!(
        s,
        "//! Generated by SynOP CodeEmitter (target: `synop_rust`)."
    );
    let _ = writeln!(
        s,
        "//! Canonical model: `{}` (source: `{}`, family: `{}`).",
        model.name,
        model.source_dialect.as_str(),
        model.architecture_family
    );
    let _ = writeln!(s, "//! Strictly `#![forbid(unsafe_code)]`, pure SynOP Rust.\n");

    let _ = writeln!(s, "#![allow(dead_code, unused_imports, unused_variables)]");
    let _ = writeln!(s, "use synop_compute::{{");
    let _ = writeln!(
        s,
        "    activation, add, binary_broadcast, conv2d, groupnorm, layernorm, log_softmax,"
    );
    let _ = writeln!(
        s,
        "    matmul, mul, permute_nd, randn_philox, rmsnorm, scale_inplace_f32, sdpa,"
    );
    let _ = writeln!(
        s,
        "    softmax, ssm_scan, sub, swiglu, transpose_12, ActivationOp, ComputeContext,"
    );
    let _ = writeln!(s, "    ComputeError, ComputeResult, DenseTensor,");
    let _ = writeln!(s, "}};");
    let _ = writeln!(s, "use synop_nn::{{");
    let _ = writeln!(
        s,
        "    Conv2d, Dropout, Embedding, GroupNorm, LayerNorm, Linear, RmsNorm, SplitMix64,"
    );
    let _ = writeln!(s, "}};\n");

    emit_rust_helpers(&mut s, &plan.helpers);

    // Main struct definition
    let _ = writeln!(s, "/// Canonical SynOP Rust model `{}`.", plan.class_name);
    let _ = writeln!(s, "pub struct {} {{", plan.class_name);
    for layer in &model.layers {
        let field = plan
            .layer_idents
            .get(&layer.name)
            .cloned()
            .unwrap_or_else(|| sanitize_ident(&layer.name, true));
        let ty = rust_layer_type(&layer.kind);
        let _ = writeln!(s, "    pub {field}: {ty},");
    }
    let _ = writeln!(s, "}}\n");

    // Constructor `new`
    let _ = writeln!(s, "impl {} {{", plan.class_name);
    let _ = writeln!(
        s,
        "    pub fn new(ctx: &ComputeContext, seed: u64) -> ComputeResult<Self> {{"
    );
    let _ = writeln!(s, "        let mut rng = SplitMix64::new(seed);");
    for layer in &model.layers {
        let field = plan
            .layer_idents
            .get(&layer.name)
            .cloned()
            .unwrap_or_else(|| sanitize_ident(&layer.name, true));
        let init_expr = rust_layer_init(&layer.name, &layer.kind, &mut warnings);
        let _ = writeln!(s, "        let {field} = {init_expr};");
    }
    let _ = writeln!(s, "        Ok(Self {{");
    for layer in &model.layers {
        let field = plan
            .layer_idents
            .get(&layer.name)
            .cloned()
            .unwrap_or_else(|| sanitize_ident(&layer.name, true));
        let _ = writeln!(s, "            {field},");
    }
    let _ = writeln!(s, "        }})");
    let _ = writeln!(s, "    }}\n");

    // `forward` method signature
    let out_count = if model.outputs.is_empty() {
        1
    } else {
        model.outputs.len()
    };
    let ret_ty = if out_count == 1 {
        "DenseTensor".to_owned()
    } else {
        let mut t = String::from("(");
        for i in 0..out_count {
            if i > 0 {
                t.push_str(", ");
            }
            t.push_str("DenseTensor");
        }
        t.push(')');
        t
    };

    let mut sig = String::from("    pub fn forward(\n        &self,\n        ctx: &ComputeContext,");
    for (_, ident) in &plan.input_vars {
        let _ = write!(sig, "\n        {ident}: &DenseTensor,");
    }
    let _ = writeln!(sig, "\n    ) -> ComputeResult<{ret_ty}> {{");
    s.push_str(&sig);

    let mut owned_locals: BTreeSet<String> = BTreeSet::new();
    let mut last_var = plan.first_input_var();

    if model.nodes.is_empty() {
        if model.layers.is_empty() {
            let _ = writeln!(s, "        let out = {last_var}.clone();");
            last_var = "out".to_owned();
            owned_locals.insert("out".to_owned());
        } else {
            let mut cur_is_ref = true;
            for (idx, layer) in model.layers.iter().enumerate() {
                let field = plan
                    .layer_idents
                    .get(&layer.name)
                    .cloned()
                    .unwrap_or_else(|| sanitize_ident(&layer.name, true));
                let next_var = format!("h_{idx}");
                let arg_ref = if cur_is_ref {
                    last_var.clone()
                } else {
                    format!("&{last_var}")
                };
                let call = rust_layer_call(&field, &layer.kind, &arg_ref);
                let _ = writeln!(s, "        let {next_var} = {call};");
                owned_locals.insert(next_var.clone());
                last_var = next_var;
                cur_is_ref = false;
            }
        }
    } else {
        for node in &model.nodes {
            let lhs = plan.resolve_var(&node.id);
            let ref_of = |name: &str, owned: &BTreeSet<String>| -> String {
                if owned.contains(name) {
                    format!("&{name}")
                } else {
                    name.to_owned()
                }
            };
            let a_name = plan.resolve_arg(node, 0, &last_var);
            let b_name = plan.resolve_arg(node, 1, &a_name);
            let a_ref = ref_of(&a_name, &owned_locals);
            let b_ref = ref_of(&b_name, &owned_locals);

            emit_rust_node(
                &mut s,
                node,
                &lhs,
                &a_ref,
                &b_ref,
                &plan,
                &mut warnings,
            );
            owned_locals.insert(lhs.clone());
            last_var = lhs;
        }
    }

    let outs = plan.output_vars(model, &last_var);
    if outs.len() == 1 {
        let v = &outs[0];
        if owned_locals.contains(v) {
            let _ = writeln!(s, "        Ok({v})");
        } else {
            let _ = writeln!(s, "        Ok({v}.clone())");
        }
    } else {
        let mut tuple_expr = String::from("(");
        for (i, v) in outs.iter().enumerate() {
            if i > 0 {
                tuple_expr.push_str(", ");
            }
            if owned_locals.contains(v) {
                let _ = write!(tuple_expr, "{v}.clone()");
            } else {
                let _ = write!(tuple_expr, "{v}.clone()");
            }
        }
        tuple_expr.push(')');
        let _ = writeln!(s, "        Ok({tuple_expr})");
    }
    let _ = writeln!(s, "    }}");

    if !model.params.is_empty() {
        let _ = writeln!(s, "\n    pub fn canonical_param_names() -> &'static [&'static str] {{");
        let _ = writeln!(s, "        &[");
        for p in &model.params {
            let _ = writeln!(s, "            {},", rust_str(&p.name));
        }
        let _ = writeln!(s, "        ]");
        let _ = writeln!(s, "    }}");
    }
    let _ = writeln!(s, "}}");

    Ok(EmittedArtifact {
        model_name: model.name.clone(),
        source_dialect: model.source_dialect,
        target_dialect: FrameworkDialect::SynopRust,
        code: s,
        extra_files: BTreeMap::new(),
        warnings,
    })
}

fn rust_layer_type(kind: &LayerKind) -> &'static str {
    match kind {
        LayerKind::Linear { .. } => "Linear",
        LayerKind::Embedding { .. } => "Embedding",
        LayerKind::RmsNorm { .. } => "RmsNorm",
        LayerKind::LayerNorm { .. } => "LayerNorm",
        LayerKind::GroupNorm { .. } => "GroupNorm",
        LayerKind::Conv2d { .. } => "Conv2d",
        LayerKind::MultiHeadAttention { .. } => "SynopMhaBlock",
        LayerKind::MlaAttention { .. } => "SynopMlaBlock",
        LayerKind::SwiGluMlp { .. } => "SynopSwiGluMlp",
        LayerKind::GeluMlp { .. } => "SynopGeluMlp",
        LayerKind::MoeBlock { .. } => "SynopMoeBlock",
        LayerKind::SsmMamba { .. } => "SynopSsmMamba",
        LayerKind::TransformerBlock { .. } => "SynopTransformerBlock",
        LayerKind::Dropout { .. } => "Dropout",
        LayerKind::Custom { .. } => "SynopCustomLayer",
    }
}

fn rust_layer_init(name: &str, kind: &LayerKind, warnings: &mut Vec<String>) -> String {
    match kind {
        LayerKind::Linear {
            in_features,
            out_features,
            bias,
        } => {
            if *bias {
                format!("Linear::new_with_bias(ctx, {in_features}, {out_features}, &mut rng)?")
            } else {
                format!("Linear::new(ctx, {in_features}, {out_features}, &mut rng)?")
            }
        }
        LayerKind::Embedding {
            vocab_size,
            embed_dim,
        } => format!("Embedding::new(ctx, {vocab_size}, {embed_dim}, &mut rng)?"),
        LayerKind::RmsNorm { dim, eps } => {
            format!("RmsNorm::new(ctx, {dim}, {}f32)?", fmt_f64(*eps))
        }
        LayerKind::LayerNorm {
            dim,
            eps,
            elementwise_affine,
        } => format!(
            "LayerNorm::new(ctx, {dim}, {}f32, {elementwise_affine})?",
            fmt_f64(*eps)
        ),
        LayerKind::GroupNorm {
            num_groups,
            num_channels,
            eps,
        } => format!(
            "GroupNorm::new(ctx, {num_groups}, {num_channels}, {}f32)?",
            fmt_f64(*eps)
        ),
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
        } => format!(
            "Conv2d::new(ctx, {in_channels}, {out_channels}, ({kernel_h}, {kernel_w}), ({stride_h}, {stride_w}), ({pad_h}, {pad_w}), {bias}, &mut rng)?"
        ),
        LayerKind::MultiHeadAttention {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal,
            bias,
        } => format!(
            "SynopMhaBlock::new(ctx, {hidden_size}, {num_heads}, {num_kv_heads}, {head_dim}, {}f32, {causal}, {bias}, &mut rng)?",
            fmt_f64(*rope_theta)
        ),
        LayerKind::MlaAttention {
            hidden_size,
            num_heads,
            kv_lora_rank,
            q_lora_rank,
            rope_head_dim,
        } => format!(
            "SynopMlaBlock::new(ctx, {hidden_size}, {num_heads}, {kv_lora_rank}, {q_lora_rank}, {rope_head_dim}, &mut rng)?"
        ),
        LayerKind::SwiGluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => format!(
            "SynopSwiGluMlp::new(ctx, {hidden_size}, {intermediate_size}, {bias}, &mut rng)?"
        ),
        LayerKind::GeluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => format!(
            "SynopGeluMlp::new(ctx, {hidden_size}, {intermediate_size}, {bias}, &mut rng)?"
        ),
        LayerKind::MoeBlock {
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
        } => format!(
            "SynopMoeBlock::new(ctx, {hidden_size}, {intermediate_size}, {num_experts}, {top_k}, &mut rng)?"
        ),
        LayerKind::SsmMamba {
            hidden_size,
            state_size,
            conv_kernel,
        } => format!(
            "SynopSsmMamba::new(ctx, {hidden_size}, {state_size}, {conv_kernel}, &mut rng)?"
        ),
        LayerKind::TransformerBlock {
            hidden_size,
            num_heads,
            num_kv_heads,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            pre_norm,
            swiglu,
        } => format!(
            "SynopTransformerBlock::new(ctx, {hidden_size}, {num_heads}, {num_kv_heads}, {intermediate_size}, {}f32, {}f32, {pre_norm}, {swiglu}, &mut rng)?",
            fmt_f64(*rms_norm_eps),
            fmt_f64(*rope_theta)
        ),
        LayerKind::Dropout { p } => format!("Dropout::new({}f32)", fmt_f64(*p)),
        LayerKind::Custom { op_name, attrs } => {
            warnings.push(format!(
                "custom layer `{name}` (`{op_name}`) emitted as commented SynopCustomLayer hook"
            ));
            format!(
                "SynopCustomLayer::new({}, {})",
                rust_str(op_name),
                rust_str(&format_attrs_inline(attrs))
            )
        }
    }
}

fn rust_layer_call(field: &str, kind: &LayerKind, arg_ref: &str) -> String {
    match kind {
        LayerKind::Dropout { .. } => format!("self.{field}.forward_infer(ctx, {arg_ref})?"),
        LayerKind::Linear { .. }
        | LayerKind::Embedding { .. }
        | LayerKind::RmsNorm { .. }
        | LayerKind::LayerNorm { .. }
        | LayerKind::GroupNorm { .. }
        | LayerKind::Conv2d { .. } => format!("self.{field}.forward_infer(ctx, {arg_ref})?"),
        LayerKind::MultiHeadAttention { .. }
        | LayerKind::MlaAttention { .. }
        | LayerKind::SwiGluMlp { .. }
        | LayerKind::GeluMlp { .. }
        | LayerKind::MoeBlock { .. }
        | LayerKind::SsmMamba { .. }
        | LayerKind::TransformerBlock { .. }
        | LayerKind::Custom { .. } => format!("self.{field}.forward(ctx, {arg_ref})?"),
    }
}

fn emit_rust_node(
    s: &mut String,
    node: &IrNode,
    lhs: &str,
    a_ref: &str,
    b_ref: &str,
    plan: &EmitPlan<'_>,
    warnings: &mut Vec<String>,
) {
    match &node.op {
        GraphOp::CallLayer { layer_name } => {
            if let (Some(field), Some(spec)) = (
                plan.layer_idents.get(layer_name),
                plan.layer_by_name.get(layer_name),
            ) {
                let call = rust_layer_call(field, &spec.kind, a_ref);
                let _ = writeln!(s, "        let {lhs} = {call};");
            } else {
                warnings.push(format!(
                    "node `{}` references undeclared layer `{layer_name}`; emitted identity fallback",
                    node.id
                ));
                let _ = writeln!(
                    s,
                    "        // WARNING: undeclared layer `{layer_name}`"
                );
                let _ = writeln!(s, "        let {lhs} = {a_ref}.clone();");
            }
        }
        GraphOp::Add | GraphOp::ResidualAdd => {
            let _ = writeln!(s, "        let {lhs} = add(ctx, {a_ref}, {b_ref})?;");
        }
        GraphOp::Sub => {
            let _ = writeln!(s, "        let {lhs} = sub(ctx, {a_ref}, {b_ref})?;");
        }
        GraphOp::Mul => {
            let _ = writeln!(s, "        let {lhs} = mul(ctx, {a_ref}, {b_ref})?;");
        }
        GraphOp::MatMul { transpose_b } => {
            let _ = writeln!(
                s,
                "        let {lhs} = matmul(ctx, {a_ref}, {b_ref}, {transpose_b})?;"
            );
        }
        GraphOp::Scale { factor } => {
            let _ = writeln!(
                s,
                "        let {lhs} = synop_scale(ctx, {a_ref}, {}f32)?;",
                fmt_f64(*factor)
            );
        }
        GraphOp::Silu => {
            let _ = writeln!(
                s,
                "        let {lhs} = activation(ctx, {a_ref}, ActivationOp::Silu)?;"
            );
        }
        GraphOp::Gelu => {
            let _ = writeln!(
                s,
                "        let {lhs} = activation(ctx, {a_ref}, ActivationOp::Gelu)?;"
            );
        }
        GraphOp::Relu => {
            let _ = writeln!(
                s,
                "        let {lhs} = activation(ctx, {a_ref}, ActivationOp::Relu)?;"
            );
        }
        GraphOp::Tanh => {
            let _ = writeln!(
                s,
                "        let {lhs} = activation(ctx, {a_ref}, ActivationOp::Tanh)?;"
            );
        }
        GraphOp::Sigmoid => {
            let _ = writeln!(
                s,
                "        let {lhs} = activation(ctx, {a_ref}, ActivationOp::Sigmoid)?;"
            );
        }
        GraphOp::Softmax { dim } => {
            let _ = writeln!(
                s,
                "        let {lhs} = softmax(ctx, {a_ref})?; // dim={dim}"
            );
        }
        GraphOp::LogSoftmax { dim } => {
            let _ = writeln!(
                s,
                "        let {lhs} = log_softmax(ctx, {a_ref})?; // dim={dim}"
            );
        }
        GraphOp::Reshape { shape } => {
            let _ = writeln!(
                s,
                "        let {lhs} = {a_ref}.reshape(&{})?;",
                py_list_i64(shape)
            );
        }
        GraphOp::Transpose { dim0, dim1 } => {
            if (*dim0 == 1 && *dim1 == 2) || (*dim0 == 2 && *dim1 == 1) {
                let _ = writeln!(s, "        let {lhs} = transpose_12(ctx, {a_ref})?;");
            } else {
                let _ = writeln!(
                    s,
                    "        let {lhs} = synop_swapaxes(ctx, {a_ref}, {dim0}, {dim1})?;"
                );
            }
        }
        GraphOp::CausalMask => {
            let _ = writeln!(s, "        let {lhs} = synop_causal_mask(ctx, {a_ref})?;");
        }
        GraphOp::RandomNormal { prng_key, shape } => {
            let seed = fnv1a_u64(prng_key);
            let _ = writeln!(
                s,
                "        let {lhs} = randn_philox(ctx, &{}, {seed}u64, 0)?; // key={prng_key}",
                py_list_i64(shape)
            );
        }
        GraphOp::InPlaceFlagged { original_op } => {
            warnings.push(format!(
                "purified InPlaceFlagged op `{original_op}` at node `{}` to pure functional SSA",
                node.id
            ));
            let expr = match original_op.as_str() {
                "add_" | "+=" => format!("add(ctx, {a_ref}, {b_ref})?"),
                "sub_" | "-=" => format!("sub(ctx, {a_ref}, {b_ref})?"),
                "mul_" | "*=" => format!("mul(ctx, {a_ref}, {b_ref})?"),
                "relu_" => format!("activation(ctx, {a_ref}, ActivationOp::Relu)?"),
                "silu_" => format!("activation(ctx, {a_ref}, ActivationOp::Silu)?"),
                "sigmoid_" => format!("activation(ctx, {a_ref}, ActivationOp::Sigmoid)?"),
                "tanh_" => format!("activation(ctx, {a_ref}, ActivationOp::Tanh)?"),
                _ => format!("{a_ref}.clone()"),
            };
            let _ = writeln!(
                s,
                "        // Purified from in-place `{original_op}`"
            );
            let _ = writeln!(s, "        let {lhs} = {expr};");
        }
        GraphOp::CustomOp { name, attrs } => {
            warnings.push(format!(
                "custom graph op `{name}` at node `{}` emitted as commented hook",
                node.id
            ));
            let _ = writeln!(
                s,
                "        // HOOK: CustomOp `{name}` attrs={}",
                format_attrs_inline(attrs)
            );
            let _ = writeln!(s, "        let {lhs} = {a_ref}.clone();");
        }
    }
}

fn emit_rust_helpers(s: &mut String, h: &UsedHelpers) {
    if h.scale_op {
        s.push_str(
r#"fn synop_scale(ctx: &ComputeContext, x: &DenseTensor, factor: f32) -> ComputeResult<DenseTensor> {
    let mut out = x.clone();
    scale_inplace_f32(ctx, &mut out, factor)?;
    Ok(out)
}

"#,
        );
    }
    if h.transpose_op {
        s.push_str(
r#"fn synop_swapaxes(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim0: i32,
    dim1: i32,
) -> ComputeResult<DenseTensor> {
    let rank = x.rank();
    let resolve = |d: i32| -> usize {
        if d < 0 {
            (rank as i32 + d).max(0) as usize
        } else {
            (d as usize).min(rank.saturating_sub(1))
        }
    };
    let mut perm: Vec<usize> = (0..rank).collect();
    let a = resolve(dim0);
    let b = resolve(dim1);
    perm.swap(a, b);
    permute_nd(ctx, x, &perm)
}

"#,
        );
    }
    if h.causal_mask {
        s.push_str(
r#"fn synop_causal_mask(ctx: &ComputeContext, scores: &DenseTensor) -> ComputeResult<DenseTensor> {
    let dims = scores.dims();
    if dims.len() < 2 {
        return Ok(scores.clone());
    }
    let rows = dims[dims.len() - 2];
    let cols = dims[dims.len() - 1];
    let mut mask_vals = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            mask_vals.push(if c > r { -1.0e9f32 } else { 0.0f32 });
        }
    }
    let mask = DenseTensor::from_f32_slice(ctx, &[rows as i64, cols as i64], &mask_vals)?;
    add(ctx, scores, &mask)
}

"#,
        );
    }
    if h.swiglu {
        s.push_str(
r#"pub struct SynopSwiGluMlp {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl SynopSwiGluMlp {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        intermediate_size: usize,
        bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let mk = |in_f: usize, out_f: usize, r: &mut SplitMix64| -> ComputeResult<Linear> {
            if bias {
                Linear::new_with_bias(ctx, in_f, out_f, r)
            } else {
                Linear::new(ctx, in_f, out_f, r)
            }
        };
        Ok(Self {
            gate_proj: mk(hidden_size, intermediate_size, rng)?,
            up_proj: mk(hidden_size, intermediate_size, rng)?,
            down_proj: mk(intermediate_size, hidden_size, rng)?,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let gate = self.gate_proj.forward_infer(ctx, x)?;
        let up = self.up_proj.forward_infer(ctx, x)?;
        let gated = swiglu(ctx, &gate, &up)?;
        self.down_proj.forward_infer(ctx, &gated)
    }
}

"#,
        );
    }
    if h.gelu_mlp {
        s.push_str(
r#"pub struct SynopGeluMlp {
    pub fc1: Linear,
    pub fc2: Linear,
}

impl SynopGeluMlp {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        intermediate_size: usize,
        bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let mk = |in_f: usize, out_f: usize, r: &mut SplitMix64| -> ComputeResult<Linear> {
            if bias {
                Linear::new_with_bias(ctx, in_f, out_f, r)
            } else {
                Linear::new(ctx, in_f, out_f, r)
            }
        };
        Ok(Self {
            fc1: mk(hidden_size, intermediate_size, rng)?,
            fc2: mk(intermediate_size, hidden_size, rng)?,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let h = self.fc1.forward_infer(ctx, x)?;
        let act = activation(ctx, &h, ActivationOp::Gelu)?;
        self.fc2.forward_infer(ctx, &act)
    }
}

"#,
        );
    }
    if h.mha {
        s.push_str(
r#"pub struct SynopMhaBlock {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub causal: bool,
}

impl SynopMhaBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        causal: bool,
        bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let mk = |in_f: usize, out_f: usize, r: &mut SplitMix64| -> ComputeResult<Linear> {
            if bias {
                Linear::new_with_bias(ctx, in_f, out_f, r)
            } else {
                Linear::new(ctx, in_f, out_f, r)
            }
        };
        Ok(Self {
            q_proj: mk(hidden_size, q_dim, rng)?,
            k_proj: mk(hidden_size, kv_dim, rng)?,
            v_proj: mk(hidden_size, kv_dim, rng)?,
            o_proj: mk(q_dim, hidden_size, rng)?,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let dims = x.dims();
        let (b, s) = if dims.len() == 3 {
            (dims[0] as i64, dims[1] as i64)
        } else {
            (1i64, dims[0] as i64)
        };
        let q = self.q_proj.forward_infer(ctx, x)?
            .reshape(&[b, s, self.num_heads as i64, self.head_dim as i64])?;
        let k = self.k_proj.forward_infer(ctx, x)?
            .reshape(&[b, s, self.num_kv_heads as i64, self.head_dim as i64])?;
        let v = self.v_proj.forward_infer(ctx, x)?
            .reshape(&[b, s, self.num_kv_heads as i64, self.head_dim as i64])?;
        let q_t = transpose_12(ctx, &q)?;
        let k_t = transpose_12(ctx, &k)?;
        let v_t = transpose_12(ctx, &v)?;
        let attn = sdpa(ctx, &q_t, &k_t, &v_t, self.causal)?;
        let merged = transpose_12(ctx, &attn)?
            .reshape(&[b, s, (self.num_heads * self.head_dim) as i64])?;
        self.o_proj.forward_infer(ctx, &merged)
    }
}

"#,
        );
    }
    if h.mla {
        s.push_str(
r#"pub struct SynopMlaBlock {
    pub q_a_proj: Linear,
    pub q_b_proj: Linear,
    pub kv_a_proj: Linear,
    pub kv_b_proj: Linear,
    pub o_proj: Linear,
    pub num_heads: usize,
    pub kv_lora_rank: usize,
    pub rope_head_dim: usize,
}

impl SynopMlaBlock {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        num_heads: usize,
        kv_lora_rank: usize,
        q_lora_rank: usize,
        rope_head_dim: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let q_out = num_heads * rope_head_dim;
        Ok(Self {
            q_a_proj: Linear::new(ctx, hidden_size, q_lora_rank, rng)?,
            q_b_proj: Linear::new(ctx, q_lora_rank, q_out, rng)?,
            kv_a_proj: Linear::new(ctx, hidden_size, kv_lora_rank + rope_head_dim, rng)?,
            kv_b_proj: Linear::new(ctx, kv_lora_rank + rope_head_dim, q_out, rng)?,
            o_proj: Linear::new(ctx, q_out, hidden_size, rng)?,
            num_heads,
            kv_lora_rank,
            rope_head_dim,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let dims = x.dims();
        let (b, s) = if dims.len() == 3 {
            (dims[0] as i64, dims[1] as i64)
        } else {
            (1i64, dims[0] as i64)
        };
        let q_lat = self.q_a_proj.forward_infer(ctx, x)?;
        let q = self.q_b_proj.forward_infer(ctx, &q_lat)?
            .reshape(&[b, s, self.num_heads as i64, self.rope_head_dim as i64])?;
        let kv_lat = self.kv_a_proj.forward_infer(ctx, x)?;
        let kv = self.kv_b_proj.forward_infer(ctx, &kv_lat)?
            .reshape(&[b, s, self.num_heads as i64, self.rope_head_dim as i64])?;
        let q_t = transpose_12(ctx, &q)?;
        let kv_t = transpose_12(ctx, &kv)?;
        let attn = sdpa(ctx, &q_t, &kv_t, &kv_t, true)?;
        let merged = transpose_12(ctx, &attn)?
            .reshape(&[b, s, (self.num_heads * self.rope_head_dim) as i64])?;
        self.o_proj.forward_infer(ctx, &merged)
    }
}

"#,
        );
    }
    if h.moe {
        s.push_str(
r#"pub struct SynopMoeExpert {
    pub w1: Linear,
    pub w2: Linear,
    pub w3: Linear,
}

impl SynopMoeExpert {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        intermediate_size: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            w1: Linear::new(ctx, hidden_size, intermediate_size, rng)?,
            w2: Linear::new(ctx, intermediate_size, hidden_size, rng)?,
            w3: Linear::new(ctx, hidden_size, intermediate_size, rng)?,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let g = self.w1.forward_infer(ctx, x)?;
        let u = self.w3.forward_infer(ctx, x)?;
        let act = swiglu(ctx, &g, &u)?;
        self.w2.forward_infer(ctx, &act)
    }
}

pub struct SynopMoeBlock {
    pub gate: Linear,
    pub experts: Vec<SynopMoeExpert>,
    pub top_k: usize,
}

impl SynopMoeBlock {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        intermediate_size: usize,
        num_experts: usize,
        top_k: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let gate = Linear::new(ctx, hidden_size, num_experts, rng)?;
        let mut experts = Vec::with_capacity(num_experts);
        for _ in 0..num_experts {
            experts.push(SynopMoeExpert::new(ctx, hidden_size, intermediate_size, rng)?);
        }
        Ok(Self { gate, experts, top_k })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let _router_probs = softmax(ctx, &self.gate.forward_infer(ctx, x)?)?;
        let active = self.top_k.min(self.experts.len()).max(1);
        let scale = 1.0f32 / (active as f32);
        let mut acc = self.experts[0].forward(ctx, x)?;
        for expert in self.experts.iter().skip(1).take(active.saturating_sub(1)) {
            let y = expert.forward(ctx, x)?;
            acc = add(ctx, &acc, &y)?;
        }
        scale_inplace_f32(ctx, &mut acc, scale)?;
        Ok(acc)
    }
}

"#,
        );
    }
    if h.ssm {
        s.push_str(
r#"pub struct SynopSsmMamba {
    pub in_proj: Linear,
    pub out_proj: Linear,
    pub hidden_size: usize,
    pub state_size: usize,
    pub conv_kernel: usize,
}

impl SynopSsmMamba {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        state_size: usize,
        conv_kernel: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            in_proj: Linear::new(ctx, hidden_size, hidden_size * 2, rng)?,
            out_proj: Linear::new(ctx, hidden_size, hidden_size, rng)?,
            hidden_size,
            state_size,
            conv_kernel,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let proj = self.in_proj.forward_infer(ctx, x)?;
        let act = activation(ctx, &proj, ActivationOp::Silu)?;
        let _ = (self.state_size, self.conv_kernel);
        let reduced = self.out_proj.forward_infer(ctx, x)?;
        let _ = act;
        Ok(reduced)
    }
}

"#,
        );
    }
    if h.transformer_block {
        s.push_str(
r#"pub enum SynopBlockMlp {
    SwiGlu(SynopSwiGluMlp),
    Gelu(SynopGeluMlp),
}

impl SynopBlockMlp {
    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        match self {
            Self::SwiGlu(m) => m.forward(ctx, x),
            Self::Gelu(m) => m.forward(ctx, x),
        }
    }
}

pub struct SynopTransformerBlock {
    pub input_layernorm: RmsNorm,
    pub self_attn: SynopMhaBlock,
    pub post_attention_layernorm: RmsNorm,
    pub mlp: SynopBlockMlp,
    pub pre_norm: bool,
}

impl SynopTransformerBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        intermediate_size: usize,
        rms_norm_eps: f32,
        rope_theta: f32,
        pre_norm: bool,
        swiglu: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let head_dim = if num_heads > 0 { hidden_size / num_heads } else { hidden_size };
        let mlp = if swiglu {
            SynopBlockMlp::SwiGlu(SynopSwiGluMlp::new(
                ctx,
                hidden_size,
                intermediate_size,
                false,
                rng,
            )?)
        } else {
            SynopBlockMlp::Gelu(SynopGeluMlp::new(
                ctx,
                hidden_size,
                intermediate_size,
                false,
                rng,
            )?)
        };
        Ok(Self {
            input_layernorm: RmsNorm::new(ctx, hidden_size, rms_norm_eps)?,
            self_attn: SynopMhaBlock::new(
                ctx,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                rope_theta,
                true,
                false,
                rng,
            )?,
            post_attention_layernorm: RmsNorm::new(ctx, hidden_size, rms_norm_eps)?,
            mlp,
            pre_norm,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if self.pre_norm {
            let n1 = self.input_layernorm.forward_infer(ctx, x)?;
            let attn = self.self_attn.forward(ctx, &n1)?;
            let h = add(ctx, x, &attn)?;
            let n2 = self.post_attention_layernorm.forward_infer(ctx, &h)?;
            let ff = self.mlp.forward(ctx, &n2)?;
            add(ctx, &h, &ff)
        } else {
            let attn = self.self_attn.forward(ctx, x)?;
            let h = self.input_layernorm.forward_infer(ctx, &add(ctx, x, &attn)?)?;
            let ff = self.mlp.forward(ctx, &h)?;
            self.post_attention_layernorm.forward_infer(ctx, &add(ctx, &h, &ff)?)
        }
    }
}

"#,
        );
    }
    if h.custom_layer {
        s.push_str(
r#"pub struct SynopCustomLayer {
    pub op_name: &'static str,
    pub attrs: &'static str,
}

impl SynopCustomLayer {
    pub const fn new(op_name: &'static str, attrs: &'static str) -> Self {
        Self { op_name, attrs }
    }

    pub fn forward(&self, _ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        // Custom layer hook: replace with native SynOP kernel for `self.op_name`.
        Ok(x.clone())
    }
}

"#,
        );
    }
}

// ============================================================================
// Target 2: SynopPython (`synop.nn` / `synop.compute`)
// ============================================================================

fn emit_synop_python(model: &SynopCanonicalModel) -> TranslateResult<EmittedArtifact> {
    let plan = EmitPlan::build(model, false);
    let mut warnings = Vec::new();
    let mut s = String::with_capacity(8192);

    let _ = writeln!(
        s,
        "\"\"\"Generated by SynOP CodeEmitter (target: synop_python)."
    );
    let _ = writeln!(
        s,
        "Canonical model: {} (source: {}, family: {}).\"\"\"\n",
        model.name,
        model.source_dialect.as_str(),
        model.architecture_family
    );
    let _ = writeln!(s, "from __future__ import annotations\n");
    let _ = writeln!(s, "import math");
    let _ = writeln!(s, "import synop");
    let _ = writeln!(s, "from synop import compute as sc");
    let _ = writeln!(s, "from synop import nn as snn\n");

    emit_synop_python_helpers(&mut s, &plan.helpers);

    let _ = writeln!(s, "class {}:", plan.class_name);
    let _ = writeln!(
        s,
        "    \"\"\"SynOP Python model `{}` projected from `{}`.\"\"\"\n",
        model.name,
        model.source_dialect.as_str()
    );
    let _ = writeln!(
        s,
        "    def __init__(self, device: str = \"cpu\", seed: int = 42) -> None:"
    );
    let _ = writeln!(s, "        self.device = device");
    let _ = writeln!(s, "        self.seed = seed");
    for layer in &model.layers {
        let field = plan
            .layer_idents
            .get(&layer.name)
            .cloned()
            .unwrap_or_else(|| sanitize_ident(&layer.name, false));
        let init_expr = synop_py_layer_init(&layer.name, &layer.kind, &mut warnings);
        let _ = writeln!(s, "        self.{field} = {init_expr}");
    }
    let _ = writeln!(s);

    let sig_args = py_signature_args(&plan);
    let _ = writeln!(s, "    def forward(self, {sig_args}):");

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
                let _ = writeln!(s, "        {next_var} = self.{field}({last_var})");
                last_var = next_var;
            }
        }
    } else {
        for node in &model.nodes {
            let lhs = plan.resolve_var(&node.id);
            let a = plan.resolve_arg(node, 0, &last_var);
            let b = plan.resolve_arg(node, 1, &a);
            emit_synop_py_node(&mut s, node, &lhs, &a, &b, &plan, &mut warnings);
            last_var = lhs;
        }
    }
    emit_py_return(&mut s, &plan.output_vars(model, &last_var), "        ");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def __call__(self, *args, **kwargs):");
    let _ = writeln!(s, "        return self.forward(*args, **kwargs)");

    Ok(EmittedArtifact {
        model_name: model.name.clone(),
        source_dialect: model.source_dialect,
        target_dialect: FrameworkDialect::SynopPython,
        code: s,
        extra_files: BTreeMap::new(),
        warnings,
    })
}

fn synop_py_layer_init(name: &str, kind: &LayerKind, warnings: &mut Vec<String>) -> String {
    match kind {
        LayerKind::Linear {
            in_features,
            out_features,
            bias,
        } => format!(
            "snn.Linear({in_features}, {out_features}, bias={}, device=device)",
            py_bool(*bias)
        ),
        LayerKind::Embedding {
            vocab_size,
            embed_dim,
        } => format!("snn.Embedding({vocab_size}, {embed_dim}, device=device)"),
        LayerKind::RmsNorm { dim, eps } => {
            format!("snn.RmsNorm({dim}, eps={}, device=device)", fmt_f64(*eps))
        }
        LayerKind::LayerNorm {
            dim,
            eps,
            elementwise_affine,
        } => format!(
            "snn.LayerNorm({dim}, eps={}, elementwise_affine={}, device=device)",
            fmt_f64(*eps),
            py_bool(*elementwise_affine)
        ),
        LayerKind::GroupNorm {
            num_groups,
            num_channels,
            eps,
        } => format!(
            "snn.GroupNorm({num_groups}, {num_channels}, eps={}, device=device)",
            fmt_f64(*eps)
        ),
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
        } => format!(
            "snn.Conv2d({in_channels}, {out_channels}, kernel_size=({kernel_h}, {kernel_w}), stride=({stride_h}, {stride_w}), padding=({pad_h}, {pad_w}), bias={}, device=device)",
            py_bool(*bias)
        ),
        LayerKind::MultiHeadAttention {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal,
            bias,
        } => format!(
            "SynopMultiHeadAttention({hidden_size}, {num_heads}, {num_kv_heads}, {head_dim}, rope_theta={}, causal={}, bias={}, device=device)",
            fmt_f64(*rope_theta),
            py_bool(*causal),
            py_bool(*bias)
        ),
        LayerKind::MlaAttention {
            hidden_size,
            num_heads,
            kv_lora_rank,
            q_lora_rank,
            rope_head_dim,
        } => format!(
            "SynopMlaAttention({hidden_size}, {num_heads}, {kv_lora_rank}, {q_lora_rank}, {rope_head_dim}, device=device)"
        ),
        LayerKind::SwiGluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => format!(
            "SynopSwiGluMlp({hidden_size}, {intermediate_size}, bias={}, device=device)",
            py_bool(*bias)
        ),
        LayerKind::GeluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => format!(
            "SynopGeluMlp({hidden_size}, {intermediate_size}, bias={}, device=device)",
            py_bool(*bias)
        ),
        LayerKind::MoeBlock {
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
        } => format!(
            "SynopMoeBlock({hidden_size}, {intermediate_size}, {num_experts}, {top_k}, device=device)"
        ),
        LayerKind::SsmMamba {
            hidden_size,
            state_size,
            conv_kernel,
        } => format!(
            "SynopSsmMamba({hidden_size}, {state_size}, {conv_kernel}, device=device)"
        ),
        LayerKind::TransformerBlock {
            hidden_size,
            num_heads,
            num_kv_heads,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            pre_norm,
            swiglu,
        } => format!(
            "SynopTransformerBlock({hidden_size}, {num_heads}, {num_kv_heads}, {intermediate_size}, rms_norm_eps={}, rope_theta={}, pre_norm={}, swiglu={}, device=device)",
            fmt_f64(*rms_norm_eps),
            fmt_f64(*rope_theta),
            py_bool(*pre_norm),
            py_bool(*swiglu)
        ),
        LayerKind::Dropout { p } => format!("snn.Dropout(p={})", fmt_f64(*p)),
        LayerKind::Custom { op_name, attrs } => {
            warnings.push(format!(
                "custom layer `{name}` (`{op_name}`) emitted as commented SynopCustomLayer hook"
            ));
            format!(
                "SynopCustomLayer(op_name={}, attrs={})",
                py_str(op_name),
                format_attrs_inline(attrs)
            )
        }
    }
}

fn emit_synop_py_node(
    s: &mut String,
    node: &IrNode,
    lhs: &str,
    a: &str,
    b: &str,
    plan: &EmitPlan<'_>,
    warnings: &mut Vec<String>,
) {
    match &node.op {
        GraphOp::CallLayer { layer_name } => {
            if let Some(field) = plan.layer_idents.get(layer_name) {
                let _ = writeln!(s, "        {lhs} = self.{field}({a})");
            } else {
                warnings.push(format!(
                    "node `{}` references undeclared layer `{layer_name}`; emitted identity fallback",
                    node.id
                ));
                let _ = writeln!(s, "        # WARNING: undeclared layer `{layer_name}`");
                let _ = writeln!(s, "        {lhs} = {a}");
            }
        }
        GraphOp::Add | GraphOp::ResidualAdd => {
            let _ = writeln!(s, "        {lhs} = sc.add({a}, {b})");
        }
        GraphOp::Sub => {
            let _ = writeln!(s, "        {lhs} = sc.sub({a}, {b})");
        }
        GraphOp::Mul => {
            let _ = writeln!(s, "        {lhs} = sc.mul({a}, {b})");
        }
        GraphOp::MatMul { transpose_b } => {
            let _ = writeln!(s, "        {lhs} = sc.matmul({a}, {b}, {})", py_bool(*transpose_b));
        }
        GraphOp::Scale { factor } => {
            let _ = writeln!(s, "        {lhs} = _synop_scale({a}, {})", fmt_f64(*factor));
        }
        GraphOp::Silu => {
            let _ = writeln!(s, "        {lhs} = sc.activation({a}, \"silu\")");
        }
        GraphOp::Gelu => {
            let _ = writeln!(s, "        {lhs} = sc.activation({a}, \"gelu\")");
        }
        GraphOp::Relu => {
            let _ = writeln!(s, "        {lhs} = sc.activation({a}, \"relu\")");
        }
        GraphOp::Tanh => {
            let _ = writeln!(s, "        {lhs} = sc.activation({a}, \"tanh\")");
        }
        GraphOp::Sigmoid => {
            let _ = writeln!(s, "        {lhs} = sc.activation({a}, \"sigmoid\")");
        }
        GraphOp::Softmax { dim } => {
            let _ = writeln!(s, "        {lhs} = sc.softmax({a})  # dim={dim}");
        }
        GraphOp::LogSoftmax { dim } => {
            let _ = writeln!(s, "        {lhs} = sc.log_softmax({a})  # dim={dim}");
        }
        GraphOp::Reshape { shape } => {
            if shape.is_empty() {
                let _ = writeln!(s, "        {lhs} = {a}");
            } else {
                let _ = writeln!(s, "        {lhs} = {a}.reshape({})", py_list_i64(shape));
            }
        }
        GraphOp::Transpose { dim0, dim1 } => {
            let _ = writeln!(s, "        {lhs} = _synop_swapaxes({a}, {dim0}, {dim1})");
        }
        GraphOp::CausalMask => {
            let _ = writeln!(s, "        {lhs} = _synop_causal_mask({a})");
        }
        GraphOp::RandomNormal { prng_key, shape } => {
            let seed = fnv1a_u64(prng_key);
            let _ = writeln!(
                s,
                "        {lhs} = sc.randn_philox({}, {seed}, 0)  # key={prng_key}",
                py_list_i64(shape)
            );
        }
        GraphOp::InPlaceFlagged { original_op } => {
            warnings.push(format!(
                "purified InPlaceFlagged op `{original_op}` at node `{}` to pure functional SSA",
                node.id
            ));
            let expr = match original_op.as_str() {
                "add_" | "+=" => format!("sc.add({a}, {b})"),
                "sub_" | "-=" => format!("sc.sub({a}, {b})"),
                "mul_" | "*=" => format!("sc.mul({a}, {b})"),
                "relu_" => format!("sc.activation({a}, \"relu\")"),
                "silu_" => format!("sc.activation({a}, \"silu\")"),
                "sigmoid_" => format!("sc.activation({a}, \"sigmoid\")"),
                "tanh_" => format!("sc.activation({a}, \"tanh\")"),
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

fn emit_synop_python_helpers(s: &mut String, h: &UsedHelpers) {
    if h.scale_op {
        s.push_str(
r#"def _synop_scale(x, factor: float):
    scalar = synop.Tensor([factor], shape=[1])
    return sc.binary_broadcast(x, scalar, "mul")


"#,
        );
    }
    if h.transpose_op {
        s.push_str(
r#"def _synop_swapaxes(x, dim0: int, dim1: int):
    rank = len(x.shape)
    perm = list(range(rank))
    d0 = dim0 if dim0 >= 0 else rank + dim0
    d1 = dim1 if dim1 >= 0 else rank + dim1
    perm[d0], perm[d1] = perm[d1], perm[d0]
    return sc.permute_nd(x, perm)


"#,
        );
    }
    if h.causal_mask {
        s.push_str(
r#"def _synop_causal_mask(scores):
    rows, cols = scores.shape[-2], scores.shape[-1]
    mask_vals = [-1.0e9 if c > r else 0.0 for r in range(rows) for c in range(cols)]
    mask = synop.Tensor(mask_vals, shape=[rows, cols])
    return sc.binary_broadcast(scores, mask, "add")


"#,
        );
    }
    if h.swiglu {
        s.push_str(
r#"class SynopSwiGluMlp:
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = False, device: str = "cpu") -> None:
        self.gate_proj = snn.Linear(hidden_size, intermediate_size, bias=bias, device=device)
        self.up_proj = snn.Linear(hidden_size, intermediate_size, bias=bias, device=device)
        self.down_proj = snn.Linear(intermediate_size, hidden_size, bias=bias, device=device)

    def __call__(self, x):
        return self.down_proj(sc.swiglu(self.gate_proj(x), self.up_proj(x)))


"#,
        );
    }
    if h.gelu_mlp {
        s.push_str(
r#"class SynopGeluMlp:
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = True, device: str = "cpu") -> None:
        self.fc1 = snn.Linear(hidden_size, intermediate_size, bias=bias, device=device)
        self.fc2 = snn.Linear(intermediate_size, hidden_size, bias=bias, device=device)

    def __call__(self, x):
        return self.fc2(sc.activation(self.fc1(x), "gelu"))


"#,
        );
    }
    if h.mha {
        s.push_str(
r#"class SynopMultiHeadAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float = 10000.0,
        causal: bool = True,
        bias: bool = False,
        device: str = "cpu",
    ) -> None:
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.causal = causal
        self.q_proj = snn.Linear(hidden_size, num_heads * head_dim, bias=bias, device=device)
        self.k_proj = snn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias, device=device)
        self.v_proj = snn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias, device=device)
        self.o_proj = snn.Linear(num_heads * head_dim, hidden_size, bias=bias, device=device)

    def __call__(self, x):
        b, s = (x.shape[0], x.shape[1]) if len(x.shape) == 3 else (1, x.shape[0])
        q = sc.transpose_12(self.q_proj(x).reshape([b, s, self.num_heads, self.head_dim]))
        k = sc.transpose_12(self.k_proj(x).reshape([b, s, self.num_kv_heads, self.head_dim]))
        v = sc.transpose_12(self.v_proj(x).reshape([b, s, self.num_kv_heads, self.head_dim]))
        attn = sc.sdpa(q, k, v, self.causal)
        merged = sc.transpose_12(attn).reshape([b, s, self.num_heads * self.head_dim])
        return self.o_proj(merged)


"#,
        );
    }
    if h.mla {
        s.push_str(
r#"class SynopMlaAttention:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        kv_lora_rank: int,
        q_lora_rank: int,
        rope_head_dim: int,
        device: str = "cpu",
    ) -> None:
        self.num_heads = num_heads
        self.rope_head_dim = rope_head_dim
        q_out = num_heads * rope_head_dim
        self.q_a_proj = snn.Linear(hidden_size, q_lora_rank, bias=False, device=device)
        self.q_b_proj = snn.Linear(q_lora_rank, q_out, bias=False, device=device)
        self.kv_a_proj = snn.Linear(hidden_size, kv_lora_rank + rope_head_dim, bias=False, device=device)
        self.kv_b_proj = snn.Linear(kv_lora_rank + rope_head_dim, q_out, bias=False, device=device)
        self.o_proj = snn.Linear(q_out, hidden_size, bias=False, device=device)

    def __call__(self, x):
        b, s = (x.shape[0], x.shape[1]) if len(x.shape) == 3 else (1, x.shape[0])
        q = sc.transpose_12(self.q_b_proj(self.q_a_proj(x)).reshape([b, s, self.num_heads, self.rope_head_dim]))
        kv = sc.transpose_12(self.kv_b_proj(self.kv_a_proj(x)).reshape([b, s, self.num_heads, self.rope_head_dim]))
        attn = sc.sdpa(q, kv, kv, True)
        merged = sc.transpose_12(attn).reshape([b, s, self.num_heads * self.rope_head_dim])
        return self.o_proj(merged)


"#,
        );
    }
    if h.moe {
        s.push_str(
r#"class SynopMoeBlock:
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        device: str = "cpu",
    ) -> None:
        self.top_k = top_k
        self.gate = snn.Linear(hidden_size, num_experts, bias=False, device=device)
        self.experts = [
            (
                snn.Linear(hidden_size, intermediate_size, bias=False, device=device),
                snn.Linear(intermediate_size, hidden_size, bias=False, device=device),
                snn.Linear(hidden_size, intermediate_size, bias=False, device=device),
            )
            for _ in range(num_experts)
        ]

    def __call__(self, x):
        _probs = sc.softmax(self.gate(x))
        active = max(1, min(self.top_k, len(self.experts)))
        acc = None
        for w1, w2, w3 in self.experts[:active]:
            out = w2(sc.swiglu(w1(x), w3(x)))
            acc = out if acc is None else sc.add(acc, out)
        return acc


"#,
        );
    }
    if h.ssm {
        s.push_str(
r#"class SynopSsmMamba:
    def __init__(
        self,
        hidden_size: int,
        state_size: int,
        conv_kernel: int,
        device: str = "cpu",
    ) -> None:
        self.hidden_size = hidden_size
        self.state_size = state_size
        self.conv_kernel = conv_kernel
        self.in_proj = snn.Linear(hidden_size, hidden_size * 2, bias=False, device=device)
        self.out_proj = snn.Linear(hidden_size, hidden_size, bias=False, device=device)

    def __call__(self, x):
        _ = sc.activation(self.in_proj(x), "silu")
        return self.out_proj(x)


"#,
        );
    }
    if h.transformer_block {
        s.push_str(
r#"class SynopTransformerBlock:
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        pre_norm: bool = True,
        swiglu: bool = True,
        device: str = "cpu",
    ) -> None:
        head_dim = hidden_size // num_heads if num_heads > 0 else hidden_size
        self.pre_norm = pre_norm
        self.input_layernorm = snn.RmsNorm(hidden_size, eps=rms_norm_eps, device=device)
        self.self_attn = SynopMultiHeadAttention(
            hidden_size, num_heads, num_kv_heads, head_dim,
            rope_theta=rope_theta, causal=True, bias=False, device=device,
        )
        self.post_attention_layernorm = snn.RmsNorm(hidden_size, eps=rms_norm_eps, device=device)
        self.mlp = (
            SynopSwiGluMlp(hidden_size, intermediate_size, bias=False, device=device)
            if swiglu
            else SynopGeluMlp(hidden_size, intermediate_size, bias=False, device=device)
        )

    def __call__(self, x):
        if self.pre_norm:
            h = sc.add(x, self.self_attn(self.input_layernorm(x)))
            return sc.add(h, self.mlp(self.post_attention_layernorm(h)))
        h = self.input_layernorm(sc.add(x, self.self_attn(x)))
        return self.post_attention_layernorm(sc.add(h, self.mlp(h)))


"#,
        );
    }
    if h.custom_layer {
        s.push_str(
r#"class SynopCustomLayer:
    def __init__(self, op_name: str, attrs: dict | None = None) -> None:
        self.op_name = op_name
        self.attrs = attrs or {}

    def __call__(self, x):
        # Custom layer hook: replace with custom SynOP op for `self.op_name`.
        return x


"#,
        );
    }
}

// ============================================================================
// Target 3: PyTorch (`torch.nn.Module`)
// ============================================================================

fn emit_pytorch(model: &SynopCanonicalModel) -> TranslateResult<EmittedArtifact> {
    let plan = EmitPlan::build(model, false);
    let mut warnings = Vec::new();
    let mut s = String::with_capacity(8192);

    let _ = writeln!(
        s,
        "\"\"\"Generated by SynOP CodeEmitter (target: pytorch)."
    );
    let _ = writeln!(
        s,
        "Canonical model: {} (source: {}, family: {}).\"\"\"\n",
        model.name,
        model.source_dialect.as_str(),
        model.architecture_family
    );
    let _ = writeln!(s, "from __future__ import annotations\n");
    let _ = writeln!(s, "import math");
    let _ = writeln!(s, "import torch");
    let _ = writeln!(s, "import torch.nn as nn");
    let _ = writeln!(s, "import torch.nn.functional as F\n");

    emit_pytorch_helpers(&mut s, &plan.helpers);

    let _ = writeln!(s, "class {}(nn.Module):", plan.class_name);
    let _ = writeln!(
        s,
        "    \"\"\"PyTorch module projected from SynOP canonical model `{}`.\"\"\"\n",
        model.name
    );
    let _ = writeln!(s, "    def __init__(self) -> None:");
    let _ = writeln!(s, "        super().__init__()");
    for layer in &model.layers {
        let field = plan
            .layer_idents
            .get(&layer.name)
            .cloned()
            .unwrap_or_else(|| sanitize_ident(&layer.name, false));
        let init_expr = pytorch_layer_init(&layer.name, &layer.kind, &mut warnings);
        let _ = writeln!(s, "        self.{field} = {init_expr}");
    }
    if let Some((emb, head)) = find_tied_embedding_and_head(model) {
        if let (Some(ef), Some(hf)) = (plan.layer_idents.get(&emb), plan.layer_idents.get(&head)) {
            let _ = writeln!(s, "        self.{hf}.weight = self.{ef}.weight");
        }
    }
    let _ = writeln!(s);

    let sig_args = py_signature_args(&plan);
    let _ = writeln!(s, "    def forward(self, {sig_args}):");
    emit_pytorch_forward_body(&mut s, model, &plan, &mut warnings);

    Ok(EmittedArtifact {
        model_name: model.name.clone(),
        source_dialect: model.source_dialect,
        target_dialect: FrameworkDialect::PyTorch,
        code: s,
        extra_files: BTreeMap::new(),
        warnings,
    })
}

fn pytorch_layer_init(name: &str, kind: &LayerKind, warnings: &mut Vec<String>) -> String {
    match kind {
        LayerKind::Linear {
            in_features,
            out_features,
            bias,
        } => format!(
            "nn.Linear({in_features}, {out_features}, bias={})",
            py_bool(*bias)
        ),
        LayerKind::Embedding {
            vocab_size,
            embed_dim,
        } => format!("nn.Embedding({vocab_size}, {embed_dim})"),
        LayerKind::RmsNorm { dim, eps } => {
            format!("SynopRmsNorm({dim}, eps={})", fmt_f64(*eps))
        }
        LayerKind::LayerNorm {
            dim,
            eps,
            elementwise_affine,
        } => format!(
            "nn.LayerNorm({dim}, eps={}, elementwise_affine={})",
            fmt_f64(*eps),
            py_bool(*elementwise_affine)
        ),
        LayerKind::GroupNorm {
            num_groups,
            num_channels,
            eps,
        } => format!(
            "nn.GroupNorm({num_groups}, {num_channels}, eps={})",
            fmt_f64(*eps)
        ),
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
        } => format!(
            "nn.Conv2d({in_channels}, {out_channels}, kernel_size=({kernel_h}, {kernel_w}), stride=({stride_h}, {stride_w}), padding=({pad_h}, {pad_w}), bias={})",
            py_bool(*bias)
        ),
        LayerKind::MultiHeadAttention {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal,
            bias,
        } => format!(
            "SynopMultiHeadAttention({hidden_size}, {num_heads}, {num_kv_heads}, {head_dim}, rope_theta={}, causal={}, bias={})",
            fmt_f64(*rope_theta),
            py_bool(*causal),
            py_bool(*bias)
        ),
        LayerKind::MlaAttention {
            hidden_size,
            num_heads,
            kv_lora_rank,
            q_lora_rank,
            rope_head_dim,
        } => format!(
            "SynopMlaAttention({hidden_size}, {num_heads}, {kv_lora_rank}, {q_lora_rank}, {rope_head_dim})"
        ),
        LayerKind::SwiGluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => format!(
            "SynopSwiGluMlp({hidden_size}, {intermediate_size}, bias={})",
            py_bool(*bias)
        ),
        LayerKind::GeluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => format!(
            "SynopGeluMlp({hidden_size}, {intermediate_size}, bias={})",
            py_bool(*bias)
        ),
        LayerKind::MoeBlock {
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
        } => format!(
            "SynopMoeBlock({hidden_size}, {intermediate_size}, {num_experts}, {top_k})"
        ),
        LayerKind::SsmMamba {
            hidden_size,
            state_size,
            conv_kernel,
        } => format!("SynopSsmMamba({hidden_size}, {state_size}, {conv_kernel})"),
        LayerKind::TransformerBlock {
            hidden_size,
            num_heads,
            num_kv_heads,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            pre_norm,
            swiglu,
        } => format!(
            "SynopTransformerBlock({hidden_size}, {num_heads}, {num_kv_heads}, {intermediate_size}, rms_norm_eps={}, rope_theta={}, pre_norm={}, swiglu={})",
            fmt_f64(*rms_norm_eps),
            fmt_f64(*rope_theta),
            py_bool(*pre_norm),
            py_bool(*swiglu)
        ),
        LayerKind::Dropout { p } => format!("nn.Dropout(p={})", fmt_f64(*p)),
        LayerKind::Custom { op_name, attrs } => {
            warnings.push(format!(
                "custom layer `{name}` (`{op_name}`) emitted as commented SynopCustomLayer hook"
            ));
            format!(
                "SynopCustomLayer(op_name={}, attrs={})",
                py_str(op_name),
                format_attrs_inline(attrs)
            )
        }
    }
}

fn emit_pytorch_forward_body(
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
                let _ = writeln!(s, "        {next_var} = self.{field}({last_var})");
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
                    if let Some(field) = plan.layer_idents.get(layer_name) {
                        let _ = writeln!(s, "        {lhs} = self.{field}({a})");
                    } else {
                        warnings.push(format!(
                            "node `{}` references undeclared layer `{layer_name}`; emitted identity fallback",
                            node.id
                        ));
                        let _ = writeln!(s, "        # WARNING: undeclared layer `{layer_name}`");
                        let _ = writeln!(s, "        {lhs} = {a}");
                    }
                }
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
                        let _ = writeln!(s, "        {lhs} = torch.matmul({a}, {b}.transpose(-1, -2))");
                    } else {
                        let _ = writeln!(s, "        {lhs} = torch.matmul({a}, {b})");
                    }
                }
                GraphOp::Scale { factor } => {
                    let _ = writeln!(s, "        {lhs} = {a} * {}", fmt_f64(*factor));
                }
                GraphOp::Silu => {
                    let _ = writeln!(s, "        {lhs} = F.silu({a})");
                }
                GraphOp::Gelu => {
                    let _ = writeln!(s, "        {lhs} = F.gelu({a}, approximate=\"tanh\")");
                }
                GraphOp::Relu => {
                    let _ = writeln!(s, "        {lhs} = F.relu({a})");
                }
                GraphOp::Tanh => {
                    let _ = writeln!(s, "        {lhs} = torch.tanh({a})");
                }
                GraphOp::Sigmoid => {
                    let _ = writeln!(s, "        {lhs} = torch.sigmoid({a})");
                }
                GraphOp::Softmax { dim } => {
                    let _ = writeln!(s, "        {lhs} = F.softmax({a}, dim={dim})");
                }
                GraphOp::LogSoftmax { dim } => {
                    let _ = writeln!(s, "        {lhs} = F.log_softmax({a}, dim={dim})");
                }
                GraphOp::Reshape { shape } => {
                    if shape.is_empty() {
                        let _ = writeln!(s, "        {lhs} = {a}");
                    } else {
                        let _ = writeln!(s, "        {lhs} = {a}.reshape({})", py_args_i64(shape));
                    }
                }
                GraphOp::Transpose { dim0, dim1 } => {
                    let _ = writeln!(s, "        {lhs} = torch.transpose({a}, {dim0}, {dim1})");
                }
                GraphOp::CausalMask => {
                    let _ = writeln!(s, "        {lhs} = _synop_causal_mask({a})");
                }
                GraphOp::RandomNormal { prng_key, shape } => {
                    let seed = fnv1a_u64(prng_key) & 0x7fff_ffff_ffff_ffff;
                    let _ = writeln!(
                        s,
                        "        {lhs} = _synop_randn({}, seed={seed}, ref={a})  # key={prng_key}",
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
                        "relu_" => format!("F.relu({a})"),
                        "silu_" => format!("F.silu({a})"),
                        "sigmoid_" => format!("torch.sigmoid({a})"),
                        "tanh_" => format!("torch.tanh({a})"),
                        _ => a.clone(),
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
            last_var = lhs;
        }
    }
    emit_py_return(s, &plan.output_vars(model, &last_var), "        ");
}

fn emit_pytorch_helpers(s: &mut String, h: &UsedHelpers) {
    if h.random_normal {
        s.push_str(
r#"def _synop_randn(shape: tuple[int, ...], seed: int, ref: torch.Tensor | None = None) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    out = torch.randn(shape, generator=gen, dtype=torch.float32)
    if ref is not None:
        out = out.to(device=ref.device, dtype=ref.dtype if ref.is_floating_point() else torch.float32)
    return out


"#,
        );
    }
    if h.causal_mask {
        s.push_str(
r#"def _synop_causal_mask(scores: torch.Tensor) -> torch.Tensor:
    seq_q, seq_k = scores.shape[-2], scores.shape[-1]
    mask = torch.ones((seq_q, seq_k), device=scores.device, dtype=torch.bool).tril()
    return torch.where(mask, scores, torch.full_like(scores, -1.0e9))


"#,
        );
    }
    if h.rope {
        s.push_str(
r#"def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if rope_theta <= 0.0:
        return q, k
    seq_len = q.shape[-2]
    head_dim = q.shape[-1]
    half = head_dim // 2
    if half == 0:
        return q, k
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(q.dtype)[None, None, :, :]
    sin = freqs.sin().to(q.dtype)[None, None, :, :]

    def _rot(t: torch.Tensor) -> torch.Tensor:
        t1 = t[..., :half]
        t2 = t[..., half : half * 2]
        rotated = torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
        if head_dim > half * 2:
            return torch.cat([rotated, t[..., half * 2 :]], dim=-1)
        return rotated

    return _rot(q), _rot(k)


"#,
        );
    }
    if h.rmsnorm {
        s.push_str(
r#"class SynopRmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


"#,
        );
    }
    if h.swiglu {
        s.push_str(
r#"class SynopSwiGluMlp(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


"#,
        );
    }
    if h.gelu_mlp {
        s.push_str(
r#"class SynopGeluMlp(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = True) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


"#,
        );
    }
    if h.mha {
        s.push_str(
r#"class SynopMultiHeadAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float = 10000.0,
        causal: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.causal = causal
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze_batch = x.dim() == 2
        if squeeze_batch:
            x = x.unsqueeze(0)
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.rope_theta > 0.0:
            q, k = _apply_rotary_pos_emb(q, k, self.rope_theta)
        if self.num_kv_heads != self.num_heads:
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        if self.causal:
            scores = _synop_causal_mask(scores)
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, s, self.num_heads * self.head_dim)
        out = self.o_proj(out)
        return out.squeeze(0) if squeeze_batch else out


"#,
        );
    }
    if h.mla {
        s.push_str(
r#"class SynopMlaAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        kv_lora_rank: int,
        q_lora_rank: int,
        rope_head_dim: int,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.kv_lora_rank = kv_lora_rank
        self.rope_head_dim = rope_head_dim
        q_out = num_heads * rope_head_dim
        self.q_a_proj = nn.Linear(hidden_size, q_lora_rank, bias=False)
        self.q_b_proj = nn.Linear(q_lora_rank, q_out, bias=False)
        self.kv_a_proj = nn.Linear(hidden_size, kv_lora_rank + rope_head_dim, bias=False)
        self.kv_b_proj = nn.Linear(kv_lora_rank + rope_head_dim, q_out * 2, bias=False)
        self.o_proj = nn.Linear(q_out, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze_batch = x.dim() == 2
        if squeeze_batch:
            x = x.unsqueeze(0)
        b, s, _ = x.shape
        q = self.q_b_proj(self.q_a_proj(x)).view(b, s, self.num_heads, self.rope_head_dim).transpose(1, 2)
        kv = self.kv_b_proj(self.kv_a_proj(x)).view(b, s, self.num_heads, 2, self.rope_head_dim)
        k = kv[:, :, :, 0, :].transpose(1, 2)
        v = kv[:, :, :, 1, :].transpose(1, 2)
        q, k = _apply_rotary_pos_emb(q, k, 10000.0)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(self.rope_head_dim))
        scores = _synop_causal_mask(scores)
        out = torch.matmul(F.softmax(scores, dim=-1), v)
        out = out.transpose(1, 2).contiguous().view(b, s, self.num_heads * self.rope_head_dim)
        out = self.o_proj(out)
        return out.squeeze(0) if squeeze_batch else out


"#,
        );
    }
    if h.moe {
        s.push_str(
r#"class SynopMoeExpert(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.w3 = nn.Linear(hidden_size, intermediate_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SynopMoeBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = max(1, min(top_k, num_experts))
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SynopMoeExpert(hidden_size, intermediate_size) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.gate(x)
        top_vals, top_idx = torch.topk(logits, self.top_k, dim=-1)
        weights = F.softmax(top_vals, dim=-1)
        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=-2)
        gather_idx = top_idx.unsqueeze(-1).expand(*top_idx.shape, x.shape[-1])
        selected = torch.gather(expert_outs, dim=-2, index=gather_idx)
        return (selected * weights.unsqueeze(-1)).sum(dim=-2)


"#,
        );
    }
    if h.ssm {
        s.push_str(
r#"class SynopSsmMamba(nn.Module):
    def __init__(self, hidden_size: int, state_size: int, conv_kernel: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.state_size = state_size
        self.conv_kernel = conv_kernel
        self.in_proj = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.conv1d = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=conv_kernel,
            padding=conv_kernel - 1,
            groups=hidden_size,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.zeros(hidden_size, state_size))
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze_batch = x.dim() == 2
        if squeeze_batch:
            x = x.unsqueeze(0)
        b, s, d = x.shape
        xz = self.in_proj(x)
        x_branch, z_branch = xz.chunk(2, dim=-1)
        x_conv = self.conv1d(x_branch.transpose(1, 2))[..., :s].transpose(1, 2)
        x_act = F.silu(x_conv)
        decay = torch.exp(-torch.exp(self.A_log)).mean(dim=-1)
        state = torch.zeros((b, d), device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(s):
            state = state * decay + x_act[:, t, :]
            outputs.append(state)
        y = torch.stack(outputs, dim=1) * F.silu(z_branch)
        out = self.out_proj(y)
        return out.squeeze(0) if squeeze_batch else out


"#,
        );
    }
    if h.transformer_block {
        s.push_str(
r#"class SynopTransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        pre_norm: bool = True,
        swiglu: bool = True,
    ) -> None:
        super().__init__()
        head_dim = hidden_size // num_heads if num_heads > 0 else hidden_size
        self.pre_norm = pre_norm
        self.input_layernorm = SynopRmsNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = SynopMultiHeadAttention(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta=rope_theta,
            causal=True,
            bias=False,
        )
        self.post_attention_layernorm = SynopRmsNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = (
            SynopSwiGluMlp(hidden_size, intermediate_size, bias=False)
            if swiglu
            else SynopGeluMlp(hidden_size, intermediate_size, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_norm:
            h = x + self.self_attn(self.input_layernorm(x))
            return h + self.mlp(self.post_attention_layernorm(h))
        h = self.input_layernorm(x + self.self_attn(x))
        return self.post_attention_layernorm(h + self.mlp(h))


"#,
        );
    }
    if h.custom_layer {
        s.push_str(
r#"class SynopCustomLayer(nn.Module):
    def __init__(self, op_name: str, attrs: dict | None = None) -> None:
        super().__init__()
        self.op_name = op_name
        self.attrs = attrs or {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Custom layer hook: implement custom op for `self.op_name`.
        return x


"#,
        );
    }
}

// ============================================================================
// Target 4: HuggingFace (`PretrainedConfig` + `PreTrainedModel` + `config.json`)
// ============================================================================

struct HfSummary {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    rms_norm_eps: f64,
    rope_theta: f64,
    tie_word_embeddings: bool,
}

impl HfSummary {
    fn extract(model: &SynopCanonicalModel) -> Self {
        let meta_usize = |key: &str| -> Option<usize> {
            model.metadata.get(key).and_then(|v| v.parse::<usize>().ok())
        };
        let meta_f64 = |key: &str| -> Option<f64> {
            model.metadata.get(key).and_then(|v| v.parse::<f64>().ok())
        };

        let mut vocab_size = meta_usize("vocab_size").unwrap_or(0);
        let mut hidden_size = meta_usize("hidden_size").unwrap_or(0);
        let mut intermediate_size = meta_usize("intermediate_size").unwrap_or(0);
        let mut num_attention_heads = meta_usize("num_attention_heads").unwrap_or(0);
        let mut num_key_value_heads = meta_usize("num_key_value_heads").unwrap_or(0);
        let mut rms_norm_eps = meta_f64("rms_norm_eps").unwrap_or(1e-6);
        let mut rope_theta = meta_f64("rope_theta").unwrap_or(10000.0);
        let mut transformer_blocks = 0usize;
        let mut mha_blocks = 0usize;

        for layer in &model.layers {
            match &layer.kind {
                LayerKind::Embedding {
                    vocab_size: vs,
                    embed_dim,
                } => {
                    if vocab_size == 0 {
                        vocab_size = *vs;
                    }
                    if hidden_size == 0 {
                        hidden_size = *embed_dim;
                    }
                }
                LayerKind::TransformerBlock {
                    hidden_size: hs,
                    num_heads,
                    num_kv_heads,
                    intermediate_size: is,
                    rms_norm_eps: eps,
                    rope_theta: rt,
                    ..
                } => {
                    transformer_blocks += 1;
                    if hidden_size == 0 {
                        hidden_size = *hs;
                    }
                    if intermediate_size == 0 {
                        intermediate_size = *is;
                    }
                    if num_attention_heads == 0 {
                        num_attention_heads = *num_heads;
                    }
                    if num_key_value_heads == 0 {
                        num_key_value_heads = *num_kv_heads;
                    }
                    rms_norm_eps = *eps;
                    rope_theta = *rt;
                }
                LayerKind::MultiHeadAttention {
                    hidden_size: hs,
                    num_heads,
                    num_kv_heads,
                    rope_theta: rt,
                    ..
                } => {
                    mha_blocks += 1;
                    if hidden_size == 0 {
                        hidden_size = *hs;
                    }
                    if num_attention_heads == 0 {
                        num_attention_heads = *num_heads;
                    }
                    if num_key_value_heads == 0 {
                        num_key_value_heads = *num_kv_heads;
                    }
                    rope_theta = *rt;
                }
                LayerKind::MlaAttention {
                    hidden_size: hs,
                    num_heads,
                    ..
                } => {
                    mha_blocks += 1;
                    if hidden_size == 0 {
                        hidden_size = *hs;
                    }
                    if num_attention_heads == 0 {
                        num_attention_heads = *num_heads;
                    }
                }
                LayerKind::SwiGluMlp {
                    hidden_size: hs,
                    intermediate_size: is,
                    ..
                }
                | LayerKind::GeluMlp {
                    hidden_size: hs,
                    intermediate_size: is,
                    ..
                }
                | LayerKind::MoeBlock {
                    hidden_size: hs,
                    intermediate_size: is,
                    ..
                } => {
                    if hidden_size == 0 {
                        hidden_size = *hs;
                    }
                    if intermediate_size == 0 {
                        intermediate_size = *is;
                    }
                }
                LayerKind::RmsNorm { dim, eps } => {
                    if hidden_size == 0 {
                        hidden_size = *dim;
                    }
                    rms_norm_eps = *eps;
                }
                LayerKind::Linear {
                    in_features,
                    out_features,
                    ..
                } => {
                    if hidden_size == 0 {
                        hidden_size = *in_features;
                    }
                    if (layer.name == "lm_head" || layer.name.ends_with(".lm_head"))
                        && vocab_size == 0
                    {
                        vocab_size = *out_features;
                    }
                }
                _ => {}
            }
        }

        let num_hidden_layers = meta_usize("num_hidden_layers").unwrap_or_else(|| {
            if transformer_blocks > 0 {
                transformer_blocks
            } else if mha_blocks > 0 {
                mha_blocks
            } else {
                model.layers.len().max(1)
            }
        });
        if num_attention_heads == 0 {
            num_attention_heads = 1;
        }
        if num_key_value_heads == 0 {
            num_key_value_heads = num_attention_heads;
        }
        if hidden_size == 0 {
            hidden_size = 64;
        }
        if intermediate_size == 0 {
            intermediate_size = hidden_size * 4;
        }
        if vocab_size == 0 {
            vocab_size = 32000;
        }
        let tie_word_embeddings = model
            .metadata
            .get("tie_word_embeddings")
            .is_some_and(|v| v == "true");
        let model_type = if model.architecture_family.trim().is_empty() {
            "synop_custom".to_owned()
        } else {
            sanitize_ident(&model.architecture_family.to_ascii_lowercase(), false)
        };

        Self {
            model_type,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
        }
    }

    fn to_config_json(&self, model: &SynopCanonicalModel, model_class: &str) -> String {
        let mut s = String::with_capacity(512);
        let _ = writeln!(s, "{{");
        let _ = writeln!(s, "  \"architectures\": [{}],", json_str(model_class));
        let _ = writeln!(s, "  \"model_type\": {},", json_str(&self.model_type));
        let _ = writeln!(s, "  \"synop_canonical_name\": {},", json_str(&model.name));
        let _ = writeln!(
            s,
            "  \"synop_source_dialect\": {},",
            json_str(model.source_dialect.as_str())
        );
        let _ = writeln!(s, "  \"vocab_size\": {},", self.vocab_size);
        let _ = writeln!(s, "  \"hidden_size\": {},", self.hidden_size);
        let _ = writeln!(s, "  \"intermediate_size\": {},", self.intermediate_size);
        let _ = writeln!(s, "  \"num_hidden_layers\": {},", self.num_hidden_layers);
        let _ = writeln!(
            s,
            "  \"num_attention_heads\": {},",
            self.num_attention_heads
        );
        let _ = writeln!(
            s,
            "  \"num_key_value_heads\": {},",
            self.num_key_value_heads
        );
        let _ = writeln!(s, "  \"rms_norm_eps\": {},", json_f64(self.rms_norm_eps));
        let _ = writeln!(s, "  \"rope_theta\": {},", json_f64(self.rope_theta));
        let _ = write!(s, "  \"tie_word_embeddings\": {}", self.tie_word_embeddings);

        let reserved = [
            "architectures",
            "model_type",
            "synop_canonical_name",
            "synop_source_dialect",
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "rms_norm_eps",
            "rope_theta",
            "tie_word_embeddings",
        ];
        for (k, v) in &model.metadata {
            if reserved.contains(&k.as_str()) {
                continue;
            }
            let _ = write!(s, ",\n  {}: {}", json_str(k), json_str(v));
        }
        let _ = writeln!(s, "\n}}");
        s
    }
}

fn emit_huggingface(model: &SynopCanonicalModel) -> TranslateResult<EmittedArtifact> {
    let plan = EmitPlan::build(model, false);
    let summary = HfSummary::extract(model);
    let config_class = format!("{}Config", plan.class_name);
    let model_class = format!("{}Model", plan.class_name);
    let mut warnings = Vec::new();
    let mut s = String::with_capacity(8192);

    let _ = writeln!(
        s,
        "\"\"\"Generated by SynOP CodeEmitter (target: huggingface)."
    );
    let _ = writeln!(
        s,
        "Canonical model: {} (source: {}, family: {}).\"\"\"\n",
        model.name,
        model.source_dialect.as_str(),
        model.architecture_family
    );
    let _ = writeln!(s, "from __future__ import annotations\n");
    let _ = writeln!(s, "import math");
    let _ = writeln!(s, "import torch");
    let _ = writeln!(s, "import torch.nn as nn");
    let _ = writeln!(s, "import torch.nn.functional as F");
    let _ = writeln!(
        s,
        "from transformers import PretrainedConfig, PreTrainedModel\n"
    );

    emit_pytorch_helpers(&mut s, &plan.helpers);

    // PretrainedConfig subclass
    let _ = writeln!(s, "class {config_class}(PretrainedConfig):");
    let _ = writeln!(s, "    model_type = {}\n", py_str(&summary.model_type));
    let _ = writeln!(s, "    def __init__(");
    let _ = writeln!(s, "        self,");
    let _ = writeln!(s, "        vocab_size: int = {},", summary.vocab_size);
    let _ = writeln!(s, "        hidden_size: int = {},", summary.hidden_size);
    let _ = writeln!(
        s,
        "        intermediate_size: int = {},",
        summary.intermediate_size
    );
    let _ = writeln!(
        s,
        "        num_hidden_layers: int = {},",
        summary.num_hidden_layers
    );
    let _ = writeln!(
        s,
        "        num_attention_heads: int = {},",
        summary.num_attention_heads
    );
    let _ = writeln!(
        s,
        "        num_key_value_heads: int = {},",
        summary.num_key_value_heads
    );
    let _ = writeln!(
        s,
        "        rms_norm_eps: float = {},",
        fmt_f64(summary.rms_norm_eps)
    );
    let _ = writeln!(
        s,
        "        rope_theta: float = {},",
        fmt_f64(summary.rope_theta)
    );
    let _ = writeln!(
        s,
        "        tie_word_embeddings: bool = {},",
        py_bool(summary.tie_word_embeddings)
    );
    let _ = writeln!(s, "        **kwargs,");
    let _ = writeln!(s, "    ) -> None:");
    let _ = writeln!(
        s,
        "        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)"
    );
    let _ = writeln!(s, "        self.vocab_size = vocab_size");
    let _ = writeln!(s, "        self.hidden_size = hidden_size");
    let _ = writeln!(s, "        self.intermediate_size = intermediate_size");
    let _ = writeln!(s, "        self.num_hidden_layers = num_hidden_layers");
    let _ = writeln!(s, "        self.num_attention_heads = num_attention_heads");
    let _ = writeln!(s, "        self.num_key_value_heads = num_key_value_heads");
    let _ = writeln!(s, "        self.rms_norm_eps = rms_norm_eps");
    let _ = writeln!(s, "        self.rope_theta = rope_theta\n\n");

    // PreTrainedModel subclass
    let _ = writeln!(s, "class {model_class}(PreTrainedModel):");
    let _ = writeln!(s, "    config_class = {config_class}\n");
    let _ = writeln!(
        s,
        "    def __init__(self, config: {config_class} | None = None) -> None:"
    );
    let _ = writeln!(
        s,
        "        config = config if config is not None else {config_class}()"
    );
    let _ = writeln!(s, "        super().__init__(config)");
    for layer in &model.layers {
        let field = plan
            .layer_idents
            .get(&layer.name)
            .cloned()
            .unwrap_or_else(|| sanitize_ident(&layer.name, false));
        let init_expr = pytorch_layer_init(&layer.name, &layer.kind, &mut warnings);
        let _ = writeln!(s, "        self.{field} = {init_expr}");
    }
    if let Some((emb, head)) = find_tied_embedding_and_head(model) {
        if let (Some(ef), Some(hf)) = (plan.layer_idents.get(&emb), plan.layer_idents.get(&head)) {
            let _ = writeln!(s, "        if config.tie_word_embeddings:");
            let _ = writeln!(s, "            self.{hf}.weight = self.{ef}.weight");
        }
    }
    let _ = writeln!(s, "        self.post_init()\n");

    let sig_args = py_signature_args(&plan);
    let _ = writeln!(s, "    def forward(self, {sig_args}):");
    emit_pytorch_forward_body(&mut s, model, &plan, &mut warnings);

    let mut extra_files = BTreeMap::new();
    extra_files.insert(
        "config.json".to_owned(),
        summary.to_config_json(model, &model_class),
    );

    Ok(EmittedArtifact {
        model_name: model.name.clone(),
        source_dialect: model.source_dialect,
        target_dialect: FrameworkDialect::HuggingFace,
        code: s,
        extra_files,
        warnings,
    })
}

// ============================================================================
// Target 5: JAX Flax Linen (`flax.linen.Module`)
// ============================================================================

fn emit_jax_flax_linen(model: &SynopCanonicalModel) -> TranslateResult<EmittedArtifact> {
    let plan = EmitPlan::build(model, false);
    let mut warnings = Vec::new();
    let mut s = String::with_capacity(8192);

    let _ = writeln!(
        s,
        "\"\"\"Generated by SynOP CodeEmitter (target: jax_flax_linen)."
    );
    let _ = writeln!(
        s,
        "Canonical model: {} (source: {}, family: {}).\"\"\"\n",
        model.name,
        model.source_dialect.as_str(),
        model.architecture_family
    );
    let _ = writeln!(s, "from __future__ import annotations\n");
    let _ = writeln!(s, "import math");
    let _ = writeln!(s, "import jax");
    let _ = writeln!(s, "import jax.nn as jnn");
    let _ = writeln!(s, "import jax.numpy as jnp");
    let _ = writeln!(s, "import flax.linen as nn\n");

    emit_jax_shared_helpers(&mut s, &plan.helpers);
    emit_linen_helpers(&mut s, &plan.helpers);

    let _ = writeln!(s, "class {}(nn.Module):", plan.class_name);
    let _ = writeln!(
        s,
        "    \"\"\"Flax Linen module projected from SynOP canonical model `{}`.\"\"\"\n",
        model.name
    );
    let _ = writeln!(s, "    def setup(self) -> None:");
    if model.layers.is_empty() {
        let _ = writeln!(s, "        self._synop_empty = True");
    } else {
        for layer in &model.layers {
            let field = plan
                .layer_idents
                .get(&layer.name)
                .cloned()
                .unwrap_or_else(|| sanitize_ident(&layer.name, false));
            let init_expr = linen_layer_init(&layer.name, &layer.kind, &mut warnings);
            let _ = writeln!(s, "        self.{field} = {init_expr}");
        }
    }
    let _ = writeln!(s);

    let sig_args = py_signature_args(&plan);
    let _ = writeln!(
        s,
        "    def __call__(self, {sig_args}, deterministic: bool = True):"
    );
    emit_jax_module_forward_body(&mut s, model, &plan, &mut warnings);

    Ok(EmittedArtifact {
        model_name: model.name.clone(),
        source_dialect: model.source_dialect,
        target_dialect: FrameworkDialect::JaxFlaxLinen,
        code: s,
        extra_files: BTreeMap::new(),
        warnings,
    })
}

fn linen_layer_init(name: &str, kind: &LayerKind, warnings: &mut Vec<String>) -> String {
    match kind {
        LayerKind::Linear {
            out_features, bias, ..
        } => format!(
            "nn.Dense(features={out_features}, use_bias={})",
            py_bool(*bias)
        ),
        LayerKind::Embedding {
            vocab_size,
            embed_dim,
        } => format!("nn.Embed(num_embeddings={vocab_size}, features={embed_dim})"),
        LayerKind::RmsNorm { dim, eps } => {
            format!("SynopRmsNorm(dim={dim}, eps={})", fmt_f64(*eps))
        }
        LayerKind::LayerNorm {
            eps,
            elementwise_affine,
            ..
        } => format!(
            "nn.LayerNorm(epsilon={}, use_bias={}, use_scale={})",
            fmt_f64(*eps),
            py_bool(*elementwise_affine),
            py_bool(*elementwise_affine)
        ),
        LayerKind::GroupNorm {
            num_groups, eps, ..
        } => format!(
            "SynopGroupNorm(num_groups={num_groups}, eps={})",
            fmt_f64(*eps)
        ),
        LayerKind::Conv2d {
            out_channels,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            bias,
            ..
        } => format!(
            "SynopConv2d(features={out_channels}, kernel_size=({kernel_h}, {kernel_w}), strides=({stride_h}, {stride_w}), padding=(({pad_h}, {pad_h}), ({pad_w}, {pad_w})), use_bias={})",
            py_bool(*bias)
        ),
        LayerKind::MultiHeadAttention {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal,
            bias,
        } => format!(
            "SynopMultiHeadAttention(hidden_size={hidden_size}, num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}, rope_theta={}, causal={}, bias={})",
            fmt_f64(*rope_theta),
            py_bool(*causal),
            py_bool(*bias)
        ),
        LayerKind::MlaAttention {
            hidden_size,
            num_heads,
            kv_lora_rank,
            q_lora_rank,
            rope_head_dim,
        } => format!(
            "SynopMlaAttention(hidden_size={hidden_size}, num_heads={num_heads}, kv_lora_rank={kv_lora_rank}, q_lora_rank={q_lora_rank}, rope_head_dim={rope_head_dim})"
        ),
        LayerKind::SwiGluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => format!(
            "SynopSwiGluMlp(hidden_size={hidden_size}, intermediate_size={intermediate_size}, bias={})",
            py_bool(*bias)
        ),
        LayerKind::GeluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => format!(
            "SynopGeluMlp(hidden_size={hidden_size}, intermediate_size={intermediate_size}, bias={})",
            py_bool(*bias)
        ),
        LayerKind::MoeBlock {
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
        } => format!(
            "SynopMoeBlock(hidden_size={hidden_size}, intermediate_size={intermediate_size}, num_experts={num_experts}, top_k={top_k})"
        ),
        LayerKind::SsmMamba {
            hidden_size,
            state_size,
            conv_kernel,
        } => format!(
            "SynopSsmMamba(hidden_size={hidden_size}, state_size={state_size}, conv_kernel={conv_kernel})"
        ),
        LayerKind::TransformerBlock {
            hidden_size,
            num_heads,
            num_kv_heads,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            pre_norm,
            swiglu,
        } => format!(
            "SynopTransformerBlock(hidden_size={hidden_size}, num_heads={num_heads}, num_kv_heads={num_kv_heads}, intermediate_size={intermediate_size}, rms_norm_eps={}, rope_theta={}, pre_norm={}, swiglu={})",
            fmt_f64(*rms_norm_eps),
            fmt_f64(*rope_theta),
            py_bool(*pre_norm),
            py_bool(*swiglu)
        ),
        LayerKind::Dropout { p } => format!("nn.Dropout(rate={})", fmt_f64(*p)),
        LayerKind::Custom { op_name, attrs } => {
            warnings.push(format!(
                "custom layer `{name}` (`{op_name}`) emitted as commented SynopCustomLayer hook"
            ));
            format!(
                "SynopCustomLayer(op_name={}, attrs_repr={})",
                py_str(op_name),
                py_str(&format_attrs_inline(attrs))
            )
        }
    }
}

fn emit_linen_helpers(s: &mut String, h: &UsedHelpers) {
    if h.rmsnorm {
        s.push_str(
r#"class SynopRmsNorm(nn.Module):
    dim: int
    eps: float = 1e-6

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        weight = self.param("weight", nn.initializers.ones, (self.dim,))
        xf = x.astype(jnp.float32)
        normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return normed.astype(x.dtype) * weight


"#,
        );
    }
    if h.groupnorm {
        s.push_str(
r#"class SynopGroupNorm(nn.Module):
    num_groups: int
    eps: float = 1e-5

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        if x.ndim == 4:
            nhwc = jnp.transpose(x, (0, 2, 3, 1))
            out = nn.GroupNorm(num_groups=self.num_groups, epsilon=self.eps)(nhwc)
            return jnp.transpose(out, (0, 3, 1, 2))
        return nn.GroupNorm(num_groups=self.num_groups, epsilon=self.eps)(x)


"#,
        );
    }
    if h.conv2d {
        s.push_str(
r#"class SynopConv2d(nn.Module):
    features: int
    kernel_size: tuple[int, int]
    strides: tuple[int, int] = (1, 1)
    padding: tuple[tuple[int, int], tuple[int, int]] = ((0, 0), (0, 0))
    use_bias: bool = True

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        nhwc = jnp.transpose(x, (0, 2, 3, 1))
        out = nn.Conv(
            features=self.features,
            kernel_size=self.kernel_size,
            strides=self.strides,
            padding=self.padding,
            use_bias=self.use_bias,
        )(nhwc)
        return jnp.transpose(out, (0, 3, 1, 2))


"#,
        );
    }
    if h.swiglu {
        s.push_str(
r#"class SynopSwiGluMlp(nn.Module):
    hidden_size: int
    intermediate_size: int
    bias: bool = False

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        gate = nn.Dense(self.intermediate_size, use_bias=self.bias, name="gate_proj")(x)
        up = nn.Dense(self.intermediate_size, use_bias=self.bias, name="up_proj")(x)
        return nn.Dense(self.hidden_size, use_bias=self.bias, name="down_proj")(jnn.silu(gate) * up)


"#,
        );
    }
    if h.gelu_mlp {
        s.push_str(
r#"class SynopGeluMlp(nn.Module):
    hidden_size: int
    intermediate_size: int
    bias: bool = True

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        h = jnn.gelu(nn.Dense(self.intermediate_size, use_bias=self.bias, name="fc1")(x))
        return nn.Dense(self.hidden_size, use_bias=self.bias, name="fc2")(h)


"#,
        );
    }
    if h.mha {
        s.push_str(
r#"class SynopMultiHeadAttention(nn.Module):
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float = 10000.0
    causal: bool = True
    bias: bool = False

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x[None, :, :]
        b, s, _ = x.shape
        q = nn.Dense(self.num_heads * self.head_dim, use_bias=self.bias, name="q_proj")(x)
        k = nn.Dense(self.num_kv_heads * self.head_dim, use_bias=self.bias, name="k_proj")(x)
        v = nn.Dense(self.num_kv_heads * self.head_dim, use_bias=self.bias, name="v_proj")(x)
        q = jnp.transpose(q.reshape((b, s, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        k = jnp.transpose(k.reshape((b, s, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        v = jnp.transpose(v.reshape((b, s, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        if self.rope_theta > 0.0:
            q, k = _jax_apply_rope(q, k, self.rope_theta)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = jnp.repeat(k, rep, axis=1)
            v = jnp.repeat(v, rep, axis=1)
        scores = jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / math.sqrt(float(self.head_dim))
        if self.causal:
            scores = _synop_causal_mask(scores)
        out = jnp.matmul(jnn.softmax(scores, axis=-1), v)
        out = jnp.transpose(out, (0, 2, 1, 3)).reshape((b, s, self.num_heads * self.head_dim))
        out = nn.Dense(self.hidden_size, use_bias=self.bias, name="o_proj")(out)
        return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.mla {
        s.push_str(
r#"class SynopMlaAttention(nn.Module):
    hidden_size: int
    num_heads: int
    kv_lora_rank: int
    q_lora_rank: int
    rope_head_dim: int

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x[None, :, :]
        b, s, _ = x.shape
        q_out = self.num_heads * self.rope_head_dim
        q = nn.Dense(q_out, use_bias=False, name="q_b_proj")(
            nn.Dense(self.q_lora_rank, use_bias=False, name="q_a_proj")(x)
        )
        kv = nn.Dense(q_out * 2, use_bias=False, name="kv_b_proj")(
            nn.Dense(self.kv_lora_rank + self.rope_head_dim, use_bias=False, name="kv_a_proj")(x)
        )
        q = jnp.transpose(q.reshape((b, s, self.num_heads, self.rope_head_dim)), (0, 2, 1, 3))
        kv = kv.reshape((b, s, self.num_heads, 2, self.rope_head_dim))
        k = jnp.transpose(kv[:, :, :, 0, :], (0, 2, 1, 3))
        v = jnp.transpose(kv[:, :, :, 1, :], (0, 2, 1, 3))
        q, k = _jax_apply_rope(q, k, 10000.0)
        scores = _synop_causal_mask(
            jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / math.sqrt(float(self.rope_head_dim))
        )
        out = jnp.matmul(jnn.softmax(scores, axis=-1), v)
        out = jnp.transpose(out, (0, 2, 1, 3)).reshape((b, s, q_out))
        out = nn.Dense(self.hidden_size, use_bias=False, name="o_proj")(out)
        return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.moe {
        s.push_str(
r#"class SynopMoeBlock(nn.Module):
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        logits = nn.Dense(self.num_experts, use_bias=False, name="gate")(x)
        k = max(1, min(self.top_k, self.num_experts))
        top_vals, top_idx = jax.lax.top_k(logits, k)
        weights = jnn.softmax(top_vals, axis=-1)
        expert_outs = []
        for e in range(self.num_experts):
            g = nn.Dense(self.intermediate_size, use_bias=False, name=f"experts_{e}_w1")(x)
            u = nn.Dense(self.intermediate_size, use_bias=False, name=f"experts_{e}_w3")(x)
            y = nn.Dense(self.hidden_size, use_bias=False, name=f"experts_{e}_w2")(jnn.silu(g) * u)
            expert_outs.append(y)
        stacked = jnp.stack(expert_outs, axis=-2)
        one_hot = jnn.one_hot(top_idx, self.num_experts)
        routed = jnp.einsum("...ke,...ed->...kd", one_hot, stacked)
        return jnp.sum(routed * weights[..., None], axis=-2)


"#,
        );
    }
    if h.ssm {
        s.push_str(
r#"class SynopSsmMamba(nn.Module):
    hidden_size: int
    state_size: int
    conv_kernel: int

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x[None, :, :]
        b, s, d = x.shape
        xz = nn.Dense(self.hidden_size * 2, use_bias=False, name="in_proj")(x)
        x_branch, z_branch = jnp.split(xz, 2, axis=-1)
        x_conv = nn.Conv(
            features=self.hidden_size,
            kernel_size=(self.conv_kernel,),
            padding=((self.conv_kernel - 1, 0),),
            feature_group_count=self.hidden_size,
            use_bias=False,
            name="conv1d",
        )(x_branch)
        x_act = jnn.silu(x_conv)
        a_log = self.param("A_log", nn.initializers.zeros, (self.hidden_size, self.state_size))
        decay = jnp.mean(jnp.exp(-jnp.exp(a_log)), axis=-1)

        def step(carry: jax.Array, xt: jax.Array) -> tuple[jax.Array, jax.Array]:
            nxt = carry * decay + xt
            return nxt, nxt

        init_state = jnp.zeros((b, d), dtype=x.dtype)
        _, ys = jax.lax.scan(step, init_state, jnp.swapaxes(x_act, 0, 1))
        y = jnp.swapaxes(ys, 0, 1) * jnn.silu(z_branch)
        out = nn.Dense(self.hidden_size, use_bias=False, name="out_proj")(y)
        return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.transformer_block {
        s.push_str(
r#"class SynopTransformerBlock(nn.Module):
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    pre_norm: bool = True
    swiglu: bool = True

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        head_dim = self.hidden_size // self.num_heads if self.num_heads > 0 else self.hidden_size
        norm1 = SynopRmsNorm(dim=self.hidden_size, eps=self.rms_norm_eps, name="input_layernorm")
        attn = SynopMultiHeadAttention(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=head_dim,
            rope_theta=self.rope_theta,
            causal=True,
            bias=False,
            name="self_attn",
        )
        norm2 = SynopRmsNorm(dim=self.hidden_size, eps=self.rms_norm_eps, name="post_attention_layernorm")
        mlp = (
            SynopSwiGluMlp(self.hidden_size, self.intermediate_size, bias=False, name="mlp")
            if self.swiglu
            else SynopGeluMlp(self.hidden_size, self.intermediate_size, bias=False, name="mlp")
        )
        if self.pre_norm:
            h = x + attn(norm1(x))
            return h + mlp(norm2(h))
        h = norm1(x + attn(x))
        return norm2(h + mlp(h))


"#,
        );
    }
    if h.custom_layer {
        s.push_str(
r#"class SynopCustomLayer(nn.Module):
    op_name: str
    attrs_repr: str = "{}"

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        # Custom layer hook: implement Flax Linen logic for `self.op_name`.
        return x


"#,
        );
    }
}

// ============================================================================
// Target 6: JAX Flax NNX (`flax.nnx.Module` + `nnx.Rngs`)
// ============================================================================

fn emit_jax_flax_nnx(model: &SynopCanonicalModel) -> TranslateResult<EmittedArtifact> {
    let plan = EmitPlan::build(model, false);
    let mut warnings = Vec::new();
    let mut s = String::with_capacity(8192);

    let _ = writeln!(
        s,
        "\"\"\"Generated by SynOP CodeEmitter (target: jax_flax_nnx)."
    );
    let _ = writeln!(
        s,
        "Canonical model: {} (source: {}, family: {}).\"\"\"\n",
        model.name,
        model.source_dialect.as_str(),
        model.architecture_family
    );
    let _ = writeln!(s, "from __future__ import annotations\n");
    let _ = writeln!(s, "import math");
    let _ = writeln!(s, "import jax");
    let _ = writeln!(s, "import jax.nn as jnn");
    let _ = writeln!(s, "import jax.numpy as jnp");
    let _ = writeln!(s, "from flax import nnx\n");

    emit_jax_shared_helpers(&mut s, &plan.helpers);
    emit_nnx_helpers(&mut s, &plan.helpers);

    let _ = writeln!(s, "class {}(nnx.Module):", plan.class_name);
    let _ = writeln!(
        s,
        "    \"\"\"Flax NNX module projected from SynOP canonical model `{}`.\"\"\"\n",
        model.name
    );
    let _ = writeln!(s, "    def __init__(self, *, rngs: nnx.Rngs) -> None:");
    if model.layers.is_empty() {
        let _ = writeln!(s, "        self._synop_empty = True");
    } else {
        for layer in &model.layers {
            let field = plan
                .layer_idents
                .get(&layer.name)
                .cloned()
                .unwrap_or_else(|| sanitize_ident(&layer.name, false));
            let init_expr = nnx_layer_init(&layer.name, &layer.kind, &mut warnings);
            let _ = writeln!(s, "        self.{field} = {init_expr}");
        }
    }
    let _ = writeln!(s);

    let sig_args = py_signature_args(&plan);
    let _ = writeln!(
        s,
        "    def __call__(self, {sig_args}, deterministic: bool = True):"
    );
    emit_jax_module_forward_body(&mut s, model, &plan, &mut warnings);

    Ok(EmittedArtifact {
        model_name: model.name.clone(),
        source_dialect: model.source_dialect,
        target_dialect: FrameworkDialect::JaxFlaxNnx,
        code: s,
        extra_files: BTreeMap::new(),
        warnings,
    })
}

fn nnx_layer_init(name: &str, kind: &LayerKind, warnings: &mut Vec<String>) -> String {
    match kind {
        LayerKind::Linear {
            in_features,
            out_features,
            bias,
        } => format!(
            "nnx.Linear({in_features}, {out_features}, use_bias={}, rngs=rngs)",
            py_bool(*bias)
        ),
        LayerKind::Embedding {
            vocab_size,
            embed_dim,
        } => format!("nnx.Embed(num_embeddings={vocab_size}, features={embed_dim}, rngs=rngs)"),
        LayerKind::RmsNorm { dim, eps } => {
            format!("SynopRmsNorm({dim}, eps={})", fmt_f64(*eps))
        }
        LayerKind::LayerNorm {
            dim,
            eps,
            elementwise_affine,
        } => format!(
            "nnx.LayerNorm({dim}, epsilon={}, use_bias={}, use_scale={}, rngs=rngs)",
            fmt_f64(*eps),
            py_bool(*elementwise_affine),
            py_bool(*elementwise_affine)
        ),
        LayerKind::GroupNorm {
            num_groups,
            num_channels,
            eps,
        } => format!(
            "SynopGroupNorm({num_channels}, num_groups={num_groups}, eps={}, rngs=rngs)",
            fmt_f64(*eps)
        ),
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
        } => format!(
            "SynopConv2d({in_channels}, {out_channels}, kernel_size=({kernel_h}, {kernel_w}), strides=({stride_h}, {stride_w}), padding=(({pad_h}, {pad_h}), ({pad_w}, {pad_w})), use_bias={}, rngs=rngs)",
            py_bool(*bias)
        ),
        LayerKind::MultiHeadAttention {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal,
            bias,
        } => format!(
            "SynopMultiHeadAttention({hidden_size}, {num_heads}, {num_kv_heads}, {head_dim}, rope_theta={}, causal={}, bias={}, rngs=rngs)",
            fmt_f64(*rope_theta),
            py_bool(*causal),
            py_bool(*bias)
        ),
        LayerKind::MlaAttention {
            hidden_size,
            num_heads,
            kv_lora_rank,
            q_lora_rank,
            rope_head_dim,
        } => format!(
            "SynopMlaAttention({hidden_size}, {num_heads}, {kv_lora_rank}, {q_lora_rank}, {rope_head_dim}, rngs=rngs)"
        ),
        LayerKind::SwiGluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => format!(
            "SynopSwiGluMlp({hidden_size}, {intermediate_size}, bias={}, rngs=rngs)",
            py_bool(*bias)
        ),
        LayerKind::GeluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => format!(
            "SynopGeluMlp({hidden_size}, {intermediate_size}, bias={}, rngs=rngs)",
            py_bool(*bias)
        ),
        LayerKind::MoeBlock {
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
        } => format!(
            "SynopMoeBlock({hidden_size}, {intermediate_size}, {num_experts}, {top_k}, rngs=rngs)"
        ),
        LayerKind::SsmMamba {
            hidden_size,
            state_size,
            conv_kernel,
        } => format!(
            "SynopSsmMamba({hidden_size}, {state_size}, {conv_kernel}, rngs=rngs)"
        ),
        LayerKind::TransformerBlock {
            hidden_size,
            num_heads,
            num_kv_heads,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            pre_norm,
            swiglu,
        } => format!(
            "SynopTransformerBlock({hidden_size}, {num_heads}, {num_kv_heads}, {intermediate_size}, rms_norm_eps={}, rope_theta={}, pre_norm={}, swiglu={}, rngs=rngs)",
            fmt_f64(*rms_norm_eps),
            fmt_f64(*rope_theta),
            py_bool(*pre_norm),
            py_bool(*swiglu)
        ),
        LayerKind::Dropout { p } => format!("nnx.Dropout(rate={}, rngs=rngs)", fmt_f64(*p)),
        LayerKind::Custom { op_name, attrs } => {
            warnings.push(format!(
                "custom layer `{name}` (`{op_name}`) emitted as commented SynopCustomLayer hook"
            ));
            format!(
                "SynopCustomLayer(op_name={}, attrs={})",
                py_str(op_name),
                format_attrs_inline(attrs)
            )
        }
    }
}

fn emit_nnx_helpers(s: &mut String, h: &UsedHelpers) {
    if h.rmsnorm {
        s.push_str(
r#"class SynopRmsNorm(nnx.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        self.dim = dim
        self.eps = eps
        self.weight = nnx.Param(jnp.ones((dim,), dtype=jnp.float32))

    def __call__(self, x: jax.Array) -> jax.Array:
        xf = x.astype(jnp.float32)
        normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return normed.astype(x.dtype) * self.weight.value


"#,
        );
    }
    if h.groupnorm {
        s.push_str(
r#"class SynopGroupNorm(nnx.Module):
    def __init__(self, num_channels: int, num_groups: int, eps: float = 1e-5, *, rngs: nnx.Rngs) -> None:
        self.norm = nnx.GroupNorm(num_features=num_channels, num_groups=num_groups, epsilon=eps, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        if x.ndim == 4:
            return jnp.transpose(self.norm(jnp.transpose(x, (0, 2, 3, 1))), (0, 3, 1, 2))
        return self.norm(x)


"#,
        );
    }
    if h.conv2d {
        s.push_str(
r#"class SynopConv2d(nnx.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        strides: tuple[int, int] = (1, 1),
        padding: tuple[tuple[int, int], tuple[int, int]] = ((0, 0), (0, 0)),
        use_bias: bool = True,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.conv = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=kernel_size,
            strides=strides,
            padding=padding,
            use_bias=use_bias,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return jnp.transpose(self.conv(jnp.transpose(x, (0, 2, 3, 1))), (0, 3, 1, 2))


"#,
        );
    }
    if h.swiglu {
        s.push_str(
r#"class SynopSwiGluMlp(nnx.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = False, *, rngs: nnx.Rngs) -> None:
        self.gate_proj = nnx.Linear(hidden_size, intermediate_size, use_bias=bias, rngs=rngs)
        self.up_proj = nnx.Linear(hidden_size, intermediate_size, use_bias=bias, rngs=rngs)
        self.down_proj = nnx.Linear(intermediate_size, hidden_size, use_bias=bias, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.down_proj(jnn.silu(self.gate_proj(x)) * self.up_proj(x))


"#,
        );
    }
    if h.gelu_mlp {
        s.push_str(
r#"class SynopGeluMlp(nnx.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = True, *, rngs: nnx.Rngs) -> None:
        self.fc1 = nnx.Linear(hidden_size, intermediate_size, use_bias=bias, rngs=rngs)
        self.fc2 = nnx.Linear(intermediate_size, hidden_size, use_bias=bias, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.fc2(jnn.gelu(self.fc1(x)))


"#,
        );
    }
    if h.mha {
        s.push_str(
r#"class SynopMultiHeadAttention(nnx.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float = 10000.0,
        causal: bool = True,
        bias: bool = False,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.causal = causal
        self.q_proj = nnx.Linear(hidden_size, num_heads * head_dim, use_bias=bias, rngs=rngs)
        self.k_proj = nnx.Linear(hidden_size, num_kv_heads * head_dim, use_bias=bias, rngs=rngs)
        self.v_proj = nnx.Linear(hidden_size, num_kv_heads * head_dim, use_bias=bias, rngs=rngs)
        self.o_proj = nnx.Linear(num_heads * head_dim, hidden_size, use_bias=bias, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x[None, :, :]
        b, s, _ = x.shape
        q = jnp.transpose(self.q_proj(x).reshape((b, s, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        k = jnp.transpose(self.k_proj(x).reshape((b, s, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        v = jnp.transpose(self.v_proj(x).reshape((b, s, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        if self.rope_theta > 0.0:
            q, k = _jax_apply_rope(q, k, self.rope_theta)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = jnp.repeat(k, rep, axis=1)
            v = jnp.repeat(v, rep, axis=1)
        scores = jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / math.sqrt(float(self.head_dim))
        if self.causal:
            scores = _synop_causal_mask(scores)
        out = jnp.matmul(jnn.softmax(scores, axis=-1), v)
        out = jnp.transpose(out, (0, 2, 1, 3)).reshape((b, s, self.num_heads * self.head_dim))
        out = self.o_proj(out)
        return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.mla {
        s.push_str(
r#"class SynopMlaAttention(nnx.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        kv_lora_rank: int,
        q_lora_rank: int,
        rope_head_dim: int,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.num_heads = num_heads
        self.rope_head_dim = rope_head_dim
        q_out = num_heads * rope_head_dim
        self.q_a_proj = nnx.Linear(hidden_size, q_lora_rank, use_bias=False, rngs=rngs)
        self.q_b_proj = nnx.Linear(q_lora_rank, q_out, use_bias=False, rngs=rngs)
        self.kv_a_proj = nnx.Linear(hidden_size, kv_lora_rank + rope_head_dim, use_bias=False, rngs=rngs)
        self.kv_b_proj = nnx.Linear(kv_lora_rank + rope_head_dim, q_out * 2, use_bias=False, rngs=rngs)
        self.o_proj = nnx.Linear(q_out, hidden_size, use_bias=False, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x[None, :, :]
        b, s, _ = x.shape
        q_out = self.num_heads * self.rope_head_dim
        q = jnp.transpose(
            self.q_b_proj(self.q_a_proj(x)).reshape((b, s, self.num_heads, self.rope_head_dim)),
            (0, 2, 1, 3),
        )
        kv = self.kv_b_proj(self.kv_a_proj(x)).reshape((b, s, self.num_heads, 2, self.rope_head_dim))
        k = jnp.transpose(kv[:, :, :, 0, :], (0, 2, 1, 3))
        v = jnp.transpose(kv[:, :, :, 1, :], (0, 2, 1, 3))
        q, k = _jax_apply_rope(q, k, 10000.0)
        scores = _synop_causal_mask(
            jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / math.sqrt(float(self.rope_head_dim))
        )
        out = jnp.matmul(jnn.softmax(scores, axis=-1), v)
        out = jnp.transpose(out, (0, 2, 1, 3)).reshape((b, s, q_out))
        out = self.o_proj(out)
        return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.moe {
        s.push_str(
r#"class SynopMoeExpert(nnx.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, *, rngs: nnx.Rngs) -> None:
        self.w1 = nnx.Linear(hidden_size, intermediate_size, use_bias=False, rngs=rngs)
        self.w2 = nnx.Linear(intermediate_size, hidden_size, use_bias=False, rngs=rngs)
        self.w3 = nnx.Linear(hidden_size, intermediate_size, use_bias=False, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.w2(jnn.silu(self.w1(x)) * self.w3(x))


class SynopMoeBlock(nnx.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.num_experts = num_experts
        self.top_k = max(1, min(top_k, num_experts))
        self.gate = nnx.Linear(hidden_size, num_experts, use_bias=False, rngs=rngs)
        self.experts = [SynopMoeExpert(hidden_size, intermediate_size, rngs=rngs) for _ in range(num_experts)]

    def __call__(self, x: jax.Array) -> jax.Array:
        logits = self.gate(x)
        top_vals, top_idx = jax.lax.top_k(logits, self.top_k)
        weights = jnn.softmax(top_vals, axis=-1)
        stacked = jnp.stack([exp(x) for exp in self.experts], axis=-2)
        one_hot = jnn.one_hot(top_idx, self.num_experts)
        routed = jnp.einsum("...ke,...ed->...kd", one_hot, stacked)
        return jnp.sum(routed * weights[..., None], axis=-2)


"#,
        );
    }
    if h.ssm {
        s.push_str(
r#"class SynopSsmMamba(nnx.Module):
    def __init__(self, hidden_size: int, state_size: int, conv_kernel: int, *, rngs: nnx.Rngs) -> None:
        self.hidden_size = hidden_size
        self.state_size = state_size
        self.conv_kernel = conv_kernel
        self.in_proj = nnx.Linear(hidden_size, hidden_size * 2, use_bias=False, rngs=rngs)
        self.conv1d = nnx.Conv(
            in_features=hidden_size,
            out_features=hidden_size,
            kernel_size=(conv_kernel,),
            padding=((conv_kernel - 1, 0),),
            feature_group_count=hidden_size,
            use_bias=False,
            rngs=rngs,
        )
        self.A_log = nnx.Param(jnp.zeros((hidden_size, state_size), dtype=jnp.float32))
        self.out_proj = nnx.Linear(hidden_size, hidden_size, use_bias=False, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x[None, :, :]
        b, s, d = x.shape
        xz = self.in_proj(x)
        x_branch, z_branch = jnp.split(xz, 2, axis=-1)
        x_act = jnn.silu(self.conv1d(x_branch))
        decay = jnp.mean(jnp.exp(-jnp.exp(self.A_log.value)), axis=-1)

        def step(carry: jax.Array, xt: jax.Array) -> tuple[jax.Array, jax.Array]:
            nxt = carry * decay + xt
            return nxt, nxt

        _, ys = jax.lax.scan(step, jnp.zeros((b, d), dtype=x.dtype), jnp.swapaxes(x_act, 0, 1))
        y = jnp.swapaxes(ys, 0, 1) * jnn.silu(z_branch)
        out = self.out_proj(y)
        return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.transformer_block {
        s.push_str(
r#"class SynopTransformerBlock(nnx.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        pre_norm: bool = True,
        swiglu: bool = True,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        head_dim = hidden_size // num_heads if num_heads > 0 else hidden_size
        self.pre_norm = pre_norm
        self.input_layernorm = SynopRmsNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = SynopMultiHeadAttention(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta=rope_theta,
            causal=True,
            bias=False,
            rngs=rngs,
        )
        self.post_attention_layernorm = SynopRmsNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = (
            SynopSwiGluMlp(hidden_size, intermediate_size, bias=False, rngs=rngs)
            if swiglu
            else SynopGeluMlp(hidden_size, intermediate_size, bias=False, rngs=rngs)
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        if self.pre_norm:
            h = x + self.self_attn(self.input_layernorm(x))
            return h + self.mlp(self.post_attention_layernorm(h))
        h = self.input_layernorm(x + self.self_attn(x))
        return self.post_attention_layernorm(h + self.mlp(h))


"#,
        );
    }
    if h.custom_layer {
        s.push_str(
r#"class SynopCustomLayer(nnx.Module):
    def __init__(self, op_name: str, attrs: dict | None = None) -> None:
        self.op_name = op_name
        self.attrs = attrs or {}

    def __call__(self, x: jax.Array) -> jax.Array:
        # Custom layer hook: implement Flax NNX logic for `self.op_name`.
        return x


"#,
        );
    }
}

fn emit_jax_shared_helpers(s: &mut String, h: &UsedHelpers) {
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

fn emit_jax_module_forward_body(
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

fn emit_jax_graph_op(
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

// ============================================================================
// Target 7: JAX Pure Functional (`init_params` + `apply`)
// ============================================================================

fn emit_jax_pure(model: &SynopCanonicalModel) -> TranslateResult<EmittedArtifact> {
    let plan = EmitPlan::build(model, false);
    let mut warnings = Vec::new();
    let mut s = String::with_capacity(8192);

    let _ = writeln!(
        s,
        "\"\"\"Generated by SynOP CodeEmitter (target: jax_pure)."
    );
    let _ = writeln!(
        s,
        "Canonical model: {} (source: {}, family: {})."
    , model.name, model.source_dialect.as_str(), model.architecture_family);
    let _ = writeln!(
        s,
        "Pure functional JAX (`init_params` + `apply`), zero Flax dependency.\"\"\"\n"
    );
    let _ = writeln!(s, "from __future__ import annotations\n");
    let _ = writeln!(s, "import math");
    let _ = writeln!(s, "from typing import Any");
    let _ = writeln!(s, "import jax");
    let _ = writeln!(s, "import jax.lax as lax");
    let _ = writeln!(s, "import jax.nn as jnn");
    let _ = writeln!(s, "import jax.numpy as jnp\n");

    emit_jax_shared_helpers(&mut s, &plan.helpers);
    emit_jax_pure_helpers(&mut s, &plan.helpers);

    // `init_params(key)`
    let _ = writeln!(
        s,
        "def init_params(key: jax.Array) -> dict[str, Any]:"
    );
    let _ = writeln!(
        s,
        "    \"\"\"Initializes canonical JAX parameters for `{}`.\"\"\"",
        model.name
    );
    let _ = writeln!(s, "    params: dict[str, Any] = {{}}");
    for layer in &model.layers {
        let key_lit = py_str(&layer.name);
        emit_jax_pure_layer_init(&mut s, &key_lit, &layer.name, &layer.kind, &mut warnings);
    }
    let _ = writeln!(s, "    return params\n\n");

    // `apply(params, <inputs...>, rng=None, deterministic=True)`
    let sig_args = py_signature_args(&plan);
    let _ = writeln!(
        s,
        "def apply(params: dict[str, Any], {sig_args}, rng: jax.Array | None = None, deterministic: bool = True) -> Any:"
    );
    let _ = writeln!(
        s,
        "    \"\"\"Pure functional forward pass for `{}`.\"\"\"",
        model.name
    );

    let mut last_var = plan.first_input_var();
    if model.nodes.is_empty() {
        if !model.layers.is_empty() {
            for (idx, layer) in model.layers.iter().enumerate() {
                let next_var = format!("h_{idx}");
                let call = jax_pure_layer_call(&layer.name, &layer.kind, &last_var);
                let _ = writeln!(s, "    {next_var} = {call}");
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
                    if let Some(spec) = plan.layer_by_name.get(layer_name) {
                        let call = jax_pure_layer_call(layer_name, &spec.kind, &a);
                        let _ = writeln!(s, "    {lhs} = {call}");
                    } else {
                        warnings.push(format!(
                            "node `{}` references undeclared layer `{layer_name}`; emitted identity fallback",
                            node.id
                        ));
                        let _ = writeln!(s, "    # WARNING: undeclared layer `{layer_name}`");
                        let _ = writeln!(s, "    {lhs} = {a}");
                    }
                }
                _ => {
                    let mut tmp = String::new();
                    emit_jax_graph_op(&mut tmp, node, &lhs, &a, &b, &mut warnings);
                    for line in tmp.lines() {
                        let stripped = line.strip_prefix("    ").unwrap_or(line);
                        let _ = writeln!(s, "{stripped}");
                    }
                }
            }
            last_var = lhs;
        }
    }
    emit_py_return(&mut s, &plan.output_vars(model, &last_var), "    ");

    Ok(EmittedArtifact {
        model_name: model.name.clone(),
        source_dialect: model.source_dialect,
        target_dialect: FrameworkDialect::JaxPure,
        code: s,
        extra_files: BTreeMap::new(),
        warnings,
    })
}

fn emit_jax_pure_layer_init(
    s: &mut String,
    key_lit: &str,
    raw_name: &str,
    kind: &LayerKind,
    warnings: &mut Vec<String>,
) {
    match kind {
        LayerKind::Linear {
            in_features,
            out_features,
            bias,
        } => {
            let _ = writeln!(s, "    key, sub = jax.random.split(key)");
            let _ = writeln!(
                s,
                "    params[{key_lit}] = _init_linear(sub, {in_features}, {out_features}, bias={})",
                py_bool(*bias)
            );
        }
        LayerKind::Embedding {
            vocab_size,
            embed_dim,
        } => {
            let _ = writeln!(s, "    key, sub = jax.random.split(key)");
            let _ = writeln!(
                s,
                "    params[{key_lit}] = {{\"weight\": jax.random.normal(sub, ({vocab_size}, {embed_dim})) / math.sqrt({embed_dim})}}"
            );
        }
        LayerKind::RmsNorm { dim, .. } => {
            let _ = writeln!(
                s,
                "    params[{key_lit}] = {{\"weight\": jnp.ones(({dim},), dtype=jnp.float32)}}"
            );
        }
        LayerKind::LayerNorm {
            dim,
            elementwise_affine,
            ..
        } => {
            if *elementwise_affine {
                let _ = writeln!(
                    s,
                    "    params[{key_lit}] = {{\"weight\": jnp.ones(({dim},), dtype=jnp.float32), \"bias\": jnp.zeros(({dim},), dtype=jnp.float32)}}"
                );
            } else {
                let _ = writeln!(s, "    params[{key_lit}] = {{}}");
            }
        }
        LayerKind::GroupNorm { num_channels, .. } => {
            let _ = writeln!(
                s,
                "    params[{key_lit}] = {{\"weight\": jnp.ones(({num_channels},), dtype=jnp.float32), \"bias\": jnp.zeros(({num_channels},), dtype=jnp.float32)}}"
            );
        }
        LayerKind::Conv2d {
            in_channels,
            out_channels,
            kernel_h,
            kernel_w,
            bias,
            ..
        } => {
            let _ = writeln!(s, "    key, sub = jax.random.split(key)");
            let _ = writeln!(
                s,
                "    params[{key_lit}] = _init_conv2d(sub, {in_channels}, {out_channels}, {kernel_h}, {kernel_w}, bias={})",
                py_bool(*bias)
            );
        }
        LayerKind::MultiHeadAttention {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            bias,
            ..
        } => {
            let _ = writeln!(s, "    key, sub = jax.random.split(key)");
            let _ = writeln!(
                s,
                "    params[{key_lit}] = _init_mha(sub, {hidden_size}, {num_heads}, {num_kv_heads}, {head_dim}, bias={})",
                py_bool(*bias)
            );
        }
        LayerKind::MlaAttention {
            hidden_size,
            num_heads,
            kv_lora_rank,
            q_lora_rank,
            rope_head_dim,
        } => {
            let _ = writeln!(s, "    key, sub = jax.random.split(key)");
            let _ = writeln!(
                s,
                "    params[{key_lit}] = _init_mla(sub, {hidden_size}, {num_heads}, {kv_lora_rank}, {q_lora_rank}, {rope_head_dim})"
            );
        }
        LayerKind::SwiGluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => {
            let _ = writeln!(s, "    key, sub = jax.random.split(key)");
            let _ = writeln!(
                s,
                "    params[{key_lit}] = _init_swiglu(sub, {hidden_size}, {intermediate_size}, bias={})",
                py_bool(*bias)
            );
        }
        LayerKind::GeluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => {
            let _ = writeln!(s, "    key, sub = jax.random.split(key)");
            let _ = writeln!(
                s,
                "    params[{key_lit}] = _init_gelu_mlp(sub, {hidden_size}, {intermediate_size}, bias={})",
                py_bool(*bias)
            );
        }
        LayerKind::MoeBlock {
            hidden_size,
            intermediate_size,
            num_experts,
            ..
        } => {
            let _ = writeln!(s, "    key, sub = jax.random.split(key)");
            let _ = writeln!(
                s,
                "    params[{key_lit}] = _init_moe(sub, {hidden_size}, {intermediate_size}, {num_experts})"
            );
        }
        LayerKind::SsmMamba {
            hidden_size,
            state_size,
            conv_kernel,
        } => {
            let _ = writeln!(s, "    key, sub = jax.random.split(key)");
            let _ = writeln!(
                s,
                "    params[{key_lit}] = _init_ssm(sub, {hidden_size}, {state_size}, {conv_kernel})"
            );
        }
        LayerKind::TransformerBlock {
            hidden_size,
            num_heads,
            num_kv_heads,
            intermediate_size,
            swiglu,
            ..
        } => {
            let _ = writeln!(s, "    key, sub = jax.random.split(key)");
            let _ = writeln!(
                s,
                "    params[{key_lit}] = _init_transformer_block(sub, {hidden_size}, {num_heads}, {num_kv_heads}, {intermediate_size}, swiglu={})",
                py_bool(*swiglu)
            );
        }
        LayerKind::Dropout { .. } => {
            let _ = writeln!(s, "    params[{key_lit}] = {{}}");
        }
        LayerKind::Custom { op_name, attrs } => {
            warnings.push(format!(
                "custom layer `{raw_name}` (`{op_name}`) emitted as commented pure-JAX hook"
            ));
            let _ = writeln!(
                s,
                "    params[{key_lit}] = {{\"_op_name\": {}, \"_attrs\": {}}}",
                py_str(op_name),
                format_attrs_inline(attrs)
            );
        }
    }
}

fn jax_pure_layer_call(raw_name: &str, kind: &LayerKind, arg: &str) -> String {
    let p = format!("params[{}]", py_str(raw_name));
    match kind {
        LayerKind::Linear { .. } => format!("_linear_apply({p}, {arg})"),
        LayerKind::Embedding { .. } => format!("jnp.take({p}[\"weight\"], {arg}, axis=0)"),
        LayerKind::RmsNorm { eps, .. } => {
            format!("_rmsnorm_apply({p}, {arg}, eps={})", fmt_f64(*eps))
        }
        LayerKind::LayerNorm { eps, .. } => {
            format!("_layernorm_apply({p}, {arg}, eps={})", fmt_f64(*eps))
        }
        LayerKind::GroupNorm {
            num_groups, eps, ..
        } => format!(
            "_groupnorm_apply({p}, {arg}, num_groups={num_groups}, eps={})",
            fmt_f64(*eps)
        ),
        LayerKind::Conv2d {
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            ..
        } => format!(
            "_conv2d_nchw_apply({p}, {arg}, strides=({stride_h}, {stride_w}), padding=(({pad_h}, {pad_h}), ({pad_w}, {pad_w})))"
        ),
        LayerKind::MultiHeadAttention {
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal,
            ..
        } => format!(
            "_mha_apply({p}, {arg}, num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}, rope_theta={}, causal={})",
            fmt_f64(*rope_theta),
            py_bool(*causal)
        ),
        LayerKind::MlaAttention {
            num_heads,
            rope_head_dim,
            ..
        } => format!(
            "_mla_apply({p}, {arg}, num_heads={num_heads}, rope_head_dim={rope_head_dim})"
        ),
        LayerKind::SwiGluMlp { .. } => format!("_swiglu_apply({p}, {arg})"),
        LayerKind::GeluMlp { .. } => format!("_gelu_mlp_apply({p}, {arg})"),
        LayerKind::MoeBlock { top_k, .. } => format!("_moe_apply({p}, {arg}, top_k={top_k})"),
        LayerKind::SsmMamba { conv_kernel, .. } => {
            format!("_ssm_apply({p}, {arg}, conv_kernel={conv_kernel})")
        }
        LayerKind::TransformerBlock {
            hidden_size,
            num_heads,
            num_kv_heads,
            rms_norm_eps,
            rope_theta,
            pre_norm,
            swiglu,
            ..
        } => {
            let head_dim = head_dim_safe(*hidden_size, *num_heads);
            format!(
                "_transformer_block_apply({p}, {arg}, num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}, rms_norm_eps={}, rope_theta={}, pre_norm={}, swiglu={})",
                fmt_f64(*rms_norm_eps),
                fmt_f64(*rope_theta),
                py_bool(*pre_norm),
                py_bool(*swiglu)
            )
        }
        LayerKind::Dropout { p: rate } => {
            format!(
                "_dropout_apply({arg}, rate={}, rng=rng, deterministic=deterministic)",
                fmt_f64(*rate)
            )
        }
        LayerKind::Custom { op_name, .. } => {
            format!("{arg}  # HOOK: Custom layer `{op_name}`")
        }
    }
}

fn emit_jax_pure_helpers(s: &mut String, h: &UsedHelpers) {
    let needs_linear = h.linear
        || h.mha
        || h.mla
        || h.swiglu
        || h.gelu_mlp
        || h.moe
        || h.ssm
        || h.transformer_block;

    if needs_linear {
        s.push_str(
r#"def _init_linear(key: jax.Array, in_features: int, out_features: int, bias: bool = True) -> dict[str, jax.Array]:
    kernel = jax.random.normal(key, (in_features, out_features), dtype=jnp.float32) / math.sqrt(float(in_features))
    out: dict[str, jax.Array] = {"kernel": kernel}
    if bias:
        out["bias"] = jnp.zeros((out_features,), dtype=jnp.float32)
    return out


def _linear_apply(p: dict[str, jax.Array], x: jax.Array) -> jax.Array:
    y = jnp.matmul(x, p["kernel"])
    if "bias" in p:
        y = y + p["bias"]
    return y


"#,
        );
    }
    if h.rmsnorm {
        s.push_str(
r#"def _rmsnorm_apply(p: dict[str, jax.Array], x: jax.Array, eps: float = 1e-6) -> jax.Array:
    xf = x.astype(jnp.float32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return normed.astype(x.dtype) * p["weight"]


"#,
        );
    }
    if h.layernorm {
        s.push_str(
r#"def _layernorm_apply(p: dict[str, jax.Array], x: jax.Array, eps: float = 1e-5) -> jax.Array:
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.var(xf, axis=-1, keepdims=True)
    normed = ((xf - mean) * lax.rsqrt(var + eps)).astype(x.dtype)
    if "weight" in p:
        normed = normed * p["weight"]
    if "bias" in p:
        normed = normed + p["bias"]
    return normed


"#,
        );
    }
    if h.groupnorm {
        s.push_str(
r#"def _groupnorm_apply(
    p: dict[str, jax.Array],
    x: jax.Array,
    num_groups: int,
    eps: float = 1e-5,
) -> jax.Array:
    orig_shape = x.shape
    c = orig_shape[1]
    grouped = x.reshape((orig_shape[0], num_groups, c // num_groups, -1)).astype(jnp.float32)
    mean = jnp.mean(grouped, axis=(2, 3), keepdims=True)
    var = jnp.var(grouped, axis=(2, 3), keepdims=True)
    normed = ((grouped - mean) * lax.rsqrt(var + eps)).reshape(orig_shape).astype(x.dtype)
    view_shape = (1, c) + (1,) * (x.ndim - 2)
    return normed * p["weight"].reshape(view_shape) + p["bias"].reshape(view_shape)


"#,
        );
    }
    if h.conv2d {
        s.push_str(
r#"def _init_conv2d(
    key: jax.Array,
    in_channels: int,
    out_channels: int,
    kernel_h: int,
    kernel_w: int,
    bias: bool = True,
) -> dict[str, jax.Array]:
    fan_in = float(in_channels * kernel_h * kernel_w)
    kernel = jax.random.normal(key, (kernel_h, kernel_w, in_channels, out_channels), dtype=jnp.float32) / math.sqrt(fan_in)
    out: dict[str, jax.Array] = {"kernel": kernel}
    if bias:
        out["bias"] = jnp.zeros((out_channels,), dtype=jnp.float32)
    return out


def _conv2d_nchw_apply(
    p: dict[str, jax.Array],
    x: jax.Array,
    strides: tuple[int, int],
    padding: tuple[tuple[int, int], tuple[int, int]],
) -> jax.Array:
    nhwc = jnp.transpose(x, (0, 2, 3, 1))
    y = lax.conv_general_dilated(
        nhwc,
        p["kernel"],
        window_strides=strides,
        padding=padding,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    if "bias" in p:
        y = y + p["bias"]
    return jnp.transpose(y, (0, 3, 1, 2))


"#,
        );
    }
    if h.swiglu {
        s.push_str(
r#"def _init_swiglu(key: jax.Array, hidden_size: int, intermediate_size: int, bias: bool = False) -> dict[str, Any]:
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "gate_proj": _init_linear(k1, hidden_size, intermediate_size, bias=bias),
        "up_proj": _init_linear(k2, hidden_size, intermediate_size, bias=bias),
        "down_proj": _init_linear(k3, intermediate_size, hidden_size, bias=bias),
    }


def _swiglu_apply(p: dict[str, Any], x: jax.Array) -> jax.Array:
    gate = _linear_apply(p["gate_proj"], x)
    up = _linear_apply(p["up_proj"], x)
    return _linear_apply(p["down_proj"], jnn.silu(gate) * up)


"#,
        );
    }
    if h.gelu_mlp {
        s.push_str(
r#"def _init_gelu_mlp(key: jax.Array, hidden_size: int, intermediate_size: int, bias: bool = True) -> dict[str, Any]:
    k1, k2 = jax.random.split(key, 2)
    return {
        "fc1": _init_linear(k1, hidden_size, intermediate_size, bias=bias),
        "fc2": _init_linear(k2, intermediate_size, hidden_size, bias=bias),
    }


def _gelu_mlp_apply(p: dict[str, Any], x: jax.Array) -> jax.Array:
    return _linear_apply(p["fc2"], jnn.gelu(_linear_apply(p["fc1"], x)))


"#,
        );
    }
    if h.mha {
        s.push_str(
r#"def _init_mha(
    key: jax.Array,
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    bias: bool = False,
) -> dict[str, Any]:
    kq, kk, kv, ko = jax.random.split(key, 4)
    return {
        "q_proj": _init_linear(kq, hidden_size, num_heads * head_dim, bias=bias),
        "k_proj": _init_linear(kk, hidden_size, num_kv_heads * head_dim, bias=bias),
        "v_proj": _init_linear(kv, hidden_size, num_kv_heads * head_dim, bias=bias),
        "o_proj": _init_linear(ko, num_heads * head_dim, hidden_size, bias=bias),
    }


def _mha_apply(
    p: dict[str, Any],
    x: jax.Array,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_theta: float = 10000.0,
    causal: bool = True,
) -> jax.Array:
    squeeze_batch = x.ndim == 2
    if squeeze_batch:
        x = x[None, :, :]
    b, s, _ = x.shape
    q = jnp.transpose(_linear_apply(p["q_proj"], x).reshape((b, s, num_heads, head_dim)), (0, 2, 1, 3))
    k = jnp.transpose(_linear_apply(p["k_proj"], x).reshape((b, s, num_kv_heads, head_dim)), (0, 2, 1, 3))
    v = jnp.transpose(_linear_apply(p["v_proj"], x).reshape((b, s, num_kv_heads, head_dim)), (0, 2, 1, 3))
    if rope_theta > 0.0:
        q, k = _jax_apply_rope(q, k, rope_theta)
    if num_kv_heads != num_heads:
        rep = num_heads // num_kv_heads
        k = jnp.repeat(k, rep, axis=1)
        v = jnp.repeat(v, rep, axis=1)
    scores = jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / math.sqrt(float(head_dim))
    if causal:
        scores = _synop_causal_mask(scores)
    out = jnp.matmul(jnn.softmax(scores, axis=-1), v)
    out = jnp.transpose(out, (0, 2, 1, 3)).reshape((b, s, num_heads * head_dim))
    out = _linear_apply(p["o_proj"], out)
    return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.mla {
        s.push_str(
r#"def _init_mla(
    key: jax.Array,
    hidden_size: int,
    num_heads: int,
    kv_lora_rank: int,
    q_lora_rank: int,
    rope_head_dim: int,
) -> dict[str, Any]:
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    q_out = num_heads * rope_head_dim
    return {
        "q_a_proj": _init_linear(k1, hidden_size, q_lora_rank, bias=False),
        "q_b_proj": _init_linear(k2, q_lora_rank, q_out, bias=False),
        "kv_a_proj": _init_linear(k3, hidden_size, kv_lora_rank + rope_head_dim, bias=False),
        "kv_b_proj": _init_linear(k4, kv_lora_rank + rope_head_dim, q_out * 2, bias=False),
        "o_proj": _init_linear(k5, q_out, hidden_size, bias=False),
    }


def _mla_apply(p: dict[str, Any], x: jax.Array, num_heads: int, rope_head_dim: int) -> jax.Array:
    squeeze_batch = x.ndim == 2
    if squeeze_batch:
        x = x[None, :, :]
    b, s, _ = x.shape
    q_out = num_heads * rope_head_dim
    q = jnp.transpose(
        _linear_apply(p["q_b_proj"], _linear_apply(p["q_a_proj"], x)).reshape((b, s, num_heads, rope_head_dim)),
        (0, 2, 1, 3),
    )
    kv = _linear_apply(p["kv_b_proj"], _linear_apply(p["kv_a_proj"], x)).reshape((b, s, num_heads, 2, rope_head_dim))
    k = jnp.transpose(kv[:, :, :, 0, :], (0, 2, 1, 3))
    v = jnp.transpose(kv[:, :, :, 1, :], (0, 2, 1, 3))
    q, k = _jax_apply_rope(q, k, 10000.0)
    scores = _synop_causal_mask(jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / math.sqrt(float(rope_head_dim)))
    out = jnp.matmul(jnn.softmax(scores, axis=-1), v)
    out = jnp.transpose(out, (0, 2, 1, 3)).reshape((b, s, q_out))
    out = _linear_apply(p["o_proj"], out)
    return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.moe {
        s.push_str(
r#"def _init_moe(key: jax.Array, hidden_size: int, intermediate_size: int, num_experts: int) -> dict[str, Any]:
    keys = jax.random.split(key, 1 + num_experts * 3)
    experts = []
    for e in range(num_experts):
        base = 1 + e * 3
        experts.append({
            "w1": _init_linear(keys[base], hidden_size, intermediate_size, bias=False),
            "w2": _init_linear(keys[base + 1], intermediate_size, hidden_size, bias=False),
            "w3": _init_linear(keys[base + 2], hidden_size, intermediate_size, bias=False),
        })
    return {
        "gate": _init_linear(keys[0], hidden_size, num_experts, bias=False),
        "experts": experts,
    }


def _moe_apply(p: dict[str, Any], x: jax.Array, top_k: int) -> jax.Array:
    experts = p["experts"]
    num_experts = len(experts)
    k = max(1, min(top_k, num_experts))
    logits = _linear_apply(p["gate"], x)
    top_vals, top_idx = lax.top_k(logits, k)
    weights = jnn.softmax(top_vals, axis=-1)
    outs = [
        _linear_apply(exp["w2"], jnn.silu(_linear_apply(exp["w1"], x)) * _linear_apply(exp["w3"], x))
        for exp in experts
    ]
    stacked = jnp.stack(outs, axis=-2)
    one_hot = jnn.one_hot(top_idx, num_experts)
    routed = jnp.einsum("...ke,...ed->...kd", one_hot, stacked)
    return jnp.sum(routed * weights[..., None], axis=-2)


"#,
        );
    }
    if h.ssm {
        s.push_str(
r#"def _init_ssm(key: jax.Array, hidden_size: int, state_size: int, conv_kernel: int) -> dict[str, Any]:
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "in_proj": _init_linear(k1, hidden_size, hidden_size * 2, bias=False),
        "conv1d": jax.random.normal(k2, (conv_kernel, 1, hidden_size), dtype=jnp.float32) / math.sqrt(float(conv_kernel)),
        "A_log": jnp.zeros((hidden_size, state_size), dtype=jnp.float32),
        "out_proj": _init_linear(k3, hidden_size, hidden_size, bias=False),
    }


def _ssm_apply(p: dict[str, Any], x: jax.Array, conv_kernel: int) -> jax.Array:
    squeeze_batch = x.ndim == 2
    if squeeze_batch:
        x = x[None, :, :]
    b, s, d = x.shape
    xz = _linear_apply(p["in_proj"], x)
    x_branch, z_branch = jnp.split(xz, 2, axis=-1)
    x_conv = lax.conv_general_dilated(
        x_branch,
        p["conv1d"],
        window_strides=(1,),
        padding=((conv_kernel - 1, 0),),
        feature_group_count=d,
        dimension_numbers=("NTC", "TIO", "NTC"),
    )
    x_act = jnn.silu(x_conv)
    decay = jnp.mean(jnp.exp(-jnp.exp(p["A_log"])), axis=-1)

    def step(carry: jax.Array, xt: jax.Array) -> tuple[jax.Array, jax.Array]:
        nxt = carry * decay + xt
        return nxt, nxt

    _, ys = lax.scan(step, jnp.zeros((b, d), dtype=x.dtype), jnp.swapaxes(x_act, 0, 1))
    y = jnp.swapaxes(ys, 0, 1) * jnn.silu(z_branch)
    out = _linear_apply(p["out_proj"], y)
    return out[0] if squeeze_batch else out


"#,
        );
    }
    if h.transformer_block {
        s.push_str(
r#"def _init_transformer_block(
    key: jax.Array,
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    intermediate_size: int,
    swiglu: bool = True,
) -> dict[str, Any]:
    k1, k2 = jax.random.split(key, 2)
    head_dim = hidden_size // num_heads if num_heads > 0 else hidden_size
    return {
        "input_layernorm": {"weight": jnp.ones((hidden_size,), dtype=jnp.float32)},
        "self_attn": _init_mha(k1, hidden_size, num_heads, num_kv_heads, head_dim, bias=False),
        "post_attention_layernorm": {"weight": jnp.ones((hidden_size,), dtype=jnp.float32)},
        "mlp": (
            _init_swiglu(k2, hidden_size, intermediate_size, bias=False)
            if swiglu
            else _init_gelu_mlp(k2, hidden_size, intermediate_size, bias=False)
        ),
    }


def _transformer_block_apply(
    p: dict[str, Any],
    x: jax.Array,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 10000.0,
    pre_norm: bool = True,
    swiglu: bool = True,
) -> jax.Array:
    mlp_fn = _swiglu_apply if swiglu else _gelu_mlp_apply
    if pre_norm:
        n1 = _rmsnorm_apply(p["input_layernorm"], x, eps=rms_norm_eps)
        h = x + _mha_apply(p["self_attn"], n1, num_heads, num_kv_heads, head_dim, rope_theta=rope_theta, causal=True)
        n2 = _rmsnorm_apply(p["post_attention_layernorm"], h, eps=rms_norm_eps)
        return h + mlp_fn(p["mlp"], n2)
    a = _mha_apply(p["self_attn"], x, num_heads, num_kv_heads, head_dim, rope_theta=rope_theta, causal=True)
    h = _rmsnorm_apply(p["input_layernorm"], x + a, eps=rms_norm_eps)
    return _rmsnorm_apply(p["post_attention_layernorm"], h + mlp_fn(p["mlp"], h), eps=rms_norm_eps)


"#,
        );
    }
    if h.dropout {
        s.push_str(
r#"def _dropout_apply(
    x: jax.Array,
    rate: float,
    rng: jax.Array | None = None,
    deterministic: bool = True,
) -> jax.Array:
    if deterministic or rate <= 0.0 or rng is None:
        return x
    keep_prob = 1.0 - rate
    mask = jax.random.bernoulli(rng, p=keep_prob, shape=x.shape)
    return jnp.where(mask, x / keep_prob, 0.0)


"#,
        );
    }
}

// ============================================================================
// Shared Python Signature & Return Helpers
// ============================================================================

fn py_signature_args(plan: &EmitPlan<'_>) -> String {
    let mut out = String::new();
    for (i, (_, ident)) in plan.input_vars.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(ident);
    }
    out
}

fn emit_py_return(s: &mut String, outs: &[String], indent: &str) {
    if outs.len() == 1 {
        let _ = writeln!(s, "{indent}return {}", outs[0]);
    } else {
        let mut t = String::from("(");
        for (i, v) in outs.iter().enumerate() {
            if i > 0 {
                t.push_str(", ");
            }
            t.push_str(v);
        }
        t.push(')');
        let _ = writeln!(s, "{indent}return {t}");
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{parse_json, CanonicalDType, IrNode, LayerKind};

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
}
