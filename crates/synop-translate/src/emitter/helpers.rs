use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{GraphOp, IrNode, LayerKind, LayerSpec, SynopCanonicalModel};

// ============================================================================
// Model Analysis, Identifier Sanitization & Formatting Helpers
// ============================================================================

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct UsedHelpers {
    pub(super) rmsnorm: bool,
    pub(super) layernorm: bool,
    pub(super) groupnorm: bool,
    pub(super) conv2d: bool,
    pub(super) mha: bool,
    pub(super) mla: bool,
    pub(super) swiglu: bool,
    pub(super) gelu_mlp: bool,
    pub(super) moe: bool,
    pub(super) ssm: bool,
    pub(super) transformer_block: bool,
    pub(super) dropout: bool,
    pub(super) custom_layer: bool,
    pub(super) rope: bool,
    pub(super) causal_mask: bool,
    pub(super) scale_op: bool,
    pub(super) transpose_op: bool,
    pub(super) random_normal: bool,
    pub(super) linear: bool,
    pub(super) embedding: bool,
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

pub(super) struct EmitPlan<'a> {
    pub(super) class_name: String,
    pub(super) input_vars: Vec<(String, String)>,
    pub(super) layer_idents: BTreeMap<String, String>,
    pub(super) layer_by_name: BTreeMap<String, &'a LayerSpec>,
    pub(super) ssa_vars: BTreeMap<String, String>,
    pub(super) helpers: UsedHelpers,
}

impl<'a> EmitPlan<'a> {
    pub(super) fn build(model: &'a SynopCanonicalModel, is_rust: bool) -> Self {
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

    pub(super) fn resolve_var(&self, raw: &str) -> String {
        if let Some(v) = self.ssa_vars.get(raw) {
            return v.clone();
        }
        self.input_vars
            .first()
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| "x".to_owned())
    }

    pub(super) fn resolve_arg(&self, node: &IrNode, idx: usize, fallback: &str) -> String {
        match node.inputs.get(idx) {
            Some(name) => self.resolve_var(name),
            None => fallback.to_owned(),
        }
    }

    pub(super) fn first_input_var(&self) -> String {
        self.input_vars
            .first()
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| "x".to_owned())
    }

    pub(super) fn output_vars(&self, model: &SynopCanonicalModel, last_var: &str) -> Vec<String> {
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

pub(super) fn sanitize_ident(raw: &str, is_rust: bool) -> String {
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

pub(super) fn fmt_f64(v: f64) -> String {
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

pub(super) fn py_bool(b: bool) -> &'static str {
    if b {
        "True"
    } else {
        "False"
    }
}

pub(super) fn py_str(raw: &str) -> String {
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

pub(super) fn rust_str(raw: &str) -> String {
    py_str(raw)
}

pub(super) fn py_tuple_i64(xs: &[i64]) -> String {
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

pub(super) fn py_list_i64(xs: &[i64]) -> String {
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

pub(super) fn py_args_i64(xs: &[i64]) -> String {
    let mut s = String::new();
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{x}");
    }
    s
}

pub(super) fn fnv1a_u64(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

pub(super) fn format_attrs_inline(attrs: &BTreeMap<String, String>) -> String {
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

pub(super) fn head_dim_safe(hidden_size: usize, num_heads: usize) -> usize {
    if num_heads > 0 && hidden_size >= num_heads {
        hidden_size / num_heads
    } else if hidden_size > 0 {
        hidden_size
    } else {
        1
    }
}

pub(super) fn find_tied_embedding_and_head(model: &SynopCanonicalModel) -> Option<(String, String)> {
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
// Shared Python Signature & Return Helpers
// ============================================================================

pub(super) fn py_signature_args(plan: &EmitPlan<'_>) -> String {
    let mut out = String::new();
    for (i, (_, ident)) in plan.input_vars.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(ident);
    }
    out
}

pub(super) fn emit_py_return(s: &mut String, outs: &[String], indent: &str) {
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
