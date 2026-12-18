//! SynOP Interop Axis 1 (`synop-translate`) Node-API v9 bindings.
//!
//! Exposes the SynOP Central Hub Transpiler, Dialect Verifier & Functional SSA Purifier,
//! Bidirectional Weight/Layout Translator, Live Numerical Equivalence Oracle, and
//! 58-op Surgical Source-to-Source Rewrite Registry directly to TypeScript / Node.js.
//!
//! Zero `.unwrap()`, zero `unsafe`, zero external JSON crates — strict RFC 8259 JSON serialization
//! and clean `napi::Error::from_reason(...)` diagnostics.

use core::fmt::Write as _;
use std::collections::BTreeMap;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_inspect::SeverityLevel;
use synop_translate::{
    build_remap_plan, certify_model_hub, fuse_qkv_f32, ingest_hf_config_json,
    rope_half_to_interleaved_f32, rope_interleaved_to_half_f32, split_fused_qkv_f32,
    transpose_2d_f32, transpose_hwio_to_oihw_f32, transpose_oihw_to_hwio_f32,
    verify_numerical_equivalence, CanonicalOpKey, DialectPreamble, DialectVerifier,
    EmittedArtifact, FrameworkDialect, HubCertificationReport, HubTranslationReceipt,
    KwargProjection, RewriteRecord, RewriteRegistry, SynopCanonicalModel, SynopTranslationHub,
    TargetRewriteRule, TranslateError, VerificationReport, WeightRemapPlan,
    ALL_CANONICAL_REWRITE_OPS, ALL_TARGET_DIALECTS, SUPPORTED_HF_FAMILIES,
};

fn translate_err(err: TranslateError) -> Error {
    Error::from_reason(err.to_string())
}

fn dialect_file_ext(d: FrameworkDialect) -> &'static str {
    match d {
        FrameworkDialect::SynopRust => "rs",
        FrameworkDialect::SynopPython
        | FrameworkDialect::PyTorch
        | FrameworkDialect::HuggingFace
        | FrameworkDialect::JaxFlaxLinen
        | FrameworkDialect::JaxFlaxNnx
        | FrameworkDialect::JaxPure => "py",
    }
}

fn severity_str(sev: SeverityLevel) -> &'static str {
    match sev {
        SeverityLevel::Info => "info",
        SeverityLevel::Warn => "warn",
        SeverityLevel::Critical => "critical",
    }
}

// ============================================================================
// Strict RFC 8259 JSON Serialization Helpers (Zero External Crates)
// ============================================================================

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json_opt_str(out: &mut String, opt: Option<&str>) {
    match opt {
        Some(s) => write_json_str(out, s),
        None => out.push_str("null"),
    }
}

fn write_json_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("null");
    }
}

fn write_json_str_slice(out: &mut String, items: &[String]) {
    out.push('[');
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_str(out, item);
    }
    out.push(']');
}

fn write_json_str_map(out: &mut String, map: &BTreeMap<String, String>) {
    out.push('{');
    for (idx, (k, v)) in map.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_str(out, k);
        out.push(':');
        write_json_str(out, v);
    }
    out.push('}');
}

fn write_rewrites_json(out: &mut String, rewrites: &[RewriteRecord]) {
    out.push('[');
    for (idx, r) in rewrites.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"kind\":");
        write_json_str(out, &r.kind);
        out.push_str(",\"location\":");
        write_json_str(out, &r.location);
        out.push_str(",\"detail\":");
        write_json_str(out, &r.detail);
        out.push('}');
    }
    out.push(']');
}

fn write_findings_json(out: &mut String, ver: &VerificationReport) {
    out.push('[');
    for (idx, f) in ver.inspect_report.findings.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"severity\":");
        write_json_str(out, severity_str(f.severity));
        out.push_str(",\"category\":");
        write_json_str(out, f.category);
        let _ = write!(out, ",\"path_id\":{},\"message\":", f.path_id);
        write_json_str(out, &f.message);
        out.push('}');
    }
    out.push(']');
}

fn write_verification_json(
    out: &mut String,
    ver: &VerificationReport,
    rewrites: &[RewriteRecord],
    canonical_ir_json: Option<&str>,
) {
    let _ = write!(
        out,
        "{{\"passed\":{},\"known_op_count\":{},\"custom_op_count\":{},\"coverage_pct\":",
        ver.passed, ver.known_op_count, ver.custom_op_count
    );
    write_json_f64(out, ver.coverage_pct);
    let _ = write!(
        out,
        ",\"rewrites_applied\":{},\"critical_count\":{},\"warn_count\":{},\"info_count\":{},\"rewrites\":",
        ver.rewrites_applied,
        ver.critical_count(),
        ver.warn_count(),
        ver.info_count()
    );
    write_rewrites_json(out, rewrites);
    out.push_str(",\"findings\":");
    write_findings_json(out, ver);
    if let Some(ir) = canonical_ir_json {
        out.push_str(",\"canonical_ir_json\":");
        write_json_str(out, ir);
    }
    out.push('}');
}

fn render_receipt_markdown(
    model: &SynopCanonicalModel,
    verification: &VerificationReport,
    artifact: &EmittedArtifact,
    weight_plan: &WeightRemapPlan,
) -> String {
    let mut s = String::with_capacity(1024);
    let _ = writeln!(s, "# SynOP Central Hub Migration Receipt: `{}`", model.name);
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "- **Route**: `{}` → **SynOP Central Hub** → `{}`",
        model.source_dialect.as_str(),
        artifact.target_dialect.as_str()
    );
    let _ = writeln!(
        s,
        "- **Architecture**: `{}` | **Verified**: `{}` | **Op Coverage**: `{:.1}%` ({} known, {} custom)",
        model.architecture_family,
        verification.passed,
        verification.coverage_pct,
        verification.known_op_count,
        verification.custom_op_count,
    );
    let _ = writeln!(
        s,
        "- **Auto-Rewrites Applied**: `{}` | **Weight Entries**: `{}`",
        verification.rewrites_applied,
        weight_plan.entries.len(),
    );
    if !model.rewrites.is_empty() {
        let _ = writeln!(s, "\n## Automatic Purifications");
        for r in &model.rewrites {
            let _ = writeln!(s, "- `{}` @ `{}`: {}", r.kind, r.location, r.detail);
        }
    }
    if !artifact.warnings.is_empty() {
        let _ = writeln!(s, "\n## Warnings");
        for w in &artifact.warnings {
            let _ = writeln!(s, "- {w}");
        }
    }
    s
}

fn write_receipt_parts_json(
    out: &mut String,
    model: &SynopCanonicalModel,
    canonical_ir_json: &str,
    verification: &VerificationReport,
    artifact: &EmittedArtifact,
    weight_plan: &WeightRemapPlan,
    receipt_markdown: &str,
) {
    let plan_json = weight_plan.to_json();
    let remap_script = weight_plan.to_python_script();

    out.push_str("{\"model_name\":");
    write_json_str(out, &model.name);
    out.push_str(",\"source_dialect\":");
    write_json_str(out, model.source_dialect.as_str());
    out.push_str(",\"target_dialect\":");
    write_json_str(out, artifact.target_dialect.as_str());
    out.push_str(",\"architecture_family\":");
    write_json_str(out, &model.architecture_family);
    out.push_str(",\"file_extension\":");
    write_json_str(out, dialect_file_ext(artifact.target_dialect));
    out.push_str(",\"code\":");
    write_json_str(out, &artifact.code);
    out.push_str(",\"canonical_ir_json\":");
    write_json_str(out, canonical_ir_json);
    out.push_str(",\"weight_plan_json\":");
    write_json_str(out, &plan_json);
    out.push_str(",\"weight_remap_script\":");
    write_json_str(out, &remap_script);
    let _ = write!(out, ",\"weight_entry_count\":{}", weight_plan.entries.len());
    out.push_str(",\"receipt_markdown\":");
    write_json_str(out, receipt_markdown);
    out.push_str(",\"extra_files\":");
    write_json_str_map(out, &artifact.extra_files);
    out.push_str(",\"warnings\":");
    write_json_str_slice(out, &artifact.warnings);
    let _ = write!(
        out,
        ",\"rewrites_applied\":{},\"coverage_pct\":",
        verification.rewrites_applied
    );
    write_json_f64(out, verification.coverage_pct);
    out.push_str(",\"rewrites\":");
    write_rewrites_json(out, &model.rewrites);
    out.push('}');
}

fn format_receipt_json(receipt: &HubTranslationReceipt) -> String {
    let canonical_ir = receipt.canonical_model.to_json();
    let markdown = receipt.to_markdown();
    let mut out = String::with_capacity(
        receipt.artifact.code.len() + canonical_ir.len() + markdown.len() + 2048,
    );
    write_receipt_parts_json(
        &mut out,
        &receipt.canonical_model,
        &canonical_ir,
        &receipt.verification,
        &receipt.artifact,
        &receipt.weight_plan,
        &markdown,
    );
    out
}

fn format_certification_json(rep: &HubCertificationReport) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\"model_name\":");
    write_json_str(&mut out, &rep.model_name);
    let _ = write!(out, ",\"certified\":{},\"dims_tested\":[", rep.is_certified());
    for (idx, d) in rep.dims_tested.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{d}");
    }
    let _ = write!(
        out,
        "],\"all_finite\":{},\"grad_check_passed\":{},\"grad_max_rel_err\":",
        rep.all_finite, rep.grad_check_passed
    );
    write_json_f64(&mut out, rep.grad_max_rel_err);
    let _ = write!(
        out,
        ",\"norm_has_critical\":{},\"output_l2_by_dim\":[",
        rep.norm_has_critical
    );
    for (idx, (dim, l2)) in rep.output_l2_by_dim.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"dim\":{dim},\"l2\":");
        write_json_f64(&mut out, *l2);
        out.push('}');
    }
    out.push_str("]}");
    out
}

fn format_rewrite_rule_json(rule: &TargetRewriteRule) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\"canonical_op\":");
    write_json_str(&mut out, rule.canonical_op.as_str());
    out.push_str(",\"purified_op\":");
    write_json_str(&mut out, rule.purified_op.as_str());
    out.push_str(",\"target_dialect\":");
    write_json_str(&mut out, rule.target_dialect.as_str());
    out.push_str(",\"target_expr\":");
    write_json_str(&mut out, &rule.target_expr);
    out.push_str(",\"call_style\":");
    write_json_str(&mut out, rule.call_style.as_str());
    out.push_str(",\"style_tag\":");
    write_json_opt_str(&mut out, rule.style_tag.as_deref());
    out.push_str(",\"extra_kwargs\":");
    write_json_str_map(&mut out, &rule.extra_kwargs);
    let _ = write!(
        out,
        ",\"purifies_inplace\":{},\"requires_rng_key\":{},\"is_layer\":{},\"note\":",
        rule.purifies_inplace,
        rule.requires_rng_key,
        rule.canonical_op.is_layer()
    );
    write_json_opt_str(&mut out, rule.note.as_deref());
    out.push('}');
    out
}

fn format_kwarg_projection_json(proj: &KwargProjection) -> String {
    let mut out = String::with_capacity(128);
    out.push_str("{\"source_kwarg\":");
    write_json_str(&mut out, &proj.source_kwarg);
    out.push_str(",\"canonical_kwarg\":");
    write_json_str(&mut out, &proj.canonical_kwarg);
    out.push_str(",\"target_kwarg\":");
    write_json_opt_str(&mut out, proj.target_kwarg.as_deref());
    let _ = write!(out, ",\"dropped\":{}}}", proj.dropped);
    out
}

fn format_preamble_json(p: &DialectPreamble) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\"dialect\":");
    write_json_str(&mut out, p.dialect.as_str());
    out.push_str(",\"imports\":");
    write_json_str_slice(&mut out, &p.imports);
    out.push_str(",\"base_class\":");
    write_json_str(&mut out, &p.base_class);
    out.push_str(",\"forward_method\":");
    write_json_str(&mut out, &p.forward_method);
    out.push_str(",\"init_method\":");
    write_json_str(&mut out, &p.init_method);
    let _ = write!(
        out,
        ",\"needs_rngs_in_init\":{},\"jax_jit_sensitive\":{}}}",
        p.needs_rngs_in_init, p.jax_jit_sensitive
    );
    out
}

// ============================================================================
// Discovery & Hub Transpilation Exports
// ============================================================================

/// Returns all 7 supported target framework dialects orbiting the SynOP Central Hub.
#[napi]
pub fn translate_supported_dialects() -> Vec<String> {
    ALL_TARGET_DIALECTS
        .iter()
        .map(|d| d.as_str().to_owned())
        .collect()
}

/// Returns all supported HuggingFace `config.json` architecture family identifiers.
#[napi]
pub fn translate_supported_hf_families() -> Vec<String> {
    SUPPORTED_HF_FAMILIES
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
}

/// Ingests a HuggingFace `config.json` string into a serialized `SynopCanonicalModel` JSON.
#[napi]
pub fn translate_ingest_hf_config_json(
    config_json: String,
    model_name: Option<String>,
) -> Result<String> {
    let model = ingest_hf_config_json(&config_json, model_name.as_deref()).map_err(translate_err)?;
    Ok(model.to_json())
}

/// Purifies impure ops (in-place mutations, stateful RNG) and verifies canonical SSA invariants.
#[napi]
pub fn translate_purify_and_verify_json(ir_json: String) -> Result<String> {
    let mut model = SynopCanonicalModel::from_json(&ir_json).map_err(translate_err)?;
    let ver = DialectVerifier::purify_and_verify(&mut model).map_err(translate_err)?;
    let canonical_ir = model.to_json();
    let mut out = String::with_capacity(canonical_ir.len() + 512);
    write_verification_json(&mut out, &ver, &model.rewrites, Some(&canonical_ir));
    Ok(out)
}

/// Purifies, verifies, and transpiles a canonical IR JSON model to a target framework dialect.
#[napi]
pub fn translate_transpile_ir_json(ir_json: String, target: String) -> Result<String> {
    let model = SynopCanonicalModel::from_json(&ir_json).map_err(translate_err)?;
    let dialect = FrameworkDialect::parse(&target).map_err(translate_err)?;
    let receipt = SynopTranslationHub::transpile(model, dialect).map_err(translate_err)?;
    Ok(format_receipt_json(&receipt))
}

/// Ingests a HuggingFace `config.json` and transpiles it through the SynOP Hub to `target`.
#[napi]
pub fn translate_transpile_hf_config_json(
    config_json: String,
    target: String,
    model_name: Option<String>,
) -> Result<String> {
    let dialect = FrameworkDialect::parse(&target).map_err(translate_err)?;
    let receipt =
        SynopTranslationHub::transpile_hf_config(&config_json, dialect, model_name.as_deref())
            .map_err(translate_err)?;
    Ok(format_receipt_json(&receipt))
}

/// Purifies & verifies a canonical IR model once at the Hub and weaves it to ALL 7 target dialects.
#[napi]
pub fn translate_weave_all_json(ir_json: String) -> Result<String> {
    let model = SynopCanonicalModel::from_json(&ir_json).map_err(translate_err)?;
    let (verified_model, ver, all) = SynopTranslationHub::weave_all(model).map_err(translate_err)?;
    let canonical_ir = verified_model.to_json();

    let mut out = String::with_capacity(canonical_ir.len() + 8192);
    out.push_str("{\"model_name\":");
    write_json_str(&mut out, &verified_model.name);
    out.push_str(",\"source_dialect\":");
    write_json_str(&mut out, verified_model.source_dialect.as_str());
    out.push_str(",\"architecture_family\":");
    write_json_str(&mut out, &verified_model.architecture_family);
    out.push_str(",\"canonical_ir_json\":");
    write_json_str(&mut out, &canonical_ir);
    out.push_str(",\"verification\":");
    write_verification_json(&mut out, &ver, &verified_model.rewrites, None);
    out.push_str(",\"targets\":{");

    for (idx, (dialect, (artifact, plan))) in all.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_str(&mut out, dialect.as_str());
        out.push(':');
        let md = render_receipt_markdown(&verified_model, &ver, artifact, plan);
        write_receipt_parts_json(
            &mut out,
            &verified_model,
            &canonical_ir,
            &ver,
            artifact,
            plan,
            &md,
        );
    }

    out.push_str("}}");
    Ok(out)
}

/// Synthesizes a target `WeightRemapPlan` and executable Python safetensors remapping script.
#[napi]
pub fn translate_build_weight_remap_plan_json(ir_json: String, target: String) -> Result<String> {
    let mut model = SynopCanonicalModel::from_json(&ir_json).map_err(translate_err)?;
    if model.params.is_empty() && !model.layers.is_empty() {
        model.synthesize_canonical_params();
    }
    let dialect = FrameworkDialect::parse(&target).map_err(translate_err)?;
    let plan = build_remap_plan(&model, dialect);
    let plan_json = plan.to_json();
    let python_script = plan.to_python_script();

    let mut out = String::with_capacity(plan_json.len() + python_script.len() + 256);
    out.push_str("{\"model_name\":");
    write_json_str(&mut out, &plan.model_name);
    out.push_str(",\"source_dialect\":");
    write_json_str(&mut out, plan.source_dialect.as_str());
    out.push_str(",\"target_dialect\":");
    write_json_str(&mut out, plan.target_dialect.as_str());
    out.push_str(",\"plan_json\":");
    write_json_str(&mut out, &plan_json);
    out.push_str(",\"python_script\":");
    write_json_str(&mut out, &python_script);
    let _ = write!(out, ",\"entry_count\":{}}}", plan.entries.len());
    Ok(out)
}

// ============================================================================
// Bidirectional Weight & Tensor Layout Algebra (`Float32Array`)
// ============================================================================

/// Exact 2D transpose `[rows, cols] -> [cols, rows]` (`OutIn` <-> `InOut`).
#[napi(js_name = "translateTranspose2dF32")]
pub fn translate_transpose_2d_f32(
    data: Float32Array,
    rows: u32,
    cols: u32,
) -> Result<Float32Array> {
    let out = transpose_2d_f32(data.as_ref(), rows as usize, cols as usize).map_err(translate_err)?;
    Ok(Float32Array::new(out))
}

/// Exact 4D Conv2d kernel transposition `[O, I, kH, kW] -> [kH, kW, I, O]`.
#[napi]
pub fn translate_transpose_oihw_to_hwio_f32(
    data: Float32Array,
    o: u32,
    i: u32,
    kh: u32,
    kw: u32,
) -> Result<Float32Array> {
    let out = transpose_oihw_to_hwio_f32(
        data.as_ref(),
        o as usize,
        i as usize,
        kh as usize,
        kw as usize,
    )
    .map_err(translate_err)?;
    Ok(Float32Array::new(out))
}

/// Exact 4D Conv2d kernel transposition `[kH, kW, I, O] -> [O, I, kH, kW]`.
#[napi]
pub fn translate_transpose_hwio_to_oihw_f32(
    data: Float32Array,
    kh: u32,
    kw: u32,
    i: u32,
    o: u32,
) -> Result<Float32Array> {
    let out = transpose_hwio_to_oihw_f32(
        data.as_ref(),
        kh as usize,
        kw as usize,
        i as usize,
        o as usize,
    )
    .map_err(translate_err)?;
    Ok(Float32Array::new(out))
}

/// Splits a fused QKV projection `[q_dim + k_dim + v_dim, in_dim]` into `[Q, K, V]`.
#[napi]
pub fn translate_split_fused_qkv_f32(
    data: Float32Array,
    q_dim: u32,
    k_dim: u32,
    v_dim: u32,
    in_dim: u32,
) -> Result<Vec<Float32Array>> {
    let (q, k, v) = split_fused_qkv_f32(
        data.as_ref(),
        q_dim as usize,
        k_dim as usize,
        v_dim as usize,
        in_dim as usize,
    )
    .map_err(translate_err)?;
    Ok(vec![
        Float32Array::new(q),
        Float32Array::new(k),
        Float32Array::new(v),
    ])
}

/// Fuses separate `(Q, K, V)` projections into `[q_dim + k_dim + v_dim, in_dim]`.
#[napi]
#[allow(clippy::too_many_arguments)]
pub fn translate_fuse_qkv_f32(
    q: Float32Array,
    k: Float32Array,
    v: Float32Array,
    q_dim: u32,
    k_dim: u32,
    v_dim: u32,
    in_dim: u32,
) -> Result<Float32Array> {
    let out = fuse_qkv_f32(
        q.as_ref(),
        k.as_ref(),
        v.as_ref(),
        q_dim as usize,
        k_dim as usize,
        v_dim as usize,
        in_dim as usize,
    )
    .map_err(translate_err)?;
    Ok(Float32Array::new(out))
}

/// Permutes Q/K weights `[num_heads * head_dim, in_dim]` from interleaved RoPE to split-half RoPE.
#[napi]
pub fn translate_rope_interleaved_to_half_f32(
    data: Float32Array,
    num_heads: u32,
    head_dim: u32,
    in_dim: u32,
) -> Result<Float32Array> {
    let out = rope_interleaved_to_half_f32(
        data.as_ref(),
        num_heads as usize,
        head_dim as usize,
        in_dim as usize,
    )
    .map_err(translate_err)?;
    Ok(Float32Array::new(out))
}

/// Permutes Q/K weights `[num_heads * head_dim, in_dim]` from split-half RoPE to interleaved RoPE.
#[napi]
pub fn translate_rope_half_to_interleaved_f32(
    data: Float32Array,
    num_heads: u32,
    head_dim: u32,
    in_dim: u32,
) -> Result<Float32Array> {
    let out = rope_half_to_interleaved_f32(
        data.as_ref(),
        num_heads as usize,
        head_dim as usize,
        in_dim as usize,
    )
    .map_err(translate_err)?;
    Ok(Float32Array::new(out))
}

// ============================================================================
// Live Numerical Equivalence Oracle & Multi-Batch Hub Certification
// ============================================================================

/// Verifies elementwise numerical equivalence and cosine similarity between two `Float32Array` outputs.
#[napi]
pub fn translate_verify_equivalence_f32(
    source_out: Float32Array,
    target_out: Float32Array,
    rtol: Option<f64>,
    atol: Option<f64>,
) -> Result<String> {
    let rep = verify_numerical_equivalence(
        source_out.as_ref(),
        target_out.as_ref(),
        rtol.unwrap_or(1e-4),
        atol.unwrap_or(1e-5),
    )
    .map_err(translate_err)?;
    Ok(rep.to_json())
}

/// Runs live multi-batch Hub certification (`execute_canonical_f32` + `NormChecker` + `GradientChecker`).
#[napi]
pub fn translate_certify_model_hub_json(
    ir_json: String,
    batch_dims: Option<Vec<u32>>,
    seed: Option<u32>,
) -> Result<String> {
    let model = SynopCanonicalModel::from_json(&ir_json).map_err(translate_err)?;
    let dims: Vec<usize> = match batch_dims {
        Some(v) => v.into_iter().map(|d| d as usize).collect(),
        None => vec![1, 2, 4],
    };
    let rep = certify_model_hub(&model, &dims, u64::from(seed.unwrap_or(42)))
        .map_err(translate_err)?;
    Ok(format_certification_json(&rep))
}

// ============================================================================
// 58-Op Surgical Source-to-Source Rewrite Registry
// ============================================================================

/// Lists all canonical SynOP rewrite op keys (`synop::<category>::<name>`).
#[napi]
pub fn translate_list_canonical_rewrite_ops() -> Vec<String> {
    ALL_CANONICAL_REWRITE_OPS
        .iter()
        .map(|k| k.as_str().to_owned())
        .collect()
}

/// Resolves a source framework symbol into its canonical SynOP hub key, or `null` if unknown.
#[napi]
pub fn translate_resolve_canonical_op(
    source_dialect: String,
    symbol: String,
) -> Result<Option<String>> {
    let src = FrameworkDialect::parse(&source_dialect).map_err(translate_err)?;
    Ok(RewriteRegistry::resolve_source_symbol(src, &symbol).map(|k| k.as_str().to_owned()))
}

/// Projects a source framework symbol through the SynOP Central Hub into a target rewrite rule JSON.
#[napi]
pub fn translate_symbol_through_hub_json(
    source_dialect: String,
    symbol: String,
    target_dialect: String,
) -> Result<Option<String>> {
    let src = FrameworkDialect::parse(&source_dialect).map_err(translate_err)?;
    let dst = FrameworkDialect::parse(&target_dialect).map_err(translate_err)?;
    Ok(RewriteRegistry::translate_symbol(src, &symbol, dst)
        .map(|rule| format_rewrite_rule_json(&rule)))
}

/// Projects a source keyword argument through the SynOP Hub into a target `KwargProjection` JSON.
#[napi]
pub fn translate_kwarg_through_hub_json(
    source_dialect: String,
    canonical_op: String,
    kwarg: String,
    target_dialect: String,
) -> Result<String> {
    let src = FrameworkDialect::parse(&source_dialect).map_err(translate_err)?;
    let dst = FrameworkDialect::parse(&target_dialect).map_err(translate_err)?;
    let op = CanonicalOpKey::parse(&canonical_op).ok_or_else(|| {
        Error::from_reason(format!("unknown canonical rewrite op `{canonical_op}`"))
    })?;
    let proj = RewriteRegistry::translate_kwarg(src, op, &kwarg, dst);
    Ok(format_kwarg_projection_json(&proj))
}

/// Returns dialect imports, base class, and init/forward conventions as JSON.
#[napi]
pub fn translate_dialect_preamble_json(target_dialect: String) -> Result<String> {
    let dst = FrameworkDialect::parse(&target_dialect).map_err(translate_err)?;
    let p = RewriteRegistry::preamble(dst);
    Ok(format_preamble_json(&p))
}
