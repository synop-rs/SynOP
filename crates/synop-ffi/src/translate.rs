//! Pure C99 ABI (`extern "C"`) bindings for `synop-translate` (SynOP Central Hub Transpiler,
//! DialectVerifier, Bidirectional Weight/Layout Translator, Multi-Target Code Emitter,
//! Live Numerical Equivalence Oracle, and Hub RewriteRegistry).
//!
//! Every entry point is guarded by [`crate::firewall::ffi_guard`] with strict `NonNull` / `CStr` /
//! slice validation, fixed-layout `#[repr(C)]` PODs, zero external crates, and zero `.unwrap()`.
//! All returned heap-allocated UTF-8 strings (`char** out_*`) are allocated via
//! `std::ffi::CString::into_raw` and must be released by [`crate::synop_string_free`].

use core::ffi::{c_char, CStr};
use core::fmt::Write as _;
use core::ptr::NonNull;
use std::collections::BTreeMap;
use std::ffi::CString;

use synop_inspect::SeverityLevel;
use synop_translate::{
    build_remap_plan, certify_model_hub, fuse_qkv_f32, ingest_hf_config_json,
    rope_half_to_interleaved_f32, rope_interleaved_to_half_f32, split_fused_qkv_f32,
    transpose_2d_f32, transpose_hwio_to_oihw_f32, transpose_oihw_to_hwio_f32,
    verify_numerical_equivalence, CanonicalOpKey, DialectVerifier, EmittedArtifact,
    FrameworkDialect, HubTranslationReceipt, KwargProjection, RewriteRegistry,
    SynopCanonicalModel, SynopTranslationHub, TargetRewriteRule, TranslateError,
    VerificationReport, WeightRemapPlan, ALL_CANONICAL_REWRITE_OPS, ALL_TARGET_DIALECTS,
    SUPPORTED_HF_FAMILIES,
};

use crate::firewall::{
    ffi_guard, require_non_null_mut, require_slice, require_slice_mut, FfiResult, SynopStatus,
    SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};

// ============================================================================
// 1. Fixed-Layout `#[repr(C)]` POD Structs (Exact ABI Sizes & Alignments)
// ============================================================================

/// C99 POD summary of `synop_translate::EquivalenceReport` (`48` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopEquivalenceReport {
    pub passed: u32,
    pub _pad0: u32,
    pub num_elements: u64,
    pub non_finite_count: u64,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub cosine_similarity: f64,
}

/// C99 POD summary of `synop_translate::HubCertificationReport` (`32` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopHubCertSummary {
    pub certified: u32,
    pub all_finite: u32,
    pub grad_check_passed: u32,
    pub norm_has_critical: u32,
    pub dims_tested_count: u64,
    pub grad_max_rel_err: f64,
}

const _: () = {
    assert!(core::mem::size_of::<SynopEquivalenceReport>() == 48);
    assert!(core::mem::align_of::<SynopEquivalenceReport>() == 8);
    assert!(core::mem::size_of::<SynopHubCertSummary>() == 32);
    assert!(core::mem::align_of::<SynopHubCertSummary>() == 8);
};

// ============================================================================
// 2. Internal FFI & RFC 8259 JSON Helpers (Zero External Crates, Zero Unwrap)
// ============================================================================

fn map_translate_err(e: TranslateError) -> (SynopStatus, String) {
    let code = match &e {
        TranslateError::InvalidArgument(_)
        | TranslateError::ParseError(_)
        | TranslateError::UnsupportedDialect(_)
        | TranslateError::UnsupportedOp(_)
        | TranslateError::WeightMismatch(_) => SYNOP_ERR_INVALID_ARG,
        TranslateError::VerificationFailed(_) | TranslateError::ExecutionError(_) => {
            SYNOP_ERR_COMPUTE
        }
    };
    (code, format!("{e}"))
}

fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    if ptr.is_null() {
        return Err((SYNOP_ERR_NULL_POINTER, format!("null C string: {name}")));
    }
    // SAFETY: Caller passes a valid NUL-terminated UTF-8 C string for the duration of the FFI call.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str()
        .map_err(|_| (SYNOP_ERR_INVALID_ARG, format!("non-UTF-8 C string: {name}")))
}

fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
    if ptr.is_null() {
        return Ok(None);
    }
    require_cstr(ptr, name).map(Some)
}

fn make_owned_cstring(text: &str, name: &str) -> FfiResult<CString> {
    CString::new(text).map_err(|_| {
        (
            SYNOP_ERR_INVALID_ARG,
            format!("{name} output contained interior NUL byte"),
        )
    })
}

fn write_owned_cstring(out: *mut *mut c_char, text: &str, name: &str) -> FfiResult<()> {
    let slot = require_non_null_mut(out, name)?;
    let cstr = make_owned_cstring(text, name)?;
    *slot = cstr.into_raw();
    Ok(())
}

fn checked_mul2(a: usize, b: usize, ctx: &str) -> FfiResult<usize> {
    a.checked_mul(b).ok_or_else(|| {
        (
            SYNOP_ERR_INVALID_ARG,
            format!("{ctx}: shape product overflows usize ({a} * {b})"),
        )
    })
}

fn checked_mul3(a: usize, b: usize, c: usize, ctx: &str) -> FfiResult<usize> {
    checked_mul2(a, b, ctx).and_then(|ab| checked_mul2(ab, c, ctx))
}

fn checked_mul4(a: usize, b: usize, c: usize, d: usize, ctx: &str) -> FfiResult<usize> {
    checked_mul2(a, b, ctx)
        .and_then(|ab| checked_mul2(ab, c, ctx))
        .and_then(|abc| checked_mul2(abc, d, ctx))
}

fn require_dst_buffer<'a>(
    dst: *mut f32,
    dst_len: usize,
    needed: usize,
    ctx: &str,
) -> FfiResult<&'a mut [f32]> {
    if needed > 0 && dst.is_null() {
        return Err((
            SYNOP_ERR_NULL_POINTER,
            format!("{ctx}: null output pointer `dst`"),
        ));
    }
    if dst_len < needed {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("{ctx}: dst_len ({dst_len}) < required ({needed})"),
        ));
    }
    let slice = require_slice_mut(dst, dst_len, "dst")?;
    Ok(&mut slice[..needed])
}

fn push_json_str(out: &mut String, input: &str) {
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
}

fn push_json_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("null");
    }
}

fn push_json_str_slice(out: &mut String, items: &[&str]) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(out, item);
    }
    out.push(']');
}

fn push_json_string_vec(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(out, item);
    }
    out.push(']');
}

fn push_json_string_map(out: &mut String, map: &BTreeMap<String, String>) {
    out.push('{');
    for (i, (k, v)) in map.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(out, k);
        out.push(':');
        push_json_str(out, v);
    }
    out.push('}');
}

fn severity_str(sev: SeverityLevel) -> &'static str {
    match sev {
        SeverityLevel::Info => "info",
        SeverityLevel::Warn => "warn",
        SeverityLevel::Critical => "critical",
    }
}

fn push_verification_fields(out: &mut String, rep: &VerificationReport) {
    let _ = write!(
        out,
        "\"passed\":{},\"known_op_count\":{},\"custom_op_count\":{},\"coverage_pct\":",
        rep.passed, rep.known_op_count, rep.custom_op_count,
    );
    push_json_f64(out, rep.coverage_pct);
    let _ = write!(
        out,
        ",\"rewrites_applied\":{},\"critical_count\":{},\"warn_count\":{},\"info_count\":{},\"findings\":[",
        rep.rewrites_applied,
        rep.critical_count(),
        rep.warn_count(),
        rep.info_count(),
    );
    for (i, f) in rep.inspect_report.findings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"severity\":");
        push_json_str(out, severity_str(f.severity));
        out.push_str(",\"category\":");
        push_json_str(out, f.category);
        let _ = write!(out, ",\"path_id\":{},\"message\":", f.path_id);
        push_json_str(out, &f.message);
        out.push('}');
    }
    out.push(']');
}

fn verification_with_model_to_json(
    rep: &VerificationReport,
    model: &SynopCanonicalModel,
) -> String {
    let model_json = model.to_json();
    let mut out = String::with_capacity(512 + model_json.len());
    out.push('{');
    push_verification_fields(&mut out, rep);
    out.push_str(",\"purified_model\":");
    out.push_str(&model_json);
    out.push('}');
    out
}

fn receipt_to_json(receipt: &HubTranslationReceipt) -> String {
    let plan_json = receipt.weight_plan.to_json();
    let model_json = receipt.canonical_model.to_json();
    let md = receipt.to_markdown();
    let mut out = String::with_capacity(
        1024 + receipt.artifact.code.len() + plan_json.len() + model_json.len() + md.len(),
    );
    out.push_str("{\"model_name\":");
    push_json_str(&mut out, &receipt.artifact.model_name);
    out.push_str(",\"source_dialect\":");
    push_json_str(&mut out, receipt.artifact.source_dialect.as_str());
    out.push_str(",\"target_dialect\":");
    push_json_str(&mut out, receipt.artifact.target_dialect.as_str());
    out.push_str(",\"code\":");
    push_json_str(&mut out, &receipt.artifact.code);
    out.push_str(",\"extra_files\":");
    push_json_string_map(&mut out, &receipt.artifact.extra_files);
    out.push_str(",\"warnings\":");
    push_json_string_vec(&mut out, &receipt.artifact.warnings);
    out.push_str(",\"markdown\":");
    push_json_str(&mut out, &md);
    out.push_str(",\"verification\":{");
    push_verification_fields(&mut out, &receipt.verification);
    out.push_str("},\"weight_plan\":");
    out.push_str(&plan_json);
    out.push_str(",\"canonical_model\":");
    out.push_str(&model_json);
    out.push('}');
    out
}

fn woven_to_json(
    model: &SynopCanonicalModel,
    verification: &VerificationReport,
    targets: &BTreeMap<FrameworkDialect, (EmittedArtifact, WeightRemapPlan)>,
) -> String {
    let model_json = model.to_json();
    let mut out = String::with_capacity(4096 + model_json.len());
    out.push_str("{\"model_name\":");
    push_json_str(&mut out, &model.name);
    out.push_str(",\"source_dialect\":");
    push_json_str(&mut out, model.source_dialect.as_str());
    out.push_str(",\"verification\":{");
    push_verification_fields(&mut out, verification);
    out.push_str("},\"canonical_model\":");
    out.push_str(&model_json);
    out.push_str(",\"targets\":{");
    for (idx, (dialect, (artifact, plan))) in targets.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_str(&mut out, dialect.as_str());
        out.push_str(":{\"target_dialect\":");
        push_json_str(&mut out, artifact.target_dialect.as_str());
        out.push_str(",\"code\":");
        push_json_str(&mut out, &artifact.code);
        out.push_str(",\"extra_files\":");
        push_json_string_map(&mut out, &artifact.extra_files);
        out.push_str(",\"warnings\":");
        push_json_string_vec(&mut out, &artifact.warnings);
        out.push_str(",\"weight_plan\":");
        out.push_str(&plan.to_json());
        out.push('}');
    }
    out.push_str("}}");
    out
}

fn rewrite_rule_to_json(rule: &TargetRewriteRule) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\"canonical_op\":");
    push_json_str(&mut out, rule.canonical_op.as_str());
    out.push_str(",\"purified_op\":");
    push_json_str(&mut out, rule.purified_op.as_str());
    out.push_str(",\"target_dialect\":");
    push_json_str(&mut out, rule.target_dialect.as_str());
    out.push_str(",\"target_expr\":");
    push_json_str(&mut out, &rule.target_expr);
    out.push_str(",\"call_style\":");
    push_json_str(&mut out, rule.call_style.as_str());
    out.push_str(",\"style_tag\":");
    match &rule.style_tag {
        Some(tag) => push_json_str(&mut out, tag),
        None => out.push_str("null"),
    }
    out.push_str(",\"extra_kwargs\":");
    push_json_string_map(&mut out, &rule.extra_kwargs);
    let _ = write!(
        out,
        ",\"purifies_inplace\":{},\"requires_rng_key\":{},\"note\":",
        rule.purifies_inplace, rule.requires_rng_key
    );
    match &rule.note {
        Some(note) => push_json_str(&mut out, note),
        None => out.push_str("null"),
    }
    out.push('}');
    out
}

fn kwarg_projection_to_json(proj: &KwargProjection) -> String {
    let mut out = String::with_capacity(160);
    out.push_str("{\"source_kwarg\":");
    push_json_str(&mut out, &proj.source_kwarg);
    out.push_str(",\"canonical_kwarg\":");
    push_json_str(&mut out, &proj.canonical_kwarg);
    out.push_str(",\"target_kwarg\":");
    match &proj.target_kwarg {
        Some(tk) => push_json_str(&mut out, tk),
        None => out.push_str("null"),
    }
    let _ = write!(out, ",\"dropped\":{}}}", proj.dropped);
    out
}

// ============================================================================
// 3. 20 Pure C99 ABI Symbols for `synop-translate`
// ============================================================================

/// 1. Returns a JSON array of all 7 target framework dialect identifiers.
#[no_mangle]
pub extern "C" fn synop_translate_supported_dialects_json(
    out_json: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let mut out = String::with_capacity(128);
        out.push('[');
        for (i, d) in ALL_TARGET_DIALECTS.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_str(&mut out, d.as_str());
        }
        out.push(']');
        write_owned_cstring(out_json, &out, "out_json")
    })
}

/// 2. Returns a JSON array of all supported HuggingFace architecture family identifiers.
#[no_mangle]
pub extern "C" fn synop_translate_supported_hf_families_json(
    out_json: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let mut out = String::with_capacity(256);
        push_json_str_slice(&mut out, SUPPORTED_HF_FAMILIES);
        write_owned_cstring(out_json, &out, "out_json")
    })
}

/// 3. Ingests a HuggingFace `config.json` string into a canonical `SynopCanonicalModel` JSON.
#[no_mangle]
pub extern "C" fn synop_translate_ingest_hf_config(
    config_json: *const c_char,
    model_name_opt: *const c_char,
    out_ir_json: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_cstr(config_json, "config_json")?;
        let name_opt = optional_cstr(model_name_opt, "model_name_opt")?;
        let _ = require_non_null_mut(out_ir_json, "out_ir_json")?;
        let model = ingest_hf_config_json(cfg, name_opt).map_err(map_translate_err)?;
        write_owned_cstring(out_ir_json, &model.to_json(), "out_ir_json")
    })
}

/// 4. Purifies in-place ops / stateful RNG and verifies a canonical IR JSON, returning the
///    verification report plus the purified canonical model as JSON.
#[no_mangle]
pub extern "C" fn synop_translate_purify_and_verify(
    ir_json: *const c_char,
    out_report_json: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let ir = require_cstr(ir_json, "ir_json")?;
        let _ = require_non_null_mut(out_report_json, "out_report_json")?;
        let mut model = SynopCanonicalModel::from_json(ir).map_err(map_translate_err)?;
        let rep = DialectVerifier::purify_and_verify(&mut model).map_err(map_translate_err)?;
        let json = verification_with_model_to_json(&rep, &model);
        write_owned_cstring(out_report_json, &json, "out_report_json")
    })
}

/// 5. Purifies, verifies, builds the weight plan, and emits target dialect code from a canonical IR JSON.
#[no_mangle]
pub extern "C" fn synop_translate_transpile_ir(
    ir_json: *const c_char,
    target_dialect: *const c_char,
    out_receipt_json: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let ir = require_cstr(ir_json, "ir_json")?;
        let dialect_str = require_cstr(target_dialect, "target_dialect")?;
        let _ = require_non_null_mut(out_receipt_json, "out_receipt_json")?;
        let model = SynopCanonicalModel::from_json(ir).map_err(map_translate_err)?;
        let target = FrameworkDialect::parse(dialect_str).map_err(map_translate_err)?;
        let receipt = SynopTranslationHub::transpile(model, target).map_err(map_translate_err)?;
        let json = receipt_to_json(&receipt);
        write_owned_cstring(out_receipt_json, &json, "out_receipt_json")
    })
}

/// 6. End-to-end HuggingFace `config.json` -> SynOP Central Hub -> target dialect transpilation.
#[no_mangle]
pub extern "C" fn synop_translate_transpile_hf_config(
    config_json: *const c_char,
    target_dialect: *const c_char,
    model_name_opt: *const c_char,
    out_receipt_json: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let cfg = require_cstr(config_json, "config_json")?;
        let dialect_str = require_cstr(target_dialect, "target_dialect")?;
        let name_opt = optional_cstr(model_name_opt, "model_name_opt")?;
        let _ = require_non_null_mut(out_receipt_json, "out_receipt_json")?;
        let target = FrameworkDialect::parse(dialect_str).map_err(map_translate_err)?;
        let receipt = SynopTranslationHub::transpile_hf_config(cfg, target, name_opt)
            .map_err(map_translate_err)?;
        let json = receipt_to_json(&receipt);
        write_owned_cstring(out_receipt_json, &json, "out_receipt_json")
    })
}

/// 7. Purifies & verifies a canonical IR once at the SynOP hub and weaves it to ALL 7 target dialects.
#[no_mangle]
pub extern "C" fn synop_translate_weave_all(
    ir_json: *const c_char,
    out_woven_json: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let ir = require_cstr(ir_json, "ir_json")?;
        let _ = require_non_null_mut(out_woven_json, "out_woven_json")?;
        let model = SynopCanonicalModel::from_json(ir).map_err(map_translate_err)?;
        let (verified_model, verification, targets) =
            SynopTranslationHub::weave_all(model).map_err(map_translate_err)?;
        let json = woven_to_json(&verified_model, &verification, &targets);
        write_owned_cstring(out_woven_json, &json, "out_woven_json")
    })
}

/// 8. Builds a target dialect `WeightRemapPlan` JSON and standalone Python safetensors remapping script.
#[no_mangle]
pub extern "C" fn synop_translate_build_weight_plan(
    ir_json: *const c_char,
    target_dialect: *const c_char,
    out_plan_json: *mut *mut c_char,
    out_python_script: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let ir = require_cstr(ir_json, "ir_json")?;
        let dialect_str = require_cstr(target_dialect, "target_dialect")?;
        let plan_slot = require_non_null_mut(out_plan_json, "out_plan_json")?;
        let script_slot = require_non_null_mut(out_python_script, "out_python_script")?;
        let model = SynopCanonicalModel::from_json(ir).map_err(map_translate_err)?;
        let target = FrameworkDialect::parse(dialect_str).map_err(map_translate_err)?;
        let plan = build_remap_plan(&model, target);
        let plan_cstr = make_owned_cstring(&plan.to_json(), "out_plan_json")?;
        let script_cstr = make_owned_cstring(&plan.to_python_script(), "out_python_script")?;
        *plan_slot = plan_cstr.into_raw();
        *script_slot = script_cstr.into_raw();
        Ok(())
    })
}

/// 9. Exact 2D transpose `[rows, cols] -> [cols, rows]` (PyTorch `OutIn` <-> Flax `InOut`).
#[no_mangle]
pub extern "C" fn synop_translate_transpose_2d_f32(
    src: *const f32,
    rows: usize,
    cols: usize,
    dst: *mut f32,
    dst_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let total = checked_mul2(rows, cols, "synop_translate_transpose_2d_f32")?;
        let src_s = require_slice(src, total, "src")?;
        let dst_s = require_dst_buffer(dst, dst_len, total, "synop_translate_transpose_2d_f32")?;
        let out = transpose_2d_f32(src_s, rows, cols).map_err(map_translate_err)?;
        dst_s.copy_from_slice(&out);
        Ok(())
    })
}

/// 10. Exact 4D Conv2d kernel transposition `[O, I, kH, kW] -> [kH, kW, I, O]`.
#[no_mangle]
pub extern "C" fn synop_translate_transpose_oihw_to_hwio_f32(
    src: *const f32,
    o: usize,
    i: usize,
    kh: usize,
    kw: usize,
    dst: *mut f32,
    dst_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let total = checked_mul4(o, i, kh, kw, "synop_translate_transpose_oihw_to_hwio_f32")?;
        let src_s = require_slice(src, total, "src")?;
        let dst_s = require_dst_buffer(
            dst,
            dst_len,
            total,
            "synop_translate_transpose_oihw_to_hwio_f32",
        )?;
        let out = transpose_oihw_to_hwio_f32(src_s, o, i, kh, kw).map_err(map_translate_err)?;
        dst_s.copy_from_slice(&out);
        Ok(())
    })
}

/// 11. Exact 4D Conv2d kernel transposition `[kH, kW, I, O] -> [O, I, kH, kW]`.
#[no_mangle]
pub extern "C" fn synop_translate_transpose_hwio_to_oihw_f32(
    src: *const f32,
    kh: usize,
    kw: usize,
    i: usize,
    o: usize,
    dst: *mut f32,
    dst_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let total = checked_mul4(kh, kw, i, o, "synop_translate_transpose_hwio_to_oihw_f32")?;
        let src_s = require_slice(src, total, "src")?;
        let dst_s = require_dst_buffer(
            dst,
            dst_len,
            total,
            "synop_translate_transpose_hwio_to_oihw_f32",
        )?;
        let out = transpose_hwio_to_oihw_f32(src_s, kh, kw, i, o).map_err(map_translate_err)?;
        dst_s.copy_from_slice(&out);
        Ok(())
    })
}

/// 12. Splits a fused QKV projection `[q_dim + k_dim + v_dim, in_dim]` into `(out_q, out_k, out_v)`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn synop_translate_split_fused_qkv_f32(
    src: *const f32,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    in_dim: usize,
    out_q: *mut f32,
    out_k: *mut f32,
    out_v: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let q_len = checked_mul2(q_dim, in_dim, "synop_translate_split_fused_qkv_f32(q)")?;
        let k_len = checked_mul2(k_dim, in_dim, "synop_translate_split_fused_qkv_f32(k)")?;
        let v_len = checked_mul2(v_dim, in_dim, "synop_translate_split_fused_qkv_f32(v)")?;
        let total = q_len
            .checked_add(k_len)
            .and_then(|qk| qk.checked_add(v_len))
            .ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    "synop_translate_split_fused_qkv_f32: total length overflows usize".to_owned(),
                )
            })?;
        let src_s = require_slice(src, total, "src")?;
        let q_dst = require_slice_mut(out_q, q_len, "out_q")?;
        let k_dst = require_slice_mut(out_k, k_len, "out_k")?;
        let v_dst = require_slice_mut(out_v, v_len, "out_v")?;
        let (q, k, v) =
            split_fused_qkv_f32(src_s, q_dim, k_dim, v_dim, in_dim).map_err(map_translate_err)?;
        q_dst.copy_from_slice(&q);
        k_dst.copy_from_slice(&k);
        v_dst.copy_from_slice(&v);
        Ok(())
    })
}

/// 13. Fuses separate `(q, k, v)` projections into `[q_dim + k_dim + v_dim, in_dim]`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn synop_translate_fuse_qkv_f32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    in_dim: usize,
    dst: *mut f32,
    dst_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let q_len = checked_mul2(q_dim, in_dim, "synop_translate_fuse_qkv_f32(q)")?;
        let k_len = checked_mul2(k_dim, in_dim, "synop_translate_fuse_qkv_f32(k)")?;
        let v_len = checked_mul2(v_dim, in_dim, "synop_translate_fuse_qkv_f32(v)")?;
        let total = q_len
            .checked_add(k_len)
            .and_then(|qk| qk.checked_add(v_len))
            .ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    "synop_translate_fuse_qkv_f32: total length overflows usize".to_owned(),
                )
            })?;
        let q_s = require_slice(q, q_len, "q")?;
        let k_s = require_slice(k, k_len, "k")?;
        let v_s = require_slice(v, v_len, "v")?;
        let dst_s = require_dst_buffer(dst, dst_len, total, "synop_translate_fuse_qkv_f32")?;
        let fused =
            fuse_qkv_f32(q_s, k_s, v_s, q_dim, k_dim, v_dim, in_dim).map_err(map_translate_err)?;
        dst_s.copy_from_slice(&fused);
        Ok(())
    })
}

/// 14. Permutes Q/K projection rows from interleaved RoPE layout to split-half RoPE layout.
#[no_mangle]
pub extern "C" fn synop_translate_rope_interleaved_to_half_f32(
    src: *const f32,
    num_heads: usize,
    head_dim: usize,
    in_dim: usize,
    dst: *mut f32,
    dst_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let total = checked_mul3(
            num_heads,
            head_dim,
            in_dim,
            "synop_translate_rope_interleaved_to_half_f32",
        )?;
        let src_s = require_slice(src, total, "src")?;
        let dst_s = require_dst_buffer(
            dst,
            dst_len,
            total,
            "synop_translate_rope_interleaved_to_half_f32",
        )?;
        let out = rope_interleaved_to_half_f32(src_s, num_heads, head_dim, in_dim)
            .map_err(map_translate_err)?;
        dst_s.copy_from_slice(&out);
        Ok(())
    })
}

/// 15. Permutes Q/K projection rows from split-half RoPE layout to interleaved RoPE layout.
#[no_mangle]
pub extern "C" fn synop_translate_rope_half_to_interleaved_f32(
    src: *const f32,
    num_heads: usize,
    head_dim: usize,
    in_dim: usize,
    dst: *mut f32,
    dst_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let total = checked_mul3(
            num_heads,
            head_dim,
            in_dim,
            "synop_translate_rope_half_to_interleaved_f32",
        )?;
        let src_s = require_slice(src, total, "src")?;
        let dst_s = require_dst_buffer(
            dst,
            dst_len,
            total,
            "synop_translate_rope_half_to_interleaved_f32",
        )?;
        let out = rope_half_to_interleaved_f32(src_s, num_heads, head_dim, in_dim)
            .map_err(map_translate_err)?;
        dst_s.copy_from_slice(&out);
        Ok(())
    })
}

/// 16. Verifies numerical equivalence between `source_out` and `target_out` elementwise and by cosine similarity.
#[no_mangle]
pub extern "C" fn synop_translate_verify_equivalence_f32(
    source_out: *const f32,
    target_out: *const f32,
    len: usize,
    rtol: f64,
    atol: f64,
    out_report: *mut SynopEquivalenceReport,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_report, "out_report")?;
        let src_s = require_slice(source_out, len, "source_out")?;
        let tgt_s = require_slice(target_out, len, "target_out")?;
        let rep = verify_numerical_equivalence(src_s, tgt_s, rtol, atol)
            .map_err(map_translate_err)?;
        *out_ref = SynopEquivalenceReport {
            passed: u32::from(rep.passed),
            _pad0: 0,
            num_elements: rep.num_elements as u64,
            non_finite_count: rep.non_finite_count as u64,
            max_abs_err: rep.max_abs_err,
            max_rel_err: rep.max_rel_err,
            cosine_similarity: rep.cosine_similarity,
        };
        Ok(())
    })
}

/// 17. Certifies a canonical model JSON across `batch_dims` with `NormChecker` & `GradientChecker`.
///     Writes the fixed-layout `SynopHubCertSummary` to `out_summary` and optionally writes the
///     full RFC 8259 JSON report to `out_json_opt` when non-null.
#[no_mangle]
pub extern "C" fn synop_translate_certify_model_hub(
    ir_json: *const c_char,
    batch_dims: *const usize,
    dims_len: usize,
    seed: u64,
    out_summary: *mut SynopHubCertSummary,
    out_json_opt: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let ir = require_cstr(ir_json, "ir_json")?;
        let dims = require_slice(batch_dims, dims_len, "batch_dims")?;
        let summary_out = require_non_null_mut(out_summary, "out_summary")?;
        let model = SynopCanonicalModel::from_json(ir).map_err(map_translate_err)?;
        let rep = certify_model_hub(&model, dims, seed).map_err(map_translate_err)?;
        let json_cstr = if !out_json_opt.is_null() {
            Some(make_owned_cstring(&rep.to_json(), "out_json_opt")?)
        } else {
            None
        };
        *summary_out = SynopHubCertSummary {
            certified: u32::from(rep.is_certified()),
            all_finite: u32::from(rep.all_finite),
            grad_check_passed: u32::from(rep.grad_check_passed),
            norm_has_critical: u32::from(rep.norm_has_critical),
            dims_tested_count: rep.dims_tested.len() as u64,
            grad_max_rel_err: rep.grad_max_rel_err,
        };
        if let Some(cstr) = json_cstr {
            if let Some(nn) = NonNull::new(out_json_opt) {
                // SAFETY: `nn` is non-null and writable per C API contract.
                unsafe {
                    *nn.as_ptr() = cstr.into_raw();
                }
            }
        }
        Ok(())
    })
}

/// 18. Lists all canonical hub rewrite op keys registered in `RewriteRegistry` as a JSON array.
#[no_mangle]
pub extern "C" fn synop_translate_list_rewrite_ops_json(
    out_json: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let mut out = String::with_capacity(1536);
        out.push('[');
        for (i, op) in ALL_CANONICAL_REWRITE_OPS.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_str(&mut out, op.as_str());
        }
        out.push(']');
        write_owned_cstring(out_json, &out, "out_json")
    })
}

/// 19. Translates a source framework symbol through the SynOP hub to a target dialect rewrite rule JSON.
#[no_mangle]
pub extern "C" fn synop_translate_symbol_through_hub_json(
    source_dialect: *const c_char,
    symbol: *const c_char,
    target_dialect: *const c_char,
    out_rule_json: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let src_str = require_cstr(source_dialect, "source_dialect")?;
        let sym = require_cstr(symbol, "symbol")?;
        let tgt_str = require_cstr(target_dialect, "target_dialect")?;
        let _ = require_non_null_mut(out_rule_json, "out_rule_json")?;
        let src = FrameworkDialect::parse(src_str).map_err(map_translate_err)?;
        let tgt = FrameworkDialect::parse(tgt_str).map_err(map_translate_err)?;
        let rule = RewriteRegistry::translate_symbol(src, sym, tgt).ok_or_else(|| {
            map_translate_err(TranslateError::UnsupportedOp(format!(
                "symbol `{sym}` is not registered in RewriteRegistry for source `{}`",
                src.as_str()
            )))
        })?;
        let json = rewrite_rule_to_json(&rule);
        write_owned_cstring(out_rule_json, &json, "out_rule_json")
    })
}

/// 20. Projects a keyword argument through the SynOP hub (`source_kw -> canonical_kw -> target_kw`) as JSON.
#[no_mangle]
pub extern "C" fn synop_translate_kwarg_through_hub_json(
    source_dialect: *const c_char,
    canonical_op: *const c_char,
    kwarg: *const c_char,
    target_dialect: *const c_char,
    out_proj_json: *mut *mut c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let src_str = require_cstr(source_dialect, "source_dialect")?;
        let op_str = require_cstr(canonical_op, "canonical_op")?;
        let kw = require_cstr(kwarg, "kwarg")?;
        let tgt_str = require_cstr(target_dialect, "target_dialect")?;
        let _ = require_non_null_mut(out_proj_json, "out_proj_json")?;
        let src = FrameworkDialect::parse(src_str).map_err(map_translate_err)?;
        let tgt = FrameworkDialect::parse(tgt_str).map_err(map_translate_err)?;
        let op = CanonicalOpKey::parse(op_str).ok_or_else(|| {
            map_translate_err(TranslateError::UnsupportedOp(format!(
                "unknown canonical op key `{op_str}`"
            )))
        })?;
        let proj = RewriteRegistry::translate_kwarg(src, op, kw, tgt);
        let json = kwarg_projection_to_json(&proj);
        write_owned_cstring(out_proj_json, &json, "out_proj_json")
    })
}
