//! PyO3 bindings for `synop-translate` (SynOP Central Hub Transpiler, Weight Translator,
//! and Live Numerical Equivalence Oracle) exposed as `synop._core.translate`.

use std::collections::BTreeMap;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use synop_inspect::SeverityLevel;
use synop_translate::{
    apply_remap_plan, build_remap_plan, certify_model_hub, execute_canonical_f32, fuse_qkv_f32,
    ingest_hf_config_json, init_deterministic_params, rope_half_to_interleaved_f32,
    rope_interleaved_to_half_f32, split_fused_qkv_f32, transpose_2d_f32, transpose_hwio_to_oihw_f32,
    transpose_oihw_to_hwio_f32, verify_numerical_equivalence, CanonicalOpKey, DialectVerifier,
    EmittedArtifact, EquivalenceReport, FrameworkDialect, HubCertificationReport,
    HubTranslationReceipt, RewriteRecord, RewriteRegistry, SynopCanonicalModel,
    SynopTranslationHub, TargetRewriteRule, TranslateError, VerificationReport, WeightRemapPlan,
    ALL_CANONICAL_REWRITE_OPS, ALL_TARGET_DIALECTS, SUPPORTED_HF_FAMILIES,
};

fn translate_err(err: TranslateError) -> PyErr {
    match err {
        TranslateError::InvalidArgument(_)
        | TranslateError::ParseError(_)
        | TranslateError::UnsupportedDialect(_)
        | TranslateError::UnsupportedOp(_)
        | TranslateError::WeightMismatch(_) => PyValueError::new_err(err.to_string()),
        TranslateError::VerificationFailed(_) | TranslateError::ExecutionError(_) => {
            PyRuntimeError::new_err(err.to_string())
        }
    }
}

fn severity_str(sev: SeverityLevel) -> &'static str {
    match sev {
        SeverityLevel::Info => "info",
        SeverityLevel::Warn => "warn",
        SeverityLevel::Critical => "critical",
    }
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

fn rewrites_to_py(py: Python<'_>, rewrites: &[RewriteRecord]) -> PyResult<Py<PyList>> {
    let list = PyList::empty(py);
    for r in rewrites {
        let d = PyDict::new(py);
        d.set_item("kind", &r.kind)?;
        d.set_item("location", &r.location)?;
        d.set_item("detail", &r.detail)?;
        list.append(d)?;
    }
    Ok(list.unbind())
}

fn verification_to_py(
    py: Python<'_>,
    ver: &VerificationReport,
    rewrites: &[RewriteRecord],
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("passed", ver.passed)?;
    d.set_item("known_op_count", ver.known_op_count)?;
    d.set_item("custom_op_count", ver.custom_op_count)?;
    d.set_item("coverage_pct", ver.coverage_pct)?;
    d.set_item("rewrites_applied", ver.rewrites_applied)?;
    d.set_item("critical_count", ver.critical_count())?;
    d.set_item("warn_count", ver.warn_count())?;
    d.set_item("info_count", ver.info_count())?;
    d.set_item("rewrites", rewrites_to_py(py, rewrites)?)?;

    let findings = PyList::empty(py);
    for f in &ver.inspect_report.findings {
        let fd = PyDict::new(py);
        fd.set_item("severity", severity_str(f.severity))?;
        fd.set_item("category", f.category)?;
        fd.set_item("path_id", f.path_id)?;
        fd.set_item("message", &f.message)?;
        findings.append(fd)?;
    }
    d.set_item("findings", findings)?;
    Ok(d.unbind())
}

fn artifact_and_plan_to_py(
    py: Python<'_>,
    artifact: &EmittedArtifact,
    plan: &WeightRemapPlan,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("model_name", &artifact.model_name)?;
    d.set_item("source_dialect", artifact.source_dialect.as_str())?;
    d.set_item("target_dialect", artifact.target_dialect.as_str())?;
    d.set_item("file_extension", dialect_file_ext(artifact.target_dialect))?;
    d.set_item("code", &artifact.code)?;

    let extras = PyDict::new(py);
    for (k, v) in &artifact.extra_files {
        extras.set_item(k, v)?;
    }
    d.set_item("extra_files", extras)?;
    d.set_item("warnings", &artifact.warnings)?;
    d.set_item("weight_plan_json", plan.to_json())?;
    d.set_item("weight_remap_script", plan.to_python_script())?;
    d.set_item("weight_entry_count", plan.entries.len())?;
    Ok(d.unbind())
}

fn receipt_to_py(py: Python<'_>, receipt: &HubTranslationReceipt) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("model_name", &receipt.canonical_model.name)?;
    d.set_item(
        "source_dialect",
        receipt.canonical_model.source_dialect.as_str(),
    )?;
    d.set_item("target_dialect", receipt.artifact.target_dialect.as_str())?;
    d.set_item(
        "architecture_family",
        &receipt.canonical_model.architecture_family,
    )?;
    d.set_item(
        "file_extension",
        dialect_file_ext(receipt.artifact.target_dialect),
    )?;
    d.set_item("canonical_ir_json", receipt.canonical_model.to_json())?;
    d.set_item("code", &receipt.artifact.code)?;

    let extras = PyDict::new(py);
    for (k, v) in &receipt.artifact.extra_files {
        extras.set_item(k, v)?;
    }
    d.set_item("extra_files", extras)?;
    d.set_item("warnings", &receipt.artifact.warnings)?;
    d.set_item(
        "verification",
        verification_to_py(py, &receipt.verification, &receipt.canonical_model.rewrites)?,
    )?;
    d.set_item("weight_plan_json", receipt.weight_plan.to_json())?;
    d.set_item(
        "weight_remap_script",
        receipt.weight_plan.to_python_script(),
    )?;
    d.set_item("weight_entry_count", receipt.weight_plan.entries.len())?;
    d.set_item("receipt_markdown", receipt.to_markdown())?;
    Ok(d.unbind())
}

fn equivalence_to_py(py: Python<'_>, rep: &EquivalenceReport) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("passed", rep.passed)?;
    d.set_item("num_elements", rep.num_elements)?;
    d.set_item("max_abs_err", rep.max_abs_err)?;
    d.set_item("max_rel_err", rep.max_rel_err)?;
    d.set_item("cosine_similarity", rep.cosine_similarity)?;
    d.set_item("non_finite_count", rep.non_finite_count)?;
    d.set_item("json", rep.to_json())?;
    Ok(d.unbind())
}

fn certification_to_py(py: Python<'_>, rep: &HubCertificationReport) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("model_name", &rep.model_name)?;
    d.set_item("certified", rep.is_certified())?;
    d.set_item("dims_tested", &rep.dims_tested)?;
    d.set_item("all_finite", rep.all_finite)?;
    d.set_item("grad_check_passed", rep.grad_check_passed)?;
    d.set_item("grad_max_rel_err", rep.grad_max_rel_err)?;
    d.set_item("norm_has_critical", rep.norm_has_critical)?;
    let l2_map = PyDict::new(py);
    for (dim, l2) in &rep.output_l2_by_dim {
        l2_map.set_item(*dim, *l2)?;
    }
    d.set_item("output_l2_by_dim", l2_map)?;
    d.set_item("json", rep.to_json())?;
    Ok(d.unbind())
}

#[pyfunction]
fn supported_dialects() -> Vec<&'static str> {
    ALL_TARGET_DIALECTS.iter().map(|d| d.as_str()).collect()
}

#[pyfunction]
fn supported_hf_families() -> Vec<&'static str> {
    SUPPORTED_HF_FAMILIES.to_vec()
}

#[pyfunction]
#[pyo3(name = "ingest_hf_config_json", signature = (config_json, model_name=None))]
fn py_ingest_hf_config_json(config_json: &str, model_name: Option<&str>) -> PyResult<String> {
    let model = ingest_hf_config_json(config_json, model_name).map_err(translate_err)?;
    Ok(model.to_json())
}

#[pyfunction]
fn purify_and_verify_json(py: Python<'_>, ir_json: &str) -> PyResult<Py<PyDict>> {
    let mut model = SynopCanonicalModel::from_json(ir_json).map_err(translate_err)?;
    let ver = DialectVerifier::purify_and_verify(&mut model).map_err(translate_err)?;
    let d = verification_to_py(py, &ver, &model.rewrites)?;
    d.bind(py).set_item("canonical_ir_json", model.to_json())?;
    Ok(d)
}

#[pyfunction]
fn transpile_ir_json(py: Python<'_>, ir_json: &str, target: &str) -> PyResult<Py<PyDict>> {
    let model = SynopCanonicalModel::from_json(ir_json).map_err(translate_err)?;
    let dialect = FrameworkDialect::parse(target).map_err(translate_err)?;
    let receipt = SynopTranslationHub::transpile(model, dialect).map_err(translate_err)?;
    receipt_to_py(py, &receipt)
}

#[pyfunction]
#[pyo3(signature = (config_json, target, model_name=None))]
fn transpile_hf_config_json(
    py: Python<'_>,
    config_json: &str,
    target: &str,
    model_name: Option<&str>,
) -> PyResult<Py<PyDict>> {
    let dialect = FrameworkDialect::parse(target).map_err(translate_err)?;
    let receipt = SynopTranslationHub::transpile_hf_config(config_json, dialect, model_name)
        .map_err(translate_err)?;
    receipt_to_py(py, &receipt)
}

#[pyfunction]
fn weave_all_json(py: Python<'_>, ir_json: &str) -> PyResult<Py<PyDict>> {
    let model = SynopCanonicalModel::from_json(ir_json).map_err(translate_err)?;
    let (verified_model, ver, all) = SynopTranslationHub::weave_all(model).map_err(translate_err)?;

    let out = PyDict::new(py);
    out.set_item("model_name", &verified_model.name)?;
    out.set_item("source_dialect", verified_model.source_dialect.as_str())?;
    out.set_item("architecture_family", &verified_model.architecture_family)?;
    out.set_item("canonical_ir_json", verified_model.to_json())?;
    out.set_item(
        "verification",
        verification_to_py(py, &ver, &verified_model.rewrites)?,
    )?;

    let targets = PyDict::new(py);
    for (dialect, (artifact, plan)) in &all {
        targets.set_item(dialect.as_str(), artifact_and_plan_to_py(py, artifact, plan)?)?;
    }
    out.set_item("targets", targets)?;
    Ok(out.unbind())
}

#[pyfunction]
fn build_weight_remap_plan_json(
    py: Python<'_>,
    ir_json: &str,
    target: &str,
) -> PyResult<Py<PyDict>> {
    let mut model = SynopCanonicalModel::from_json(ir_json).map_err(translate_err)?;
    if model.params.is_empty() && !model.layers.is_empty() {
        model.synthesize_canonical_params();
    }
    let dialect = FrameworkDialect::parse(target).map_err(translate_err)?;
    let plan = build_remap_plan(&model, dialect);
    let d = PyDict::new(py);
    d.set_item("model_name", &plan.model_name)?;
    d.set_item("source_dialect", plan.source_dialect.as_str())?;
    d.set_item("target_dialect", plan.target_dialect.as_str())?;
    d.set_item("entry_count", plan.entries.len())?;
    d.set_item("plan_json", plan.to_json())?;
    d.set_item("python_script", plan.to_python_script())?;
    Ok(d.unbind())
}

#[pyfunction]
fn apply_weight_remap_f32(
    py: Python<'_>,
    ir_json: &str,
    target: &str,
    tensors: &Bound<'_, PyDict>,
) -> PyResult<Py<PyDict>> {
    let mut model = SynopCanonicalModel::from_json(ir_json).map_err(translate_err)?;
    if model.params.is_empty() && !model.layers.is_empty() {
        model.synthesize_canonical_params();
    }
    let dialect = FrameworkDialect::parse(target).map_err(translate_err)?;
    let plan = build_remap_plan(&model, dialect);

    let mut src_map: BTreeMap<String, (Vec<i64>, Vec<f32>)> = BTreeMap::new();
    for (k, v) in tensors.iter() {
        let key: String = k.extract()?;
        let (shape, data): (Vec<i64>, Vec<f32>) = v.extract()?;
        src_map.insert(key, (shape, data));
    }

    let remapped = apply_remap_plan(&plan, &src_map).map_err(translate_err)?;
    let out = PyDict::new(py);
    for (k, (shape, data)) in remapped {
        let tup = PyTuple::new(
            py,
            &[
                shape.into_pyobject(py)?.into_any(),
                data.into_pyobject(py)?.into_any(),
            ],
        )?;
        out.set_item(k, tup)?;
    }
    Ok(out.unbind())
}

#[pyfunction]
#[pyo3(name = "transpose_2d_f32")]
fn py_transpose_2d_f32(data: Vec<f32>, rows: usize, cols: usize) -> PyResult<Vec<f32>> {
    transpose_2d_f32(&data, rows, cols).map_err(translate_err)
}

#[pyfunction]
#[pyo3(name = "transpose_oihw_to_hwio_f32")]
fn py_transpose_oihw_to_hwio_f32(
    data: Vec<f32>,
    o: usize,
    i: usize,
    kh: usize,
    kw: usize,
) -> PyResult<Vec<f32>> {
    transpose_oihw_to_hwio_f32(&data, o, i, kh, kw).map_err(translate_err)
}

#[pyfunction]
#[pyo3(name = "transpose_hwio_to_oihw_f32")]
fn py_transpose_hwio_to_oihw_f32(
    data: Vec<f32>,
    kh: usize,
    kw: usize,
    i: usize,
    o: usize,
) -> PyResult<Vec<f32>> {
    transpose_hwio_to_oihw_f32(&data, kh, kw, i, o).map_err(translate_err)
}

#[pyfunction]
#[pyo3(name = "split_fused_qkv_f32")]
fn py_split_fused_qkv_f32(
    data: Vec<f32>,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    in_dim: usize,
) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    split_fused_qkv_f32(&data, q_dim, k_dim, v_dim, in_dim).map_err(translate_err)
}

#[pyfunction]
#[pyo3(name = "fuse_qkv_f32")]
fn py_fuse_qkv_f32(
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    in_dim: usize,
) -> PyResult<Vec<f32>> {
    fuse_qkv_f32(&q, &k, &v, q_dim, k_dim, v_dim, in_dim).map_err(translate_err)
}

#[pyfunction]
#[pyo3(name = "rope_interleaved_to_half_f32")]
fn py_rope_interleaved_to_half_f32(
    data: Vec<f32>,
    num_heads: usize,
    head_dim: usize,
    in_dim: usize,
) -> PyResult<Vec<f32>> {
    rope_interleaved_to_half_f32(&data, num_heads, head_dim, in_dim).map_err(translate_err)
}

#[pyfunction]
#[pyo3(name = "rope_half_to_interleaved_f32")]
fn py_rope_half_to_interleaved_f32(
    data: Vec<f32>,
    num_heads: usize,
    head_dim: usize,
    in_dim: usize,
) -> PyResult<Vec<f32>> {
    rope_half_to_interleaved_f32(&data, num_heads, head_dim, in_dim).map_err(translate_err)
}

#[pyfunction]
#[pyo3(signature = (ir_json, seed=42))]
fn init_deterministic_params_f32(
    py: Python<'_>,
    ir_json: &str,
    seed: u64,
) -> PyResult<Py<PyDict>> {
    let model = SynopCanonicalModel::from_json(ir_json).map_err(translate_err)?;
    let params = init_deterministic_params(&model, seed);
    let out = PyDict::new(py);
    for (k, v) in params {
        out.set_item(k, v)?;
    }
    Ok(out.unbind())
}

#[pyfunction]
fn execute_canonical_oracle_f32(
    ir_json: &str,
    params: &Bound<'_, PyDict>,
    input_data: Vec<f32>,
    batch_size: usize,
) -> PyResult<Vec<f32>> {
    let model = SynopCanonicalModel::from_json(ir_json).map_err(translate_err)?;
    let mut param_map: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (k, v) in params.iter() {
        let key: String = k.extract()?;
        let data: Vec<f32> = v.extract()?;
        param_map.insert(key, data);
    }
    execute_canonical_f32(&model, &param_map, &input_data, batch_size).map_err(translate_err)
}

#[pyfunction]
#[pyo3(name = "verify_numerical_equivalence", signature = (source_out, target_out, rtol=1e-4, atol=1e-5))]
fn py_verify_numerical_equivalence(
    py: Python<'_>,
    source_out: Vec<f32>,
    target_out: Vec<f32>,
    rtol: f64,
    atol: f64,
) -> PyResult<Py<PyDict>> {
    let rep = verify_numerical_equivalence(&source_out, &target_out, rtol, atol)
        .map_err(translate_err)?;
    equivalence_to_py(py, &rep)
}

#[pyfunction]
#[pyo3(signature = (ir_json, batch_dims=None, seed=42))]
fn certify_model_hub_json(
    py: Python<'_>,
    ir_json: &str,
    batch_dims: Option<Vec<usize>>,
    seed: u64,
) -> PyResult<Py<PyDict>> {
    let model = SynopCanonicalModel::from_json(ir_json).map_err(translate_err)?;
    let dims = batch_dims.unwrap_or_else(|| vec![1, 2, 4]);
    let rep = certify_model_hub(&model, &dims, seed).map_err(translate_err)?;
    certification_to_py(py, &rep)
}

fn rewrite_rule_to_py(py: Python<'_>, rule: &TargetRewriteRule) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("canonical_op", rule.canonical_op.as_str())?;
    d.set_item("purified_op", rule.purified_op.as_str())?;
    d.set_item("target_dialect", rule.target_dialect.as_str())?;
    d.set_item("target_expr", &rule.target_expr)?;
    d.set_item("call_style", rule.call_style.as_str())?;
    d.set_item("style_tag", rule.style_tag.as_deref())?;
    let extras = PyDict::new(py);
    for (k, v) in &rule.extra_kwargs {
        extras.set_item(k, v)?;
    }
    d.set_item("extra_kwargs", extras)?;
    d.set_item("purifies_inplace", rule.purifies_inplace)?;
    d.set_item("requires_rng_key", rule.requires_rng_key)?;
    d.set_item("is_layer", rule.canonical_op.is_layer())?;
    d.set_item("note", rule.note.as_deref())?;
    Ok(d.unbind())
}

#[pyfunction]
fn list_canonical_rewrite_ops() -> Vec<&'static str> {
    ALL_CANONICAL_REWRITE_OPS
        .iter()
        .map(|k| k.as_str())
        .collect()
}

#[pyfunction]
fn resolve_canonical_op(source_dialect: &str, symbol: &str) -> PyResult<Option<&'static str>> {
    let src = FrameworkDialect::parse(source_dialect).map_err(translate_err)?;
    Ok(RewriteRegistry::resolve_source_symbol(src, symbol).map(|k| k.as_str()))
}

#[pyfunction]
fn translate_symbol_through_hub(
    py: Python<'_>,
    source_dialect: &str,
    symbol: &str,
    target_dialect: &str,
) -> PyResult<Option<Py<PyDict>>> {
    let src = FrameworkDialect::parse(source_dialect).map_err(translate_err)?;
    let dst = FrameworkDialect::parse(target_dialect).map_err(translate_err)?;
    match RewriteRegistry::translate_symbol(src, symbol, dst) {
        Some(rule) => Ok(Some(rewrite_rule_to_py(py, &rule)?)),
        None => Ok(None),
    }
}

#[pyfunction]
fn translate_kwarg_through_hub(
    py: Python<'_>,
    source_dialect: &str,
    canonical_op: &str,
    kwarg: &str,
    target_dialect: &str,
) -> PyResult<Py<PyDict>> {
    let src = FrameworkDialect::parse(source_dialect).map_err(translate_err)?;
    let dst = FrameworkDialect::parse(target_dialect).map_err(translate_err)?;
    let op = CanonicalOpKey::parse(canonical_op).ok_or_else(|| {
        PyValueError::new_err(format!("unknown canonical rewrite op `{canonical_op}`"))
    })?;
    let proj = RewriteRegistry::translate_kwarg(src, op, kwarg, dst);
    let d = PyDict::new(py);
    d.set_item("source_kwarg", proj.source_kwarg)?;
    d.set_item("canonical_kwarg", proj.canonical_kwarg)?;
    d.set_item("target_kwarg", proj.target_kwarg)?;
    d.set_item("dropped", proj.dropped)?;
    Ok(d.unbind())
}

#[pyfunction]
fn dialect_preamble_info(py: Python<'_>, target_dialect: &str) -> PyResult<Py<PyDict>> {
    let dst = FrameworkDialect::parse(target_dialect).map_err(translate_err)?;
    let p = RewriteRegistry::preamble(dst);
    let d = PyDict::new(py);
    d.set_item("dialect", p.dialect.as_str())?;
    d.set_item("imports", p.imports)?;
    d.set_item("base_class", p.base_class)?;
    d.set_item("forward_method", p.forward_method)?;
    d.set_item("init_method", p.init_method)?;
    d.set_item("needs_rngs_in_init", p.needs_rngs_in_init)?;
    d.set_item("jax_jit_sensitive", p.jax_jit_sensitive)?;
    Ok(d.unbind())
}

pub fn register_translate_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "translate")?;
    m.add_function(wrap_pyfunction!(supported_dialects, &m)?)?;
    m.add_function(wrap_pyfunction!(supported_hf_families, &m)?)?;
    m.add_function(wrap_pyfunction!(py_ingest_hf_config_json, &m)?)?;
    m.add_function(wrap_pyfunction!(purify_and_verify_json, &m)?)?;
    m.add_function(wrap_pyfunction!(transpile_ir_json, &m)?)?;
    m.add_function(wrap_pyfunction!(transpile_hf_config_json, &m)?)?;
    m.add_function(wrap_pyfunction!(weave_all_json, &m)?)?;
    m.add_function(wrap_pyfunction!(build_weight_remap_plan_json, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_weight_remap_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_transpose_2d_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_transpose_oihw_to_hwio_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_transpose_hwio_to_oihw_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_split_fused_qkv_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_fuse_qkv_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rope_interleaved_to_half_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_rope_half_to_interleaved_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(init_deterministic_params_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(execute_canonical_oracle_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(py_verify_numerical_equivalence, &m)?)?;
    m.add_function(wrap_pyfunction!(certify_model_hub_json, &m)?)?;
    m.add_function(wrap_pyfunction!(list_canonical_rewrite_ops, &m)?)?;
    m.add_function(wrap_pyfunction!(resolve_canonical_op, &m)?)?;
    m.add_function(wrap_pyfunction!(translate_symbol_through_hub, &m)?)?;
    m.add_function(wrap_pyfunction!(translate_kwarg_through_hub, &m)?)?;
    m.add_function(wrap_pyfunction!(dialect_preamble_info, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
