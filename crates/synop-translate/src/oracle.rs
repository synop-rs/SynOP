//! Live Pure-Rust CPU Golden Oracle (`HubOracle`) & Numerical Equivalence Verifier
//! (`EquivalenceVerifier`) for the SynOP Hub.
//!
//! Provides deterministic `PhiloxRng` parameter initialization, live `f64`-accumulated
//! canonical IR forward execution (`Linear`, `RmsNorm`, `LayerNorm`, `SwiGluMlp`, `GeluMlp`,
//! `Dropout`, and pure SSA graph ops), cross-framework numerical equivalence checking,
//! and multi-batch hub certification backed by `synop_inspect::NormChecker` and
//! `synop_inspect::GradientChecker`.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()`/`.expect()` in
//! production paths, and zero `partial_cmp`.

use core::fmt::Write as _;
use std::collections::BTreeMap;

use synop_dtype::{PhiloxRng, RngDomain};
use synop_inspect::{
    FiniteDiffMethod, GradCheckConfig, GradientChecker, InspectError, LayerNormInput, NormChecker,
};

use crate::ir::{
    json_f64, json_str, GraphOp, LayerKind, LayerSpec, ParamRole, ParamSpec, SynopCanonicalModel,
    TranslateError, TranslateResult,
};

const ORACLE_INPUT_PROBE_TAG: u64 = 0x4F52_4143_4C45_494E;
const MAX_GRAD_CHECK_COORDS: usize = 64;

/// Numerical equivalence comparison summary between two framework output buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct EquivalenceReport {
    pub passed: bool,
    pub num_elements: usize,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub cosine_similarity: f64,
    pub non_finite_count: usize,
}

impl EquivalenceReport {
    /// Serializes this report to strict RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"passed\":{},\"num_elements\":{},\"max_abs_err\":{},\"max_rel_err\":{},\"cosine_similarity\":{},\"non_finite_count\":{}}}",
            self.passed,
            self.num_elements,
            json_f64(self.max_abs_err),
            json_f64(self.max_rel_err),
            json_f64(self.cosine_similarity),
            self.non_finite_count
        )
    }
}

/// Comprehensive hub certification report spanning multi-batch forward execution,
/// parameter & activation norm health (`NormChecker`), and higher-order finite-difference
/// gradient consistency (`GradientChecker`).
#[derive(Debug, Clone, PartialEq)]
pub struct HubCertificationReport {
    pub model_name: String,
    pub dims_tested: Vec<usize>,
    pub all_finite: bool,
    pub grad_check_passed: bool,
    pub grad_max_rel_err: f64,
    pub norm_has_critical: bool,
    pub output_l2_by_dim: Vec<(usize, f64)>,
}

impl HubCertificationReport {
    /// Returns `true` when all finiteness, gradient, and norm health gates passed.
    pub fn is_certified(&self) -> bool {
        !self.dims_tested.is_empty()
            && self.all_finite
            && self.grad_check_passed
            && !self.norm_has_critical
    }

    /// Serializes this report to strict RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        let _ = write!(
            out,
            "{{\"model_name\":{},\"dims_tested\":[",
            json_str(&self.model_name)
        );
        for (i, d) in self.dims_tested.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{d}");
        }
        let _ = write!(
            out,
            "],\"all_finite\":{},\"grad_check_passed\":{},\"grad_max_rel_err\":{},\"norm_has_critical\":{},\"output_l2_by_dim\":[",
            self.all_finite,
            self.grad_check_passed,
            json_f64(self.grad_max_rel_err),
            self.norm_has_critical,
        );
        for (i, (dim, l2)) in self.output_l2_by_dim.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"dim\":{dim},\"l2\":{}}}", json_f64(*l2));
        }
        out.push_str("]}");
        out
    }
}

/// Facade namespace for the live canonical CPU golden oracle and hub certification pipeline.
#[derive(Debug, Clone, Copy, Default)]
pub struct HubOracle;

impl HubOracle {
    /// Deterministically initializes every canonical parameter of `model` via `PhiloxRng`.
    pub fn init_deterministic_params(
        model: &SynopCanonicalModel,
        seed: u64,
    ) -> BTreeMap<String, Vec<f32>> {
        init_deterministic_params(model, seed)
    }

    /// Executes `model` in pure Rust (`f64` accumulation -> `f32` output) for `batch_size`.
    pub fn execute_canonical_f32(
        model: &SynopCanonicalModel,
        params: &BTreeMap<String, Vec<f32>>,
        input_data: &[f32],
        batch_size: usize,
    ) -> TranslateResult<Vec<f32>> {
        execute_canonical_f32(model, params, input_data, batch_size)
    }

    /// Certifies `model` across `batch_dims` with `NormChecker` and `GradientChecker`.
    pub fn certify_model_hub(
        model: &SynopCanonicalModel,
        batch_dims: &[usize],
        seed: u64,
    ) -> TranslateResult<HubCertificationReport> {
        certify_model_hub(model, batch_dims, seed)
    }
}

/// Facade namespace for cross-framework numerical equivalence verification.
#[derive(Debug, Clone, Copy, Default)]
pub struct EquivalenceVerifier;

impl EquivalenceVerifier {
    /// Compares `source_out` and `target_out` elementwise against `(rtol, atol)` and cosine similarity.
    pub fn verify_numerical_equivalence(
        source_out: &[f32],
        target_out: &[f32],
        rtol: f64,
        atol: f64,
    ) -> TranslateResult<EquivalenceReport> {
        verify_numerical_equivalence(source_out, target_out, rtol, atol)
    }
}

// ============================================================================
// Deterministic Parameter Initialization (PhiloxRng)
// ============================================================================

/// Initializes every canonical parameter in `model` with deterministic, finite values
/// using `synop_dtype::PhiloxRng`:
/// - Normalization weights -> `1.0f32`
/// - Biases -> `0.0f32`
/// - Linear / Conv / Embedding / general weights -> Xavier normal (`Box-Muller` on open `(0, 1)`)
/// - `ParamRole::TiedAlias` -> exact clone of its `tied_to` source tensor
pub fn init_deterministic_params(
    model: &SynopCanonicalModel,
    seed: u64,
) -> BTreeMap<String, Vec<f32>> {
    let synthesized_owned: Vec<ParamSpec>;
    let specs: &[ParamSpec] = if model.params.is_empty() && !model.layers.is_empty() {
        let mut tmp = model.clone();
        tmp.synthesize_canonical_params();
        synthesized_owned = tmp.params;
        &synthesized_owned
    } else {
        &model.params
    };

    let base_rng = PhiloxRng::from_seed(seed, RngDomain::WEIGHT_INIT);
    let mut params: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut deferred_ties: Vec<&ParamSpec> = Vec::new();

    for spec in specs {
        if spec.role == ParamRole::TiedAlias && spec.tied_to.is_some() {
            deferred_ties.push(spec);
            continue;
        }
        let data = init_single_param(model, spec, base_rng);
        params.insert(spec.name.clone(), data);
    }

    for spec in deferred_ties {
        if let Some(ref src_key) = spec.tied_to {
            if let Some(src_data) = params.get(src_key) {
                params.insert(spec.name.clone(), src_data.clone());
                continue;
            }
        }
        let data = init_single_param(model, spec, base_rng);
        params.insert(spec.name.clone(), data);
    }

    params
}

fn init_single_param(
    model: &SynopCanonicalModel,
    spec: &ParamSpec,
    base_rng: PhiloxRng,
) -> Vec<f32> {
    let numel = shape_numel_saturating(&spec.shape);
    if numel == 0 {
        return Vec::new();
    }

    if spec.role == ParamRole::Bias || spec.name.ends_with(".bias") {
        return vec![0.0f32; numel];
    }

    if is_norm_weight_param(model, spec) {
        return vec![1.0f32; numel];
    }

    let std_dev = compute_xavier_std(model, spec);
    let mut rng = base_rng.fork(fnv1a_u64(spec.name.as_bytes()));
    sample_normal_f32(&mut rng, numel, std_dev)
}

fn compute_xavier_std(model: &SynopCanonicalModel, spec: &ParamSpec) -> f64 {
    if is_embedding_weight_param(model, spec) && spec.shape.len() == 2 && spec.shape[1] > 0 {
        return (1.0 / (spec.shape[1] as f64)).sqrt();
    }
    match spec.shape.as_slice() {
        [rows, cols] if *rows > 0 && *cols > 0 => {
            (2.0 / ((*rows as f64) + (*cols as f64))).sqrt()
        }
        [o, i, kh, kw] if *o > 0 && *i > 0 && *kh > 0 && *kw > 0 => {
            let k = (*kh as f64) * (*kw as f64);
            let fan_in = (*i as f64) * k;
            let fan_out = (*o as f64) * k;
            (2.0 / (fan_in + fan_out)).sqrt()
        }
        _ => 0.02,
    }
}

fn sample_normal_f32(rng: &mut PhiloxRng, len: usize, std_dev: f64) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        let u1 = rng.next_open01_f64();
        let u2 = rng.next_open01_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = core::f64::consts::TAU * u2;
        let z0 = (radius * theta.cos() * std_dev) as f32;
        out.push(if z0.is_finite() { z0 } else { 0.0 });
        i += 1;
        if i < len {
            let z1 = (radius * theta.sin() * std_dev) as f32;
            out.push(if z1.is_finite() { z1 } else { 0.0 });
            i += 1;
        }
    }
    out
}

fn sample_normal_f64(rng: &mut PhiloxRng, len: usize, std_dev: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        let u1 = rng.next_open01_f64();
        let u2 = rng.next_open01_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = core::f64::consts::TAU * u2;
        let z0 = radius * theta.cos() * std_dev;
        out.push(if z0.is_finite() { z0 } else { 0.0 });
        i += 1;
        if i < len {
            let z1 = radius * theta.sin() * std_dev;
            out.push(if z1.is_finite() { z1 } else { 0.0 });
            i += 1;
        }
    }
    out
}

fn fnv1a_u64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3u64);
    }
    hash
}

fn is_norm_weight_param(model: &SynopCanonicalModel, spec: &ParamSpec) -> bool {
    if !spec.name.ends_with(".weight") {
        return false;
    }
    let module_path = &spec.name[..spec.name.len() - ".weight".len()];
    for layer in &model.layers {
        if layer.name == module_path {
            return matches!(
                layer.kind,
                LayerKind::RmsNorm { .. }
                    | LayerKind::LayerNorm { .. }
                    | LayerKind::GroupNorm { .. }
            );
        }
    }
    let lower = module_path.to_ascii_lowercase();
    lower.ends_with("layernorm")
        || lower.ends_with("layer_norm")
        || lower.ends_with("rmsnorm")
        || lower.ends_with("rms_norm")
        || lower.ends_with("groupnorm")
        || lower.ends_with("group_norm")
        || lower == "norm"
        || lower.ends_with(".norm")
}

fn is_embedding_weight_param(model: &SynopCanonicalModel, spec: &ParamSpec) -> bool {
    if !spec.name.ends_with(".weight") {
        return false;
    }
    let module_path = &spec.name[..spec.name.len() - ".weight".len()];
    for layer in &model.layers {
        if layer.name == module_path {
            return matches!(layer.kind, LayerKind::Embedding { .. });
        }
    }
    let lower = module_path.to_ascii_lowercase();
    lower.contains("embed") || lower == "wte" || lower.ends_with(".wte")
}

fn shape_numel_saturating(shape: &[i64]) -> usize {
    if shape.is_empty() {
        return 0;
    }
    let mut prod = 1usize;
    for &d in shape {
        if d <= 0 {
            return 0;
        }
        prod = prod.saturating_mul(d as usize);
    }
    prod
}

// ============================================================================
// Live Pure-Rust CPU Golden Oracle
// ============================================================================

#[derive(Debug, Clone)]
struct RuntimeTensor {
    data: Vec<f64>,
    shape: Vec<usize>,
}

/// Executes `model` on CPU in pure Rust with `f64` accumulation and returns finite `f32` outputs.
///
/// Supports `Linear`, `RmsNorm`, `LayerNorm`, `SwiGluMlp`, `GeluMlp`, `Dropout` (eval identity),
/// plus SSA operations `CallLayer`, `Add`, `Sub`, `Mul`, `Scale`, `Silu`, `Gelu`, `Relu`, `Tanh`,
/// `Sigmoid`, `Softmax`, `LogSoftmax`, `ResidualAdd`, `MatMul`, `Reshape`, and `Transpose`.
pub fn execute_canonical_f32(
    model: &SynopCanonicalModel,
    params: &BTreeMap<String, Vec<f32>>,
    input_data: &[f32],
    batch_size: usize,
) -> TranslateResult<Vec<f32>> {
    let mut input_f64 = Vec::with_capacity(input_data.len());
    for (idx, &v) in input_data.iter().enumerate() {
        if !v.is_finite() {
            return Err(TranslateError::ExecutionError(format!(
                "non-finite input element ({v}) at index {idx}"
            )));
        }
        input_f64.push(v as f64);
    }

    let out_f64 = execute_canonical_f64(model, params, &input_f64, batch_size)?;
    let mut out_f32 = Vec::with_capacity(out_f64.len());
    for (idx, &v64) in out_f64.iter().enumerate() {
        let v32 = v64 as f32;
        if !v64.is_finite() || !v32.is_finite() {
            return Err(TranslateError::ExecutionError(format!(
                "non-finite oracle output ({v64}) at index {idx}"
            )));
        }
        out_f32.push(v32);
    }
    Ok(out_f32)
}

fn execute_canonical_f64(
    model: &SynopCanonicalModel,
    params: &BTreeMap<String, Vec<f32>>,
    input_data: &[f64],
    batch_size: usize,
) -> TranslateResult<Vec<f64>> {
    if batch_size == 0 {
        return Err(TranslateError::InvalidArgument(
            "execute_canonical_f32 requires batch_size > 0".to_owned(),
        ));
    }
    if input_data.is_empty() {
        return Err(TranslateError::InvalidArgument(
            "execute_canonical_f32 requires non-empty input_data".to_owned(),
        ));
    }
    for (idx, &v) in input_data.iter().enumerate() {
        if !v.is_finite() {
            return Err(TranslateError::ExecutionError(format!(
                "non-finite input element ({v}) at index {idx}"
            )));
        }
    }

    let input_shape = resolve_input_shape(model, input_data.len(), batch_size)?;
    let input_name = model
        .inputs
        .first()
        .map(|p| p.name.clone())
        .unwrap_or_else(|| "x".to_owned());

    let input_tensor = RuntimeTensor {
        data: input_data.to_vec(),
        shape: input_shape,
    };

    // Fast path: if no explicit SSA nodes were populated, execute layers sequentially.
    if model.nodes.is_empty() {
        if model.layers.is_empty() {
            return Ok(input_tensor.data);
        }
        let mut current = input_tensor;
        for layer in &model.layers {
            current = eval_layer(layer, &current, params)?;
            check_runtime_finite(&layer.name, &current.data)?;
        }
        return Ok(current.data);
    }

    let mut layer_map: BTreeMap<&str, &LayerSpec> = BTreeMap::new();
    for layer in &model.layers {
        layer_map.insert(layer.name.as_str(), layer);
    }

    let mut env: BTreeMap<String, RuntimeTensor> = BTreeMap::new();
    env.insert(input_name, input_tensor);

    let mut last_id: Option<String> = None;
    for node in &model.nodes {
        let out = eval_node(node, &env, &layer_map, params)?;
        check_runtime_finite(&node.id, &out.data)?;
        last_id = Some(node.id.clone());
        env.insert(node.id.clone(), out);
    }

    if let Some(out_port) = model.outputs.first() {
        if let Some(t) = env.get(&out_port.name) {
            return Ok(t.data.clone());
        }
    }

    match last_id.and_then(|id| env.remove(&id)) {
        Some(t) => Ok(t.data),
        None => Err(TranslateError::ExecutionError(
            "canonical model produced no output tensor".to_owned(),
        )),
    }
}

fn resolve_input_shape(
    model: &SynopCanonicalModel,
    len: usize,
    batch_size: usize,
) -> TranslateResult<Vec<usize>> {
    if let Some(port) = model.inputs.first() {
        if port.shape.len() >= 2 && port.shape[1..].iter().all(|&d| d > 0) {
            let mut trailing = 1usize;
            let mut valid = true;
            for &d in &port.shape[1..] {
                match trailing.checked_mul(d as usize) {
                    Some(p) => trailing = p,
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            if valid && batch_size.checked_mul(trailing) == Some(len) {
                let mut shape = Vec::with_capacity(port.shape.len());
                shape.push(batch_size);
                for &d in &port.shape[1..] {
                    shape.push(d as usize);
                }
                return Ok(shape);
            }
        }
    }
    if len % batch_size != 0 {
        return Err(TranslateError::ExecutionError(format!(
            "input length {len} is not divisible by batch_size {batch_size}"
        )));
    }
    Ok(vec![batch_size, len / batch_size])
}

fn eval_node(
    node: &crate::ir::IrNode,
    env: &BTreeMap<String, RuntimeTensor>,
    layer_map: &BTreeMap<&str, &LayerSpec>,
    params: &BTreeMap<String, Vec<f32>>,
) -> TranslateResult<RuntimeTensor> {
    let get_inp = |idx: usize| -> TranslateResult<&RuntimeTensor> {
        let name = node.inputs.get(idx).ok_or_else(|| {
            TranslateError::ExecutionError(format!(
                "node `{}` expected at least {} input(s), got {}",
                node.id,
                idx + 1,
                node.inputs.len()
            ))
        })?;
        env.get(name).ok_or_else(|| {
            TranslateError::ExecutionError(format!(
                "node `{}` references undefined SSA tensor `{name}`",
                node.id
            ))
        })
    };

    match &node.op {
        GraphOp::CallLayer { layer_name } => {
            let layer = layer_map.get(layer_name.as_str()).ok_or_else(|| {
                TranslateError::ExecutionError(format!(
                    "node `{}` calls unknown layer `{layer_name}`",
                    node.id
                ))
            })?;
            let x = get_inp(0)?;
            eval_layer(layer, x, params)
        }
        GraphOp::Add | GraphOp::ResidualAdd => {
            let a = get_inp(0)?;
            let b = get_inp(1)?;
            eval_binary(a, b, |x, y| x + y, &node.id)
        }
        GraphOp::Sub => {
            let a = get_inp(0)?;
            let b = get_inp(1)?;
            eval_binary(a, b, |x, y| x - y, &node.id)
        }
        GraphOp::Mul => {
            let a = get_inp(0)?;
            let b = get_inp(1)?;
            eval_binary(a, b, |x, y| x * y, &node.id)
        }
        GraphOp::Scale { factor } => {
            if !factor.is_finite() {
                return Err(TranslateError::ExecutionError(format!(
                    "node `{}` Scale factor is non-finite ({factor})",
                    node.id
                )));
            }
            let a = get_inp(0)?;
            Ok(RuntimeTensor {
                data: a.data.iter().map(|&v| v * *factor).collect(),
                shape: a.shape.clone(),
            })
        }
        GraphOp::Silu => {
            let a = get_inp(0)?;
            Ok(RuntimeTensor {
                data: a.data.iter().map(|&v| silu_f64(v)).collect(),
                shape: a.shape.clone(),
            })
        }
        GraphOp::Gelu => {
            let a = get_inp(0)?;
            Ok(RuntimeTensor {
                data: a.data.iter().map(|&v| gelu_tanh_f64(v)).collect(),
                shape: a.shape.clone(),
            })
        }
        GraphOp::Relu => {
            let a = get_inp(0)?;
            Ok(RuntimeTensor {
                data: a
                    .data
                    .iter()
                    .map(|&v| if v.total_cmp(&0.0).is_gt() { v } else { 0.0 })
                    .collect(),
                shape: a.shape.clone(),
            })
        }
        GraphOp::Tanh => {
            let a = get_inp(0)?;
            Ok(RuntimeTensor {
                data: a.data.iter().map(|&v| v.tanh()).collect(),
                shape: a.shape.clone(),
            })
        }
        GraphOp::Sigmoid => {
            let a = get_inp(0)?;
            Ok(RuntimeTensor {
                data: a.data.iter().map(|&v| sigmoid_f64(v)).collect(),
                shape: a.shape.clone(),
            })
        }
        GraphOp::Softmax { dim } => {
            let a = get_inp(0)?;
            eval_softmax(a, *dim, false, &node.id)
        }
        GraphOp::LogSoftmax { dim } => {
            let a = get_inp(0)?;
            eval_softmax(a, *dim, true, &node.id)
        }
        GraphOp::MatMul { transpose_b } => {
            let a = get_inp(0)?;
            let b = get_inp(1)?;
            eval_matmul(a, b, *transpose_b, &node.id)
        }
        GraphOp::Reshape { shape } => {
            let a = get_inp(0)?;
            eval_reshape(a, shape, &node.id)
        }
        GraphOp::Transpose { dim0, dim1 } => {
            let a = get_inp(0)?;
            eval_transpose(a, *dim0, *dim1, &node.id)
        }
        other => Err(TranslateError::UnsupportedOp(format!(
            "oracle does not support SSA op `{other:?}` in node `{}`",
            node.id
        ))),
    }
}

fn eval_layer(
    layer: &LayerSpec,
    x: &RuntimeTensor,
    params: &BTreeMap<String, Vec<f32>>,
) -> TranslateResult<RuntimeTensor> {
    let p = &layer.name;
    match &layer.kind {
        LayerKind::Linear {
            in_features,
            out_features,
            bias,
        } => {
            let w_key = format!("{p}.weight");
            let b_key = if *bias {
                Some(format!("{p}.bias"))
            } else {
                None
            };
            eval_linear(x, params, &w_key, b_key.as_deref(), *in_features, *out_features)
        }
        LayerKind::RmsNorm { dim, eps } => eval_rmsnorm(x, params, p, *dim, *eps),
        LayerKind::LayerNorm {
            dim,
            eps,
            elementwise_affine,
        } => eval_layernorm(x, params, p, *dim, *eps, *elementwise_affine),
        LayerKind::SwiGluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => {
            let gate_w = format!("{p}.gate_proj.weight");
            let gate_b = if *bias {
                Some(format!("{p}.gate_proj.bias"))
            } else {
                None
            };
            let up_w = format!("{p}.up_proj.weight");
            let up_b = if *bias {
                Some(format!("{p}.up_proj.bias"))
            } else {
                None
            };
            let down_w = format!("{p}.down_proj.weight");
            let down_b = if *bias {
                Some(format!("{p}.down_proj.bias"))
            } else {
                None
            };

            let gate = eval_linear(
                x,
                params,
                &gate_w,
                gate_b.as_deref(),
                *hidden_size,
                *intermediate_size,
            )?;
            let up = eval_linear(
                x,
                params,
                &up_w,
                up_b.as_deref(),
                *hidden_size,
                *intermediate_size,
            )?;
            let mut gated = Vec::with_capacity(gate.data.len());
            for (&g, &u) in gate.data.iter().zip(up.data.iter()) {
                gated.push(silu_f64(g) * u);
            }
            let hidden = RuntimeTensor {
                data: gated,
                shape: gate.shape,
            };
            eval_linear(
                &hidden,
                params,
                &down_w,
                down_b.as_deref(),
                *intermediate_size,
                *hidden_size,
            )
        }
        LayerKind::GeluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => {
            let fc1_w = format!("{p}.fc1.weight");
            let fc1_b = if *bias {
                Some(format!("{p}.fc1.bias"))
            } else {
                None
            };
            let fc2_w = format!("{p}.fc2.weight");
            let fc2_b = if *bias {
                Some(format!("{p}.fc2.bias"))
            } else {
                None
            };

            let mut h = eval_linear(
                x,
                params,
                &fc1_w,
                fc1_b.as_deref(),
                *hidden_size,
                *intermediate_size,
            )?;
            for v in &mut h.data {
                *v = gelu_tanh_f64(*v);
            }
            eval_linear(
                &h,
                params,
                &fc2_w,
                fc2_b.as_deref(),
                *intermediate_size,
                *hidden_size,
            )
        }
        LayerKind::Dropout { .. } => {
            // Eval-mode deterministic identity.
            Ok(x.clone())
        }
        other => Err(TranslateError::UnsupportedOp(format!(
            "oracle does not support layer `{p}` of kind `{other:?}`"
        ))),
    }
}

fn fetch_param<'a>(
    params: &'a BTreeMap<String, Vec<f32>>,
    key: &str,
    expected_len: usize,
) -> TranslateResult<&'a [f32]> {
    let data = params.get(key).ok_or_else(|| {
        TranslateError::WeightMismatch(format!("missing canonical parameter `{key}`"))
    })?;
    if data.len() != expected_len {
        return Err(TranslateError::WeightMismatch(format!(
            "parameter `{key}` length mismatch: expected {expected_len}, got {}",
            data.len()
        )));
    }
    for (idx, &v) in data.iter().enumerate() {
        if !v.is_finite() {
            return Err(TranslateError::ExecutionError(format!(
                "non-finite parameter value ({v}) in `{key}` at index {idx}"
            )));
        }
    }
    Ok(data.as_slice())
}

fn eval_linear(
    x: &RuntimeTensor,
    params: &BTreeMap<String, Vec<f32>>,
    weight_key: &str,
    bias_key: Option<&str>,
    in_features: usize,
    out_features: usize,
) -> TranslateResult<RuntimeTensor> {
    if in_features == 0 || out_features == 0 {
        return Err(TranslateError::InvalidArgument(format!(
            "Linear `{weight_key}` requires non-zero features ({in_features} -> {out_features})"
        )));
    }
    let last_dim = x.shape.last().copied().unwrap_or(0);
    if last_dim != in_features || x.data.len() % in_features != 0 {
        return Err(TranslateError::ExecutionError(format!(
            "Linear `{weight_key}` input dim mismatch: expected last_dim={in_features}, got shape {:?}",
            x.shape
        )));
    }
    let w_len = out_features.checked_mul(in_features).ok_or_else(|| {
        TranslateError::InvalidArgument(format!("Linear `{weight_key}` shape overflow"))
    })?;
    let w = fetch_param(params, weight_key, w_len)?;
    let b = match bias_key {
        Some(bk) => Some(fetch_param(params, bk, out_features)?),
        None => None,
    };

    let outer = x.data.len() / in_features;
    let out_len = outer.checked_mul(out_features).ok_or_else(|| {
        TranslateError::ExecutionError(format!("Linear `{weight_key}` output size overflow"))
    })?;
    let mut out = vec![0.0f64; out_len];

    for r in 0..outer {
        let x_row = &x.data[r * in_features..(r + 1) * in_features];
        let y_row = &mut out[r * out_features..(r + 1) * out_features];
        for o in 0..out_features {
            let w_row = &w[o * in_features..(o + 1) * in_features];
            let mut acc = match b {
                Some(bias_slice) => bias_slice[o] as f64,
                None => 0.0,
            };
            for k in 0..in_features {
                acc += x_row[k] * (w_row[k] as f64);
            }
            y_row[o] = acc;
        }
    }

    let mut out_shape = x.shape.clone();
    if let Some(last) = out_shape.last_mut() {
        *last = out_features;
    }
    Ok(RuntimeTensor {
        data: out,
        shape: out_shape,
    })
}

fn eval_rmsnorm(
    x: &RuntimeTensor,
    params: &BTreeMap<String, Vec<f32>>,
    layer_name: &str,
    dim: usize,
    eps: f64,
) -> TranslateResult<RuntimeTensor> {
    if dim == 0 || !eps.is_finite() || eps < 0.0 {
        return Err(TranslateError::InvalidArgument(format!(
            "RmsNorm `{layer_name}` invalid dim={dim} or eps={eps}"
        )));
    }
    let last_dim = x.shape.last().copied().unwrap_or(0);
    if last_dim != dim || x.data.len() % dim != 0 {
        return Err(TranslateError::ExecutionError(format!(
            "RmsNorm `{layer_name}` input dim mismatch: expected {dim}, got shape {:?}",
            x.shape
        )));
    }
    let w = fetch_param(params, &format!("{layer_name}.weight"), dim)?;
    let outer = x.data.len() / dim;
    let mut out = vec![0.0f64; x.data.len()];
    let inv_dim = 1.0 / (dim as f64);

    for r in 0..outer {
        let row = &x.data[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0f64;
        for &v in row {
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq * inv_dim + eps).sqrt();
        for k in 0..dim {
            dst[k] = row[k] * inv_rms * (w[k] as f64);
        }
    }

    Ok(RuntimeTensor {
        data: out,
        shape: x.shape.clone(),
    })
}

fn eval_layernorm(
    x: &RuntimeTensor,
    params: &BTreeMap<String, Vec<f32>>,
    layer_name: &str,
    dim: usize,
    eps: f64,
    elementwise_affine: bool,
) -> TranslateResult<RuntimeTensor> {
    if dim == 0 || !eps.is_finite() || eps < 0.0 {
        return Err(TranslateError::InvalidArgument(format!(
            "LayerNorm `{layer_name}` invalid dim={dim} or eps={eps}"
        )));
    }
    let last_dim = x.shape.last().copied().unwrap_or(0);
    if last_dim != dim || x.data.len() % dim != 0 {
        return Err(TranslateError::ExecutionError(format!(
            "LayerNorm `{layer_name}` input dim mismatch: expected {dim}, got shape {:?}",
            x.shape
        )));
    }
    let (gamma, beta) = if elementwise_affine {
        let g = fetch_param(params, &format!("{layer_name}.weight"), dim)?;
        let b = fetch_param(params, &format!("{layer_name}.bias"), dim)?;
        (Some(g), Some(b))
    } else {
        (None, None)
    };

    let outer = x.data.len() / dim;
    let mut out = vec![0.0f64; x.data.len()];
    let inv_dim = 1.0 / (dim as f64);

    for r in 0..outer {
        let row = &x.data[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut mean = 0.0f64;
        for &v in row {
            mean += v;
        }
        mean *= inv_dim;

        let mut var = 0.0f64;
        for &v in row {
            let d = v - mean;
            var += d * d;
        }
        var *= inv_dim;
        let inv_std = 1.0 / (var + eps).sqrt();

        for k in 0..dim {
            let mut norm = (row[k] - mean) * inv_std;
            if let Some(g) = gamma {
                norm *= g[k] as f64;
            }
            if let Some(b) = beta {
                norm += b[k] as f64;
            }
            dst[k] = norm;
        }
    }

    Ok(RuntimeTensor {
        data: out,
        shape: x.shape.clone(),
    })
}

fn eval_binary(
    a: &RuntimeTensor,
    b: &RuntimeTensor,
    op: impl Fn(f64, f64) -> f64,
    node_id: &str,
) -> TranslateResult<RuntimeTensor> {
    if a.data.len() == b.data.len() {
        let data = a
            .data
            .iter()
            .zip(b.data.iter())
            .map(|(&x, &y)| op(x, y))
            .collect();
        return Ok(RuntimeTensor {
            data,
            shape: a.shape.clone(),
        });
    }
    if b.data.len() == 1 {
        let bv = b.data[0];
        let data = a.data.iter().map(|&x| op(x, bv)).collect();
        return Ok(RuntimeTensor {
            data,
            shape: a.shape.clone(),
        });
    }
    if a.data.len() == 1 {
        let av = a.data[0];
        let data = b.data.iter().map(|&y| op(av, y)).collect();
        return Ok(RuntimeTensor {
            data,
            shape: b.shape.clone(),
        });
    }
    if !b.data.is_empty() && a.data.len() % b.data.len() == 0 {
        let blen = b.data.len();
        let data = a
            .data
            .iter()
            .enumerate()
            .map(|(idx, &x)| op(x, b.data[idx % blen]))
            .collect();
        return Ok(RuntimeTensor {
            data,
            shape: a.shape.clone(),
        });
    }
    if !a.data.is_empty() && b.data.len() % a.data.len() == 0 {
        let alen = a.data.len();
        let data = b
            .data
            .iter()
            .enumerate()
            .map(|(idx, &y)| op(a.data[idx % alen], y))
            .collect();
        return Ok(RuntimeTensor {
            data,
            shape: b.shape.clone(),
        });
    }
    Err(TranslateError::ExecutionError(format!(
        "node `{node_id}` incompatible binary shapes {:?} vs {:?}",
        a.shape, b.shape
    )))
}

fn eval_softmax(
    x: &RuntimeTensor,
    dim: i32,
    log_mode: bool,
    node_id: &str,
) -> TranslateResult<RuntimeTensor> {
    let rank = x.shape.len();
    if rank == 0 {
        return Err(TranslateError::ExecutionError(format!(
            "node `{node_id}` softmax requires tensor rank >= 1"
        )));
    }
    let axis_i32 = if dim < 0 { rank as i32 + dim } else { dim };
    if axis_i32 < 0 || axis_i32 >= rank as i32 {
        return Err(TranslateError::ExecutionError(format!(
            "node `{node_id}` softmax dim {dim} out of bounds for rank {rank}"
        )));
    }
    let ax = axis_i32 as usize;
    let outer: usize = x.shape[..ax].iter().product();
    let dim_size = x.shape[ax];
    let inner: usize = x.shape[ax + 1..].iter().product();
    if dim_size == 0 {
        return Err(TranslateError::ExecutionError(format!(
            "node `{node_id}` softmax axis has zero length"
        )));
    }

    let mut out = vec![0.0f64; x.data.len()];
    for o in 0..outer {
        for i in 0..inner {
            let mut max_v = f64::NEG_INFINITY;
            for k in 0..dim_size {
                let idx = (o * dim_size + k) * inner + i;
                let v = x.data[idx];
                if v.total_cmp(&max_v).is_gt() {
                    max_v = v;
                }
            }
            let mut sum_exp = 0.0f64;
            for k in 0..dim_size {
                let idx = (o * dim_size + k) * inner + i;
                sum_exp += (x.data[idx] - max_v).exp();
            }
            if log_mode {
                let log_z = max_v + sum_exp.ln();
                for k in 0..dim_size {
                    let idx = (o * dim_size + k) * inner + i;
                    out[idx] = x.data[idx] - log_z;
                }
            } else {
                let inv_sum = 1.0 / sum_exp;
                for k in 0..dim_size {
                    let idx = (o * dim_size + k) * inner + i;
                    out[idx] = (x.data[idx] - max_v).exp() * inv_sum;
                }
            }
        }
    }

    Ok(RuntimeTensor {
        data: out,
        shape: x.shape.clone(),
    })
}

fn eval_matmul(
    a: &RuntimeTensor,
    b: &RuntimeTensor,
    transpose_b: bool,
    node_id: &str,
) -> TranslateResult<RuntimeTensor> {
    if a.shape.len() < 2 || b.shape.len() < 2 {
        return Err(TranslateError::ExecutionError(format!(
            "node `{node_id}` MatMul requires rank >= 2, got {:?} and {:?}",
            a.shape, b.shape
        )));
    }
    let a_rank = a.shape.len();
    let b_rank = b.shape.len();
    let m = a.shape[a_rank - 2];
    let k = a.shape[a_rank - 1];
    let (k_b, n) = if transpose_b {
        (b.shape[b_rank - 1], b.shape[b_rank - 2])
    } else {
        (b.shape[b_rank - 2], b.shape[b_rank - 1])
    };
    if k != k_b {
        return Err(TranslateError::ExecutionError(format!(
            "node `{node_id}` MatMul inner dim mismatch: a={:?}, b={:?}, transpose_b={transpose_b}",
            a.shape, b.shape
        )));
    }

    let a_batch: usize = a.shape[..a_rank - 2].iter().product();
    let b_batch: usize = b.shape[..b_rank - 2].iter().product();
    if a_batch != b_batch && a_batch != 1 && b_batch != 1 {
        return Err(TranslateError::ExecutionError(format!(
            "node `{node_id}` MatMul batch mismatch: a_batch={a_batch} vs b_batch={b_batch}"
        )));
    }
    let out_batch = a_batch.max(b_batch);
    let out_len = out_batch
        .checked_mul(m)
        .and_then(|v| v.checked_mul(n))
        .ok_or_else(|| {
            TranslateError::ExecutionError(format!("node `{node_id}` MatMul output size overflow"))
        })?;
    let mut out = vec![0.0f64; out_len];

    let a_stride = m * k;
    let b_stride = k * n;
    let out_stride = m * n;

    for batch_idx in 0..out_batch {
        let a_base = (if a_batch == 1 { 0 } else { batch_idx }) * a_stride;
        let b_base = (if b_batch == 1 { 0 } else { batch_idx }) * b_stride;
        let o_base = batch_idx * out_stride;

        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    let av = a.data[a_base + row * k + kk];
                    let bv = if transpose_b {
                        b.data[b_base + col * k + kk]
                    } else {
                        b.data[b_base + kk * n + col]
                    };
                    acc += av * bv;
                }
                out[o_base + row * n + col] = acc;
            }
        }
    }

    let mut out_shape = if a_batch >= b_batch {
        a.shape[..a_rank - 2].to_vec()
    } else {
        b.shape[..b_rank - 2].to_vec()
    };
    out_shape.push(m);
    out_shape.push(n);

    Ok(RuntimeTensor {
        data: out,
        shape: out_shape,
    })
}

fn eval_reshape(
    x: &RuntimeTensor,
    target: &[i64],
    node_id: &str,
) -> TranslateResult<RuntimeTensor> {
    if target.is_empty() {
        return Err(TranslateError::ExecutionError(format!(
            "node `{node_id}` Reshape target shape is empty"
        )));
    }
    let mut inferred_idx: Option<usize> = None;
    let mut known_prod = 1usize;
    let mut resolved = Vec::with_capacity(target.len());
    for (idx, &d) in target.iter().enumerate() {
        if d == -1 {
            if inferred_idx.is_some() {
                return Err(TranslateError::ExecutionError(format!(
                    "node `{node_id}` Reshape allows at most one -1 dimension"
                )));
            }
            inferred_idx = Some(idx);
            resolved.push(0);
        } else if d <= 0 {
            return Err(TranslateError::ExecutionError(format!(
                "node `{node_id}` Reshape invalid dimension {d}"
            )));
        } else {
            let du = d as usize;
            known_prod = known_prod.checked_mul(du).ok_or_else(|| {
                TranslateError::ExecutionError(format!("node `{node_id}` Reshape shape overflow"))
            })?;
            resolved.push(du);
        }
    }
    if let Some(idx) = inferred_idx {
        if x.data.len() % known_prod != 0 {
            return Err(TranslateError::ExecutionError(format!(
                "node `{node_id}` Reshape numel {} not divisible by {known_prod}",
                x.data.len()
            )));
        }
        resolved[idx] = x.data.len() / known_prod;
    } else if known_prod != x.data.len() {
        return Err(TranslateError::ExecutionError(format!(
            "node `{node_id}` Reshape numel mismatch: expected {}, got {known_prod}",
            x.data.len()
        )));
    }
    Ok(RuntimeTensor {
        data: x.data.clone(),
        shape: resolved,
    })
}

fn eval_transpose(
    x: &RuntimeTensor,
    dim0: i32,
    dim1: i32,
    node_id: &str,
) -> TranslateResult<RuntimeTensor> {
    let rank = x.shape.len();
    let d0 = if dim0 < 0 { rank as i32 + dim0 } else { dim0 };
    let d1 = if dim1 < 0 { rank as i32 + dim1 } else { dim1 };
    if d0 < 0 || d0 >= rank as i32 || d1 < 0 || d1 >= rank as i32 {
        return Err(TranslateError::ExecutionError(format!(
            "node `{node_id}` Transpose dims ({dim0}, {dim1}) out of bounds for rank {rank}"
        )));
    }
    let a0 = d0 as usize;
    let a1 = d1 as usize;
    if a0 == a1 {
        return Ok(x.clone());
    }

    let mut out_shape = x.shape.clone();
    out_shape.swap(a0, a1);

    let mut src_strides = vec![1usize; rank];
    let mut dst_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        src_strides[i] = src_strides[i + 1] * x.shape[i + 1];
        dst_strides[i] = dst_strides[i + 1] * out_shape[i + 1];
    }

    let mut out = vec![0.0f64; x.data.len()];
    let mut coords = vec![0usize; rank];
    for (src_idx, &val) in x.data.iter().enumerate() {
        let mut rem = src_idx;
        for d in 0..rank {
            coords[d] = rem / src_strides[d];
            rem %= src_strides[d];
        }
        coords.swap(a0, a1);
        let mut dst_idx = 0usize;
        for d in 0..rank {
            dst_idx += coords[d] * dst_strides[d];
        }
        out[dst_idx] = val;
    }

    Ok(RuntimeTensor {
        data: out,
        shape: out_shape,
    })
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x.total_cmp(&0.0).is_ge() {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline]
fn gelu_tanh_f64(x: f64) -> f64 {
    // Hendrycks & Gimpel tanh GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const SQRT_2_OVER_PI: f64 = 0.7978845608028654;
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

fn check_runtime_finite(label: &str, data: &[f64]) -> TranslateResult<()> {
    for (idx, &v) in data.iter().enumerate() {
        if !v.is_finite() {
            return Err(TranslateError::ExecutionError(format!(
                "non-finite activation ({v}) produced by `{label}` at index {idx}"
            )));
        }
    }
    Ok(())
}

// ============================================================================
// Numerical Equivalence Verification
// ============================================================================

/// Verifies numerical equivalence between `source_out` and `target_out` using elementwise
/// `|s - t| <= atol + rtol * max(|s|, |t|)`, strict finiteness enforcement, and cosine similarity.
pub fn verify_numerical_equivalence(
    source_out: &[f32],
    target_out: &[f32],
    rtol: f64,
    atol: f64,
) -> TranslateResult<EquivalenceReport> {
    if !rtol.is_finite() || rtol < 0.0 {
        return Err(TranslateError::InvalidArgument(format!(
            "verify_numerical_equivalence requires finite rtol >= 0.0, got {rtol}"
        )));
    }
    if !atol.is_finite() || atol < 0.0 {
        return Err(TranslateError::InvalidArgument(format!(
            "verify_numerical_equivalence requires finite atol >= 0.0, got {atol}"
        )));
    }
    if source_out.len() != target_out.len() {
        return Err(TranslateError::WeightMismatch(format!(
            "verify_numerical_equivalence length mismatch: source={} vs target={}",
            source_out.len(),
            target_out.len()
        )));
    }
    if source_out.is_empty() {
        return Err(TranslateError::InvalidArgument(
            "verify_numerical_equivalence requires non-empty output slices".to_owned(),
        ));
    }

    let mut non_finite_count = 0usize;
    let mut max_abs_err = 0.0f64;
    let mut max_rel_err = 0.0f64;
    let mut all_close = true;
    let mut dot = 0.0f64;
    let mut norm_s_sq = 0.0f64;
    let mut norm_t_sq = 0.0f64;

    for (&s32, &t32) in source_out.iter().zip(target_out.iter()) {
        if !s32.is_finite() || !t32.is_finite() {
            non_finite_count += 1;
            all_close = false;
            continue;
        }
        let s = s32 as f64;
        let t = t32 as f64;
        let abs_err = (s - t).abs();
        let sa = s.abs();
        let ta = t.abs();
        let scale = if sa.total_cmp(&ta).is_gt() { sa } else { ta };
        let denom = if scale.total_cmp(&1e-12).is_gt() {
            scale
        } else {
            1e-12
        };
        let rel_err = if abs_err == 0.0 {
            0.0
        } else {
            abs_err / denom
        };

        if abs_err.total_cmp(&max_abs_err).is_gt() {
            max_abs_err = abs_err;
        }
        if rel_err.total_cmp(&max_rel_err).is_gt() {
            max_rel_err = rel_err;
        }

        let tol = atol + rtol * scale;
        if abs_err.total_cmp(&tol).is_gt() {
            all_close = false;
        }

        dot += s * t;
        norm_s_sq += s * s;
        norm_t_sq += t * t;
    }

    if non_finite_count > 0 {
        return Ok(EquivalenceReport {
            passed: false,
            num_elements: source_out.len(),
            max_abs_err: f64::INFINITY,
            max_rel_err: f64::INFINITY,
            cosine_similarity: 0.0,
            non_finite_count,
        });
    }

    let cosine_similarity = if norm_s_sq == 0.0 && norm_t_sq == 0.0 {
        1.0
    } else if norm_s_sq == 0.0 || norm_t_sq == 0.0 {
        0.0
    } else {
        let raw = dot / (norm_s_sq.sqrt() * norm_t_sq.sqrt());
        if raw.total_cmp(&1.0).is_gt() {
            1.0
        } else if raw.total_cmp(&-1.0).is_lt() {
            -1.0
        } else {
            raw
        }
    };

    Ok(EquivalenceReport {
        passed: all_close,
        num_elements: source_out.len(),
        max_abs_err,
        max_rel_err,
        cosine_similarity,
        non_finite_count: 0,
    })
}

// ============================================================================
// Multi-Batch Hub Certification (NormChecker + GradientChecker)
// ============================================================================

/// Certifies a canonical SynOP model across every batch size in `batch_dims` (e.g. `&[1, 2, 4]`),
/// checking:
/// 1. Multi-batch forward execution finiteness & L2 output stability (`execute_canonical_f32`),
/// 2. Parameter & activation norm health via `synop_inspect::NormChecker`,
/// 3. Richardson 4th-order vs Central 2nd-order finite-difference gradient consistency of
///    $L(x) = \sum y(x)^2$ on the live canonical oracle via `synop_inspect::GradientChecker`.
pub fn certify_model_hub(
    model: &SynopCanonicalModel,
    batch_dims: &[usize],
    seed: u64,
) -> TranslateResult<HubCertificationReport> {
    if batch_dims.is_empty() {
        return Err(TranslateError::InvalidArgument(
            "certify_model_hub requires at least one batch dimension".to_owned(),
        ));
    }
    for &b in batch_dims {
        if b == 0 {
            return Err(TranslateError::InvalidArgument(
                "certify_model_hub batch dimensions must all be > 0".to_owned(),
            ));
        }
    }

    let trailing_elems = infer_trailing_input_elems(model)?;
    let params = init_deterministic_params(model, seed);

    let mut all_finite = true;
    let mut dims_tested = Vec::with_capacity(batch_dims.len());
    let mut output_l2_by_dim = Vec::with_capacity(batch_dims.len());
    let mut last_output: Vec<f32> = Vec::new();
    let mut probe_batch = batch_dims[0];
    let mut probe_input_f64: Vec<f64> = Vec::new();

    let input_base_rng = PhiloxRng::from_seed(seed, RngDomain::TELEMETRY).fork(ORACLE_INPUT_PROBE_TAG);

    for (idx, &batch) in batch_dims.iter().enumerate() {
        let total_in = batch.checked_mul(trailing_elems).ok_or_else(|| {
            TranslateError::InvalidArgument(format!(
                "certify_model_hub input size overflow for batch={batch}, trailing={trailing_elems}"
            ))
        })?;
        let mut rng = input_base_rng.fork(batch as u64);
        let inp_f64 = sample_normal_f64(&mut rng, total_in, 0.5);
        let inp_f32: Vec<f32> = inp_f64.iter().map(|&v| v as f32).collect();

        let out = execute_canonical_f32(model, &params, &inp_f32, batch)?;
        let mut sum_sq = 0.0f64;
        for &v in &out {
            if !v.is_finite() {
                all_finite = false;
            } else {
                let vf = v as f64;
                sum_sq += vf * vf;
            }
        }
        let l2 = sum_sq.sqrt();
        if !l2.is_finite() {
            all_finite = false;
        }
        dims_tested.push(batch);
        output_l2_by_dim.push((batch, l2));
        if idx == 0 {
            probe_batch = batch;
            probe_input_f64 = inp_f64;
        }
        last_output = out;
    }

    // 2. NormChecker over all canonical parameters & final output activations
    let mut param_shapes: BTreeMap<&str, Option<(usize, usize)>> = BTreeMap::new();
    for spec in &model.params {
        let mat_shape = if spec.shape.len() == 2 && spec.shape[0] > 0 && spec.shape[1] > 0 {
            Some((spec.shape[0] as usize, spec.shape[1] as usize))
        } else {
            None
        };
        param_shapes.insert(spec.name.as_str(), mat_shape);
    }

    let mut norm_inputs: Vec<LayerNormInput<'_>> = Vec::with_capacity(params.len().max(1));
    let param_count = params.len();
    for (idx, (name, data)) in params.iter().enumerate() {
        let mut entry = LayerNormInput::new(idx as u32, name.as_str(), data.as_slice());
        if let Some(Some((r, c))) = param_shapes.get(name.as_str()) {
            entry = entry.with_weight_shape(*r, *c);
        }
        if idx + 1 == param_count && !last_output.is_empty() {
            entry = entry.with_activations(last_output.as_slice());
        }
        norm_inputs.push(entry);
    }
    if norm_inputs.is_empty() && !last_output.is_empty() {
        norm_inputs.push(
            LayerNormInput::new(0, "oracle_output", last_output.as_slice())
                .with_activations(last_output.as_slice()),
        );
    }

    let mut norm_checker = NormChecker::default();
    let norm_report = norm_checker
        .observe_step(0, &norm_inputs, None)
        .map_err(|e| TranslateError::VerificationFailed(format!("NormChecker failed: {e}")))?;

    for lh in &norm_report.layers {
        if lh.weight_norms.has_non_finite() {
            all_finite = false;
        }
        if let Some(ref act) = lh.activation_norms {
            if act.has_non_finite() {
                all_finite = false;
            }
        }
    }
    let norm_has_critical = norm_report.inspect_report.has_critical();

    // 3. GradientChecker: Richardson 4th finite-diff vs Central 2nd consistency on L(x) = sum y(x)^2
    let active_coords = probe_input_f64.len().min(MAX_GRAD_CHECK_COORDS);
    let sub_x = &probe_input_f64[..active_coords];
    let base_tail = &probe_input_f64[active_coords..];

    let loss_fn = |x_sub: &[f64]| -> Result<f64, InspectError> {
        let mut full_x = Vec::with_capacity(x_sub.len() + base_tail.len());
        full_x.extend_from_slice(x_sub);
        full_x.extend_from_slice(base_tail);
        let y = execute_canonical_f64(model, &params, &full_x, probe_batch)
            .map_err(|e| InspectError::Compute(e.to_string()))?;
        let mut loss = 0.0f64;
        for &v in &y {
            loss += v * v;
        }
        Ok(loss)
    };

    let central_checker =
        GradientChecker::new(GradCheckConfig::for_method(FiniteDiffMethod::Central2nd));
    let central_grad = central_checker
        .numerical_scalar_grad(sub_x, &loss_fn)
        .map_err(|e| {
            TranslateError::VerificationFailed(format!("Central2nd gradient check failed: {e}"))
        })?;

    let richardson_checker =
        GradientChecker::new(GradCheckConfig::for_method(FiniteDiffMethod::Richardson4th));
    let grad_report = richardson_checker
        .check_scalar_grad(sub_x, &central_grad, &loss_fn)
        .map_err(|e| {
            TranslateError::VerificationFailed(format!("Richardson4th gradient check failed: {e}"))
        })?;

    if grad_report.non_finite_count > 0 {
        all_finite = false;
    }

    Ok(HubCertificationReport {
        model_name: model.name.clone(),
        dims_tested,
        all_finite,
        grad_check_passed: grad_report.passed,
        grad_max_rel_err: grad_report.max_rel_err,
        norm_has_critical,
        output_l2_by_dim,
    })
}

fn infer_trailing_input_elems(model: &SynopCanonicalModel) -> TranslateResult<usize> {
    if let Some(port) = model.inputs.first() {
        if port.shape.len() >= 2 && port.shape[1..].iter().all(|&d| d > 0) {
            let mut prod = 1usize;
            for &d in &port.shape[1..] {
                prod = prod.checked_mul(d as usize).ok_or_else(|| {
                    TranslateError::InvalidArgument(
                        "input port trailing dimensions overflow usize".to_owned(),
                    )
                })?;
            }
            return Ok(prod);
        }
        if port.shape.len() == 1 && port.shape[0] > 0 {
            return Ok(port.shape[0] as usize);
        }
    }
    if let Some(first_layer) = model.layers.first() {
        let inferred = match &first_layer.kind {
            LayerKind::Linear { in_features, .. } => Some(*in_features),
            LayerKind::RmsNorm { dim, .. } | LayerKind::LayerNorm { dim, .. } => Some(*dim),
            LayerKind::SwiGluMlp { hidden_size, .. } | LayerKind::GeluMlp { hidden_size, .. } => {
                Some(*hidden_size)
            }
            _ => None,
        };
        if let Some(d) = inferred.filter(|&d| d > 0) {
            return Ok(d);
        }
    }
    Err(TranslateError::InvalidArgument(
        "cannot infer input feature dimension from model inputs or first layer".to_owned(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{CanonicalDType, FrameworkDialect, IrNode};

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
}
