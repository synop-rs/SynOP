use std::collections::BTreeMap;

use synop_dtype::{PhiloxRng, RngDomain};

use crate::ir::{LayerKind, ParamRole, ParamSpec, SynopCanonicalModel};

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

pub(super) fn sample_normal_f64(rng: &mut PhiloxRng, len: usize, std_dev: f64) -> Vec<f64> {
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
