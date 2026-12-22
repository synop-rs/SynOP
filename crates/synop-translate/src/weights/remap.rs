use std::collections::BTreeMap;

use crate::ir::{
    FrameworkDialect, LayerKind, ParamRole, ParamSpec, SynopCanonicalModel, TensorLayout,
    TranslateError, TranslateResult,
};

use super::algebra::{
    checked_mul2, fuse_qkv_f32, rope_half_to_interleaved_f32, rope_interleaved_to_half_f32,
    split_fused_qkv_f32, transpose_2d_f32, transpose_hwio_to_oihw_f32, transpose_oihw_to_hwio_f32,
};
use super::plan::{WeightRemapEntry, WeightRemapPlan, WeightTransform};

// ============================================================================
// Plan Synthesis & Execution
// ============================================================================

/// Builds a [`WeightRemapPlan`] translating canonical SynOP model parameters (`OutIn`, `Oihw`)
/// to `target` framework dialect naming and layout conventions.
pub fn build_remap_plan(
    model: &SynopCanonicalModel,
    target: FrameworkDialect,
) -> WeightRemapPlan {
    let synthesized_owned: Vec<ParamSpec>;
    let params: &[ParamSpec] = if model.params.is_empty() && !model.layers.is_empty() {
        let mut tmp = model.clone();
        tmp.synthesize_canonical_params();
        synthesized_owned = tmp.params;
        &synthesized_owned
    } else {
        &model.params
    };

    let mut entries = Vec::with_capacity(params.len());
    for param in params {
        let is_norm = is_norm_param(model, param);
        let is_embed = is_embedding_param(model, param);

        let (target_key, target_shape, transform) = match target {
            FrameworkDialect::SynopRust
            | FrameworkDialect::SynopPython
            | FrameworkDialect::PyTorch => {
                let transform = tied_or_identity(param);
                (param.name.clone(), param.shape.clone(), transform)
            }
            FrameworkDialect::HuggingFace => {
                let tk = format_hf_key(&param.name);
                let transform = tied_or_identity(param);
                (tk, param.shape.clone(), transform)
            }
            FrameworkDialect::JaxFlaxLinen => {
                map_flax_param(param, is_norm, is_embed, true)
            }
            FrameworkDialect::JaxFlaxNnx | FrameworkDialect::JaxPure => {
                map_flax_param(param, is_norm, is_embed, false)
            }
        };

        entries.push(WeightRemapEntry {
            source_key: param.name.clone(),
            target_key,
            source_shape: param.shape.clone(),
            target_shape,
            transform,
        });
    }

    WeightRemapPlan {
        model_name: model.name.clone(),
        source_dialect: model.source_dialect,
        target_dialect: target,
        entries,
    }
}

/// Executes all transforms in `plan` over `source_tensors`, validating shapes and verifying
/// zero non-finite (`NaN`/`Inf`) corruption across every source and target tensor.
pub fn apply_remap_plan(
    plan: &WeightRemapPlan,
    source_tensors: &BTreeMap<String, (Vec<i64>, Vec<f32>)>,
) -> TranslateResult<BTreeMap<String, (Vec<i64>, Vec<f32>)>> {
    let mut out: BTreeMap<String, (Vec<i64>, Vec<f32>)> = BTreeMap::new();

    for entry in &plan.entries {
        match &entry.transform {
            WeightTransform::Identity => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let target_shape = if entry.target_shape.is_empty() {
                    src_shape.clone()
                } else {
                    entry.target_shape.clone()
                };
                validate_shape_numel(&entry.target_key, &target_shape, src_data.len())?;
                out.insert(entry.target_key.clone(), (target_shape, src_data.clone()));
            }
            WeightTransform::Transpose2d { rows, cols } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let transposed = transpose_2d_f32(src_data, *rows, *cols)?;
                validate_all_finite(&entry.target_key, &transposed)?;
                let target_shape = vec![*cols as i64, *rows as i64];
                if !entry.target_shape.is_empty() && entry.target_shape != target_shape {
                    return Err(TranslateError::WeightMismatch(format!(
                        "Transpose2d target_shape mismatch for `{}`: plan={:?} vs computed={:?}",
                        entry.target_key, entry.target_shape, target_shape
                    )));
                }
                out.insert(entry.target_key.clone(), (target_shape, transposed));
            }
            WeightTransform::Transpose4dOihwToHwio { o, i, kh, kw } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let transposed = transpose_oihw_to_hwio_f32(src_data, *o, *i, *kh, *kw)?;
                validate_all_finite(&entry.target_key, &transposed)?;
                let target_shape = vec![*kh as i64, *kw as i64, *i as i64, *o as i64];
                if !entry.target_shape.is_empty() && entry.target_shape != target_shape {
                    return Err(TranslateError::WeightMismatch(format!(
                        "Transpose4dOihwToHwio target_shape mismatch for `{}`: plan={:?} vs computed={:?}",
                        entry.target_key, entry.target_shape, target_shape
                    )));
                }
                out.insert(entry.target_key.clone(), (target_shape, transposed));
            }
            WeightTransform::Transpose4dHwioToOihw { kh, kw, i, o } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let transposed = transpose_hwio_to_oihw_f32(src_data, *kh, *kw, *i, *o)?;
                validate_all_finite(&entry.target_key, &transposed)?;
                let target_shape = vec![*o as i64, *i as i64, *kh as i64, *kw as i64];
                if !entry.target_shape.is_empty() && entry.target_shape != target_shape {
                    return Err(TranslateError::WeightMismatch(format!(
                        "Transpose4dHwioToOihw target_shape mismatch for `{}`: plan={:?} vs computed={:?}",
                        entry.target_key, entry.target_shape, target_shape
                    )));
                }
                out.insert(entry.target_key.clone(), (target_shape, transposed));
            }
            WeightTransform::SplitFusedQkv {
                q_dim,
                k_dim,
                v_dim,
                in_dim,
            } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let (q, k, v) = split_fused_qkv_f32(src_data, *q_dim, *k_dim, *v_dim, *in_dim)?;
                let (qk, kk, vk) = split_qkv_keys(&entry.target_key);
                validate_all_finite(&qk, &q)?;
                validate_all_finite(&kk, &k)?;
                validate_all_finite(&vk, &v)?;
                out.insert(qk, (vec![*q_dim as i64, *in_dim as i64], q));
                out.insert(kk, (vec![*k_dim as i64, *in_dim as i64], k));
                out.insert(vk, (vec![*v_dim as i64, *in_dim as i64], v));
            }
            WeightTransform::FuseQkv {
                q_dim,
                k_dim,
                v_dim,
                in_dim,
            } => {
                let (qk, kk, vk) = split_qkv_keys(&entry.source_key);
                let (_, q_data) = get_source_tensor(source_tensors, &qk)?;
                let (_, k_data) = get_source_tensor(source_tensors, &kk)?;
                let (_, v_data) = get_source_tensor(source_tensors, &vk)?;
                validate_all_finite(&qk, q_data)?;
                validate_all_finite(&kk, k_data)?;
                validate_all_finite(&vk, v_data)?;
                let fused = fuse_qkv_f32(q_data, k_data, v_data, *q_dim, *k_dim, *v_dim, *in_dim)?;
                validate_all_finite(&entry.target_key, &fused)?;
                let total_rows = q_dim
                    .checked_add(*k_dim)
                    .and_then(|s| s.checked_add(*v_dim))
                    .ok_or_else(|| {
                        TranslateError::InvalidArgument(
                            "FuseQkv: output rows overflow usize".to_owned(),
                        )
                    })?;
                let target_shape = vec![total_rows as i64, *in_dim as i64];
                out.insert(entry.target_key.clone(), (target_shape, fused));
            }
            WeightTransform::RopeInterleavedToHalf {
                num_heads,
                head_dim,
                in_dim,
            } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let permuted =
                    rope_interleaved_to_half_f32(src_data, *num_heads, *head_dim, *in_dim)?;
                validate_all_finite(&entry.target_key, &permuted)?;
                let rows = checked_mul2(*num_heads, *head_dim, "RopeInterleavedToHalf")?;
                out.insert(
                    entry.target_key.clone(),
                    (vec![rows as i64, *in_dim as i64], permuted),
                );
            }
            WeightTransform::RopeHalfToInterleaved {
                num_heads,
                head_dim,
                in_dim,
            } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let permuted =
                    rope_half_to_interleaved_f32(src_data, *num_heads, *head_dim, *in_dim)?;
                validate_all_finite(&entry.target_key, &permuted)?;
                let rows = checked_mul2(*num_heads, *head_dim, "RopeHalfToInterleaved")?;
                out.insert(
                    entry.target_key.clone(),
                    (vec![rows as i64, *in_dim as i64], permuted),
                );
            }
            WeightTransform::TiedAlias { source_key } => {
                let (src_shape, src_data) = match source_tensors.get(source_key) {
                    Some(found) => found,
                    None => get_source_tensor(source_tensors, &entry.source_key)?,
                };
                validate_all_finite(source_key, src_data)?;
                let target_shape = if entry.target_shape.is_empty() {
                    src_shape.clone()
                } else {
                    entry.target_shape.clone()
                };
                validate_shape_numel(&entry.target_key, &target_shape, src_data.len())?;
                out.insert(entry.target_key.clone(), (target_shape, src_data.clone()));
            }
        }
    }

    Ok(out)
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn tied_or_identity(param: &ParamSpec) -> WeightTransform {
    if param.role == ParamRole::TiedAlias {
        if let Some(ref src) = param.tied_to {
            return WeightTransform::TiedAlias {
                source_key: src.clone(),
            };
        }
    }
    WeightTransform::Identity
}

fn format_hf_key(canonical: &str) -> String {
    if canonical.starts_with("model.")
        || canonical == "lm_head.weight"
        || canonical == "lm_head.bias"
    {
        canonical.to_owned()
    } else {
        format!("model.{canonical}")
    }
}

fn is_norm_param(model: &SynopCanonicalModel, param: &ParamSpec) -> bool {
    if !param.name.ends_with(".weight") {
        return false;
    }
    let module_path = &param.name[..param.name.len() - ".weight".len()];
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

fn is_embedding_param(model: &SynopCanonicalModel, param: &ParamSpec) -> bool {
    if !param.name.ends_with(".weight") {
        return false;
    }
    let module_path = &param.name[..param.name.len() - ".weight".len()];
    for layer in &model.layers {
        if layer.name == module_path {
            return matches!(layer.kind, LayerKind::Embedding { .. });
        }
    }
    let lower = module_path.to_ascii_lowercase();
    lower.contains("embed") || lower == "wte" || lower.ends_with(".wte")
}

fn format_flax_key(module_path: &str, leaf: &str, linen: bool) -> String {
    if linen {
        let slash_path = module_path.replace('.', "/");
        if slash_path.is_empty() {
            format!("params/{leaf}")
        } else {
            format!("params/{slash_path}/{leaf}")
        }
    } else if module_path.is_empty() {
        leaf.to_owned()
    } else {
        format!("{module_path}.{leaf}")
    }
}

fn map_flax_param(
    param: &ParamSpec,
    is_norm: bool,
    is_embed: bool,
    linen: bool,
) -> (String, Vec<i64>, WeightTransform) {
    let (module_path, leaf) = match param.name.rsplit_once('.') {
        Some((m, l)) => (m, l),
        None => ("", param.name.as_str()),
    };

    if param.role == ParamRole::TiedAlias {
        if let Some(ref src) = param.tied_to {
            let target_leaf = if leaf == "weight" { "kernel" } else { leaf };
            return (
                format_flax_key(module_path, target_leaf, linen),
                param.shape.clone(),
                WeightTransform::TiedAlias {
                    source_key: src.clone(),
                },
            );
        }
    }

    if is_norm && leaf == "weight" {
        return (
            format_flax_key(module_path, "scale", linen),
            param.shape.clone(),
            WeightTransform::Identity,
        );
    }

    if is_embed && leaf == "weight" {
        return (
            format_flax_key(module_path, "embedding", linen),
            param.shape.clone(),
            WeightTransform::Identity,
        );
    }

    if param.layout == TensorLayout::OutIn
        && param.shape.len() == 2
        && param.shape[0] >= 0
        && param.shape[1] >= 0
    {
        let rows = param.shape[0] as usize;
        let cols = param.shape[1] as usize;
        let target_leaf = if leaf == "weight" { "kernel" } else { leaf };
        return (
            format_flax_key(module_path, target_leaf, linen),
            vec![cols as i64, rows as i64],
            WeightTransform::Transpose2d { rows, cols },
        );
    }

    if param.layout == TensorLayout::Oihw
        && param.shape.len() == 4
        && param.shape[0] >= 0
        && param.shape[1] >= 0
        && param.shape[2] >= 0
        && param.shape[3] >= 0
    {
        let o = param.shape[0] as usize;
        let i = param.shape[1] as usize;
        let kh = param.shape[2] as usize;
        let kw = param.shape[3] as usize;
        let target_leaf = if leaf == "weight" { "kernel" } else { leaf };
        return (
            format_flax_key(module_path, target_leaf, linen),
            vec![kh as i64, kw as i64, i as i64, o as i64],
            WeightTransform::Transpose4dOihwToHwio { o, i, kh, kw },
        );
    }

    (
        format_flax_key(module_path, leaf, linen),
        param.shape.clone(),
        WeightTransform::Identity,
    )
}

pub(super) fn split_qkv_keys(spec: &str) -> (String, String, String) {
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    if parts.len() == 3 && !parts[0].is_empty() && !parts[1].is_empty() && !parts[2].is_empty() {
        return (
            parts[0].to_owned(),
            parts[1].to_owned(),
            parts[2].to_owned(),
        );
    }
    (format!("{spec}.q"), format!("{spec}.k"), format!("{spec}.v"))
}

fn get_source_tensor<'a>(
    map: &'a BTreeMap<String, (Vec<i64>, Vec<f32>)>,
    key: &str,
) -> TranslateResult<&'a (Vec<i64>, Vec<f32>)> {
    map.get(key).ok_or_else(|| {
        TranslateError::WeightMismatch(format!("missing source tensor `{key}` in remap input"))
    })
}

fn validate_all_finite(key: &str, data: &[f32]) -> TranslateResult<()> {
    for (idx, &v) in data.iter().enumerate() {
        if !v.is_finite() {
            return Err(TranslateError::WeightMismatch(format!(
                "non-finite value ({v}) detected in tensor `{key}` at flat index {idx}"
            )));
        }
    }
    Ok(())
}

fn validate_expected_shape(key: &str, actual: &[i64], expected: &[i64]) -> TranslateResult<()> {
    if !expected.is_empty() && actual != expected {
        return Err(TranslateError::WeightMismatch(format!(
            "shape mismatch for tensor `{key}`: expected {expected:?}, got {actual:?}"
        )));
    }
    Ok(())
}

fn validate_shape_numel(key: &str, shape: &[i64], len: usize) -> TranslateResult<()> {
    let mut prod = 1usize;
    for &d in shape {
        if d < 0 {
            return Err(TranslateError::InvalidArgument(format!(
                "negative dimension {d} in concrete tensor shape for `{key}`"
            )));
        }
        prod = prod.checked_mul(d as usize).ok_or_else(|| {
            TranslateError::InvalidArgument(format!(
                "shape product overflows usize for tensor `{key}`"
            ))
        })?;
    }
    if prod != len {
        return Err(TranslateError::WeightMismatch(format!(
            "tensor `{key}` numel mismatch: shape {shape:?} expects {prod} elements, got {len}"
        )));
    }
    Ok(())
}
