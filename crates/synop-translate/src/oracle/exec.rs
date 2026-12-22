use std::collections::BTreeMap;

use crate::ir::{
    GraphOp, LayerKind, LayerSpec, SynopCanonicalModel, TranslateError, TranslateResult,
};

use super::ops::{
    check_runtime_finite, eval_binary, eval_layernorm, eval_linear, eval_matmul, eval_reshape,
    eval_rmsnorm, eval_softmax, eval_transpose, gelu_tanh_f64, sigmoid_f64, silu_f64,
};

// ============================================================================
// Live Pure-Rust CPU Golden Oracle
// ============================================================================

#[derive(Debug, Clone)]
pub(super) struct RuntimeTensor {
    pub(super) data: Vec<f64>,
    pub(super) shape: Vec<usize>,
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

pub(super) fn execute_canonical_f64(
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

pub(super) fn fetch_param<'a>(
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
