use std::collections::BTreeMap;

use crate::ir::{TranslateError, TranslateResult};

use super::exec::{fetch_param, RuntimeTensor};

pub(super) fn eval_linear(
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

pub(super) fn eval_rmsnorm(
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

pub(super) fn eval_layernorm(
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

pub(super) fn eval_binary(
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

pub(super) fn eval_softmax(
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

pub(super) fn eval_matmul(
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

pub(super) fn eval_reshape(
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

pub(super) fn eval_transpose(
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
pub(super) fn sigmoid_f64(x: f64) -> f64 {
    if x.total_cmp(&0.0).is_ge() {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub(super) fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline]
pub(super) fn gelu_tanh_f64(x: f64) -> f64 {
    // Hendrycks & Gimpel tanh GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const SQRT_2_OVER_PI: f64 = 0.7978845608028654;
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

pub(super) fn check_runtime_finite(label: &str, data: &[f64]) -> TranslateResult<()> {
    for (idx, &v) in data.iter().enumerate() {
        if !v.is_finite() {
            return Err(TranslateError::ExecutionError(format!(
                "non-finite activation ({v}) produced by `{label}` at index {idx}"
            )));
        }
    }
    Ok(())
}
