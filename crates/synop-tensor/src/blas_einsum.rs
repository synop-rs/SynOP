//! Classes `099`–`100` — Full Einstein Summation (`einsum`), `ScaledBlas v2` (`scaled_mm`)
//! & MoE Variable-Length `grouped_mm` (CPU + NVIDIA RTX 6000 Ada GPU).

use std::collections::{BTreeMap, BTreeSet};

use synop_compute::{
    cat_dim, matmul_ex, matmul_typed, permute_nd, scale_inplace_f32, slice_dim, sum_dim,
    BackendRegistry, ComputeContext, DenseTensor,
};
use synop_dtype::{AccumulationPolicyTable, ScalarDType, StorageFormat};

use crate::meta::{Tensor, TensorError, TensorResult};

// ============================================================================
// Class 099: Full Einstein Summation (`einsum`) with Multi-Operand Contraction Planner
// ============================================================================

#[derive(Debug, Clone)]
pub struct EinsumSpec {
    pub inputs: Vec<Vec<char>>,
    pub output: Vec<char>,
}

impl EinsumSpec {
    /// Parses standard PyTorch/NumPy Einstein summation equations:
    /// - Explicit: `"ij,jk->ik"`, `"bhid,bhjd->bhij"`, `"ii->"`, `"ij->ji"`, `"...ij,...jk->...ik"`
    /// - Implicit (no `->`): outputs all non-repeated subscripts in lexicographical order.
    pub fn parse(equation: &str, operand_ranks: &[usize]) -> TensorResult<Self> {
        let cleaned: String = equation.chars().filter(|c| !c.is_whitespace()).collect();
        let (lhs_str, explicit_rhs) = match cleaned.split_once("->") {
            Some((l, r)) => (l, Some(r)),
            None => (cleaned.as_str(), None),
        };
        let raw_inputs: Vec<&str> = lhs_str.split(',').collect();
        if raw_inputs.len() != operand_ranks.len() {
            return Err(TensorError::InvalidArgumentDetail(format!(
                "einsum expects {} operands, got {}",
                raw_inputs.len(),
                operand_ranks.len()
            )));
        }

        // Determine ellipsis broadcast rank if `...` is present.
        let mut ellipsis_ndim = 0usize;
        for (spec, &rank) in raw_inputs.iter().zip(operand_ranks.iter()) {
            if let Some((pre, post)) = spec.split_once("...") {
                let explicit_count = pre.len() + post.len();
                if rank < explicit_count {
                    return Err(TensorError::ShapeMismatch(format!(
                        "einsum operand rank {rank} < explicit subscripts {explicit_count}"
                    )));
                }
                ellipsis_ndim = ellipsis_ndim.max(rank - explicit_count);
            } else if spec.len() != rank {
                return Err(TensorError::ShapeMismatch(format!(
                    "einsum subscript '{spec}' len {} != operand rank {rank}",
                    spec.len()
                )));
            }
        }
        // Synthetic unique batch chars for ellipsis dimensions (outside ASCII letters)
        let ellipsis_chars: Vec<char> = (0..ellipsis_ndim)
            .map(|i| {
                char::from_u32(0xE000 + i as u32).ok_or(TensorError::InvalidArgument(
                    "einsum ellipsis dimension count exceeds Unicode PUA range",
                ))
            })
            .collect::<TensorResult<Vec<_>>>()?;

        let expand = |s: &str, rank_opt: Option<usize>| -> TensorResult<Vec<char>> {
            if let Some((pre, post)) = s.split_once("...") {
                if post.contains("...") {
                    return Err(TensorError::InvalidArgument("duplicate '...' in einsum subscript"));
                }
                let need = match rank_opt {
                    Some(r) => r - pre.len() - post.len(),
                    None => ellipsis_ndim,
                };
                let mut v = Vec::with_capacity(pre.len() + need + post.len());
                v.extend(pre.chars());
                // Right-aligned ellipsis broadcast dims
                let start = ellipsis_ndim - need;
                v.extend_from_slice(&ellipsis_chars[start..]);
                v.extend(post.chars());
                Ok(v)
            } else {
                Ok(s.chars().collect())
            }
        };

        let mut inputs = Vec::with_capacity(raw_inputs.len());
        for (s, &r) in raw_inputs.iter().zip(operand_ranks.iter()) {
            inputs.push(expand(s, Some(r))?);
        }

        let output = if let Some(rhs) = explicit_rhs {
            expand(rhs, None)?
        } else {
            let mut counts: BTreeMap<char, usize> = BTreeMap::new();
            for inp in &inputs {
                for &c in inp {
                    *counts.entry(c).or_insert(0) += 1;
                }
            }
            let mut out = Vec::new();
            for &ec in &ellipsis_chars {
                if counts.contains_key(&ec) {
                    out.push(ec);
                }
            }
            for (c, cnt) in counts {
                if cnt == 1 && !ellipsis_chars.contains(&c) {
                    out.push(c);
                }
            }
            out
        };

        Ok(Self { inputs, output })
    }
}

/// Reduces repeated indices (diagonal extraction) and unreferenced indices (sum) on a single operand.
fn preprocess_unary(
    ctx: &ComputeContext,
    t: &DenseTensor,
    labels: &[char],
    keep_set: &BTreeSet<char>,
) -> TensorResult<(DenseTensor, Vec<char>)> {
    let mut cur = t.clone();
    let mut cur_labels: Vec<char> = labels.to_vec();

    // 1. Handle repeated labels (e.g., trace `"ii->"` or diag `"ii->i"`)
    loop {
        let mut dup_pair = None;
        for i in 0..cur_labels.len() {
            for j in (i + 1)..cur_labels.len() {
                if cur_labels[i] == cur_labels[j] {
                    dup_pair = Some((i, j));
                    break;
                }
            }
            if dup_pair.is_some() {
                break;
            }
        }
        let Some((i, j)) = dup_pair else { break };
        let dims: Vec<usize> = cur.dims()[..cur.rank()].to_vec();
        if dims[i] != dims[j] {
            return Err(TensorError::ShapeMismatch(format!(
                "einsum diagonal dims mismatch: {} != {}",
                dims[i], dims[j]
            )));
        }
        let dt = cur.dtype();
        let elem_bytes = dt.byte_size();
        let raw = cur.to_raw_bytes(ctx)?;
        let mut new_dims = Vec::with_capacity(dims.len() - 1);
        for (k, &d) in dims.iter().enumerate() {
            if k != j {
                new_dims.push(d);
            }
        }
        let out_numel: usize = new_dims.iter().product::<usize>().max(1);
        let mut strides = vec![1usize; dims.len()];
        for k in (0..dims.len().saturating_sub(1)).rev() {
            strides[k] = strides[k + 1] * dims[k + 1];
        }
        let mut new_strides = vec![1usize; new_dims.len()];
        for k in (0..new_dims.len().saturating_sub(1)).rev() {
            new_strides[k] = new_strides[k + 1] * new_dims[k + 1];
        }
        let mut out_bytes = vec![0u8; out_numel * elem_bytes];
        for flat in 0..out_numel {
            let mut rem = flat;
            let mut src_flat = 0usize;
            let mut diag_coord = 0usize;
            let mut nd_idx = 0usize;
            for k in 0..dims.len() {
                if k == j {
                    src_flat += diag_coord * strides[j];
                } else {
                    let coord = rem / new_strides[nd_idx];
                    rem %= new_strides[nd_idx];
                    if k == i {
                        diag_coord = coord;
                    }
                    src_flat += coord * strides[k];
                    nd_idx += 1;
                }
            }
            out_bytes[flat * elem_bytes..(flat + 1) * elem_bytes]
                .copy_from_slice(&raw[src_flat * elem_bytes..(src_flat + 1) * elem_bytes]);
        }
        let new_dims_i64: Vec<i64> = if new_dims.is_empty() {
            vec![1]
        } else {
            new_dims.iter().map(|&d| d as i64).collect()
        };
        cur = DenseTensor::from_raw_bytes(ctx, &new_dims_i64, StorageFormat::Dense(dt), &out_bytes)?;
        cur_labels.remove(j);
    }

    // 2. Sum out any indices not in `keep_set` (preserving F64 precision!)
    let mut idx = 0usize;
    while idx < cur_labels.len() {
        if !keep_set.contains(&cur_labels[idx]) {
            let dt = cur.dtype();
            if cur_labels.len() == 1 {
                if dt == ScalarDType::F64 {
                    let raw = cur.to_raw_bytes(ctx)?;
                    let s: f64 = raw
                        .chunks_exact(8)
                        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                        .sum();
                    cur = DenseTensor::from_raw_bytes(
                        ctx,
                        &[1],
                        StorageFormat::Dense(ScalarDType::F64),
                        &s.to_le_bytes(),
                    )?;
                } else {
                    cur = sum_dim(ctx, &cur, 0, true)?;
                }
                cur_labels.clear();
                break;
            } else if dt == ScalarDType::F64 {
                let backend = BackendRegistry::global().get(ctx.device_kind())?;
                cur = backend.reduce_axis_typed(ctx, &cur, idx, false, false)?;
                cur_labels.remove(idx);
            } else {
                cur = sum_dim(ctx, &cur, idx, false)?;
                cur_labels.remove(idx);
            }
        } else {
            idx += 1;
        }
    }
    Ok((cur, cur_labels))
}

/// Binary contraction lowered directly to `permute_nd` + `reshape` + hardware `matmul_ex` (cuBLASLt on GPU / AVX2 on CPU)!
fn contract_pair(
    ctx: &ComputeContext,
    a: &DenseTensor,
    la: &[char],
    b: &DenseTensor,
    lb: &[char],
    needed_after: &BTreeSet<char>,
) -> TensorResult<(DenseTensor, Vec<char>)> {
    let set_a: BTreeSet<char> = la.iter().copied().collect();
    let set_b: BTreeSet<char> = lb.iter().copied().collect();

    let mut batch_chars = Vec::new();
    let mut contract_chars = Vec::new();
    let mut free_a = Vec::new();
    let mut free_b = Vec::new();

    for &c in la {
        if set_b.contains(&c) {
            if needed_after.contains(&c) {
                batch_chars.push(c);
            } else {
                contract_chars.push(c);
            }
        } else {
            free_a.push(c);
        }
    }
    for &c in lb {
        if !set_a.contains(&c) {
            free_b.push(c);
        }
    }

    let dim_of = |t: &DenseTensor, labels: &[char], c: char| -> TensorResult<usize> {
        let pos = labels
            .iter()
            .position(|&x| x == c)
            .ok_or(TensorError::InvalidArgument("einsum subscript label missing from operand"))?;
        Ok(t.dims()[pos])
    };

    // Validate shared dim sizes
    for &c in batch_chars.iter().chain(contract_chars.iter()) {
        let da = dim_of(a, la, c)?;
        let db = dim_of(b, lb, c)?;
        if da != db {
            return Err(TensorError::ShapeMismatch(format!(
                "einsum dim mismatch on '{c}': {da} != {db}"
            )));
        }
    }

    let is_f64 = a.dtype() == ScalarDType::F64 || b.dtype() == ScalarDType::F64;

    // Fast-path A: avoid `permute_nd` if A is already `[batch..., free_a..., contract...]`
    // OR (for non-F64 `matmul_ex`) `[batch..., contract..., free_a...]` via `transpose_a = true`!
    let order_a: Vec<char> = batch_chars
        .iter()
        .chain(free_a.iter())
        .chain(contract_chars.iter())
        .copied()
        .collect();
    let order_a_t: Vec<char> = batch_chars
        .iter()
        .chain(contract_chars.iter())
        .chain(free_a.iter())
        .copied()
        .collect();
    let (a_perm, transpose_a) = if la.is_empty() || la == order_a.as_slice() {
        (a.clone(), false)
    } else if !is_f64 && !free_a.is_empty() && !contract_chars.is_empty() && la == order_a_t.as_slice() {
        (a.clone(), true)
    } else {
        let perm_a: Vec<usize> = order_a
            .iter()
            .map(|c| {
                la.iter()
                    .position(|x| x == c)
                    .ok_or(TensorError::InvalidArgument("einsum subscript missing from operand A"))
            })
            .collect::<TensorResult<Vec<_>>>()?;
        (permute_nd(ctx, a, &perm_a)?, false)
    };

    // Fast-path B: avoid `permute_nd` if B is already `[batch..., contract..., free_b...]`
    // OR `[batch..., free_b..., contract...]` via `transpose_b = true`!
    let order_b: Vec<char> = batch_chars
        .iter()
        .chain(contract_chars.iter())
        .chain(free_b.iter())
        .copied()
        .collect();
    let order_b_t: Vec<char> = batch_chars
        .iter()
        .chain(free_b.iter())
        .chain(contract_chars.iter())
        .copied()
        .collect();
    let (b_perm, transpose_b) = if lb.is_empty() || lb == order_b.as_slice() {
        (b.clone(), false)
    } else if !free_b.is_empty() && !contract_chars.is_empty() && lb == order_b_t.as_slice() {
        (b.clone(), true)
    } else {
        let perm_b: Vec<usize> = order_b
            .iter()
            .map(|c| {
                lb.iter()
                    .position(|x| x == c)
                    .ok_or(TensorError::InvalidArgument("einsum subscript missing from operand B"))
            })
            .collect::<TensorResult<Vec<_>>>()?;
        (permute_nd(ctx, b, &perm_b)?, false)
    };

    let b_size: usize = batch_chars
        .iter()
        .try_fold(1usize, |acc, &c| Ok::<usize, TensorError>(acc * dim_of(a, la, c)?))?
        .max(1);
    let m_size: usize = free_a
        .iter()
        .try_fold(1usize, |acc, &c| Ok::<usize, TensorError>(acc * dim_of(a, la, c)?))?
        .max(1);
    let k_size: usize = contract_chars
        .iter()
        .try_fold(1usize, |acc, &c| Ok::<usize, TensorError>(acc * dim_of(a, la, c)?))?
        .max(1);
    let n_size: usize = free_b
        .iter()
        .try_fold(1usize, |acc, &c| Ok::<usize, TensorError>(acc * dim_of(b, lb, c)?))?
        .max(1);

    let (a_r0, a_r1) = if transpose_a { (k_size as i64, m_size as i64) } else { (m_size as i64, k_size as i64) };
    let (b_r0, b_r1) = if transpose_b { (n_size as i64, k_size as i64) } else { (k_size as i64, n_size as i64) };

    // Execute via real 3D BMM or 2D GEMM (preserving full F64 precision via `matmul_typed`!).
    let prod = if b_size == 1 {
        let a2 = a_perm.reshape(&[a_r0, a_r1])?;
        let b2 = b_perm.reshape(&[b_r0, b_r1])?;
        if is_f64 {
            matmul_typed(ctx, &a2, &b2, transpose_b)?
        } else {
            matmul_ex(ctx, &a2, &b2, transpose_a, transpose_b)?
        }
    } else if is_f64 {
        // Batched F64 contraction slice-by-slice via exact F64 `matmul_typed`
        let a3 = a_perm.reshape(&[b_size as i64, a_r0, a_r1])?;
        let b3 = b_perm.reshape(&[b_size as i64, b_r0, b_r1])?;
        let mut slices = Vec::with_capacity(b_size);
        for bi in 0..b_size {
            let as_ = slice_dim(ctx, &a3, 0, bi, bi + 1)?.reshape(&[a_r0, a_r1])?;
            let bs_ = slice_dim(ctx, &b3, 0, bi, bi + 1)?.reshape(&[b_r0, b_r1])?;
            slices.push(matmul_typed(ctx, &as_, &bs_, transpose_b)?.reshape(&[1, m_size as i64, n_size as i64])?);
        }
        let refs: Vec<&DenseTensor> = slices.iter().collect();
        cat_dim(ctx, &refs, 0)?
    } else {
        let a3 = a_perm.reshape(&[b_size as i64, a_r0, a_r1])?;
        let b3 = b_perm.reshape(&[b_size as i64, b_r0, b_r1])?;
        matmul_ex(ctx, &a3, &b3, transpose_a, transpose_b)?
    };

    let out_labels: Vec<char> = batch_chars
        .iter()
        .chain(free_a.iter())
        .chain(free_b.iter())
        .copied()
        .collect();
    let out_shape: Vec<i64> = if out_labels.is_empty() {
        vec![1]
    } else {
        batch_chars
            .iter()
            .map(|&c| dim_of(a, la, c).map(|d| d as i64))
            .chain(free_a.iter().map(|&c| dim_of(a, la, c).map(|d| d as i64)))
            .chain(free_b.iter().map(|&c| dim_of(b, lb, c).map(|d| d as i64)))
            .collect::<TensorResult<Vec<i64>>>()?
    };
    let reshaped = prod.reshape(&out_shape)?;
    Ok((reshaped, out_labels))
}

/// Evaluates arbitrary Einstein summation equations on CPU or NVIDIA RTX 6000 Ada GPU
/// using greedy minimum-intermediate contraction ordering and hardware GEMM/BMM lowering.
pub fn einsum(ctx: &ComputeContext, equation: &str, operands: &[&Tensor]) -> TensorResult<Tensor> {
    if operands.is_empty() {
        return Err(TensorError::InvalidArgument("einsum requires >= 1 operand"));
    }
    let ranks: Vec<usize> = operands.iter().map(|t| t.rank()).collect();
    let spec = EinsumSpec::parse(equation, &ranks)?;

    // Build initial active tensors after unary diag/sum preprocessing.
    let mut active: Vec<(DenseTensor, Vec<char>)> = Vec::with_capacity(operands.len());
    for (i, op) in operands.iter().enumerate() {
        let mut keep: BTreeSet<char> = spec.output.iter().copied().collect();
        for (j, other_labels) in spec.inputs.iter().enumerate() {
            if j != i {
                for &c in other_labels {
                    keep.insert(c);
                }
            }
        }
        let (t, lbls) = preprocess_unary(ctx, op.as_dense(), &spec.inputs[i], &keep)?;
        active.push((t, lbls));
    }

    // Greedy contraction loop: pick pair minimizing resulting intermediate tensor size!
    while active.len() > 1 {
        let mut best_pair = (0usize, 1usize);
        let mut best_cost = usize::MAX;
        for i in 0..active.len() {
            for j in (i + 1)..active.len() {
                let mut needed: BTreeSet<char> = spec.output.iter().copied().collect();
                for (k, (_, lk)) in active.iter().enumerate() {
                    if k != i && k != j {
                        needed.extend(lk.iter().copied());
                    }
                }
                let mut out_set: BTreeSet<char> = BTreeSet::new();
                for &c in active[i].1.iter().chain(active[j].1.iter()) {
                    if needed.contains(&c) {
                        out_set.insert(c);
                    }
                }
                let mut size = 1usize;
                for &c in &out_set {
                    if let Some(pos) = active[i].1.iter().position(|&x| x == c) {
                        size = size.saturating_mul(active[i].0.dims()[pos]);
                    } else if let Some(pos) = active[j].1.iter().position(|&x| x == c) {
                        size = size.saturating_mul(active[j].0.dims()[pos]);
                    }
                }
                if size < best_cost {
                    best_cost = size;
                    best_pair = (i, j);
                }
            }
        }
        let (i, j) = best_pair;
        let (tb, lb) = active.remove(j);
        let (ta, la) = active.remove(i);
        let mut needed: BTreeSet<char> = spec.output.iter().copied().collect();
        for (_, lk) in &active {
            needed.extend(lk.iter().copied());
        }
        let (res, res_lbls) = contract_pair(ctx, &ta, &la, &tb, &lb, &needed)?;
        active.push((res, res_lbls));
    }

    let (mut final_t, final_lbls) = active
        .pop()
        .ok_or(TensorError::InvalidArgument("einsum contraction produced no output tensor"))?;
    if spec.output.is_empty() {
        return Ok(Tensor::from_dense(final_t));
    }
    if final_lbls != spec.output {
        let perm: Vec<usize> = spec
            .output
            .iter()
            .map(|c| {
                final_lbls
                    .iter()
                    .position(|x| x == c)
                    .ok_or_else(|| TensorError::InvalidArgumentDetail(format!("missing output subscript '{c}'")))
            })
            .collect::<TensorResult<Vec<_>>>()?;
        final_t = permute_nd(ctx, &final_t, &perm)?;
    }
    Ok(Tensor::from_dense(final_t))
}

// ============================================================================
// Class 100: ScaledBlas v2 (`scaled_mm`) & MoE Variable-Length `grouped_mm`
// ============================================================================

/// ScaledBlas v2 (`torch._scaled_mm` parity): computes `(a * scale_a) @ (b * scale_b)` honoring
/// Layer 0 [`AccumulationPolicyTable::default_gemm_accum`] (`F64` inputs preserve full FP64 precision;
/// FP8/BF16/F16 accumulate safely in `F32`) and casts to `out_dtype`.
pub fn scaled_mm(
    ctx: &ComputeContext,
    a: &Tensor,
    b: &Tensor,
    scale_a: f32,
    scale_b: f32,
    out_dtype: ScalarDType,
) -> TensorResult<Tensor> {
    if a.rank() != 2 || b.rank() != 2 {
        return Err(TensorError::InvalidArgument("scaled_mm requires 2D matrices"));
    }
    let backend = BackendRegistry::global().get(ctx.device_kind())?;
    let accum_a = AccumulationPolicyTable::default_gemm_accum(a.dtype());
    let accum_b = AccumulationPolicyTable::default_gemm_accum(b.dtype());
    let use_f64 = accum_a == ScalarDType::F64 || accum_b == ScalarDType::F64;

    if use_f64 {
        let a_f64 = if a.dtype() == ScalarDType::F64 {
            a.as_dense().clone()
        } else {
            backend.cast_dense(ctx, a.as_dense(), ScalarDType::F64)?
        };
        let b_f64 = if b.dtype() == ScalarDType::F64 {
            b.as_dense().clone()
        } else {
            backend.cast_dense(ctx, b.as_dense(), ScalarDType::F64)?
        };
        let mut out = matmul_typed(ctx, &a_f64, &b_f64, false)?;
        let combined_scale = (scale_a as f64) * (scale_b as f64);
        if (combined_scale - 1.0).abs() > 1e-12 {
            let vals: Vec<f64> = Tensor::from_dense(out.clone())
                .to_f64_vec(ctx)?
                .into_iter()
                .map(|v| v * combined_scale)
                .collect();
            let shp: Vec<i64> = out.dims()[..out.rank()].iter().map(|&d| d as i64).collect();
            out = Tensor::from_f64(ctx, &shp, &vals)?.into_dense();
        }
        if out_dtype != ScalarDType::F64 {
            out = backend.cast_dense(ctx, &out, out_dtype)?;
        }
        return Ok(Tensor::from_dense(out));
    }

    let a_f32 = if a.dtype() == ScalarDType::F32 {
        a.as_dense().clone()
    } else {
        backend.cast_dense(ctx, a.as_dense(), ScalarDType::F32)?
    };
    let b_f32 = if b.dtype() == ScalarDType::F32 {
        b.as_dense().clone()
    } else {
        backend.cast_dense(ctx, b.as_dense(), ScalarDType::F32)?
    };
    let mut out = matmul_ex(ctx, &a_f32, &b_f32, false, false)?;
    let combined_scale = scale_a * scale_b;
    if (combined_scale - 1.0).abs() > 1e-7 {
        scale_inplace_f32(ctx, &mut out, combined_scale)?;
    }
    if out_dtype != ScalarDType::F32 {
        out = backend.cast_dense(ctx, &out, out_dtype)?;
    }
    Ok(Tensor::from_dense(out))
}

/// MoE Variable-Length Grouped GEMM (`torch._grouped_mm` parity):
/// Supports `F32` (fast path) AND general `ScalarDType` (`F64`, `BF16`, `F16`, etc.) via Layer 1 `matmul_typed`!
pub fn grouped_mm(
    ctx: &ComputeContext,
    x_packed: &Tensor,
    expert_weights: &[&Tensor],
    group_ends: &[usize],
    transpose_w: bool,
) -> TensorResult<Tensor> {
    if x_packed.rank() != 2 {
        return Err(TensorError::InvalidArgument("grouped_mm x_packed must be 2D [total_tokens, K]"));
    }
    if expert_weights.len() != group_ends.len() || expert_weights.is_empty() {
        return Err(TensorError::InvalidArgument(
            "grouped_mm expert_weights.len() must match group_ends.len() (> 0)",
        ));
    }
    let total_tokens = x_packed.shape()[0];
    let k_dim = x_packed.shape()[1];
    let last_end = group_ends
        .last()
        .copied()
        .ok_or(TensorError::InvalidArgument("grouped_mm group_ends must be non-empty"))?;
    if last_end != total_tokens {
        return Err(TensorError::ShapeMismatch(format!(
            "grouped_mm last offset {last_end} != total_tokens {total_tokens}"
        )));
    }

    let is_f32_fast = x_packed.storage_format() == StorageFormat::Dense(ScalarDType::F32)
        && expert_weights
            .iter()
            .all(|w| w.storage_format() == StorageFormat::Dense(ScalarDType::F32));

    if is_f32_fast {
        let mut chunks = Vec::new();
        let mut prev = 0usize;
        for (e, &end) in group_ends.iter().enumerate() {
            if end < prev {
                return Err(TensorError::InvalidArgument("grouped_mm group_ends must be non-decreasing"));
            }
            if end == prev {
                continue;
            }
            let x_slice = slice_dim(ctx, x_packed.as_dense(), 0, prev, end)?;
            let y_slice = matmul_ex(ctx, &x_slice, expert_weights[e].as_dense(), false, transpose_w)?;
            chunks.push(y_slice);
            prev = end;
        }
        if chunks.is_empty() {
            let out_n = if transpose_w {
                expert_weights[0].shape()[0]
            } else {
                expert_weights[0].shape()[1]
            };
            return Tensor::zeros(ctx, &[0, out_n as i64], x_packed.dtype());
        }
        if chunks.len() == 1 {
            if let Some(only) = chunks.pop() {
                return Ok(Tensor::from_dense(only));
            }
        }
        let refs: Vec<&DenseTensor> = chunks.iter().collect();
        return Ok(Tensor::from_dense(cat_dim(ctx, &refs, 0)?));
    }

    // DType-exact generic path (F64, BF16, F16, I64, etc.) via Layer 1 `matmul_typed`!
    let x_dt = x_packed.dtype();
    let esz = x_dt.byte_size();
    let x_raw = x_packed.as_dense().to_raw_bytes(ctx)?;
    let out_n = if transpose_w {
        expert_weights[0].shape()[0]
    } else {
        expert_weights[0].shape()[1]
    };
    let mut out_bytes = Vec::new();
    let mut out_dt = x_dt;
    let mut prev = 0usize;
    for (e, &end) in group_ends.iter().enumerate() {
        if end < prev {
            return Err(TensorError::InvalidArgument("grouped_mm group_ends must be non-decreasing"));
        }
        if end == prev {
            continue;
        }
        let rows = end - prev;
        let row_bytes = k_dim * esz;
        let x_slice = DenseTensor::from_raw_bytes(
            ctx,
            &[rows as i64, k_dim as i64],
            StorageFormat::Dense(x_dt),
            &x_raw[prev * row_bytes..end * row_bytes],
        )?;
        let y_slice = matmul_typed(ctx, &x_slice, expert_weights[e].as_dense(), transpose_w)?;
        out_dt = y_slice.dtype();
        out_bytes.extend_from_slice(&y_slice.to_raw_bytes(ctx)?);
        prev = end;
    }
    if total_tokens == 0 {
        return Tensor::zeros(ctx, &[0, out_n as i64], out_dt);
    }
    Ok(Tensor::from_dense(DenseTensor::from_raw_bytes(
        ctx,
        &[total_tokens as i64, out_n as i64],
        StorageFormat::Dense(out_dt),
        &out_bytes,
    )?))
}
