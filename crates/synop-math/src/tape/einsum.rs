//! Differentiable `Tape::einsum` backed by `synop_tensor::einsum` and `Tape::register_boundary`
//! (`OpRecord::CustomVjp`).
//!
//! Supports arbitrary multi-operand Einstein summation equations (`"ij,jk->ik"`, `"bhid,bhjd->bhij"`,
//! `"ij,jk,kl->il"`, `"ij->ji"`, `"i,j->ij"`, `"ij->i"`, `"ii->"`, `"...ij,...jk->...ik"`):
//! - Standard contractions run their VJP completely on-device via reverse `synop_tensor::einsum`.
//! - Summed-out axes (`"ij->i"`, `"ij->"`) and diagonal traces (`"ii->"`, `"ii->i"`) are
//!   reconstructed via exact broadcast / diagonal scatter.

use std::collections::BTreeSet;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_tensor::{EinsumSpec, Tensor as L2Tensor, einsum as l2_einsum};

use super::grad_store::{BoundaryVjpFn, TrackedTensor};
use super::Tape;

fn map_tensor_err(_err: synop_tensor::TensorError) -> ComputeError {
    ComputeError::InvalidArgument("Tape::einsum: synop-tensor einsum error")
}

/// Expands `base_grad` (with labels `present_labels`) into full `target_dims` (with labels `target_labels`),
/// handling both broadcast over summed-out axes and diagonal scatter for repeated subscripts.
fn expand_or_scatter_grad(
    ctx: &ComputeContext,
    base_grad: &DenseTensor,
    present_labels: &[char],
    target_labels: &[char],
    target_dims: &[usize],
) -> ComputeResult<DenseTensor> {
    let base_vals = base_grad.to_f32_vec(ctx)?;
    let target_numel: usize = target_dims.iter().product::<usize>().max(1);
    let mut out = vec![0.0_f32; target_numel];

    let rank = target_dims.len();
    let mut target_strides = vec![1usize; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        target_strides[d] = target_strides[d + 1] * target_dims[d + 1];
    }

    let p_rank = present_labels.len();
    let p_dims: Vec<usize> = (0..p_rank).map(|i| base_grad.dims()[i]).collect();
    let mut p_strides = vec![1usize; p_rank];
    for d in (0..p_rank.saturating_sub(1)).rev() {
        p_strides[d] = p_strides[d + 1] * p_dims[d + 1];
    }

    // For each target axis, find its index in `present_labels` (if present) and detect duplicates.
    let target_to_present: Vec<Option<usize>> = target_labels
        .iter()
        .map(|c| present_labels.iter().position(|p| p == c))
        .collect();

    // First occurrence of each char in `target_labels` (to enforce diagonal equality for repeated labels).
    let first_occ: Vec<usize> = target_labels
        .iter()
        .enumerate()
        .map(|(idx, c)| target_labels.iter().position(|t| t == c).unwrap_or(idx))
        .collect();

    let mut coords = vec![0usize; rank];
    for (flat, out_slot) in out.iter_mut().enumerate().take(target_numel) {
        let mut rem = flat;
        for d in 0..rank {
            coords[d] = rem / target_strides[d];
            rem %= target_strides[d];
        }
        // Check diagonal constraint: any repeated label must have equal coordinates.
        let mut diag_ok = true;
        for d in 0..rank {
            if coords[d] != coords[first_occ[d]] {
                diag_ok = false;
                break;
            }
        }
        if !diag_ok {
            continue;
        }
        // Map coordinates to `base_grad` flat index.
        let mut b_flat = 0usize;
        for d in 0..rank {
            if let Some(p_idx) = target_to_present[d] {
                b_flat += coords[d] * p_strides[p_idx];
            }
        }
        *out_slot = base_vals[b_flat];
    }

    let dims_i64: Vec<i64> = target_dims.iter().map(|&d| d as i64).collect();
    DenseTensor::from_f32_slice(ctx, &dims_i64, &out)
}

impl Tape {
    /// Differentiable Einstein summation recorded as a single `OpRecord::CustomVjp` boundary.
    ///
    /// Executes forward contraction via `synop_tensor::einsum` (CPU/CUDA, greedy planner)
    /// and automatically constructs exact reverse-mode VJPs for every input operand.
    pub fn einsum(
        &mut self,
        equation: &str,
        inputs: &[&TrackedTensor],
    ) -> ComputeResult<TrackedTensor> {
        if inputs.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "Tape::einsum: at least one operand required",
            ));
        }

        let ranks: Vec<usize> = inputs.iter().map(|t| t.data().rank()).collect();
        let spec = EinsumSpec::parse(equation, &ranks).map_err(map_tensor_err)?;

        let l2_inputs: Vec<L2Tensor> = inputs
            .iter()
            .map(|t| L2Tensor::from_dense(t.data().clone()))
            .collect();
        let l2_refs: Vec<&L2Tensor> = l2_inputs.iter().collect();
        let out_dense = l2_einsum(self.ctx(), equation, &l2_refs)
            .map_err(map_tensor_err)?
            .into_dense();

        let saved_inputs: Vec<DenseTensor> = inputs.iter().map(|t| t.data().clone()).collect();
        let saved_dims: Vec<Vec<usize>> = saved_inputs
            .iter()
            .map(|t| (0..t.rank()).map(|d| t.dims()[d]).collect())
            .collect();

        let vjp: BoundaryVjpFn = Box::new(move |ctx: &ComputeContext, grad_out: &DenseTensor| {
            let n = saved_inputs.len();
            let mut input_grads = Vec::with_capacity(n);

            for i in 0..n {
                let target_labels = &spec.inputs[i];
                let mut avail: BTreeSet<char> = spec.output.iter().copied().collect();
                for (j, lbls) in spec.inputs.iter().enumerate() {
                    if j != i {
                        avail.extend(lbls.iter().copied());
                    }
                }

                // Unique labels of operand `i` that appear in `grad_out` or other operands.
                let mut present_labels: Vec<char> = Vec::new();
                for &c in target_labels {
                    if avail.contains(&c) && !present_labels.contains(&c) {
                        present_labels.push(c);
                    }
                }

                let needs_expand = present_labels.len() != target_labels.len()
                    || present_labels.iter().zip(target_labels.iter()).any(|(a, b)| a != b);

                // Build reverse einsum: `(out, s_0, ..., s_{i-1}, s_{i+1}, ...) -> present_labels`
                let base_grad = if spec.output.is_empty() && n == 1 {
                    // Pure unary scalar reduction like "ii->" or "ij->": grad_out is scalar [1].
                    grad_out.clone()
                } else {
                    let mut lhs_parts: Vec<String> = Vec::with_capacity(n);
                    let mut op_tensors: Vec<L2Tensor> = Vec::with_capacity(n);

                    if !spec.output.is_empty() {
                        lhs_parts.push(spec.output.iter().collect());
                        op_tensors.push(L2Tensor::from_dense(grad_out.clone()));
                    }
                    for (j, t) in saved_inputs.iter().enumerate() {
                        if j != i {
                            lhs_parts.push(spec.inputs[j].iter().collect());
                            op_tensors.push(L2Tensor::from_dense(t.clone()));
                        }
                    }

                    let rhs: String = present_labels.iter().collect();
                    let bwd_eq = format!("{}->{rhs}", lhs_parts.join(","));
                    let op_refs: Vec<&L2Tensor> = op_tensors.iter().collect();
                    let contracted = l2_einsum(ctx, &bwd_eq, &op_refs)
                        .map_err(map_tensor_err)?
                        .into_dense();

                    if spec.output.is_empty() {
                        // Multiply by scalar grad_out when output was scalar (e.g. "i,i->" dot product)
                        let g0 = grad_out.to_f32_vec(ctx)?[0];
                        let scaled: Vec<f32> =
                            contracted.to_f32_vec(ctx)?.into_iter().map(|v| v * g0).collect();
                        let cdims: Vec<i64> =
                            (0..contracted.rank()).map(|d| contracted.dims()[d] as i64).collect();
                        DenseTensor::from_f32_slice(ctx, &cdims, &scaled)?
                    } else {
                        contracted
                    }
                };

                let g_i = if needs_expand {
                    expand_or_scatter_grad(
                        ctx,
                        &base_grad,
                        &present_labels,
                        target_labels,
                        &saved_dims[i],
                    )?
                } else {
                    base_grad
                };
                input_grads.push(g_i);
            }
            Ok(input_grads)
        });

        self.register_boundary(inputs, out_dense, "einsum", vjp)
    }
}

#[cfg(test)]
mod tests {
    use synop_compute::{ComputeContext, DenseTensor};

    use super::*;

    fn numerical_grad_check(
        ctx: &std::sync::Arc<ComputeContext>,
        eq: &str,
        shapes: &[&[i64]],
        datas: &[Vec<f32>],
        tol: f32,
    ) {
        let mut tape = Tape::new(std::sync::Arc::clone(ctx));
        let leaves: Vec<TrackedTensor> = shapes
            .iter()
            .zip(datas.iter())
            .map(|(s, d)| tape.leaf(DenseTensor::from_f32_slice(ctx, s, d).unwrap(), true))
            .collect();
        let refs: Vec<&TrackedTensor> = leaves.iter().collect();
        let y = tape.einsum(eq, &refs).unwrap();
        // L = sum(y * y) * 0.5 => dL/dy = y
        let y_vals = y.data().to_f32_vec(ctx).unwrap();
        let y_dims: Vec<i64> = (0..y.data().rank()).map(|d| y.data().dims()[d] as i64).collect();
        let grad_out = DenseTensor::from_f32_slice(ctx, &y_dims, &y_vals).unwrap();
        let grads = tape.into_backward(&y, grad_out).unwrap();

        let eps = 1e-3_f32;
        for op_idx in 0..datas.len() {
            let ana = grads.get(&leaves[op_idx]).unwrap().to_f32_vec(ctx).unwrap();
            for elem in 0..datas[op_idx].len() {
                let mut dp = datas.to_vec();
                let mut dm = datas.to_vec();
                dp[op_idx][elem] += eps;
                dm[op_idx][elem] -= eps;

                let eval_loss = |ds: &[Vec<f32>]| -> f32 {
                    let ts: Vec<L2Tensor> = shapes
                        .iter()
                        .zip(ds.iter())
                        .map(|(s, d)| {
                            L2Tensor::from_dense(DenseTensor::from_f32_slice(ctx, s, d).unwrap())
                        })
                        .collect();
                    let rs: Vec<&L2Tensor> = ts.iter().collect();
                    let out = l2_einsum(ctx, eq, &rs).unwrap().into_dense().to_f32_vec(ctx).unwrap();
                    0.5 * out.iter().map(|v| v * v).sum::<f32>()
                };
                let num = (eval_loss(&dp) - eval_loss(&dm)) / (2.0 * eps);
                assert!(
                    (ana[elem] - num).abs() < tol,
                    "einsum '{eq}' op {op_idx}[{elem}]: ana={} vs num={}",
                    ana[elem],
                    num
                );
            }
        }
    }

    #[test]
    fn tape_einsum_vjp_matches_finite_differences_across_patterns() {
        let ctx = ComputeContext::cpu(2).unwrap();

        // 1. Matmul: ij,jk->ik
        numerical_grad_check(
            &ctx,
            "ij,jk->ik",
            &[&[2, 3], &[3, 2]],
            &[
                vec![0.5, -1.0, 0.25, 1.5, 0.3, -0.7],
                vec![0.8, -0.4, 0.2, 1.1, -0.6, 0.9],
            ],
            1e-3,
        );

        // 2. Attention scores: bhid,bhjd->bhij
        numerical_grad_check(
            &ctx,
            "bhid,bhjd->bhij",
            &[&[1, 2, 2, 3], &[1, 2, 2, 3]],
            &[
                (0..12).map(|i| (i as f32) * 0.1 - 0.5).collect(),
                (0..12).map(|i| (i as f32) * -0.08 + 0.4).collect(),
            ],
            1e-3,
        );

        // 3. 3-tensor contraction: ij,jk,kl->il
        numerical_grad_check(
            &ctx,
            "ij,jk,kl->il",
            &[&[2, 2], &[2, 2], &[2, 2]],
            &[
                vec![0.4, -0.2, 0.7, 0.5],
                vec![0.3, 0.6, -0.5, 0.2],
                vec![-0.1, 0.8, 0.4, -0.3],
            ],
            1e-3,
        );

        // 4. Outer product: i,j->ij
        numerical_grad_check(&ctx, "i,j->ij", &[&[3], &[2]], &[vec![1.0, -2.0, 0.5], vec![0.4, -0.8]], 1e-3);

        // 5. Transpose: ij->ji
        numerical_grad_check(&ctx, "ij->ji", &[&[2, 3]], &[vec![0.1, 0.2, 0.3, -0.4, 0.5, -0.6]], 1e-3);

        // 6. Sum-out reduction: ij->i
        numerical_grad_check(&ctx, "ij->i", &[&[2, 3]], &[vec![0.5, -0.2, 0.8, -0.3, 0.4, 0.1]], 1e-3);

        // 7. Trace (repeated index + scalar output): ii->
        numerical_grad_check(&ctx, "ii->", &[&[3, 3]], &[vec![0.5, 0.1, -0.2, 0.3, -0.7, 0.4, 0.2, -0.1, 0.9]], 1e-3);

        // 8. Dot product (2-operand scalar output): i,i->
        numerical_grad_check(&ctx, "i,i->", &[&[3], &[3]], &[vec![0.5, -1.0, 0.3], vec![0.4, 0.2, -0.8]], 1e-3);
    }
}
