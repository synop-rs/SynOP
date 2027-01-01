use synop_compute::{
    BinaryBroadcastOp, ComputeResult, DenseTensor, InterpolateMode, LossReduction, PadMode,
    UnaryMathOp, binary_broadcast, cat_dim, cosine_embedding_loss_fwd_bwd,
    cross_entropy_ex_fwd_bwd, cumsum_dim, gather_dim, geglu, grouped_dropout, index_select,
    interpolate_2d, log_softmax, logsumexp_dim, margin_ranking_loss_fwd_bwd, masked_fill,
    max_min_dim, mean_dim, msa2_shared_kv_sparse_attn_fwd, nll_loss_fwd_bwd, pad_2d, permute_nd,
    prelu, scatter_add_dim, slice_dim, smooth_l1_loss_fwd_bwd, soft_target_cross_entropy_fwd_bwd,
    stack_dim, sum_dim, topk_dim,
    tril_triu, unary_math, var_dim, where_select,
};

use super::Tape;
use super::grad_store::{NodeId, OpRecord, TapeNode, TrackedTensor, tensor_dims_i64};

impl Tape {
    // ---- Priority 1: Universal PyTorch Tensor Core (Broadcast, Math, Reductions, Views & Indexing) ----

    pub fn binary_broadcast(
        &mut self,
        a: &TrackedTensor,
        b: &TrackedTensor,
        op: BinaryBroadcastOp,
    ) -> ComputeResult<TrackedTensor> {
        let out = binary_broadcast(&self.ctx, &a.data, &b.data, op)?;
        let req = a.requires_grad || b.requires_grad;
        let rec = if req {
            OpRecord::BinaryBroadcast {
                a: a.id,
                b: b.id,
                a_val: a.data.clone(),
                b_val: b.data.clone(),
                op,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn div(&mut self, a: &TrackedTensor, b: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.binary_broadcast(a, b, BinaryBroadcastOp::Div)
    }

    pub fn unary_math(
        &mut self,
        x: &TrackedTensor,
        op: UnaryMathOp,
    ) -> ComputeResult<TrackedTensor> {
        let out = unary_math(&self.ctx, &x.data, op)?;
        let rec = if x.requires_grad {
            OpRecord::UnaryMath {
                x: x.id,
                x_val: x.data.clone(),
                op,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn exp(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Exp) }
    pub fn log(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Log) }
    pub fn sqrt(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Sqrt) }
    pub fn rsqrt(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Rsqrt) }
    pub fn abs(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Abs) }
    pub fn neg(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Neg) }
    pub fn sin(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Sin) }
    pub fn cos(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Cos) }
    pub fn pow_scalar(&mut self, x: &TrackedTensor, p: f32) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::PowScalar(p)) }
    pub fn clamp(&mut self, x: &TrackedTensor, lo: f32, hi: f32) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Clamp(lo, hi)) }

    pub fn where_select(
        &mut self,
        mask: &DenseTensor,
        x: &TrackedTensor,
        y: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = where_select(&self.ctx, mask, &x.data, &y.data)?;
        let req = x.requires_grad || y.requires_grad;
        let rec = if req {
            OpRecord::WhereSelect {
                x: x.id,
                y: y.id,
                mask: mask.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn masked_fill(
        &mut self,
        x: &TrackedTensor,
        mask: &DenseTensor,
        value: f32,
    ) -> ComputeResult<TrackedTensor> {
        let out = masked_fill(&self.ctx, &x.data, mask, value)?;
        let rec = if x.requires_grad {
            OpRecord::MaskedFill {
                x: x.id,
                mask: mask.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn tril(&mut self, x: &TrackedTensor, diagonal: i32) -> ComputeResult<TrackedTensor> {
        let out = tril_triu(&self.ctx, &x.data, diagonal, false)?;
        let rec = if x.requires_grad {
            OpRecord::TrilTriu { x: x.id, diagonal, upper: false }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn triu(&mut self, x: &TrackedTensor, diagonal: i32) -> ComputeResult<TrackedTensor> {
        let out = tril_triu(&self.ctx, &x.data, diagonal, true)?;
        let rec = if x.requires_grad {
            OpRecord::TrilTriu { x: x.id, diagonal, upper: true }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn sum_dim(&mut self, x: &TrackedTensor, dim: usize, keepdim: bool) -> ComputeResult<TrackedTensor> {
        let out = sum_dim(&self.ctx, &x.data, dim, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::SumMeanDim { x: x.id, in_dims: tensor_dims_i64(&x.data), dim, is_mean: false }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn mean_dim(&mut self, x: &TrackedTensor, dim: usize, keepdim: bool) -> ComputeResult<TrackedTensor> {
        let out = mean_dim(&self.ctx, &x.data, dim, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::SumMeanDim { x: x.id, in_dims: tensor_dims_i64(&x.data), dim, is_mean: true }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn max_dim(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        keepdim: bool,
    ) -> ComputeResult<(TrackedTensor, DenseTensor)> {
        let (vals, indices) = max_min_dim(&self.ctx, &x.data, dim, true, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::MaxMinDim {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(vals, x.requires_grad, rec), indices))
    }

    pub fn min_dim(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        keepdim: bool,
    ) -> ComputeResult<(TrackedTensor, DenseTensor)> {
        let (vals, indices) = max_min_dim(&self.ctx, &x.data, dim, false, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::MaxMinDim {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(vals, x.requires_grad, rec), indices))
    }

    pub fn var_dim(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        unbiased: bool,
        keepdim: bool,
    ) -> ComputeResult<TrackedTensor> {
        let out = var_dim(&self.ctx, &x.data, dim, unbiased, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::VarDim { x: x.id, x_val: x.data.clone(), dim, unbiased }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn logsumexp_dim(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        keepdim: bool,
    ) -> ComputeResult<TrackedTensor> {
        let out = logsumexp_dim(&self.ctx, &x.data, dim, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::LogSumExpDim {
                x: x.id,
                x_val: x.data.clone(),
                lse_val: out.clone(),
                dim,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn cumsum_dim(&mut self, x: &TrackedTensor, dim: usize) -> ComputeResult<TrackedTensor> {
        let out = cumsum_dim(&self.ctx, &x.data, dim, false)?;
        let rec = if x.requires_grad {
            OpRecord::CumSumDim { x: x.id, dim }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn topk_dim(
        &mut self,
        x: &TrackedTensor,
        k: usize,
        dim: usize,
        largest: bool,
    ) -> ComputeResult<(TrackedTensor, DenseTensor)> {
        let (vals, indices) = topk_dim(&self.ctx, &x.data, k, dim, largest)?;
        let rec = if x.requires_grad {
            OpRecord::TopKDim {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(vals, x.requires_grad, rec), indices))
    }

    pub fn permute(&mut self, x: &TrackedTensor, perm: &[usize]) -> ComputeResult<TrackedTensor> {
        let out = permute_nd(&self.ctx, &x.data, perm)?;
        let mut inv = vec![0usize; perm.len()];
        for (i, &p) in perm.iter().enumerate() {
            inv[p] = i;
        }
        let rec = if x.requires_grad {
            OpRecord::PermuteNd { x: x.id, inv_perm: inv }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn cat(&mut self, tensors: &[&TrackedTensor], dim: usize) -> ComputeResult<TrackedTensor> {
        let raw: Vec<&DenseTensor> = tensors.iter().map(|t| &t.data).collect();
        let out = cat_dim(&self.ctx, &raw, dim)?;
        let req = tensors.iter().any(|t| t.requires_grad);
        let rec = if req {
            OpRecord::CatDim {
                inputs: tensors.iter().map(|t| (t.id, t.data.dims()[dim])).collect(),
                dim,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn stack(&mut self, tensors: &[&TrackedTensor], dim: usize) -> ComputeResult<TrackedTensor> {
        let raw: Vec<&DenseTensor> = tensors.iter().map(|t| &t.data).collect();
        let out = stack_dim(&self.ctx, &raw, dim)?;
        let req = tensors.iter().any(|t| t.requires_grad);
        let rec = if req {
            OpRecord::StackDim {
                inputs: tensors.iter().map(|t| t.id).collect(),
                orig_dims: tensor_dims_i64(&tensors[0].data),
                dim,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn slice(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        start: usize,
        end: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = slice_dim(&self.ctx, &x.data, dim, start, end)?;
        let rec = if x.requires_grad {
            OpRecord::SliceDim {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                start,
                end,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn gather(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        indices: &DenseTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = gather_dim(&self.ctx, &x.data, dim, indices)?;
        let rec = if x.requires_grad {
            OpRecord::GatherDim {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn scatter_add(
        &mut self,
        out_dims: &[i64],
        dim: usize,
        indices: &DenseTensor,
        src: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = scatter_add_dim(&self.ctx, out_dims, dim, indices, &src.data)?;
        let rec = if src.requires_grad {
            OpRecord::ScatterAddDim {
                src: src.id,
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, src.requires_grad, rec))
    }

    pub fn index_select(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        indices: &DenseTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = index_select(&self.ctx, &x.data, dim, indices)?;
        let rec = if x.requires_grad {
            OpRecord::IndexSelect {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    // ---- Priority 2: PReLU, LogSoftmax, GeGLU & Enhanced Losses ----

    pub fn prelu(&mut self, x: &TrackedTensor, w: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = prelu(&self.ctx, &x.data, &w.data)?;
        let req = x.requires_grad || w.requires_grad;
        let rec = if req {
            OpRecord::PReLU {
                x: x.id,
                w: w.id,
                x_val: x.data.clone(),
                w_val: w.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn log_softmax(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = log_softmax(&self.ctx, &x.data)?;
        let rec = if x.requires_grad {
            OpRecord::LogSoftmax {
                x: x.id,
                y_val: out.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn geglu(
        &mut self,
        gate: &TrackedTensor,
        up: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = geglu(&self.ctx, &gate.data, &up.data)?;
        let req = gate.requires_grad || up.requires_grad;
        let rec = if req {
            OpRecord::GeGlu {
                gate: gate.id,
                up: up.id,
                gate_val: gate.data.clone(),
                up_val: up.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn nll_loss(
        &mut self,
        log_probs: &TrackedTensor,
        targets: &DenseTensor,
        ignore_index: Option<u32>,
        reduction: LossReduction,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogp) = nll_loss_fwd_bwd(&self.ctx, &log_probs.data, targets, ignore_index, reduction)?;
        Ok((loss, self.push_scalar_loss(log_probs, dlogp)))
    }

    pub fn cross_entropy_loss_ex(
        &mut self,
        logits: &TrackedTensor,
        targets: &DenseTensor,
        ignore_index: Option<u32>,
        label_smoothing: f32,
        reduction: LossReduction,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogits) = cross_entropy_ex_fwd_bwd(
            &self.ctx,
            &logits.data,
            targets,
            ignore_index,
            label_smoothing,
            reduction,
        )?;
        Ok((loss, self.push_scalar_loss(logits, dlogits)))
    }

    /// Cancellation-free & collapse-free soft-target distillation cross-entropy
    /// (Barron et al., arXiv:2610.31642): tracks gradient w.r.t. `student_logits`.
    pub fn soft_target_cross_entropy_loss(
        &mut self,
        student_logits: &TrackedTensor,
        teacher_logits: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, d_student) =
            soft_target_cross_entropy_fwd_bwd(&self.ctx, &student_logits.data, teacher_logits)?;
        Ok((loss, self.push_scalar_loss(student_logits, d_student)))
    }

    pub fn smooth_l1_loss(
        &mut self,
        pred: &TrackedTensor,
        target: &DenseTensor,
        beta: f32,
        reduction: LossReduction,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dpred) = smooth_l1_loss_fwd_bwd(&self.ctx, &pred.data, target, beta, reduction)?;
        Ok((loss, self.push_scalar_loss(pred, dpred)))
    }

    pub fn cosine_embedding_loss(
        &mut self,
        x1: &TrackedTensor,
        x2: &TrackedTensor,
        y_sign: &DenseTensor,
        margin: f32,
        eps: f32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dx1, dx2) =
            cosine_embedding_loss_fwd_bwd(&self.ctx, &x1.data, &x2.data, y_sign, margin, eps)?;
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            requires_grad: x1.requires_grad || x2.requires_grad,
            op: OpRecord::PairLoss { x1: x1.id, x2: x2.id, dx1, dx2 },
        });
        Ok((loss, id))
    }

    pub fn margin_ranking_loss(
        &mut self,
        x1: &TrackedTensor,
        x2: &TrackedTensor,
        y_sign: &DenseTensor,
        margin: f32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dx1, dx2) =
            margin_ranking_loss_fwd_bwd(&self.ctx, &x1.data, &x2.data, y_sign, margin)?;
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            requires_grad: x1.requires_grad || x2.requires_grad,
            op: OpRecord::PairLoss { x1: x1.id, x2: x2.id, dx1, dx2 },
        });
        Ok((loss, id))
    }

    pub fn interpolate_2d(
        &mut self,
        x: &TrackedTensor,
        out_hw: [usize; 2],
        mode: InterpolateMode,
        align_corners: bool,
    ) -> ComputeResult<TrackedTensor> {
        let out = interpolate_2d(&self.ctx, &x.data, out_hw, mode, align_corners)?;
        let rec = if x.requires_grad {
            OpRecord::Interpolate2d {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                mode,
                align_corners,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn pad_2d(
        &mut self,
        x: &TrackedTensor,
        pad: [usize; 4],
        mode: PadMode,
    ) -> ComputeResult<TrackedTensor> {
        let out = pad_2d(&self.ctx, &x.data, pad, mode)?;
        let rec = if x.requires_grad {
            OpRecord::Pad2d {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                pad,
                mode,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn grouped_dropout(
        &mut self,
        x: &TrackedTensor,
        group_size: usize,
        p: f32,
        seed: u64,
    ) -> ComputeResult<TrackedTensor> {
        let out = grouped_dropout(&self.ctx, &x.data, group_size, p, seed)?;
        let rec = if x.requires_grad {
            OpRecord::GroupedDropout { x: x.id, group_size, p, seed }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    /// Differentiable MSA2 Shared-KV Rotary-Free-Value Sparse Attention (`OpCode 0x0207`),
    /// backed by device-resident GPU `msa2_shared_kv_sparse_attn_fwd` and `msa2_shared_kv_sparse_attn_bwd`
    /// (`dQ` + merged on-chip `dKVAccm`).
    pub fn msa2_sparse_attn(
        &mut self,
        q: &TrackedTensor,
        kv_shared: &TrackedTensor,
        topk_blocks: &DenseTensor,
        d_r: usize,
        block_tokens: usize,
    ) -> ComputeResult<TrackedTensor> {
        let (out, lse) = msa2_shared_kv_sparse_attn_fwd(
            &self.ctx,
            &q.data,
            &kv_shared.data,
            topk_blocks,
            d_r,
            block_tokens,
        )?;
        let req = q.requires_grad || kv_shared.requires_grad;
        let rec = if req {
            OpRecord::Msa2SparseAttn {
                q: q.id,
                kv_shared: kv_shared.id,
                q_val: q.data.clone(),
                kv_val: kv_shared.data.clone(),
                o_val: out.clone(),
                lse_val: lse,
                topk_blocks: topk_blocks.clone(),
                d_r,
                block_tokens,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }
}
