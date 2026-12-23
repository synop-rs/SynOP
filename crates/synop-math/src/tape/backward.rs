use synop_compute::{
    ComputeError, ComputeResult, DenseTensor, activation_bwd, adaptive_avg_pool2d_bwd, add,
    aelif_step_bwd, avg_pool2d_bwd, batchnorm2d_bwd, bias_bwd, cast_bf16_to_f32, cast_f32_to_bf16,
    conv1d_bwd, conv2d_bwd, dropout, embedding_bwd, gcn_aggregate_bwd, groupnorm_bwd,
    layernorm_bwd, lif_step_bwd, matmul_ex, max_pool2d_bwd, mul, rmsnorm_bwd, rope_bwd,
    scale_inplace_f32, sdpa_bwd, softmax_bwd, sub, swiglu_bwd, transpose_12, zero_f32,
};
use synop_dtype::ScalarDType;
use synop_opschema::PrecisionPolicy;

use super::Tape;
use super::grad_store::{GradStore, NodeId, OpRecord, TrackedTensor, tensor_dims_i64};

impl Tape {
    /// Runs reverse-mode automatic differentiation starting from any scalar loss node
    /// (`CrossEntropy`, `MSE`, `L1`, `Huber`, `BCEWithLogits`, `KLDiv`, `CTC`, `TripletMargin`).
    ///
    /// NumericFirewall: rejects non-finite initial loss gradients (NaN/Inf) before sweeping the tape.
    pub fn backward_from_loss(&self, loss_id: NodeId) -> ComputeResult<GradStore> {
        if loss_id.0 >= self.nodes.len() {
            return Err(ComputeError::InvalidArgument(
                "Tape::backward_from_loss: loss_id out of bounds",
            ));
        }
        let mut store = GradStore {
            grads: vec![None; self.nodes.len()],
        };
        match &self.nodes[loss_id.0].op {
            OpRecord::CrossEntropy { logits, dlogits } => {
                Self::validate_host_f32_finite(
                    dlogits,
                    "Tape::backward_from_loss: non-finite loss gradient (NaN/Inf)",
                )?;
                if self.nodes[logits.0].requires_grad {
                    store.accumulate(&self.ctx, *logits, dlogits.clone())?;
                }
            }
            OpRecord::TripletLoss { a, p, n, da, dp, dn } => {
                Self::validate_host_f32_finite(
                    da,
                    "Tape::backward_from_loss: non-finite triplet anchor gradient (NaN/Inf)",
                )?;
                Self::validate_host_f32_finite(
                    dp,
                    "Tape::backward_from_loss: non-finite triplet positive gradient (NaN/Inf)",
                )?;
                Self::validate_host_f32_finite(
                    dn,
                    "Tape::backward_from_loss: non-finite triplet negative gradient (NaN/Inf)",
                )?;
                if self.nodes[a.0].requires_grad {
                    store.accumulate(&self.ctx, *a, da.clone())?;
                }
                if self.nodes[p.0].requires_grad {
                    store.accumulate(&self.ctx, *p, dp.clone())?;
                }
                if self.nodes[n.0].requires_grad {
                    store.accumulate(&self.ctx, *n, dn.clone())?;
                }
            }
            OpRecord::PairLoss { x1, x2, dx1, dx2 } => {
                Self::validate_host_f32_finite(
                    dx1,
                    "Tape::backward_from_loss: non-finite pair loss x1 gradient (NaN/Inf)",
                )?;
                Self::validate_host_f32_finite(
                    dx2,
                    "Tape::backward_from_loss: non-finite pair loss x2 gradient (NaN/Inf)",
                )?;
                if self.nodes[x1.0].requires_grad {
                    store.accumulate(&self.ctx, *x1, dx1.clone())?;
                }
                if self.nodes[x2.0].requires_grad {
                    store.accumulate(&self.ctx, *x2, dx2.clone())?;
                }
            }
            _ => {}
        }
        self.sweep_reverse(loss_id.0.saturating_sub(1), &mut store)?;
        Ok(store)
    }

    /// Consuming reverse-mode autodiff from a scalar loss node.
    ///
    /// Unlike [`Self::backward_from_loss`], this consumes the `Tape` and releases each node's
    /// saved forward activations and intermediate gradients **immediately** as the reverse sweep
    /// finishes that node (matching PyTorch's per-node mid-backward memory release).
    pub fn into_backward_from_loss(mut self, loss_id: NodeId) -> ComputeResult<GradStore> {
        if loss_id.0 >= self.nodes.len() {
            return Err(ComputeError::InvalidArgument(
                "Tape::into_backward_from_loss: loss_id out of bounds",
            ));
        }
        let mut store = GradStore {
            grads: vec![None; self.nodes.len()],
        };
        let loss_op = std::mem::replace(&mut self.nodes[loss_id.0].op, OpRecord::Leaf);
        match &loss_op {
            OpRecord::CrossEntropy { logits, dlogits } => {
                Self::validate_host_f32_finite(
                    dlogits,
                    "Tape::into_backward_from_loss: non-finite loss gradient (NaN/Inf)",
                )?;
                if self.nodes[logits.0].requires_grad {
                    store.accumulate(&self.ctx, *logits, dlogits.clone())?;
                }
            }
            OpRecord::TripletLoss { a, p, n, da, dp, dn } => {
                Self::validate_host_f32_finite(
                    da,
                    "Tape::into_backward_from_loss: non-finite triplet anchor gradient (NaN/Inf)",
                )?;
                Self::validate_host_f32_finite(
                    dp,
                    "Tape::into_backward_from_loss: non-finite triplet positive gradient (NaN/Inf)",
                )?;
                Self::validate_host_f32_finite(
                    dn,
                    "Tape::into_backward_from_loss: non-finite triplet negative gradient (NaN/Inf)",
                )?;
                if self.nodes[a.0].requires_grad {
                    store.accumulate(&self.ctx, *a, da.clone())?;
                }
                if self.nodes[p.0].requires_grad {
                    store.accumulate(&self.ctx, *p, dp.clone())?;
                }
                if self.nodes[n.0].requires_grad {
                    store.accumulate(&self.ctx, *n, dn.clone())?;
                }
            }
            OpRecord::PairLoss { x1, x2, dx1, dx2 } => {
                Self::validate_host_f32_finite(
                    dx1,
                    "Tape::into_backward_from_loss: non-finite pair loss x1 gradient (NaN/Inf)",
                )?;
                Self::validate_host_f32_finite(
                    dx2,
                    "Tape::into_backward_from_loss: non-finite pair loss x2 gradient (NaN/Inf)",
                )?;
                if self.nodes[x1.0].requires_grad {
                    store.accumulate(&self.ctx, *x1, dx1.clone())?;
                }
                if self.nodes[x2.0].requires_grad {
                    store.accumulate(&self.ctx, *x2, dx2.clone())?;
                }
            }
            _ => {}
        }
        drop(loss_op);
        if loss_id.0 > 0 {
            self.sweep_reverse_consuming(loss_id.0 - 1, &mut store)?;
        }
        Ok(store)
    }

    /// Runs reverse-mode automatic differentiation from any tensor node with an explicit upstream `grad_out`.
    ///
    /// NumericFirewall: rejects non-finite root loss/output tensor or `grad_out` (NaN/Inf)
    /// before propagating gradients through the backward graph.
    pub fn backward(&self, root: &TrackedTensor, grad_out: DenseTensor) -> ComputeResult<GradStore> {
        if root.id.0 >= self.nodes.len() {
            return Err(ComputeError::InvalidArgument(
                "Tape::backward: root node out of bounds",
            ));
        }
        Self::validate_host_f32_finite(
            &root.data,
            "Tape::backward: non-finite root tensor/loss (NaN/Inf)",
        )?;
        Self::validate_host_f32_finite(
            &grad_out,
            "Tape::backward: non-finite root grad_out (NaN/Inf)",
        )?;
        let mut store = GradStore {
            grads: vec![None; self.nodes.len()],
        };
        store.grads[root.id.0] = Some(grad_out);
        self.sweep_reverse(root.id.0, &mut store)?;
        Ok(store)
    }

    /// Consuming reverse-mode autodiff from an arbitrary root node with immediate per-node release.
    pub fn into_backward(
        mut self,
        root: &TrackedTensor,
        grad_out: DenseTensor,
    ) -> ComputeResult<GradStore> {
        if root.id.0 >= self.nodes.len() {
            return Err(ComputeError::InvalidArgument(
                "Tape::into_backward: root node out of bounds",
            ));
        }
        Self::validate_host_f32_finite(
            &root.data,
            "Tape::into_backward: non-finite root tensor/loss (NaN/Inf)",
        )?;
        Self::validate_host_f32_finite(
            &grad_out,
            "Tape::into_backward: non-finite root grad_out (NaN/Inf)",
        )?;
        let mut store = GradStore {
            grads: vec![None; self.nodes.len()],
        };
        store.grads[root.id.0] = Some(grad_out);
        self.sweep_reverse_consuming(root.id.0, &mut store)?;
        Ok(store)
    }

    fn sweep_reverse(&self, start_idx: usize, store: &mut GradStore) -> ComputeResult<()> {
        for idx in (0..=start_idx).rev() {
            self.sweep_node(idx, store)?;
        }
        Ok(())
    }

    fn sweep_reverse_consuming(
        &mut self,
        start_idx: usize,
        store: &mut GradStore,
    ) -> ComputeResult<()> {
        for idx in (0..=start_idx).rev() {
            self.sweep_node(idx, store)?;
            // Immediately release saved forward activations / boundary closures for this node.
            let prev_op = std::mem::replace(&mut self.nodes[idx].op, OpRecord::Leaf);
            // Release intermediate node gradients too (keep Leaf grads and multi-output LIF/AELIF
            // sibling slots which are read by their companion spike node at a lower index).
            if !matches!(
                prev_op,
                OpRecord::Leaf | OpRecord::LifVNext | OpRecord::AelifStateOut
            ) {
                store.grads[idx] = None;
            }
            drop(prev_op);
        }
        Ok(())
    }

    pub(super) fn sweep_node(&self, idx: usize, store: &mut GradStore) -> ComputeResult<()> {
        {
            // Special handling for multi-output LIF step (which may receive gradients from
            // `spikes`, `v_next`, or BOTH!).
            if let OpRecord::LifSpikes {
                x,
                v_prev,
                v_pre,
                v_next_id,
                beta,
                threshold,
                surrogate_alpha,
            } = &self.nodes[idx].op
            {
                let ds_opt = store.grads[idx].clone();
                let dvn_opt = store.grads[v_next_id.0].clone();
                if ds_opt.is_none() && dvn_opt.is_none() {
                    return Ok(());
                }
                let dims = tensor_dims_i64(v_pre);
                let ds = match ds_opt {
                    Some(t) => t,
                    None => {
                        let mut z = DenseTensor::allocate(&self.ctx, &dims, v_pre.dtype())?;
                        zero_f32(&self.ctx, &mut z)?;
                        z
                    }
                };
                let dvn = match dvn_opt {
                    Some(t) => t,
                    None => {
                        let mut z = DenseTensor::allocate(&self.ctx, &dims, v_pre.dtype())?;
                        zero_f32(&self.ctx, &mut z)?;
                        z
                    }
                };
                let (dx, dvp) = lif_step_bwd(
                    &self.ctx,
                    &ds,
                    &dvn,
                    v_pre,
                    *beta,
                    *threshold,
                    *surrogate_alpha,
                )?;
                if self.nodes[x.0].requires_grad {
                    store.accumulate(&self.ctx, *x, dx)?;
                }
                if self.nodes[v_prev.0].requires_grad {
                    store.accumulate(&self.ctx, *v_prev, dvp)?;
                }
                return Ok(());
            }

            // Special handling for multi-output AELIF (AdEx) step (gradients from spikes, v_next, w_next).
            if let OpRecord::AelifSpikes {
                current,
                v_prev,
                w_prev,
                v_prev_val,
                v_pre,
                v_next_id,
                w_next_id,
                params,
                surrogate,
                surrogate_alpha,
            } = &self.nodes[idx].op
            {
                let ds_opt = store.grads[idx].clone();
                let dvn_opt = store.grads[v_next_id.0].clone();
                let dwn_opt = store.grads[w_next_id.0].clone();
                if ds_opt.is_none() && dvn_opt.is_none() && dwn_opt.is_none() {
                    return Ok(());
                }
                let dims = tensor_dims_i64(v_pre);
                let ds = match ds_opt {
                    Some(t) => t,
                    None => DenseTensor::zeros_f32(&self.ctx, &dims)?,
                };
                let dvn = match dvn_opt {
                    Some(t) => t,
                    None => DenseTensor::zeros_f32(&self.ctx, &dims)?,
                };
                let dwn = match dwn_opt {
                    Some(t) => t,
                    None => DenseTensor::zeros_f32(&self.ctx, &dims)?,
                };
                let (dcurr, dvp, dwp) = aelif_step_bwd(
                    &self.ctx,
                    &ds,
                    &dvn,
                    &dwn,
                    v_prev_val,
                    v_pre,
                    *params,
                    *surrogate,
                    *surrogate_alpha,
                )?;
                if self.nodes[current.0].requires_grad {
                    store.accumulate(&self.ctx, *current, dcurr)?;
                }
                if self.nodes[v_prev.0].requires_grad {
                    store.accumulate(&self.ctx, *v_prev, dvp)?;
                }
                if self.nodes[w_prev.0].requires_grad {
                    store.accumulate(&self.ctx, *w_prev, dwp)?;
                }
                return Ok(());
            }

            let Some(dy) = store.grads[idx].clone() else {
                return Ok(());
            };
            match &self.nodes[idx].op {
                OpRecord::Leaf
                | OpRecord::CrossEntropy { .. }
                | OpRecord::TripletLoss { .. }
                | OpRecord::PairLoss { .. }
                | OpRecord::LifVNext
                | OpRecord::LifSpikes { .. }
                | OpRecord::AelifStateOut
                | OpRecord::AelifSpikes { .. } => {}
                OpRecord::Add { a, b } => {
                    if self.nodes[a.0].requires_grad {
                        store.accumulate(&self.ctx, *a, dy.clone())?;
                    }
                    if self.nodes[b.0].requires_grad {
                        store.accumulate(&self.ctx, *b, dy)?;
                    }
                }
                OpRecord::Reshape { x, orig_dims } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = dy.reshape(orig_dims)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::Transpose12 { x } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = transpose_12(&self.ctx, &dy)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::MatMul {
                    a,
                    b,
                    a_val,
                    b_val,
                    transpose_b,
                } => {
                    // Forward:
                    // - transpose_b == true:  Y = A @ B^T  => dA = dY @ B,      dB = dY^T @ A
                    // - transpose_b == false: Y = A @ B    => dA = dY @ B^T,    dB = A^T @ dY
                    if self.nodes[a.0].requires_grad {
                        let da = if self.precision == PrecisionPolicy::MixedBf16
                            && dy.dtype() == ScalarDType::F32
                            && b_val.dtype() == ScalarDType::F32
                            && b_val.rank() == 2
                        {
                            let dy_bf = cast_f32_to_bf16(&self.ctx, &dy)?;
                            let b_bf = cast_f32_to_bf16(&self.ctx, b_val)?;
                            let da_bf = matmul_ex(&self.ctx, &dy_bf, &b_bf, false, !*transpose_b)?;
                            cast_bf16_to_f32(&self.ctx, &da_bf)?
                        } else {
                            matmul_ex(&self.ctx, &dy, b_val, false, !*transpose_b)?
                        };
                        store.accumulate(&self.ctx, *a, da)?;
                    }
                    if self.nodes[b.0].requires_grad {
                        let db = if *transpose_b {
                            matmul_ex(&self.ctx, &dy, a_val, true, false)?
                        } else {
                            matmul_ex(&self.ctx, a_val, &dy, true, false)?
                        };
                        store.accumulate(&self.ctx, *b, db)?;
                    }
                }
                OpRecord::RmsNorm {
                    x,
                    w,
                    x_val,
                    w_val,
                    rstd,
                } => {
                    let (dx, dw) = rmsnorm_bwd(&self.ctx, &dy, x_val, w_val, rstd)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                }
                OpRecord::Rope {
                    x,
                    theta,
                    pos_offset,
                } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = rope_bwd(&self.ctx, &dy, *theta, *pos_offset)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::Softmax { x, y_val } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = softmax_bwd(&self.ctx, &dy, y_val)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::SwiGlu {
                    gate,
                    up,
                    gate_val,
                    up_val,
                } => {
                    let (dg, du) = swiglu_bwd(&self.ctx, &dy, gate_val, up_val)?;
                    if self.nodes[gate.0].requires_grad {
                        store.accumulate(&self.ctx, *gate, dg)?;
                    }
                    if self.nodes[up.0].requires_grad {
                        store.accumulate(&self.ctx, *up, du)?;
                    }
                }
                OpRecord::Sdpa {
                    q,
                    k,
                    v,
                    q_val,
                    k_val,
                    v_val,
                    o_val,
                    lse_val,
                    is_causal,
                } => {
                    let (dq, dk, dv) = sdpa_bwd(
                        &self.ctx,
                        &dy,
                        q_val,
                        k_val,
                        v_val,
                        o_val,
                        lse_val,
                        *is_causal,
                    )?;
                    if self.nodes[q.0].requires_grad {
                        store.accumulate(&self.ctx, *q, dq)?;
                    }
                    if self.nodes[k.0].requires_grad {
                        store.accumulate(&self.ctx, *k, dk)?;
                    }
                    if self.nodes[v.0].requires_grad {
                        store.accumulate(&self.ctx, *v, dv)?;
                    }
                }
                OpRecord::Embedding { table, ids, vocab } => {
                    if self.nodes[table.0].requires_grad {
                        let dt = embedding_bwd(&self.ctx, &dy, ids, *vocab)?;
                        store.accumulate(&self.ctx, *table, dt)?;
                    }
                }
                OpRecord::Sub { a, b } => {
                    if self.nodes[a.0].requires_grad {
                        store.accumulate(&self.ctx, *a, dy.clone())?;
                    }
                    if self.nodes[b.0].requires_grad {
                        let mut z = DenseTensor::allocate(&self.ctx, &tensor_dims_i64(&dy), dy.dtype())?;
                        zero_f32(&self.ctx, &mut z)?;
                        let neg_dy = sub(&self.ctx, &z, &dy)?;
                        store.accumulate(&self.ctx, *b, neg_dy)?;
                    }
                }
                OpRecord::Mul { a, b, a_val, b_val } => {
                    if self.nodes[a.0].requires_grad {
                        let da = mul(&self.ctx, &dy, b_val)?;
                        store.accumulate(&self.ctx, *a, da)?;
                    }
                    if self.nodes[b.0].requires_grad {
                        let db = mul(&self.ctx, &dy, a_val)?;
                        store.accumulate(&self.ctx, *b, db)?;
                    }
                }
                OpRecord::Scale { x, factor } => {
                    if self.nodes[x.0].requires_grad {
                        let mut z = DenseTensor::allocate(&self.ctx, &tensor_dims_i64(&dy), dy.dtype())?;
                        zero_f32(&self.ctx, &mut z)?;
                        let mut dx = add(&self.ctx, &dy, &z)?;
                        scale_inplace_f32(&self.ctx, &mut dx, *factor)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::AddBias { x, bias, axis } => {
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dy.clone())?;
                    }
                    if self.nodes[bias.0].requires_grad {
                        let db = bias_bwd(&self.ctx, &dy, *axis)?;
                        store.accumulate(&self.ctx, *bias, db)?;
                    }
                }
                OpRecord::Activation { x, x_val, op } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = activation_bwd(&self.ctx, &dy, x_val, *op)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::Dropout { x, p, seed } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = dropout(&self.ctx, &dy, *p, *seed)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::LayerNorm {
                    x,
                    gamma,
                    beta,
                    x_val,
                    gamma_val,
                    mean,
                    rstd,
                } => {
                    let (dx, dg, db) =
                        layernorm_bwd(&self.ctx, &dy, x_val, gamma_val, mean, rstd)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[gamma.0].requires_grad {
                        store.accumulate(&self.ctx, *gamma, dg)?;
                    }
                    if self.nodes[beta.0].requires_grad {
                        store.accumulate(&self.ctx, *beta, db)?;
                    }
                }
                OpRecord::GroupNorm {
                    x,
                    gamma,
                    beta,
                    x_val,
                    gamma_val,
                    mean,
                    rstd,
                    num_groups,
                } => {
                    let (dx, dg, db) = groupnorm_bwd(
                        &self.ctx,
                        &dy,
                        x_val,
                        gamma_val,
                        mean,
                        rstd,
                        *num_groups,
                    )?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[gamma.0].requires_grad {
                        store.accumulate(&self.ctx, *gamma, dg)?;
                    }
                    if self.nodes[beta.0].requires_grad {
                        store.accumulate(&self.ctx, *beta, db)?;
                    }
                }
                OpRecord::BatchNorm2d {
                    x,
                    gamma,
                    beta,
                    x_val,
                    gamma_val,
                    save_mean,
                    save_rstd,
                } => {
                    let (dx, dg, db) =
                        batchnorm2d_bwd(&self.ctx, &dy, x_val, gamma_val, save_mean, save_rstd)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[gamma.0].requires_grad {
                        store.accumulate(&self.ctx, *gamma, dg)?;
                    }
                    if self.nodes[beta.0].requires_grad {
                        store.accumulate(&self.ctx, *beta, db)?;
                    }
                }
                OpRecord::Conv2d {
                    x,
                    w,
                    bias,
                    x_val,
                    w_val,
                    stride,
                    padding,
                    dilation,
                    groups,
                } => {
                    let (dx, dw, db) = conv2d_bwd(
                        &self.ctx,
                        &dy,
                        x_val,
                        w_val,
                        bias.is_some(),
                        *stride,
                        *padding,
                        *dilation,
                        *groups,
                    )?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                    if let (Some(bid), Some(db_t)) = (bias, db) {
                        if self.nodes[bid.0].requires_grad {
                            store.accumulate(&self.ctx, *bid, db_t)?;
                        }
                    }
                }
                OpRecord::Conv1d {
                    x,
                    w,
                    bias,
                    x_val,
                    w_val,
                    stride,
                    padding,
                    dilation,
                    groups,
                } => {
                    let (dx, dw, db) = conv1d_bwd(
                        &self.ctx,
                        &dy,
                        x_val,
                        w_val,
                        bias.is_some(),
                        *stride,
                        *padding,
                        *dilation,
                        *groups,
                    )?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                    if let (Some(bid), Some(db_t)) = (bias, db) {
                        if self.nodes[bid.0].requires_grad {
                            store.accumulate(&self.ctx, *bid, db_t)?;
                        }
                    }
                }
                OpRecord::MaxPool2d { x, argmax, in_dims } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = max_pool2d_bwd(&self.ctx, &dy, argmax, in_dims)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::AvgPool2d {
                    x,
                    kernel,
                    stride,
                    padding,
                    in_dims,
                } => {
                    if self.nodes[x.0].requires_grad {
                        let dx =
                            avg_pool2d_bwd(&self.ctx, &dy, *kernel, *stride, *padding, in_dims)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::AdaptiveAvgPool2d { x, in_dims } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = adaptive_avg_pool2d_bwd(&self.ctx, &dy, in_dims)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::GcnAggregate {
                    x,
                    edge_src,
                    edge_dst,
                    edge_weight,
                } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = gcn_aggregate_bwd(&self.ctx, &dy, edge_src, edge_dst, edge_weight)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                op => self.sweep_op_extended(op, dy, store)?,
            }
        }
        Ok(())
    }
}
