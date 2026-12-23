//! Multi-output, partial-input differentiation (`Tape::grad` / `Tape::into_grad`) with
//! forward reachability pruning (PyTorch `torch.autograd.grad` parity).

use synop_compute::{ComputeError, ComputeResult, DenseTensor};

use super::Tape;
use super::grad_store::{GradStore, NodeId, OpRecord, TrackedTensor};

impl OpRecord {
    /// Exhaustively visits every parent [`NodeId`] that feeds this operation (zero allocation).
    pub(super) fn visit_parents(&self, mut f: impl FnMut(NodeId)) {
        match self {
            OpRecord::Leaf | OpRecord::LifVNext | OpRecord::AelifStateOut => {}
            OpRecord::Add { a, b }
            | OpRecord::Sub { a, b }
            | OpRecord::Mul { a, b, .. }
            | OpRecord::MatMul { a, b, .. }
            | OpRecord::BinaryBroadcast { a, b, .. } => {
                f(*a);
                f(*b);
            }
            OpRecord::Reshape { x, .. }
            | OpRecord::Transpose12 { x }
            | OpRecord::Rope { x, .. }
            | OpRecord::Softmax { x, .. }
            | OpRecord::Scale { x, .. }
            | OpRecord::Activation { x, .. }
            | OpRecord::Dropout { x, .. }
            | OpRecord::MaxPool2d { x, .. }
            | OpRecord::AvgPool2d { x, .. }
            | OpRecord::AdaptiveAvgPool2d { x, .. }
            | OpRecord::GcnAggregate { x, .. }
            | OpRecord::UnaryMath { x, .. }
            | OpRecord::MaskedFill { x, .. }
            | OpRecord::TrilTriu { x, .. }
            | OpRecord::SumMeanDim { x, .. }
            | OpRecord::MaxMinDim { x, .. }
            | OpRecord::VarDim { x, .. }
            | OpRecord::LogSumExpDim { x, .. }
            | OpRecord::CumSumDim { x, .. }
            | OpRecord::TopKDim { x, .. }
            | OpRecord::PermuteNd { x, .. }
            | OpRecord::SliceDim { x, .. }
            | OpRecord::GatherDim { x, .. }
            | OpRecord::IndexSelect { x, .. }
            | OpRecord::LogSoftmax { x, .. }
            | OpRecord::Interpolate2d { x, .. }
            | OpRecord::Pad2d { x, .. }
            | OpRecord::GroupedDropout { x, .. } => f(*x),
            OpRecord::RmsNorm { x, w, .. } | OpRecord::PReLU { x, w, .. } => {
                f(*x);
                f(*w);
            }
            OpRecord::AddBias { x, bias, .. } => {
                f(*x);
                f(*bias);
            }
            OpRecord::SwiGlu { gate, up, .. } | OpRecord::GeGlu { gate, up, .. } => {
                f(*gate);
                f(*up);
            }
            OpRecord::Sdpa { q, k, v, .. } => {
                f(*q);
                f(*k);
                f(*v);
            }
            OpRecord::Msa2SparseAttn { q, kv_shared, .. } => {
                f(*q);
                f(*kv_shared);
            }
            OpRecord::Embedding { table, .. } | OpRecord::HashGridEncode { table, .. } => {
                f(*table);
            }
            OpRecord::CrossEntropy { logits, .. } => f(*logits),
            OpRecord::LayerNorm { x, gamma, beta, .. }
            | OpRecord::GroupNorm { x, gamma, beta, .. }
            | OpRecord::BatchNorm2d { x, gamma, beta, .. } => {
                f(*x);
                f(*gamma);
                f(*beta);
            }
            OpRecord::Conv2d { x, w, bias, .. }
            | OpRecord::Conv1d { x, w, bias, .. }
            | OpRecord::Conv3d { x, w, bias, .. }
            | OpRecord::ConvTranspose2d { x, w, bias, .. } => {
                f(*x);
                f(*w);
                if let Some(b) = bias {
                    f(*b);
                }
            }
            OpRecord::SparseConv3d { feats, w, bias, .. } => {
                f(*feats);
                f(*w);
                if let Some(b) = bias {
                    f(*b);
                }
            }
            OpRecord::DeformConv2d {
                x, w, offset, mask, ..
            } => {
                f(*x);
                f(*w);
                f(*offset);
                f(*mask);
            }
            OpRecord::SpectralConv1d {
                x, w_real, w_imag, ..
            } => {
                f(*x);
                f(*w_real);
                f(*w_imag);
            }
            OpRecord::SpectralConv2d { x, w_re, w_im, .. } => {
                f(*x);
                f(*w_re);
                f(*w_im);
            }
            OpRecord::SsmScan {
                x, a, b_in, c_out, ..
            } => {
                f(*x);
                f(*a);
                f(*b_in);
                f(*c_out);
            }
            OpRecord::TripletLoss { a, p, n, .. } => {
                f(*a);
                f(*p);
                f(*n);
            }
            OpRecord::PairLoss { x1, x2, .. } => {
                f(*x1);
                f(*x2);
            }
            OpRecord::E3CgTp { x, y_sh, w, .. } => {
                f(*x);
                f(*y_sh);
                f(*w);
            }
            OpRecord::WhereSelect { x, y, .. } => {
                f(*x);
                f(*y);
            }
            OpRecord::CatDim { inputs, .. } => {
                for &(nid, _) in inputs {
                    f(nid);
                }
            }
            OpRecord::StackDim { inputs, .. } | OpRecord::CustomVjp { inputs, .. } => {
                for &nid in inputs {
                    f(nid);
                }
            }
            OpRecord::ScatterAddDim { src, .. } => f(*src),
            OpRecord::LifSpikes { x, v_prev, .. } => {
                f(*x);
                f(*v_prev);
            }
            OpRecord::AelifSpikes {
                current,
                v_prev,
                w_prev,
                ..
            } => {
                f(*current);
                f(*v_prev);
                f(*w_prev);
            }
            OpRecord::GaussianSplatRasterize {
                means2d,
                conics,
                colors,
                opacities,
                ..
            } => {
                f(*means2d);
                f(*conics);
                f(*colors);
                f(*opacities);
            }
            OpRecord::NerfVolumeRender { sigmas, rgbs, .. } => {
                f(*sigmas);
                f(*rgbs);
            }
        }
    }
}

impl Tape {
    /// Computes forward reachability bitmask `reachable[idx]` from the requested `inputs` up to
    /// `max_idx`. Nodes with `reachable[idx] == false` cannot contribute gradients to any
    /// requested input and are skipped during the reverse sweep.
    fn compute_reachability(&self, inputs: &[&TrackedTensor], max_idx: usize) -> Vec<bool> {
        let mut reachable = vec![false; self.nodes.len()];
        let mut min_id = self.nodes.len();
        for t in inputs {
            if t.id.0 < reachable.len() {
                reachable[t.id.0] = true;
                min_id = min_id.min(t.id.0);
            }
        }
        if min_id > max_idx {
            return reachable;
        }
        for idx in min_id..=max_idx {
            if !reachable[idx] {
                let mut depends = false;
                self.nodes[idx].op.visit_parents(|p| {
                    if reachable[p.0] {
                        depends = true;
                    }
                });
                if depends {
                    reachable[idx] = true;
                }
            }
            // Propagate reachability to multi-output SNN companion state nodes.
            if reachable[idx] {
                match &self.nodes[idx].op {
                    OpRecord::LifSpikes { v_next_id, .. } => {
                        if v_next_id.0 < reachable.len() {
                            reachable[v_next_id.0] = true;
                        }
                    }
                    OpRecord::AelifSpikes {
                        v_next_id,
                        w_next_id,
                        ..
                    } => {
                        if v_next_id.0 < reachable.len() {
                            reachable[v_next_id.0] = true;
                        }
                        if w_next_id.0 < reachable.len() {
                            reachable[w_next_id.0] = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        reachable
    }

    fn seed_multi_outputs(
        &self,
        outputs: &[&TrackedTensor],
        grad_outputs: &[DenseTensor],
        inputs: &[&TrackedTensor],
    ) -> ComputeResult<(GradStore, usize, usize, Vec<bool>)> {
        if outputs.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "Tape::grad: outputs must be non-empty",
            ));
        }
        if outputs.len() != grad_outputs.len() {
            return Err(ComputeError::InvalidArgument(
                "Tape::grad: outputs and grad_outputs must have the same length",
            ));
        }
        if inputs.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "Tape::grad: inputs must be non-empty",
            ));
        }
        for inp in inputs {
            if inp.id.0 >= self.nodes.len() {
                return Err(ComputeError::InvalidArgument(
                    "Tape::grad: input node out of bounds",
                ));
            }
        }

        let mut store = GradStore {
            grads: vec![None; self.nodes.len()],
        };
        let mut max_out_id = 0usize;
        for (out, gout) in outputs.iter().zip(grad_outputs.iter()) {
            if out.id.0 >= self.nodes.len() {
                return Err(ComputeError::InvalidArgument(
                    "Tape::grad: output node out of bounds",
                ));
            }
            Self::validate_host_f32_finite(
                out.data(),
                "Tape::grad: non-finite output tensor (NaN/Inf)",
            )?;
            Self::validate_host_f32_finite(
                gout,
                "Tape::grad: non-finite grad_output tensor (NaN/Inf)",
            )?;
            max_out_id = max_out_id.max(out.id.0);
            store.accumulate(&self.ctx, out.id, gout.clone())?;
        }

        let min_in_id = inputs.iter().map(|t| t.id.0).min().unwrap_or(0);
        let reachable = self.compute_reachability(inputs, max_out_id);
        Ok((store, min_in_id, max_out_id, reachable))
    }

    fn extract_requested_grads(
        store: &GradStore,
        inputs: &[&TrackedTensor],
        allow_unused: bool,
    ) -> ComputeResult<Vec<Option<DenseTensor>>> {
        let mut result = Vec::with_capacity(inputs.len());
        for inp in inputs {
            match store.get(inp) {
                Some(g) => result.push(Some(g.clone())),
                None if allow_unused => result.push(None),
                None => {
                    return Err(ComputeError::InvalidArgument(
                        "Tape::grad: one of the requested inputs was not used in computing outputs (set allow_unused=true to permit)",
                    ));
                }
            }
        }
        Ok(result)
    }

    /// Multi-output, partial-input reverse-mode differentiation (`torch.autograd.grad` parity)
    /// with forward reachability pruning: dead branches unreachable from `inputs` are skipped.
    pub fn grad(
        &self,
        outputs: &[&TrackedTensor],
        grad_outputs: &[DenseTensor],
        inputs: &[&TrackedTensor],
        allow_unused: bool,
    ) -> ComputeResult<Vec<Option<DenseTensor>>> {
        let (mut store, min_in_id, max_out_id, reachable) =
            self.seed_multi_outputs(outputs, grad_outputs, inputs)?;

        if min_in_id <= max_out_id {
            for idx in (min_in_id..=max_out_id).rev() {
                if !reachable[idx] {
                    continue;
                }
                self.sweep_node(idx, &mut store)?;
            }
        }
        Self::extract_requested_grads(&store, inputs, allow_unused)
    }

    /// Consuming variant of [`Self::grad`] combining reachability pruning with immediate
    /// mid-sweep node & intermediate gradient release.
    pub fn into_grad(
        mut self,
        outputs: &[&TrackedTensor],
        grad_outputs: &[DenseTensor],
        inputs: &[&TrackedTensor],
        allow_unused: bool,
    ) -> ComputeResult<Vec<Option<DenseTensor>>> {
        let (mut store, min_in_id, max_out_id, reachable) =
            self.seed_multi_outputs(outputs, grad_outputs, inputs)?;

        let mut is_requested = vec![false; self.nodes.len()];
        for inp in inputs {
            is_requested[inp.id.0] = true;
        }

        if min_in_id <= max_out_id {
            for idx in (min_in_id..=max_out_id).rev() {
                if reachable[idx] {
                    self.sweep_node(idx, &mut store)?;
                }
                let prev_op = std::mem::replace(&mut self.nodes[idx].op, OpRecord::Leaf);
                if !is_requested[idx]
                    && !matches!(
                        prev_op,
                        OpRecord::Leaf | OpRecord::LifVNext | OpRecord::AelifStateOut
                    )
                {
                    store.grads[idx] = None;
                }
                drop(prev_op);
            }
        }
        Self::extract_requested_grads(&store, inputs, allow_unused)
    }
}
