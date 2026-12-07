//! Reverse-mode Automatic Differentiation Tape & VJP Engine (`Tape`, `TrackedTensor`, `GradStore`).
//!
//! Operates directly on device-resident `DenseTensor`s (`CPU` or `CUDA`) with zero host roundtrips
//! during the backward sweep and automatic fan-out gradient accumulation for residual skip paths.

use std::sync::Arc;

use synop_compute::{
    ActivationOp, ComputeContext, ComputeResult, DenseTensor, VoxelRulebook, activation,
    activation_bwd, adaptive_avg_pool2d, adaptive_avg_pool2d_bwd, add, add_bias, avg_pool2d,
    avg_pool2d_bwd, batchnorm2d, batchnorm2d_bwd, bce_with_logits_fwd_bwd, bias_bwd,
    cast_bf16_to_f32, cast_f32_to_bf16, conv1d, conv1d_bwd, conv2d, conv2d_bwd, conv3d, conv3d_bwd,
    conv_transpose2d, conv_transpose2d_bwd, cross_entropy_fwd_bwd, ctc_loss_fwd_bwd, deform_conv2d,
    deform_conv2d_bwd, dropout, e3_cg_tp, e3_cg_tp_bwd, embedding, embedding_bwd, gcn_aggregate,
    gcn_aggregate_bwd, groupnorm, groupnorm_bwd, huber_loss_fwd_bwd, kl_div_fwd_bwd,
    l1_loss_fwd_bwd, layernorm, layernorm_bwd, lif_step, lif_step_bwd, matmul_ex, max_pool2d,
    max_pool2d_bwd, mse_loss_fwd_bwd, mul, rmsnorm, rmsnorm_bwd, rope, rope_bwd, scale_inplace_f32,
    sdpa, sdpa_bwd, softmax, softmax_bwd, sparse_conv3d_rulebook, sparse_conv3d_rulebook_bwd,
    spectral_conv1d, spectral_conv1d_bwd, ssm_scan, ssm_scan_bwd, sub, swiglu, swiglu_bwd,
    transpose_12, triplet_margin_loss_fwd_bwd, zero_f32,
};
use synop_dtype::ScalarDType;
use synop_opschema::PrecisionPolicy;

/// Dense topological node index inside a [`Tape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

/// Differentiable tensor handle recorded on a [`Tape`].
#[derive(Clone)]
pub struct TrackedTensor {
    id: NodeId,
    data: DenseTensor,
    requires_grad: bool,
}

impl TrackedTensor {
    pub const fn id(&self) -> NodeId {
        self.id
    }
    pub fn data(&self) -> &DenseTensor {
        &self.data
    }
    pub const fn requires_grad(&self) -> bool {
        self.requires_grad
    }
}

enum OpRecord {
    Leaf,
    Add {
        a: NodeId,
        b: NodeId,
    },
    Reshape {
        x: NodeId,
        orig_dims: Vec<i64>,
    },
    Transpose12 {
        x: NodeId,
    },
    MatMul {
        a: NodeId,
        b: NodeId,
        a_val: DenseTensor,
        b_val: DenseTensor,
        transpose_b: bool,
    },
    RmsNorm {
        x: NodeId,
        w: NodeId,
        x_val: DenseTensor,
        w_val: DenseTensor,
        rstd: DenseTensor,
    },
    Rope {
        x: NodeId,
        theta: f32,
        pos_offset: usize,
    },
    Softmax {
        x: NodeId,
        y_val: DenseTensor,
    },
    SwiGlu {
        gate: NodeId,
        up: NodeId,
        gate_val: DenseTensor,
        up_val: DenseTensor,
    },
    Sdpa {
        q: NodeId,
        k: NodeId,
        v: NodeId,
        q_val: DenseTensor,
        k_val: DenseTensor,
        v_val: DenseTensor,
        o_val: DenseTensor,
        lse_val: DenseTensor,
        is_causal: bool,
    },
    Embedding {
        table: NodeId,
        ids: DenseTensor,
        vocab: usize,
    },
    CrossEntropy {
        logits: NodeId,
        dlogits: DenseTensor,
    },
    Sub {
        a: NodeId,
        b: NodeId,
    },
    Mul {
        a: NodeId,
        b: NodeId,
        a_val: DenseTensor,
        b_val: DenseTensor,
    },
    Scale {
        x: NodeId,
        factor: f32,
    },
    AddBias {
        x: NodeId,
        bias: NodeId,
        axis: usize,
    },
    Activation {
        x: NodeId,
        x_val: DenseTensor,
        op: ActivationOp,
    },
    Dropout {
        x: NodeId,
        p: f32,
        seed: u64,
    },
    LayerNorm {
        x: NodeId,
        gamma: NodeId,
        beta: NodeId,
        x_val: DenseTensor,
        gamma_val: DenseTensor,
        mean: DenseTensor,
        rstd: DenseTensor,
    },
    GroupNorm {
        x: NodeId,
        gamma: NodeId,
        beta: NodeId,
        x_val: DenseTensor,
        gamma_val: DenseTensor,
        mean: DenseTensor,
        rstd: DenseTensor,
        num_groups: usize,
    },
    BatchNorm2d {
        x: NodeId,
        gamma: NodeId,
        beta: NodeId,
        x_val: DenseTensor,
        gamma_val: DenseTensor,
        save_mean: DenseTensor,
        save_rstd: DenseTensor,
    },
    Conv2d {
        x: NodeId,
        w: NodeId,
        bias: Option<NodeId>,
        x_val: DenseTensor,
        w_val: DenseTensor,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    },
    Conv1d {
        x: NodeId,
        w: NodeId,
        bias: Option<NodeId>,
        x_val: DenseTensor,
        w_val: DenseTensor,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    },
    MaxPool2d {
        x: NodeId,
        argmax: DenseTensor,
        in_dims: Vec<i64>,
    },
    AvgPool2d {
        x: NodeId,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        in_dims: Vec<i64>,
    },
    AdaptiveAvgPool2d {
        x: NodeId,
        in_dims: Vec<i64>,
    },
    GcnAggregate {
        x: NodeId,
        edge_src: DenseTensor,
        edge_dst: DenseTensor,
        edge_weight: DenseTensor,
    },
    LifSpikes {
        x: NodeId,
        v_prev: NodeId,
        v_pre: DenseTensor,
        v_next_id: NodeId,
        beta: f32,
        threshold: f32,
        surrogate_alpha: f32,
    },
    LifVNext,
    Conv3d {
        x: NodeId,
        w: NodeId,
        bias: Option<NodeId>,
        x_val: DenseTensor,
        w_val: DenseTensor,
        stride: [usize; 3],
        padding: [usize; 3],
    },
    ConvTranspose2d {
        x: NodeId,
        w: NodeId,
        bias: Option<NodeId>,
        x_val: DenseTensor,
        w_val: DenseTensor,
        stride: [usize; 2],
        padding: [usize; 2],
    },
    DeformConv2d {
        x: NodeId,
        w: NodeId,
        offset: NodeId,
        mask: NodeId,
        x_val: DenseTensor,
        w_val: DenseTensor,
        offset_val: DenseTensor,
        mask_val: DenseTensor,
        stride: [usize; 2],
        padding: [usize; 2],
    },
    SpectralConv1d {
        x: NodeId,
        w_real: NodeId,
        w_imag: NodeId,
        x_val: DenseTensor,
        wr_val: DenseTensor,
        wi_val: DenseTensor,
    },
    SsmScan {
        x: NodeId,
        a: NodeId,
        b_in: NodeId,
        c_out: NodeId,
        x_val: DenseTensor,
        a_val: DenseTensor,
        b_val: DenseTensor,
        c_val: DenseTensor,
        h_states: DenseTensor,
    },
    TripletLoss {
        a: NodeId,
        p: NodeId,
        n: NodeId,
        da: DenseTensor,
        dp: DenseTensor,
        dn: DenseTensor,
    },
    E3CgTp {
        x: NodeId,
        y_sh: NodeId,
        w: NodeId,
        x_val: DenseTensor,
        y_sh_val: DenseTensor,
        w_val: DenseTensor,
    },
    SparseConv3d {
        feats: NodeId,
        w: NodeId,
        bias: Option<NodeId>,
        feats_val: DenseTensor,
        w_val: DenseTensor,
        rulebook: VoxelRulebook,
    },
}

struct TapeNode {
    requires_grad: bool,
    op: OpRecord,
}

/// Accumulated reverse-mode gradients indexed by `NodeId`.
pub struct GradStore {
    grads: Vec<Option<DenseTensor>>,
}

impl GradStore {
    pub fn get(&self, t: &TrackedTensor) -> Option<&DenseTensor> {
        self.grads.get(t.id.0).and_then(|g| g.as_ref())
    }

    pub fn get_by_id(&self, id: NodeId) -> Option<&DenseTensor> {
        self.grads.get(id.0).and_then(|g| g.as_ref())
    }

    fn accumulate(
        &mut self,
        ctx: &ComputeContext,
        target: NodeId,
        grad: DenseTensor,
    ) -> ComputeResult<()> {
        match self.grads[target.0].take() {
            Some(existing) => {
                self.grads[target.0] = Some(add(ctx, &existing, &grad)?);
            }
            None => {
                self.grads[target.0] = Some(grad);
            }
        }
        Ok(())
    }
}

/// Dynamic reverse-mode autograd tape bound to a [`ComputeContext`] (CPU or GPU),
/// with optional Automatic Mixed-Precision (`PrecisionPolicy::MixedBf16`).
pub struct Tape {
    ctx: Arc<ComputeContext>,
    precision: PrecisionPolicy,
    nodes: Vec<TapeNode>,
}

impl Tape {
    pub fn new(ctx: Arc<ComputeContext>) -> Self {
        Self::with_precision(ctx, PrecisionPolicy::Fp32Strict)
    }

    pub fn with_precision(ctx: Arc<ComputeContext>, precision: PrecisionPolicy) -> Self {
        Self {
            ctx,
            precision,
            nodes: Vec::with_capacity(64),
        }
    }

    pub const fn precision(&self) -> PrecisionPolicy {
        self.precision
    }

    pub fn ctx(&self) -> &Arc<ComputeContext> {
        &self.ctx
    }

    fn push(&mut self, data: DenseTensor, requires_grad: bool, op: OpRecord) -> TrackedTensor {
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode { requires_grad, op });
        TrackedTensor {
            id,
            data,
            requires_grad,
        }
    }

    /// Registers an input or trainable parameter leaf on the tape.
    pub fn leaf(&mut self, data: DenseTensor, requires_grad: bool) -> TrackedTensor {
        self.push(data, requires_grad, OpRecord::Leaf)
    }

    pub fn add(&mut self, a: &TrackedTensor, b: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = add(&self.ctx, &a.data, &b.data)?;
        let req = a.requires_grad || b.requires_grad;
        Ok(self.push(out, req, OpRecord::Add { a: a.id, b: b.id }))
    }

    pub fn reshape(&mut self, x: &TrackedTensor, new_dims: &[i64]) -> ComputeResult<TrackedTensor> {
        let orig_dims: Vec<i64> = x
            .data
            .shape()
            .as_slice()
            .iter()
            .map(|d| d.as_concrete().unwrap_or(0))
            .collect();
        let out = x.data.reshape(new_dims)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Reshape {
                x: x.id,
                orig_dims,
            },
        ))
    }

    pub fn transpose_12(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = transpose_12(&self.ctx, &x.data)?;
        Ok(self.push(out, x.requires_grad, OpRecord::Transpose12 { x: x.id }))
    }

    pub fn matmul(
        &mut self,
        a: &TrackedTensor,
        b: &TrackedTensor,
        transpose_b: bool,
    ) -> ComputeResult<TrackedTensor> {
        // Automatic Mixed-Precision (AMP): when `MixedBf16` is active and master weights are F32,
        // cast operands to BF16 -> execute cuBLASLt BF16 Tensor Core GEMM -> cast output to F32!
        let out = if self.precision == PrecisionPolicy::MixedBf16
            && a.data.dtype() == ScalarDType::F32
            && b.data.dtype() == ScalarDType::F32
            && b.data.rank() == 2
        {
            let a_bf = cast_f32_to_bf16(&self.ctx, &a.data)?;
            let b_bf = cast_f32_to_bf16(&self.ctx, &b.data)?;
            let y_bf = matmul_ex(&self.ctx, &a_bf, &b_bf, false, transpose_b)?;
            cast_bf16_to_f32(&self.ctx, &y_bf)?
        } else {
            matmul_ex(&self.ctx, &a.data, &b.data, false, transpose_b)?
        };
        let req = a.requires_grad || b.requires_grad;
        let op = if req {
            OpRecord::MatMul {
                a: a.id,
                b: b.id,
                a_val: a.data.clone(),
                b_val: b.data.clone(),
                transpose_b,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn embedding(
        &mut self,
        table: &TrackedTensor,
        ids: &DenseTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = embedding(&self.ctx, &table.data, ids)?;
        let vocab = table.data.dims()[0];
        let op = if table.requires_grad {
            OpRecord::Embedding {
                table: table.id,
                ids: ids.clone(),
                vocab,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, table.requires_grad, op))
    }

    pub fn rmsnorm(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        eps: f32,
    ) -> ComputeResult<TrackedTensor> {
        let (out, rstd) = rmsnorm(&self.ctx, &x.data, &w.data, eps)?;
        let req = x.requires_grad || w.requires_grad;
        let op = if req {
            OpRecord::RmsNorm {
                x: x.id,
                w: w.id,
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                rstd,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn rope(
        &mut self,
        x: &TrackedTensor,
        theta: f32,
        pos_offset: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = rope(&self.ctx, &x.data, theta, pos_offset)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Rope {
                x: x.id,
                theta,
                pos_offset,
            },
        ))
    }

    pub fn softmax(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = softmax(&self.ctx, &x.data)?;
        let op = if x.requires_grad {
            OpRecord::Softmax {
                x: x.id,
                y_val: out.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, op))
    }

    pub fn swiglu(
        &mut self,
        gate: &TrackedTensor,
        up: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = swiglu(&self.ctx, &gate.data, &up.data)?;
        let req = gate.requires_grad || up.requires_grad;
        let op = if req {
            OpRecord::SwiGlu {
                gate: gate.id,
                up: up.id,
                gate_val: gate.data.clone(),
                up_val: up.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn sdpa(
        &mut self,
        q: &TrackedTensor,
        k: &TrackedTensor,
        v: &TrackedTensor,
        is_causal: bool,
    ) -> ComputeResult<TrackedTensor> {
        let (out, lse) = sdpa(&self.ctx, &q.data, &k.data, &v.data, is_causal)?;
        let req = q.requires_grad || k.requires_grad || v.requires_grad;
        let op = if req {
            OpRecord::Sdpa {
                q: q.id,
                k: k.id,
                v: v.id,
                q_val: q.data.clone(),
                k_val: k.data.clone(),
                v_val: v.data.clone(),
                o_val: out.clone(),
                lse_val: lse,
                is_causal,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    /// Fused Cross-Entropy Loss: records exact `dlogits` on the tape and returns `(loss_f32, loss_node_id)`.
    pub fn cross_entropy_loss(
        &mut self,
        logits: &TrackedTensor,
        targets: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogits) = cross_entropy_fwd_bwd(&self.ctx, &logits.data, targets)?;
        Ok((loss, self.push_scalar_loss(logits, dlogits)))
    }

    fn push_scalar_loss(&mut self, pred: &TrackedTensor, dpred: DenseTensor) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            requires_grad: pred.requires_grad,
            op: OpRecord::CrossEntropy {
                logits: pred.id,
                dlogits: dpred,
            },
        });
        id
    }

    pub fn mse_loss(
        &mut self,
        pred: &TrackedTensor,
        target: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dp) = mse_loss_fwd_bwd(&self.ctx, &pred.data, target)?;
        Ok((loss, self.push_scalar_loss(pred, dp)))
    }

    pub fn l1_loss(
        &mut self,
        pred: &TrackedTensor,
        target: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dp) = l1_loss_fwd_bwd(&self.ctx, &pred.data, target)?;
        Ok((loss, self.push_scalar_loss(pred, dp)))
    }

    pub fn huber_loss(
        &mut self,
        pred: &TrackedTensor,
        target: &DenseTensor,
        delta: f32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dp) = huber_loss_fwd_bwd(&self.ctx, &pred.data, target, delta)?;
        Ok((loss, self.push_scalar_loss(pred, dp)))
    }

    pub fn bce_with_logits_loss(
        &mut self,
        logits: &TrackedTensor,
        targets: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dx) = bce_with_logits_fwd_bwd(&self.ctx, &logits.data, targets)?;
        Ok((loss, self.push_scalar_loss(logits, dx)))
    }

    pub fn kl_div_loss(
        &mut self,
        log_probs: &TrackedTensor,
        target_probs: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlq) = kl_div_fwd_bwd(&self.ctx, &log_probs.data, target_probs)?;
        Ok((loss, self.push_scalar_loss(log_probs, dlq)))
    }

    pub fn sub(&mut self, a: &TrackedTensor, b: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = sub(&self.ctx, &a.data, &b.data)?;
        let req = a.requires_grad || b.requires_grad;
        Ok(self.push(out, req, OpRecord::Sub { a: a.id, b: b.id }))
    }

    pub fn mul(&mut self, a: &TrackedTensor, b: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = mul(&self.ctx, &a.data, &b.data)?;
        let req = a.requires_grad || b.requires_grad;
        let op = if req {
            OpRecord::Mul {
                a: a.id,
                b: b.id,
                a_val: a.data.clone(),
                b_val: b.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn scale(&mut self, x: &TrackedTensor, factor: f32) -> ComputeResult<TrackedTensor> {
        let mut z = DenseTensor::allocate(&self.ctx, &tensor_dims_i64(&x.data), x.data.dtype())?;
        zero_f32(&self.ctx, &mut z)?;
        let mut out = add(&self.ctx, &x.data, &z)?;
        scale_inplace_f32(&self.ctx, &mut out, factor)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Scale { x: x.id, factor },
        ))
    }

    pub fn add_bias(
        &mut self,
        x: &TrackedTensor,
        bias: &TrackedTensor,
        axis: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = add_bias(&self.ctx, &x.data, &bias.data, axis)?;
        let req = x.requires_grad || bias.requires_grad;
        Ok(self.push(
            out,
            req,
            OpRecord::AddBias {
                x: x.id,
                bias: bias.id,
                axis,
            },
        ))
    }

    pub fn activation(
        &mut self,
        x: &TrackedTensor,
        op: ActivationOp,
    ) -> ComputeResult<TrackedTensor> {
        let out = activation(&self.ctx, &x.data, op)?;
        let rec = if x.requires_grad {
            OpRecord::Activation {
                x: x.id,
                x_val: x.data.clone(),
                op,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn relu(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Relu)
    }
    pub fn gelu(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Gelu)
    }
    pub fn silu(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Silu)
    }
    pub fn sigmoid(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Sigmoid)
    }
    pub fn tanh(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Tanh)
    }

    pub fn dropout(
        &mut self,
        x: &TrackedTensor,
        p: f32,
        seed: u64,
    ) -> ComputeResult<TrackedTensor> {
        let out = dropout(&self.ctx, &x.data, p, seed)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Dropout { x: x.id, p, seed },
        ))
    }

    pub fn layernorm(
        &mut self,
        x: &TrackedTensor,
        gamma: &TrackedTensor,
        beta: &TrackedTensor,
        eps: f32,
    ) -> ComputeResult<TrackedTensor> {
        let (out, mean, rstd) = layernorm(&self.ctx, &x.data, &gamma.data, &beta.data, eps)?;
        let req = x.requires_grad || gamma.requires_grad || beta.requires_grad;
        let op = if req {
            OpRecord::LayerNorm {
                x: x.id,
                gamma: gamma.id,
                beta: beta.id,
                x_val: x.data.clone(),
                gamma_val: gamma.data.clone(),
                mean,
                rstd,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn groupnorm(
        &mut self,
        x: &TrackedTensor,
        gamma: &TrackedTensor,
        beta: &TrackedTensor,
        num_groups: usize,
        eps: f32,
    ) -> ComputeResult<TrackedTensor> {
        let (out, mean, rstd) =
            groupnorm(&self.ctx, &x.data, &gamma.data, &beta.data, num_groups, eps)?;
        let req = x.requires_grad || gamma.requires_grad || beta.requires_grad;
        let op = if req {
            OpRecord::GroupNorm {
                x: x.id,
                gamma: gamma.id,
                beta: beta.id,
                x_val: x.data.clone(),
                gamma_val: gamma.data.clone(),
                mean,
                rstd,
                num_groups,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    /// Pure-functional BatchNorm2d on Tape: returns `(y, new_running_mean, new_running_var)`.
    #[allow(clippy::too_many_arguments)]
    pub fn batchnorm2d(
        &mut self,
        x: &TrackedTensor,
        gamma: &TrackedTensor,
        beta: &TrackedTensor,
        running_mean: &DenseTensor,
        running_var: &DenseTensor,
        is_train: bool,
        momentum: f32,
        eps: f32,
    ) -> ComputeResult<(TrackedTensor, DenseTensor, DenseTensor)> {
        let (out, save_mean, save_rstd, nrm, nrv) = batchnorm2d(
            &self.ctx,
            &x.data,
            &gamma.data,
            &beta.data,
            running_mean,
            running_var,
            is_train,
            momentum,
            eps,
        )?;
        let req = x.requires_grad || gamma.requires_grad || beta.requires_grad;
        let op = if req {
            OpRecord::BatchNorm2d {
                x: x.id,
                gamma: gamma.id,
                beta: beta.id,
                x_val: x.data.clone(),
                gamma_val: gamma.data.clone(),
                save_mean,
                save_rstd,
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(out, req, op), nrm, nrv))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = conv2d(
            &self.ctx,
            &x.data,
            &w.data,
            bias.map(|b| &b.data),
            stride,
            padding,
            dilation,
            groups,
        )?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::Conv2d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
                dilation,
                groups,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = conv1d(
            &self.ctx,
            &x.data,
            &w.data,
            bias.map(|b| &b.data),
            stride,
            padding,
            dilation,
            groups,
        )?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::Conv1d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
                dilation,
                groups,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn max_pool2d(
        &mut self,
        x: &TrackedTensor,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let (out, argmax) = max_pool2d(&self.ctx, &x.data, kernel, stride, padding)?;
        let in_dims = tensor_dims_i64(&x.data);
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::MaxPool2d {
                x: x.id,
                argmax,
                in_dims,
            },
        ))
    }

    pub fn avg_pool2d(
        &mut self,
        x: &TrackedTensor,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = avg_pool2d(&self.ctx, &x.data, kernel, stride, padding)?;
        let in_dims = tensor_dims_i64(&x.data);
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::AvgPool2d {
                x: x.id,
                kernel,
                stride,
                padding,
                in_dims,
            },
        ))
    }

    pub fn adaptive_avg_pool2d(
        &mut self,
        x: &TrackedTensor,
        out_hw: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = adaptive_avg_pool2d(&self.ctx, &x.data, out_hw)?;
        let in_dims = tensor_dims_i64(&x.data);
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::AdaptiveAvgPool2d { x: x.id, in_dims },
        ))
    }

    pub fn gcn_aggregate(
        &mut self,
        x: &TrackedTensor,
        edge_src: &DenseTensor,
        edge_dst: &DenseTensor,
        edge_weight: &DenseTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = gcn_aggregate(&self.ctx, &x.data, edge_src, edge_dst, edge_weight)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::GcnAggregate {
                x: x.id,
                edge_src: edge_src.clone(),
                edge_dst: edge_dst.clone(),
                edge_weight: edge_weight.clone(),
            },
        ))
    }

    /// Pure-functional LIF Spiking Neuron step with exact multi-output BPTT surrogate adjoint.
    /// Returns `(spikes, v_next)`.
    pub fn lif_step(
        &mut self,
        x: &TrackedTensor,
        v_prev: &TrackedTensor,
        beta: f32,
        threshold: f32,
        surrogate_alpha: f32,
    ) -> ComputeResult<(TrackedTensor, TrackedTensor)> {
        let (spikes, v_next, v_pre) = lif_step(&self.ctx, &x.data, &v_prev.data, beta, threshold)?;
        let req = x.requires_grad || v_prev.requires_grad;
        let v_next_id = NodeId(self.nodes.len() + 1);
        let spikes_t = self.push(
            spikes,
            req,
            OpRecord::LifSpikes {
                x: x.id,
                v_prev: v_prev.id,
                v_pre,
                v_next_id,
                beta,
                threshold,
                surrogate_alpha,
            },
        );
        let v_next_t = self.push(v_next, req, OpRecord::LifVNext);
        debug_assert_eq!(v_next_t.id, v_next_id);
        Ok((spikes_t, v_next_t))
    }

    pub fn conv3d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: [usize; 3],
        padding: [usize; 3],
    ) -> ComputeResult<TrackedTensor> {
        let out = conv3d(&self.ctx, &x.data, &w.data, bias.map(|b| &b.data), stride, padding)?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::Conv3d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn conv_transpose2d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = conv_transpose2d(
            &self.ctx,
            &x.data,
            &w.data,
            bias.map(|b| &b.data),
            stride,
            padding,
        )?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::ConvTranspose2d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deform_conv2d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        offset: &TrackedTensor,
        mask: &TrackedTensor,
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = deform_conv2d(
            &self.ctx,
            &x.data,
            &w.data,
            &offset.data,
            &mask.data,
            stride,
            padding,
        )?;
        let req = x.requires_grad || w.requires_grad || offset.requires_grad || mask.requires_grad;
        let op = if req {
            OpRecord::DeformConv2d {
                x: x.id,
                w: w.id,
                offset: offset.id,
                mask: mask.id,
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                offset_val: offset.data.clone(),
                mask_val: mask.data.clone(),
                stride,
                padding,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn spectral_conv1d(
        &mut self,
        x: &TrackedTensor,
        w_real: &TrackedTensor,
        w_imag: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = spectral_conv1d(&self.ctx, &x.data, &w_real.data, &w_imag.data)?;
        let req = x.requires_grad || w_real.requires_grad || w_imag.requires_grad;
        let op = if req {
            OpRecord::SpectralConv1d {
                x: x.id,
                w_real: w_real.id,
                w_imag: w_imag.id,
                x_val: x.data.clone(),
                wr_val: w_real.data.clone(),
                wi_val: w_imag.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn ssm_scan(
        &mut self,
        x: &TrackedTensor,
        a: &TrackedTensor,
        b_in: &TrackedTensor,
        c_out: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let (out, h_states) = ssm_scan(&self.ctx, &x.data, &a.data, &b_in.data, &c_out.data)?;
        let req = x.requires_grad || a.requires_grad || b_in.requires_grad || c_out.requires_grad;
        let op = if req {
            OpRecord::SsmScan {
                x: x.id,
                a: a.id,
                b_in: b_in.id,
                c_out: c_out.id,
                x_val: x.data.clone(),
                a_val: a.data.clone(),
                b_val: b_in.data.clone(),
                c_val: c_out.data.clone(),
                h_states,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn ctc_loss(
        &mut self,
        logits: &TrackedTensor,
        targets: &[Vec<u32>],
        blank: u32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogits) = ctc_loss_fwd_bwd(&self.ctx, &logits.data, targets, blank)?;
        Ok((loss, self.push_scalar_loss(logits, dlogits)))
    }

    pub fn triplet_margin_loss(
        &mut self,
        anchor: &TrackedTensor,
        positive: &TrackedTensor,
        negative: &TrackedTensor,
        margin: f32,
        eps: f32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, da, dp, dn) = triplet_margin_loss_fwd_bwd(
            &self.ctx,
            &anchor.data,
            &positive.data,
            &negative.data,
            margin,
            eps,
        )?;
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            requires_grad: anchor.requires_grad || positive.requires_grad || negative.requires_grad,
            op: OpRecord::TripletLoss {
                a: anchor.id,
                p: positive.id,
                n: negative.id,
                da,
                dp,
                dn,
            },
        });
        Ok((loss, id))
    }

    pub fn e3_cg_tp(
        &mut self,
        x: &TrackedTensor,
        y_sh: &TrackedTensor,
        w: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = e3_cg_tp(&self.ctx, &x.data, &y_sh.data, &w.data)?;
        let req = x.requires_grad || y_sh.requires_grad || w.requires_grad;
        let op = if req {
            OpRecord::E3CgTp {
                x: x.id,
                y_sh: y_sh.id,
                w: w.id,
                x_val: x.data.clone(),
                y_sh_val: y_sh.data.clone(),
                w_val: w.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn sparse_conv3d(
        &mut self,
        feats: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        rulebook: &VoxelRulebook,
    ) -> ComputeResult<TrackedTensor> {
        let out = sparse_conv3d_rulebook(
            &self.ctx,
            &feats.data,
            &w.data,
            bias.map(|b| &b.data),
            rulebook,
        )?;
        let req = feats.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::SparseConv3d {
                feats: feats.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                feats_val: feats.data.clone(),
                w_val: w.data.clone(),
                rulebook: rulebook.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    /// Runs reverse-mode automatic differentiation starting from any scalar loss node
    /// (`CrossEntropy`, `MSE`, `L1`, `Huber`, `BCEWithLogits`, `KLDiv`, `CTC`, `TripletMargin`).
    pub fn backward_from_loss(&self, loss_id: NodeId) -> ComputeResult<GradStore> {
        let mut store = GradStore {
            grads: vec![None; self.nodes.len()],
        };
        match &self.nodes[loss_id.0].op {
            OpRecord::CrossEntropy { logits, dlogits } => {
                if self.nodes[logits.0].requires_grad {
                    store.accumulate(&self.ctx, *logits, dlogits.clone())?;
                }
            }
            OpRecord::TripletLoss { a, p, n, da, dp, dn } => {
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
            _ => {}
        }
        self.sweep_reverse(loss_id.0.saturating_sub(1), &mut store)?;
        Ok(store)
    }

    /// Runs reverse-mode automatic differentiation from any tensor node with an explicit upstream `grad_out`.
    pub fn backward(&self, root: &TrackedTensor, grad_out: DenseTensor) -> ComputeResult<GradStore> {
        let mut store = GradStore {
            grads: vec![None; self.nodes.len()],
        };
        store.grads[root.id.0] = Some(grad_out);
        self.sweep_reverse(root.id.0, &mut store)?;
        Ok(store)
    }

    fn sweep_reverse(&self, start_idx: usize, store: &mut GradStore) -> ComputeResult<()> {
        for idx in (0..=start_idx).rev() {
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
                    continue;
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
                continue;
            }

            let Some(dy) = store.grads[idx].clone() else {
                continue;
            };
            match &self.nodes[idx].op {
                OpRecord::Leaf
                | OpRecord::CrossEntropy { .. }
                | OpRecord::TripletLoss { .. }
                | OpRecord::LifVNext
                | OpRecord::LifSpikes { .. } => {}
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
                OpRecord::Conv3d {
                    x,
                    w,
                    bias,
                    x_val,
                    w_val,
                    stride,
                    padding,
                } => {
                    let (dx, dw, db) =
                        conv3d_bwd(&self.ctx, &dy, x_val, w_val, bias.is_some(), *stride, *padding)?;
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
                OpRecord::ConvTranspose2d {
                    x,
                    w,
                    bias,
                    x_val,
                    w_val,
                    stride,
                    padding,
                } => {
                    let (dx, dw, db) = conv_transpose2d_bwd(
                        &self.ctx,
                        &dy,
                        x_val,
                        w_val,
                        bias.is_some(),
                        *stride,
                        *padding,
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
                OpRecord::DeformConv2d {
                    x,
                    w,
                    offset,
                    mask,
                    x_val,
                    w_val,
                    offset_val,
                    mask_val,
                    stride,
                    padding,
                } => {
                    let (dx, dw, doff, dm) = deform_conv2d_bwd(
                        &self.ctx,
                        &dy,
                        x_val,
                        w_val,
                        offset_val,
                        mask_val,
                        *stride,
                        *padding,
                    )?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                    if self.nodes[offset.0].requires_grad {
                        store.accumulate(&self.ctx, *offset, doff)?;
                    }
                    if self.nodes[mask.0].requires_grad {
                        store.accumulate(&self.ctx, *mask, dm)?;
                    }
                }
                OpRecord::SpectralConv1d {
                    x,
                    w_real,
                    w_imag,
                    x_val,
                    wr_val,
                    wi_val,
                } => {
                    let (dx, dwr, dwi) =
                        spectral_conv1d_bwd(&self.ctx, &dy, x_val, wr_val, wi_val)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w_real.0].requires_grad {
                        store.accumulate(&self.ctx, *w_real, dwr)?;
                    }
                    if self.nodes[w_imag.0].requires_grad {
                        store.accumulate(&self.ctx, *w_imag, dwi)?;
                    }
                }
                OpRecord::SsmScan {
                    x,
                    a,
                    b_in,
                    c_out,
                    x_val,
                    a_val,
                    b_val,
                    c_val,
                    h_states,
                } => {
                    let (dx, da, db, dc) =
                        ssm_scan_bwd(&self.ctx, &dy, x_val, a_val, b_val, c_val, h_states)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[a.0].requires_grad {
                        store.accumulate(&self.ctx, *a, da)?;
                    }
                    if self.nodes[b_in.0].requires_grad {
                        store.accumulate(&self.ctx, *b_in, db)?;
                    }
                    if self.nodes[c_out.0].requires_grad {
                        store.accumulate(&self.ctx, *c_out, dc)?;
                    }
                }
                OpRecord::E3CgTp {
                    x,
                    y_sh,
                    w,
                    x_val,
                    y_sh_val,
                    w_val,
                } => {
                    let (dx, dysh, dw) = e3_cg_tp_bwd(&self.ctx, &dy, x_val, y_sh_val, w_val)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[y_sh.0].requires_grad {
                        store.accumulate(&self.ctx, *y_sh, dysh)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                }
                OpRecord::SparseConv3d {
                    feats,
                    w,
                    bias,
                    feats_val,
                    w_val,
                    rulebook,
                } => {
                    let (df, dw, db) = sparse_conv3d_rulebook_bwd(
                        &self.ctx,
                        &dy,
                        feats_val,
                        w_val,
                        bias.is_some(),
                        rulebook,
                    )?;
                    if self.nodes[feats.0].requires_grad {
                        store.accumulate(&self.ctx, *feats, df)?;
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
            }
        }
        Ok(())
    }
}

fn tensor_dims_i64(t: &DenseTensor) -> Vec<i64> {
    let d = t.dims();
    (0..t.rank()).map(|i| d[i] as i64).collect()
}
