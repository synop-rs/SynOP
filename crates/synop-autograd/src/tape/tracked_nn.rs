use synop_compute::{
    ActivationOp, ComputeResult, DenseTensor, activation, adaptive_avg_pool2d, add, add_bias,
    avg_pool2d, batchnorm2d, bce_with_logits_fwd_bwd, cast_bf16_to_f32, cast_f32_to_bf16, conv1d,
    conv2d, cross_entropy_fwd_bwd, dropout, embedding, groupnorm, huber_loss_fwd_bwd,
    kl_div_fwd_bwd, l1_loss_fwd_bwd, layernorm, matmul_ex, max_pool2d, mse_loss_fwd_bwd, mul,
    rmsnorm, rope, scale_inplace_f32, sdpa, softmax, sub, swiglu, transpose_12, zero_f32,
};
use synop_dtype::ScalarDType;
use synop_opschema::PrecisionPolicy;

use super::Tape;
use super::grad_store::{NodeId, OpRecord, TrackedTensor, tensor_dims_i64};

impl Tape {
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
}
