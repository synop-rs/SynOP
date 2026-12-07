//! Reverse-mode Automatic Differentiation Tape & VJP Engine (`Tape`, `TrackedTensor`, `GradStore`).
//!
//! Operates directly on device-resident `DenseTensor`s (`CPU` or `CUDA`) with zero host roundtrips
//! during the backward sweep and automatic fan-out gradient accumulation for residual skip paths.

use std::sync::Arc;

use synop_compute::{
    ComputeContext, ComputeResult, DenseTensor, add, cast_bf16_to_f32, cast_f32_to_bf16,
    cross_entropy_fwd_bwd, embedding, embedding_bwd, matmul_ex, rmsnorm, rmsnorm_bwd, rope,
    rope_bwd, sdpa, sdpa_bwd, softmax, softmax_bwd, swiglu, swiglu_bwd, transpose_12,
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
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            requires_grad: logits.requires_grad,
            op: OpRecord::CrossEntropy {
                logits: logits.id,
                dlogits,
            },
        });
        Ok((loss, id))
    }

    /// Runs reverse-mode automatic differentiation starting from a scalar loss node (`CrossEntropy`).
    pub fn backward_from_loss(&self, loss_id: NodeId) -> ComputeResult<GradStore> {
        let mut store = GradStore {
            grads: vec![None; self.nodes.len()],
        };
        if let OpRecord::CrossEntropy { logits, dlogits } = &self.nodes[loss_id.0].op {
            if self.nodes[logits.0].requires_grad {
                store.accumulate(&self.ctx, *logits, dlogits.clone())?;
            }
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
            let Some(dy) = store.grads[idx].clone() else {
                continue;
            };
            match &self.nodes[idx].op {
                OpRecord::Leaf | OpRecord::CrossEntropy { .. } => {}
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
            }
        }
        Ok(())
    }
}
