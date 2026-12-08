//! Dense Arena Static SSA Graph IR (`ValueId`, `NodeId`, `IrOp`, `IrGraph`, `GraphBuilder`)
//! with Forward, Reverse-Mode Backward, Checkpoint Group, and Rematerialization Epoch support.

use synop_compute::{ActivationOp, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;
use synop_opschema::TensorShapeSpec;

use crate::fusion::FusedRegionIr;

/// Dense SSA value identifier inside an [`IrGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

/// Dense topological node identifier inside an [`IrGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u32);

/// Metadata for a single SSA tensor value.
#[derive(Clone, Debug)]
pub struct ValueMeta {
    pub dims: Vec<i64>,
    pub dtype: ScalarDType,
    pub numel: usize,
    pub producer: Option<NodeId>,
}

/// Static SSA operations supported by `synop-graph` (forward, fused, loss, and backward).
#[derive(Clone, Debug)]
pub enum IrOp {
    /// External graph input bound to input slot `slot`.
    Input { slot: usize },
    /// Mutable/trainable device-resident weight bound to `params[param_idx]`.
    Param { param_idx: usize, name: String },
    /// Elementwise `a + b`.
    Add { a: ValueId, b: ValueId },
    /// Elementwise `a - b`.
    Sub { a: ValueId, b: ValueId },
    /// Elementwise `a * b`.
    Mul { a: ValueId, b: ValueId },
    /// Elementwise `x * factor`.
    Scale { x: ValueId, factor_bits: u32 },
    /// Elementwise unary activation (`Relu`/`Gelu`/`Silu`/`Sigmoid`/`Tanh`).
    Activation { x: ValueId, op: ActivationOp },
    /// Elementwise unary activation backward: `dy * act'(x)`.
    ActivationBwd { dy: ValueId, x: ValueId, op: ActivationOp },
    /// RMSNorm: `y = x * rsqrt(mean(x^2) + eps) * w`.
    RmsNorm { x: ValueId, w: ValueId, eps_bits: u32 },
    /// RMSNorm backward (`outputs = [dx, dw]`, recomputes `rstd` on-the-fly with zero saved state).
    RmsNormBwd {
        dy: ValueId,
        x: ValueId,
        w: ValueId,
        eps_bits: u32,
    },
    /// General matrix multiplication `op(a) @ op(b)`.
    MatMul {
        a: ValueId,
        b: ValueId,
        transpose_a: bool,
        transpose_b: bool,
    },
    /// Channel/feature broadcast bias addition `x + bias` along `axis`.
    AddBias { x: ValueId, bias: ValueId, axis: usize },
    /// Bias gradient reduction over all axes except `axis`.
    BiasBwd { dy: ValueId, axis: usize, dim: usize },
    /// SwiGLU gated activation `silu(gate) * up`.
    SwiGlu { gate: ValueId, up: ValueId },
    /// SwiGLU backward (`outputs = [dgate, dup]`).
    SwiGluBwd {
        dy: ValueId,
        gate: ValueId,
        up: ValueId,
    },
    /// MSE loss + gradient (`outputs = [loss_scalar(1), dpred]`).
    MseLossGrad { pred: ValueId, target: ValueId },
    /// Cross-Entropy loss + gradient (`logits[S, V]`, `targets U32[S]` -> `[loss(1), dlogits]`).
    CrossEntropyLossGrad { logits: ValueId, targets: ValueId },
    /// Token embedding lookup (`table[V, D]`, `ids U32[S]` -> `[S, D]`).
    Embedding { table: ValueId, ids: ValueId },
    /// Token embedding backward (`dy[S, D]`, `ids U32[S]` -> `dtable[V, D]`).
    EmbeddingBwd {
        dy: ValueId,
        ids: ValueId,
        vocab: usize,
    },
    /// Rotary Positional Embedding on `[S, H*D_h]`.
    Rope {
        x: ValueId,
        num_heads: usize,
        head_dim: usize,
        theta_bits: u32,
    },
    /// RoPE backward (inverse rotation).
    RopeBwd {
        dy: ValueId,
        num_heads: usize,
        head_dim: usize,
        theta_bits: u32,
    },
    /// Causal multi-head Scaled Dot-Product Attention on `[S, H*D_h]`.
    CausalSdpa {
        q: ValueId,
        k: ValueId,
        v: ValueId,
        num_heads: usize,
        head_dim: usize,
    },
    /// Causal SDPA backward (`outputs = [dq, dk, dv]`).
    CausalSdpaBwd {
        dy: ValueId,
        q: ValueId,
        k: ValueId,
        v: ValueId,
        o: ValueId,
        num_heads: usize,
        head_dim: usize,
    },
    /// **Fused** multi-output residual + RMSNorm (`outputs = [residual, normed]`):
    /// single-pass read of `(a, b, w)` writing both `a + b` and `rmsnorm(a + b, w, eps)`.
    FusedAddRmsNorm {
        a: ValueId,
        b: ValueId,
        w: ValueId,
        eps_bits: u32,
    },
    /// **Fused** bias addition + activation: single-pass `act(x + bias)`.
    FusedBiasAct {
        x: ValueId,
        bias: ValueId,
        axis: usize,
        op: ActivationOp,
    },
    /// Elementwise `a / b`.
    Div { a: ValueId, b: ValueId },
    /// Elementwise `x + val`.
    AddConst { x: ValueId, val_bits: u32 },
    /// Elementwise fused multiply-add `a * b + c`.
    MulAdd { a: ValueId, b: ValueId, c: ValueId },
    /// Elementwise `-x`.
    Neg { x: ValueId },
    /// Elementwise `|x|`.
    Abs { x: ValueId },
    /// Elementwise `sqrt(x)`.
    Sqrt { x: ValueId },
    /// Elementwise `1 / sqrt(x + eps)`.
    Rsqrt { x: ValueId, eps_bits: u32 },
    /// Elementwise `exp(x)`.
    Exp { x: ValueId },
    /// Gemma2 / DiffusionGemma logit softcapping: `cap * tanh(x / cap)`.
    Softcap { x: ValueId, cap_bits: u32 },
    /// Elementwise clamp `[min, max]`.
    Clamp {
        x: ValueId,
        min_bits: u32,
        max_bits: u32,
    },
    /// Frontier Pillar 1 Gated Residual mix: `h + sigmoid(gate_raw) * f_x`.
    GatedResidualMix {
        h: ValueId,
        f_x: ValueId,
        gate_raw: ValueId,
    },
    /// Generalized arbitrary-DAG fused subgraph compiled by Phase J1/J2.
    FusedRegion { region: Box<FusedRegionIr> },
}

impl IrOp {
    pub fn is_source(&self) -> bool {
        matches!(self, Self::Input { .. } | Self::Param { .. })
    }

    pub fn inputs(&self) -> Vec<ValueId> {
        match self {
            Self::Input { .. } | Self::Param { .. } => Vec::new(),
            Self::Add { a, b }
            | Self::Sub { a, b }
            | Self::Mul { a, b }
            | Self::Div { a, b }
            | Self::MatMul { a, b, .. } => vec![*a, *b],
            Self::Scale { x, .. }
            | Self::AddConst { x, .. }
            | Self::Neg { x }
            | Self::Abs { x }
            | Self::Sqrt { x }
            | Self::Rsqrt { x, .. }
            | Self::Exp { x }
            | Self::Softcap { x, .. }
            | Self::Clamp { x, .. }
            | Self::Activation { x, .. } => vec![*x],
            Self::MulAdd { a, b, c } => vec![*a, *b, *c],
            Self::GatedResidualMix { h, f_x, gate_raw } => vec![*h, *f_x, *gate_raw],
            Self::ActivationBwd { dy, x, .. } => vec![*dy, *x],
            Self::RmsNorm { x, w, .. } => vec![*x, *w],
            Self::RmsNormBwd { dy, x, w, .. } => vec![*dy, *x, *w],
            Self::AddBias { x, bias, .. } | Self::FusedBiasAct { x, bias, .. } => vec![*x, *bias],
            Self::BiasBwd { dy, .. } => vec![*dy],
            Self::SwiGlu { gate, up } => vec![*gate, *up],
            Self::SwiGluBwd { dy, gate, up } => vec![*dy, *gate, *up],
            Self::MseLossGrad { pred, target } => vec![*pred, *target],
            Self::CrossEntropyLossGrad { logits, targets } => vec![*logits, *targets],
            Self::Embedding { table, ids } => vec![*table, *ids],
            Self::EmbeddingBwd { dy, ids, .. } => vec![*dy, *ids],
            Self::Rope { x, .. } => vec![*x],
            Self::RopeBwd { dy, .. } => vec![*dy],
            Self::CausalSdpa { q, k, v, .. } => vec![*q, *k, *v],
            Self::CausalSdpaBwd { dy, q, k, v, o, .. } => vec![*dy, *q, *k, *v, *o],
            Self::FusedAddRmsNorm { a, b, w, .. } => vec![*a, *b, *w],
            Self::FusedRegion { region } => region.external_inputs.clone(),
        }
    }

    pub fn remap_inputs(&mut self, map: &[ValueId]) {
        let r = |v: &mut ValueId| {
            *v = map[v.0 as usize];
        };
        match self {
            Self::Input { .. } | Self::Param { .. } => {}
            Self::Add { a, b }
            | Self::Sub { a, b }
            | Self::Mul { a, b }
            | Self::Div { a, b }
            | Self::MatMul { a, b, .. } => {
                r(a);
                r(b);
            }
            Self::Scale { x, .. }
            | Self::AddConst { x, .. }
            | Self::Neg { x }
            | Self::Abs { x }
            | Self::Sqrt { x }
            | Self::Rsqrt { x, .. }
            | Self::Exp { x }
            | Self::Softcap { x, .. }
            | Self::Clamp { x, .. }
            | Self::Activation { x, .. } => r(x),
            Self::MulAdd { a, b, c } => {
                r(a);
                r(b);
                r(c);
            }
            Self::GatedResidualMix { h, f_x, gate_raw } => {
                r(h);
                r(f_x);
                r(gate_raw);
            }
            Self::ActivationBwd { dy, x, .. } => {
                r(dy);
                r(x);
            }
            Self::RmsNorm { x, w, .. } => {
                r(x);
                r(w);
            }
            Self::RmsNormBwd { dy, x, w, .. } => {
                r(dy);
                r(x);
                r(w);
            }
            Self::AddBias { x, bias, .. } | Self::FusedBiasAct { x, bias, .. } => {
                r(x);
                r(bias);
            }
            Self::BiasBwd { dy, .. } => r(dy),
            Self::SwiGlu { gate, up } => {
                r(gate);
                r(up);
            }
            Self::SwiGluBwd { dy, gate, up } => {
                r(dy);
                r(gate);
                r(up);
            }
            Self::MseLossGrad { pred, target } => {
                r(pred);
                r(target);
            }
            Self::CrossEntropyLossGrad { logits, targets } => {
                r(logits);
                r(targets);
            }
            Self::Embedding { table, ids } => {
                r(table);
                r(ids);
            }
            Self::EmbeddingBwd { dy, ids, .. } => {
                r(dy);
                r(ids);
            }
            Self::Rope { x, .. } => r(x),
            Self::RopeBwd { dy, .. } => r(dy),
            Self::CausalSdpa { q, k, v, .. } => {
                r(q);
                r(k);
                r(v);
            }
            Self::CausalSdpaBwd { dy, q, k, v, o, .. } => {
                r(dy);
                r(q);
                r(k);
                r(v);
                r(o);
            }
            Self::FusedAddRmsNorm { a, b, w, .. } => {
                r(a);
                r(b);
                r(w);
            }
            Self::FusedRegion { region } => {
                for v in &mut region.external_inputs {
                    r(v);
                }
            }
        }
    }
}

/// A single SSA graph node (supports multi-output ops, checkpoint segments, and remat epochs).
#[derive(Clone, Debug)]
pub struct IrNode {
    pub id: NodeId,
    pub op: IrOp,
    pub outputs: Vec<ValueId>,
    pub alive: bool,
    /// Optional gradient-checkpointing segment ID assigned during tracing/building.
    pub checkpoint_group: Option<u32>,
    /// Rematerialization epoch (`0` = original forward/backward; `> 0` = rematerialized segment).
    /// CSE is strictly scoped by `remat_epoch` so rematerialized activations are never merged
    /// back into original forward nodes (which would defeat checkpoint VRAM savings).
    pub remat_epoch: u32,
}

/// Static SSA computation graph owned in dense contiguous arenas.
#[derive(Clone)]
pub struct IrGraph {
    pub values: Vec<ValueMeta>,
    pub nodes: Vec<IrNode>,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    pub params: Vec<DenseTensor>,
}

impl IrGraph {
    /// Counts live compute operations (excluding `Input` and `Param` sources).
    pub fn live_compute_ops(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| n.alive && !n.op.is_source())
            .count()
    }

    /// Appends a new SSA value into the arena and returns its [`ValueId`].
    pub fn push_value(
        &mut self,
        dims: Vec<i64>,
        dtype: ScalarDType,
        producer: Option<NodeId>,
    ) -> ComputeResult<ValueId> {
        let spec = TensorShapeSpec::from_concrete(&dims)?;
        let numel = spec
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("graph tensor numel overflow"))?
            as usize;
        let id = ValueId(self.values.len() as u32);
        self.values.push(ValueMeta {
            dims,
            dtype,
            numel,
            producer,
        });
        Ok(id)
    }

    /// Appends a new SSA node with one or more outputs into the arena.
    pub fn push_node(
        &mut self,
        op: IrOp,
        out_specs: &[(Vec<i64>, ScalarDType)],
        checkpoint_group: Option<u32>,
        remat_epoch: u32,
    ) -> ComputeResult<Vec<ValueId>> {
        let nid = NodeId(self.nodes.len() as u32);
        let mut outputs = Vec::with_capacity(out_specs.len());
        for (dims, dtype) in out_specs {
            outputs.push(self.push_value(dims.clone(), *dtype, Some(nid))?);
        }
        self.nodes.push(IrNode {
            id: nid,
            op,
            outputs: outputs.clone(),
            alive: true,
            checkpoint_group,
            remat_epoch,
        });
        Ok(outputs)
    }
}

/// Ergonomic SSA Graph Builder with automatic shape/dtype validation and checkpoint scoping.
#[derive(Default)]
pub struct GraphBuilder {
    values: Vec<ValueMeta>,
    nodes: Vec<IrNode>,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    params: Vec<DenseTensor>,
    active_checkpoint: Option<u32>,
    next_checkpoint_id: u32,
}

impl GraphBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Begins a gradient checkpointing segment; all nodes emitted until [`end_checkpoint`]
    /// are eligible for activation rematerialization during reverse-mode autodiff.
    pub fn begin_checkpoint(&mut self) -> u32 {
        let gid = self.next_checkpoint_id;
        self.next_checkpoint_id += 1;
        self.active_checkpoint = Some(gid);
        gid
    }

    pub fn end_checkpoint(&mut self) {
        self.active_checkpoint = None;
    }

    fn alloc_value(
        &mut self,
        dims: Vec<i64>,
        dtype: ScalarDType,
        producer: Option<NodeId>,
    ) -> ComputeResult<ValueId> {
        let spec = TensorShapeSpec::from_concrete(&dims)?;
        let numel = spec
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("graph tensor numel overflow"))?
            as usize;
        let id = ValueId(self.values.len() as u32);
        self.values.push(ValueMeta {
            dims,
            dtype,
            numel,
            producer,
        });
        Ok(id)
    }

    fn push_unary_out(
        &mut self,
        op: IrOp,
        dims: Vec<i64>,
        dtype: ScalarDType,
    ) -> ComputeResult<ValueId> {
        let nid = NodeId(self.nodes.len() as u32);
        let vid = self.alloc_value(dims, dtype, Some(nid))?;
        let ckpt = if op.is_source() {
            None
        } else {
            self.active_checkpoint
        };
        self.nodes.push(IrNode {
            id: nid,
            op,
            outputs: vec![vid],
            alive: true,
            checkpoint_group: ckpt,
            remat_epoch: 0,
        });
        Ok(vid)
    }

    pub fn value_meta(&self, v: ValueId) -> &ValueMeta {
        &self.values[v.0 as usize]
    }

    pub fn input(&mut self, dims: &[i64], dtype: ScalarDType) -> ComputeResult<ValueId> {
        let slot = self.inputs.len();
        let vid = self.push_unary_out(IrOp::Input { slot }, dims.to_vec(), dtype)?;
        self.inputs.push(vid);
        Ok(vid)
    }

    pub fn param(&mut self, name: impl Into<String>, tensor: DenseTensor) -> ComputeResult<ValueId> {
        let param_idx = self.params.len();
        let dims: Vec<i64> = (0..tensor.rank()).map(|i| tensor.dims()[i] as i64).collect();
        let dtype = tensor.dtype();
        self.params.push(tensor);
        self.push_unary_out(
            IrOp::Param {
                param_idx,
                name: name.into(),
            },
            dims,
            dtype,
        )
    }

    pub fn add(&mut self, a: ValueId, b: ValueId) -> ComputeResult<ValueId> {
        let ma = self.value_meta(a).clone();
        let mb = self.value_meta(b);
        if ma.dims != mb.dims || ma.dtype != mb.dtype {
            return Err(ComputeError::InvalidArgument("graph add shape/dtype mismatch"));
        }
        self.push_unary_out(IrOp::Add { a, b }, ma.dims, ma.dtype)
    }

    pub fn sub(&mut self, a: ValueId, b: ValueId) -> ComputeResult<ValueId> {
        let ma = self.value_meta(a).clone();
        let mb = self.value_meta(b);
        if ma.dims != mb.dims || ma.dtype != mb.dtype {
            return Err(ComputeError::InvalidArgument("graph sub shape/dtype mismatch"));
        }
        self.push_unary_out(IrOp::Sub { a, b }, ma.dims, ma.dtype)
    }

    pub fn mul(&mut self, a: ValueId, b: ValueId) -> ComputeResult<ValueId> {
        let ma = self.value_meta(a).clone();
        let mb = self.value_meta(b);
        if ma.dims != mb.dims || ma.dtype != mb.dtype {
            return Err(ComputeError::InvalidArgument("graph mul shape/dtype mismatch"));
        }
        self.push_unary_out(IrOp::Mul { a, b }, ma.dims, ma.dtype)
    }

    pub fn scale(&mut self, x: ValueId, factor: f32) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        self.push_unary_out(
            IrOp::Scale {
                x,
                factor_bits: factor.to_bits(),
            },
            mx.dims,
            mx.dtype,
        )
    }

    pub fn div(&mut self, a: ValueId, b: ValueId) -> ComputeResult<ValueId> {
        let ma = self.value_meta(a).clone();
        let mb = self.value_meta(b);
        if ma.dims != mb.dims || ma.dtype != mb.dtype {
            return Err(ComputeError::InvalidArgument("graph div shape/dtype mismatch"));
        }
        self.push_unary_out(IrOp::Div { a, b }, ma.dims, ma.dtype)
    }

    pub fn add_const(&mut self, x: ValueId, val: f32) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        self.push_unary_out(
            IrOp::AddConst {
                x,
                val_bits: val.to_bits(),
            },
            mx.dims,
            mx.dtype,
        )
    }

    pub fn mul_add(&mut self, a: ValueId, b: ValueId, c: ValueId) -> ComputeResult<ValueId> {
        let ma = self.value_meta(a).clone();
        let mb = self.value_meta(b);
        let mc = self.value_meta(c);
        if ma.dims != mb.dims || ma.dims != mc.dims || ma.dtype != mb.dtype || ma.dtype != mc.dtype {
            return Err(ComputeError::InvalidArgument("graph mul_add shape/dtype mismatch"));
        }
        self.push_unary_out(IrOp::MulAdd { a, b, c }, ma.dims, ma.dtype)
    }

    pub fn neg(&mut self, x: ValueId) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        self.push_unary_out(IrOp::Neg { x }, mx.dims, mx.dtype)
    }

    pub fn abs(&mut self, x: ValueId) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        self.push_unary_out(IrOp::Abs { x }, mx.dims, mx.dtype)
    }

    pub fn sqrt(&mut self, x: ValueId) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        self.push_unary_out(IrOp::Sqrt { x }, mx.dims, mx.dtype)
    }

    pub fn rsqrt(&mut self, x: ValueId, eps: f32) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        self.push_unary_out(
            IrOp::Rsqrt {
                x,
                eps_bits: eps.to_bits(),
            },
            mx.dims,
            mx.dtype,
        )
    }

    pub fn exp(&mut self, x: ValueId) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        self.push_unary_out(IrOp::Exp { x }, mx.dims, mx.dtype)
    }

    pub fn softcap(&mut self, x: ValueId, cap: f32) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        self.push_unary_out(
            IrOp::Softcap {
                x,
                cap_bits: cap.to_bits(),
            },
            mx.dims,
            mx.dtype,
        )
    }

    pub fn clamp(&mut self, x: ValueId, min_val: f32, max_val: f32) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        self.push_unary_out(
            IrOp::Clamp {
                x,
                min_bits: min_val.to_bits(),
                max_bits: max_val.to_bits(),
            },
            mx.dims,
            mx.dtype,
        )
    }

    pub fn gated_residual_mix(
        &mut self,
        h: ValueId,
        f_x: ValueId,
        gate_raw: ValueId,
    ) -> ComputeResult<ValueId> {
        let mh = self.value_meta(h).clone();
        let mf = self.value_meta(f_x);
        let mg = self.value_meta(gate_raw);
        if mh.dims != mf.dims || mh.dims != mg.dims || mh.dtype != mf.dtype || mh.dtype != mg.dtype {
            return Err(ComputeError::InvalidArgument(
                "graph gated_residual_mix shape/dtype mismatch",
            ));
        }
        self.push_unary_out(
            IrOp::GatedResidualMix { h, f_x, gate_raw },
            mh.dims,
            mh.dtype,
        )
    }

    pub fn activation(&mut self, x: ValueId, op: ActivationOp) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        self.push_unary_out(IrOp::Activation { x, op }, mx.dims, mx.dtype)
    }

    pub fn rmsnorm(&mut self, x: ValueId, w: ValueId, eps: f32) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        let mw = self.value_meta(w);
        if mw.dims.len() != 1 || mw.dims[0] != *mx.dims.last().unwrap_or(&0) {
            return Err(ComputeError::InvalidArgument("graph rmsnorm weight mismatch"));
        }
        self.push_unary_out(
            IrOp::RmsNorm {
                x,
                w,
                eps_bits: eps.to_bits(),
            },
            mx.dims,
            mx.dtype,
        )
    }

    pub fn matmul(&mut self, a: ValueId, b: ValueId, transpose_b: bool) -> ComputeResult<ValueId> {
        self.matmul_ex(a, b, false, transpose_b)
    }

    pub fn matmul_ex(
        &mut self,
        a: ValueId,
        b: ValueId,
        transpose_a: bool,
        transpose_b: bool,
    ) -> ComputeResult<ValueId> {
        let ma = self.value_meta(a).clone();
        let mb = self.value_meta(b);
        if ma.dims.len() != 2 || mb.dims.len() != 2 {
            return Err(ComputeError::InvalidArgument(
                "graph matmul_ex expects 2D matrices",
            ));
        }
        let (m, k_a) = if transpose_a {
            (ma.dims[1], ma.dims[0])
        } else {
            (ma.dims[0], ma.dims[1])
        };
        let (k_b, n) = if transpose_b {
            (mb.dims[1], mb.dims[0])
        } else {
            (mb.dims[0], mb.dims[1])
        };
        if k_a != k_b {
            return Err(ComputeError::InvalidArgument("graph matmul K dimension mismatch"));
        }
        self.push_unary_out(
            IrOp::MatMul {
                a,
                b,
                transpose_a,
                transpose_b,
            },
            vec![m, n],
            ma.dtype,
        )
    }

    pub fn add_bias(&mut self, x: ValueId, bias: ValueId, axis: usize) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        let mb = self.value_meta(bias);
        if axis >= mx.dims.len() || mb.dims.len() != 1 || mb.dims[0] != mx.dims[axis] {
            return Err(ComputeError::InvalidArgument("graph add_bias axis/shape mismatch"));
        }
        self.push_unary_out(IrOp::AddBias { x, bias, axis }, mx.dims, mx.dtype)
    }

    pub fn swiglu(&mut self, gate: ValueId, up: ValueId) -> ComputeResult<ValueId> {
        let mg = self.value_meta(gate).clone();
        let mu = self.value_meta(up);
        if mg.dims != mu.dims || mg.dtype != mu.dtype {
            return Err(ComputeError::InvalidArgument("graph swiglu shape/dtype mismatch"));
        }
        self.push_unary_out(IrOp::SwiGlu { gate, up }, mg.dims, mg.dtype)
    }

    pub fn embedding(&mut self, table: ValueId, ids: ValueId) -> ComputeResult<ValueId> {
        let mt = self.value_meta(table).clone();
        let mi = self.value_meta(ids).clone();
        self.push_unary_out(IrOp::Embedding { table, ids }, vec![mi.dims[0], mt.dims[1]], mt.dtype)
    }

    pub fn rope(
        &mut self,
        x: ValueId,
        num_heads: usize,
        head_dim: usize,
        theta: f32,
    ) -> ComputeResult<ValueId> {
        let mx = self.value_meta(x).clone();
        self.push_unary_out(
            IrOp::Rope {
                x,
                num_heads,
                head_dim,
                theta_bits: theta.to_bits(),
            },
            mx.dims,
            mx.dtype,
        )
    }

    pub fn causal_sdpa(
        &mut self,
        q: ValueId,
        k: ValueId,
        v: ValueId,
        num_heads: usize,
        head_dim: usize,
    ) -> ComputeResult<ValueId> {
        let mq = self.value_meta(q).clone();
        self.push_unary_out(
            IrOp::CausalSdpa {
                q,
                k,
                v,
                num_heads,
                head_dim,
            },
            mq.dims,
            mq.dtype,
        )
    }

    pub fn set_outputs(&mut self, outputs: &[ValueId]) {
        self.outputs = outputs.to_vec();
    }

    pub fn build(self) -> ComputeResult<IrGraph> {
        if self.outputs.is_empty() {
            return Err(ComputeError::InvalidArgument("graph must specify at least one output"));
        }
        Ok(IrGraph {
            values: self.values,
            nodes: self.nodes,
            inputs: self.inputs,
            outputs: self.outputs,
            params: self.params,
        })
    }
}
