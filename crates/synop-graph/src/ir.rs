//! Dense Arena Static SSA Graph IR (`ValueId`, `NodeId`, `IrOp`, `IrGraph`, `GraphBuilder`).

use synop_compute::{ActivationOp, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;
use synop_opschema::TensorShapeSpec;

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

/// Static SSA operations supported by `synop-graph`.
#[derive(Clone, Debug)]
pub enum IrOp {
    /// External graph input bound to input slot `slot`.
    Input { slot: usize },
    /// Immutable device-resident weight/parameter bound to `params[param_idx]`.
    Param { param_idx: usize, name: String },
    /// Elementwise `a + b`.
    Add { a: ValueId, b: ValueId },
    /// Elementwise `a * b`.
    Mul { a: ValueId, b: ValueId },
    /// Elementwise unary activation (`ReLU`/`GELU`/`SiLU`/`Sigmoid`/`Tanh`).
    Activation { x: ValueId, op: ActivationOp },
    /// RMSNorm: `y = x * rsqrt(mean(x^2) + eps) * w`.
    RmsNorm { x: ValueId, w: ValueId, eps_bits: u32 },
    /// Matrix multiplication (`a @ b` or `a @ b^T`).
    MatMul { a: ValueId, b: ValueId, transpose_b: bool },
    /// Channel/feature broadcast bias addition `x + bias` along `axis`.
    AddBias { x: ValueId, bias: ValueId, axis: usize },
    /// SwiGLU gated activation `silu(gate) * up`.
    SwiGlu { gate: ValueId, up: ValueId },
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
}

impl IrOp {
    pub fn is_source(&self) -> bool {
        matches!(self, Self::Input { .. } | Self::Param { .. })
    }

    pub fn inputs(&self) -> Vec<ValueId> {
        match *self {
            Self::Input { .. } | Self::Param { .. } => Vec::new(),
            Self::Add { a, b } | Self::Mul { a, b } | Self::MatMul { a, b, .. } => vec![a, b],
            Self::Activation { x, .. } => vec![x],
            Self::RmsNorm { x, w, .. } => vec![x, w],
            Self::AddBias { x, bias, .. } | Self::FusedBiasAct { x, bias, .. } => vec![x, bias],
            Self::SwiGlu { gate, up } => vec![gate, up],
            Self::FusedAddRmsNorm { a, b, w, .. } => vec![a, b, w],
        }
    }

    pub fn remap_inputs(&mut self, map: &[ValueId]) {
        let r = |v: &mut ValueId| {
            *v = map[v.0 as usize];
        };
        match self {
            Self::Input { .. } | Self::Param { .. } => {}
            Self::Add { a, b } | Self::Mul { a, b } | Self::MatMul { a, b, .. } => {
                r(a);
                r(b);
            }
            Self::Activation { x, .. } => r(x),
            Self::RmsNorm { x, w, .. } => {
                r(x);
                r(w);
            }
            Self::AddBias { x, bias, .. } | Self::FusedBiasAct { x, bias, .. } => {
                r(x);
                r(bias);
            }
            Self::SwiGlu { gate, up } => {
                r(gate);
                r(up);
            }
            Self::FusedAddRmsNorm { a, b, w, .. } => {
                r(a);
                r(b);
                r(w);
            }
        }
    }
}

/// A single SSA graph node (supports multi-output fused ops like `FusedAddRmsNorm`).
#[derive(Clone, Debug)]
pub struct IrNode {
    pub id: NodeId,
    pub op: IrOp,
    pub outputs: Vec<ValueId>,
    pub alive: bool,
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
}

/// Ergonomic SSA Graph Builder with automatic shape & dtype validation.
#[derive(Default)]
pub struct GraphBuilder {
    values: Vec<ValueMeta>,
    nodes: Vec<IrNode>,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    params: Vec<DenseTensor>,
}

impl GraphBuilder {
    pub fn new() -> Self {
        Self::default()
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
        self.nodes.push(IrNode {
            id: nid,
            op,
            outputs: vec![vid],
            alive: true,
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

    pub fn mul(&mut self, a: ValueId, b: ValueId) -> ComputeResult<ValueId> {
        let ma = self.value_meta(a).clone();
        let mb = self.value_meta(b);
        if ma.dims != mb.dims || ma.dtype != mb.dtype {
            return Err(ComputeError::InvalidArgument("graph mul shape/dtype mismatch"));
        }
        self.push_unary_out(IrOp::Mul { a, b }, ma.dims, ma.dtype)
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
        let ma = self.value_meta(a).clone();
        let mb = self.value_meta(b);
        if ma.dims.len() < 2 || mb.dims.len() != 2 {
            return Err(ComputeError::InvalidArgument(
                "graph matmul expects rank>=2 LHS and 2D RHS",
            ));
        }
        let k_a = *ma.dims.last().unwrap();
        let (k_b, n_out) = if transpose_b {
            (mb.dims[1], mb.dims[0])
        } else {
            (mb.dims[0], mb.dims[1])
        };
        if k_a != k_b {
            return Err(ComputeError::InvalidArgument("graph matmul K dimension mismatch"));
        }
        let mut out_dims = ma.dims.clone();
        *out_dims.last_mut().unwrap() = n_out;
        self.push_unary_out(
            IrOp::MatMul { a, b, transpose_b },
            out_dims,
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
