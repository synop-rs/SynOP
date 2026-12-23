//! Reverse-mode Automatic Differentiation Tape & VJP Engine (`Tape`, `TrackedTensor`, `GradStore`).
//!
//! Operates directly on device-resident `DenseTensor`s (`CPU` or `CUDA`) with zero host roundtrips
//! during the backward sweep and automatic fan-out gradient accumulation for residual skip paths.

mod backward;
mod backward_ext;
mod einsum;
mod grad_api;
mod grad_store;
mod tracked_math;
mod tracked_misc;
mod tracked_nn;

pub use grad_store::{BoundaryVjpFn, GradStore, NodeId, TrackedTensor};

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_opschema::PrecisionPolicy;

use grad_store::{OpRecord, TapeNode};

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

    /// Registers a universal differentiable operator boundary (`OpRecord::CustomVjp`) on the tape.
    ///
    /// Encapsulates any isolated sub-computation — such as definite integration (Leibniz rule),
    /// Neural ODE adjoint (`implicit::NeuralOdeAdjoint`), implicit fixed-point differentiation
    /// (`implicit::ImplicitIftSolver`), activation checkpointing, or a multi-GPU pipeline stage —
    /// as a single tape node with bidirectional `NaN`/`Inf` and shape invariant enforcement.
    pub fn register_boundary(
        &mut self,
        inputs: &[&TrackedTensor],
        output: DenseTensor,
        tag: &'static str,
        vjp: BoundaryVjpFn,
    ) -> ComputeResult<TrackedTensor> {
        Self::validate_host_f32_finite(
            &output,
            "Tape::register_boundary: non-finite boundary output (NaN/Inf)",
        )?;
        let requires_grad = inputs.iter().any(|t| t.requires_grad);
        let input_ids: Vec<NodeId> = inputs.iter().map(|t| t.id).collect();
        let input_shapes: Vec<Vec<usize>> = inputs
            .iter()
            .map(|t| (0..t.data.rank()).map(|i| t.data.dims()[i]).collect())
            .collect();
        Ok(self.push(
            output,
            requires_grad,
            OpRecord::CustomVjp {
                inputs: input_ids,
                input_shapes,
                vjp,
                tag,
                calculus: None,
            },
        ))
    }

    /// Registers a first-class calculus operator boundary (integral / variable-bound Leibniz / ODE)
    /// with explicit [`crate::calculus_op::CalculusMeta`] so the tape and [`crate::DifferentialTransform`]
    /// can inspect, audit, and control differentiation across integration boundaries.
    pub fn register_calculus_boundary(
        &mut self,
        inputs: &[&TrackedTensor],
        output: DenseTensor,
        calculus: crate::calculus_op::CalculusMeta,
        tag: &'static str,
        vjp: BoundaryVjpFn,
    ) -> ComputeResult<TrackedTensor> {
        Self::validate_host_f32_finite(
            &output,
            "Tape::register_calculus_boundary: non-finite boundary output (NaN/Inf)",
        )?;
        let requires_grad = inputs.iter().any(|t| t.requires_grad);
        let input_ids: Vec<NodeId> = inputs.iter().map(|t| t.id).collect();
        let input_shapes: Vec<Vec<usize>> = inputs
            .iter()
            .map(|t| (0..t.data.rank()).map(|i| t.data.dims()[i]).collect())
            .collect();
        Ok(self.push(
            output,
            requires_grad,
            OpRecord::CustomVjp {
                inputs: input_ids,
                input_shapes,
                vjp,
                tag,
                calculus: Some(calculus),
            },
        ))
    }

    /// Returns total number of nodes currently recorded on this tape.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if no nodes have been recorded on this tape.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Inspects a specific tape node to check whether it is a first-class calculus operator.
    pub fn calculus_op_of(&self, id: NodeId) -> Option<crate::calculus_op::CalculusNodeInfo> {
        let node = self.nodes.get(id.0)?;
        if let OpRecord::CustomVjp {
            tag,
            calculus: Some(meta),
            ..
        } = &node.op
        {
            Some(crate::calculus_op::CalculusNodeInfo {
                node_id: id,
                kind: meta.kind,
                policy: meta.policy,
                tag,
            })
        } else {
            None
        }
    }

    /// Lists all first-class calculus operator nodes (integrals, variable-bound integrals, ODEs)
    /// recorded on this tape in forward execution order.
    pub fn calculus_ops(&self) -> Vec<crate::calculus_op::CalculusNodeInfo> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(idx, node)| match &node.op {
                OpRecord::CustomVjp {
                    tag,
                    calculus: Some(meta),
                    ..
                } => Some(crate::calculus_op::CalculusNodeInfo {
                    node_id: NodeId(idx),
                    kind: meta.kind,
                    policy: meta.policy,
                    tag,
                }),
                _ => None,
            })
            .collect()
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

    /// NumericFirewall: validates that a host-accessible FP32 tensor contains no NaN/Inf.
    #[inline]
    fn validate_host_f32_finite(t: &DenseTensor, msg: &'static str) -> ComputeResult<()> {
        if let Ok(slice) = t.as_host_f32() {
            synop_dtype::validate_slice_f32(slice)
                .map_err(|_| ComputeError::InvalidArgument(msg))?;
        }
        Ok(())
    }
}
