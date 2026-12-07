//! Dynamic Graph Tracer (`GraphTracer`, `TracedTensor`) with Gradient Checkpointing Scopes.
//!
//! Records arbitrary Rust model forward closures (including multi-layer residual blocks and
//! `checkpoint` scopes) into a static SSA [`IrGraph`] with zero runtime computation during tracing.

use synop_compute::{ActivationOp, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;

use crate::ir::{GraphBuilder, IrGraph, ValueId};

/// Lightweight symbolic proxy tensor produced during dynamic tracing.
#[derive(Clone, Debug)]
pub struct TracedTensor {
    id: ValueId,
    dims: Vec<i64>,
    dtype: ScalarDType,
}

impl TracedTensor {
    pub const fn id(&self) -> ValueId {
        self.id
    }
    pub fn dims(&self) -> &[i64] {
        &self.dims
    }
    pub const fn dtype(&self) -> ScalarDType {
        self.dtype
    }
}

/// Dynamic tracing frontend (`torch.fx` / `make_fx` style) that emits a static [`IrGraph`].
#[derive(Default)]
pub struct GraphTracer {
    gb: GraphBuilder,
    param_handles: Vec<(String, TracedTensor)>,
}

impl GraphTracer {
    pub fn new() -> Self {
        Self::default()
    }

    fn wrap(&self, id: ValueId) -> TracedTensor {
        let m = self.gb.value_meta(id);
        TracedTensor {
            id,
            dims: m.dims.clone(),
            dtype: m.dtype,
        }
    }

    pub fn input(&mut self, dims: &[i64], dtype: ScalarDType) -> ComputeResult<TracedTensor> {
        let id = self.gb.input(dims, dtype)?;
        Ok(self.wrap(id))
    }

    pub fn param(
        &mut self,
        name: impl Into<String>,
        tensor: DenseTensor,
    ) -> ComputeResult<TracedTensor> {
        let name_str = name.into();
        let id = self.gb.param(name_str.clone(), tensor)?;
        let handle = self.wrap(id);
        self.param_handles.push((name_str, handle.clone()));
        Ok(handle)
    }

    pub fn traced_params(&self) -> &[(String, TracedTensor)] {
        &self.param_handles
    }

    /// Traces `f` inside an explicit gradient-checkpointing segment.
    /// During `build_backward_graph(..., enable_checkpointing = true)`, all interior activations
    /// inside `f` are discarded during forward and rematerialized on-the-fly during backward!
    pub fn checkpoint<T, F>(&mut self, f: F) -> ComputeResult<T>
    where
        F: FnOnce(&mut Self) -> ComputeResult<T>,
    {
        self.gb.begin_checkpoint();
        let res = f(self);
        self.gb.end_checkpoint();
        res
    }

    pub fn add(&mut self, a: &TracedTensor, b: &TracedTensor) -> ComputeResult<TracedTensor> {
        let id = self.gb.add(a.id, b.id)?;
        Ok(self.wrap(id))
    }

    pub fn sub(&mut self, a: &TracedTensor, b: &TracedTensor) -> ComputeResult<TracedTensor> {
        let id = self.gb.sub(a.id, b.id)?;
        Ok(self.wrap(id))
    }

    pub fn mul(&mut self, a: &TracedTensor, b: &TracedTensor) -> ComputeResult<TracedTensor> {
        let id = self.gb.mul(a.id, b.id)?;
        Ok(self.wrap(id))
    }

    pub fn scale(&mut self, x: &TracedTensor, factor: f32) -> ComputeResult<TracedTensor> {
        let id = self.gb.scale(x.id, factor)?;
        Ok(self.wrap(id))
    }

    pub fn activation(
        &mut self,
        x: &TracedTensor,
        op: ActivationOp,
    ) -> ComputeResult<TracedTensor> {
        let id = self.gb.activation(x.id, op)?;
        Ok(self.wrap(id))
    }

    pub fn relu(&mut self, x: &TracedTensor) -> ComputeResult<TracedTensor> {
        self.activation(x, ActivationOp::Relu)
    }

    pub fn gelu(&mut self, x: &TracedTensor) -> ComputeResult<TracedTensor> {
        self.activation(x, ActivationOp::Gelu)
    }

    pub fn silu(&mut self, x: &TracedTensor) -> ComputeResult<TracedTensor> {
        self.activation(x, ActivationOp::Silu)
    }

    pub fn rmsnorm(
        &mut self,
        x: &TracedTensor,
        w: &TracedTensor,
        eps: f32,
    ) -> ComputeResult<TracedTensor> {
        let id = self.gb.rmsnorm(x.id, w.id, eps)?;
        Ok(self.wrap(id))
    }

    pub fn matmul(
        &mut self,
        a: &TracedTensor,
        b: &TracedTensor,
        transpose_b: bool,
    ) -> ComputeResult<TracedTensor> {
        let id = self.gb.matmul(a.id, b.id, transpose_b)?;
        Ok(self.wrap(id))
    }

    pub fn add_bias(
        &mut self,
        x: &TracedTensor,
        bias: &TracedTensor,
        axis: usize,
    ) -> ComputeResult<TracedTensor> {
        let id = self.gb.add_bias(x.id, bias.id, axis)?;
        Ok(self.wrap(id))
    }

    /// Convenience Linear projection `x @ w^T + bias` (automatically eligible for `FusedBiasAct`).
    pub fn linear(
        &mut self,
        x: &TracedTensor,
        w: &TracedTensor,
        bias: Option<&TracedTensor>,
    ) -> ComputeResult<TracedTensor> {
        let mm = self.matmul(x, w, true)?;
        match bias {
            Some(b) => self.add_bias(&mm, b, 1),
            None => Ok(mm),
        }
    }

    pub fn swiglu(
        &mut self,
        gate: &TracedTensor,
        up: &TracedTensor,
    ) -> ComputeResult<TracedTensor> {
        let id = self.gb.swiglu(gate.id, up.id)?;
        Ok(self.wrap(id))
    }

    pub fn embedding(
        &mut self,
        table: &TracedTensor,
        ids: &TracedTensor,
    ) -> ComputeResult<TracedTensor> {
        let id = self.gb.embedding(table.id, ids.id)?;
        Ok(self.wrap(id))
    }

    pub fn rope(
        &mut self,
        x: &TracedTensor,
        num_heads: usize,
        head_dim: usize,
        theta: f32,
    ) -> ComputeResult<TracedTensor> {
        let id = self.gb.rope(x.id, num_heads, head_dim, theta)?;
        Ok(self.wrap(id))
    }

    pub fn causal_sdpa(
        &mut self,
        q: &TracedTensor,
        k: &TracedTensor,
        v: &TracedTensor,
        num_heads: usize,
        head_dim: usize,
    ) -> ComputeResult<TracedTensor> {
        let id = self.gb.causal_sdpa(q.id, k.id, v.id, num_heads, head_dim)?;
        Ok(self.wrap(id))
    }

    /// Finalizes tracing and returns the static SSA [`IrGraph`].
    pub fn finish(mut self, outputs: &[&TracedTensor]) -> ComputeResult<IrGraph> {
        let out_ids: Vec<ValueId> = outputs.iter().map(|t| t.id).collect();
        self.gb.set_outputs(&out_ids);
        self.gb.build()
    }
}
