//! Part 6 (`106`–`108`, `112`): Dyn-compatible (`0 E0191`) `Module` & `UnaryModule` traits,
//! `ExecMode`, `ForwardCtx`, `Sequential`, `ResidualBlock`, `Flatten`, `Activation`, and `Dropout`.

use synop_autograd::{Tape, TrackedTensor};
use synop_compute::{ActivationOp, ComputeContext, ComputeResult, DenseTensor, activation, add};

use crate::layers::{Linear, RmsNorm};

/// Explicit execution mode passed by value (zero TLS `torch.no_grad()` / `model.training` races).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecMode {
    Train,
    Eval,
}

/// Pure `Copy` execution context passed to modules (stateless Philox RNG seed + `ExecMode`).
#[derive(Clone, Copy, Debug)]
pub struct ForwardCtx {
    pub mode: ExecMode,
    pub rng_seed: u64,
}

impl ForwardCtx {
    pub const fn train(seed: u64) -> Self {
        Self {
            mode: ExecMode::Train,
            rng_seed: seed,
        }
    }
    pub const fn eval() -> Self {
        Self {
            mode: ExecMode::Eval,
            rng_seed: 0,
        }
    }
}

/// Core structural Module trait (0 associated types -> 100% dyn-compatible, `0 E0191`).
pub trait Module: Send + Sync {
    fn param_refs(&self) -> Vec<&DenseTensor>;
    fn param_muts(&mut self) -> Vec<&mut DenseTensor>;
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)>;
    fn as_any(&self) -> Option<&dyn core::any::Any> {
        None
    }
}

/// Single-tensor forward Module trait enabling `Sequential` (`Vec<Box<dyn UnaryModule>>`) and `ResidualBlock`.
pub trait UnaryModule: Module {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor>;

    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor>;
}

// Implement `Module` & `UnaryModule` for `Linear` and `RmsNorm`.
impl Module for Linear {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = vec![&self.weight];
        if let Some(b) = &self.bias {
            v.push(b);
        }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = vec![&mut self.weight];
        if let Some(b) = &mut self.bias {
            v.push(b);
        }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let mut v = vec![(format!("{p}weight"), &self.weight)];
        if let Some(b) = &self.bias {
            v.push((format!("{p}bias"), b));
        }
        v
    }
    fn as_any(&self) -> Option<&dyn core::any::Any> {
        Some(self)
    }
}

impl UnaryModule for Linear {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        Linear::forward_train(self, tape, x, param_leaves)
    }

    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        Linear::forward_infer(self, ctx, x)
    }
}

impl Module for RmsNorm {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.weight]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.weight]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let key = if prefix.is_empty() {
            "weight".to_string()
        } else {
            format!("{prefix}.weight")
        };
        vec![(key, &self.weight)]
    }
    fn as_any(&self) -> Option<&dyn core::any::Any> {
        Some(self)
    }
}

impl UnaryModule for RmsNorm {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        RmsNorm::forward_train(self, tape, x, param_leaves)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        RmsNorm::forward_infer(self, ctx, x)
    }
}

/// Composable `Sequential` container (`torch.nn.Sequential` equivalent).
pub struct Sequential {
    pub layers: Vec<Box<dyn UnaryModule>>,
}

impl Sequential {
    pub fn new(layers: Vec<Box<dyn UnaryModule>>) -> Self {
        Self { layers }
    }
    pub fn push<M: UnaryModule + 'static>(mut self, m: M) -> Self {
        self.layers.push(Box::new(m));
        self
    }
}

impl Module for Sequential {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut out = Vec::new();
        for l in &self.layers {
            out.extend(l.param_refs());
        }
        out
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut out = Vec::new();
        for l in &mut self.layers {
            out.extend(l.param_muts());
        }
        out
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut out = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            let sub = if prefix.is_empty() {
                format!("{i}")
            } else {
                format!("{prefix}.{i}")
            };
            out.extend(l.named_parameters(&sub));
        }
        out
    }
}

impl UnaryModule for Sequential {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let mut cur = x.clone();
        for (i, l) in self.layers.iter_mut().enumerate() {
            let step_ctx = ForwardCtx {
                mode: fctx.mode,
                rng_seed: fctx.rng_seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9)),
            };
            cur = l.forward_train(tape, &cur, step_ctx, param_leaves)?;
        }
        Ok(cur)
    }

    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let mut cur = x.clone();
        for l in &self.layers {
            cur = l.forward_infer(ctx, &cur)?;
        }
        Ok(cur)
    }
}

/// Residual skip wrapper (`out = x + inner(x)`).
pub struct ResidualBlock {
    pub inner: Box<dyn UnaryModule>,
}

impl ResidualBlock {
    pub fn new<M: UnaryModule + 'static>(inner: M) -> Self {
        Self {
            inner: Box::new(inner),
        }
    }
}

impl Module for ResidualBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        self.inner.param_refs()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        self.inner.param_muts()
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        self.inner.named_parameters(prefix)
    }
}

impl UnaryModule for ResidualBlock {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let fx = self.inner.forward_train(tape, x, fctx, param_leaves)?;
        tape.add(x, &fx)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let fx = self.inner.forward_infer(ctx, x)?;
        add(ctx, x, &fx)
    }
}

/// Flattens dimensions from `start_dim` onwards (e.g. `Flatten::new(1)` turns `[N, C, H, W]` -> `[N, C*H*W]`).
pub struct Flatten {
    pub start_dim: usize,
}

impl Flatten {
    pub const fn new(start_dim: usize) -> Self {
        Self { start_dim }
    }
    fn target_dims(&self, x: &DenseTensor) -> Vec<i64> {
        let rank = x.rank();
        let d = x.dims();
        let mut out = Vec::with_capacity(self.start_dim + 1);
        for &dim in d.iter().take(self.start_dim.min(rank)) {
            out.push(dim as i64);
        }
        let flat: usize = d[self.start_dim.min(rank)..rank].iter().product::<usize>().max(1);
        out.push(flat as i64);
        out
    }
}

impl Module for Flatten {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        Vec::new()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        Vec::new()
    }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> {
        Vec::new()
    }
}

impl UnaryModule for Flatten {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let dims = self.target_dims(x.data());
        tape.reshape(x, &dims)
    }
    fn forward_infer(&self, _ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        x.reshape(&self.target_dims(x))
    }
}

/// Universal Activation Layer (`ReLU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`).
pub struct Activation {
    pub op: ActivationOp,
}

impl Activation {
    pub const fn relu() -> Self {
        Self { op: ActivationOp::Relu }
    }
    pub const fn gelu() -> Self {
        Self { op: ActivationOp::Gelu }
    }
    pub const fn silu() -> Self {
        Self { op: ActivationOp::Silu }
    }
    pub const fn sigmoid() -> Self {
        Self { op: ActivationOp::Sigmoid }
    }
    pub const fn tanh() -> Self {
        Self { op: ActivationOp::Tanh }
    }
}

impl Module for Activation {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        Vec::new()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        Vec::new()
    }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> {
        Vec::new()
    }
}

impl UnaryModule for Activation {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        tape.activation(x, self.op)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        activation(ctx, x, self.op)
    }
}

/// Stateless Philox4x32 Dropout (`Train`: inverted dropout; `Eval`: identity).
pub struct Dropout {
    pub p: f32,
}

impl Dropout {
    pub const fn new(p: f32) -> Self {
        Self { p }
    }
}

impl Module for Dropout {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        Vec::new()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        Vec::new()
    }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> {
        Vec::new()
    }
}

impl UnaryModule for Dropout {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        if fctx.mode == ExecMode::Train && self.p > 0.0 {
            tape.dropout(x, self.p, fctx.rng_seed)
        } else {
            Ok(x.clone())
        }
    }
    fn forward_infer(&self, _ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        Ok(x.clone())
    }
}

/// Parametric ReLU (`torch.nn.PReLU`) with learnable scalar or per-channel negative slope `weight`.
pub struct PReLU {
    pub weight: DenseTensor,
}

impl PReLU {
    pub fn new(ctx: &ComputeContext, num_parameters: usize, init: f32) -> ComputeResult<Self> {
        let data = vec![init; num_parameters.max(1)];
        let weight = DenseTensor::from_f32_slice(ctx, &[data.len() as i64], &data)?;
        Ok(Self { weight })
    }
}

impl Module for PReLU {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.weight]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.weight]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        vec![(format!("{p}weight"), &self.weight)]
    }
}

impl UnaryModule for PReLU {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let w = tape.leaf(self.weight.clone(), true);
        param_leaves.push(w.clone());
        tape.prelu(x, &w)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        synop_compute::prelu(ctx, x, &self.weight)
    }
}
