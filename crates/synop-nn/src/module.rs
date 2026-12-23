//! Part 6 (`106`–`108`, `112`): Dyn-compatible (`0 E0191`) `Module` & `UnaryModule` traits,
//! `ExecMode`, `ForwardCtx`, `Sequential`, `ResidualBlock`, `Flatten`, `Activation`, and `Dropout`.

use synop_math::{RiemannianSpace, Tape, TrackedTensor};
use synop_compute::{ActivationOp, ComputeContext, ComputeResult, DenseTensor, activation, add, embedding};

use crate::layers::{Embedding, Linear, RmsNorm};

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

/// Joins a hierarchical module path prefix with a local parameter name (matching `Module::named_parameters`).
#[inline]
pub fn join_param_path(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// Dyn-compatible (`0 E0191`) Layer 3 Parameter Overlay SPI.
/// Enables upper layers (`synop-model::WeightBank`, `AdapterBank` LoRA/DoRA/QLoRA/Steering,
/// `ParamTransform`, or custom user parameter providers) to inject effective parameter tensors
/// into ANY `UnaryModule` (including recursive `Sequential`/`ResidualBlock`) with ZERO concrete downcasting!
pub trait ParamOverlay: Send + Sync {
    fn resolve(
        &self,
        ctx: &ComputeContext,
        rel_path: &str,
        base: &DenseTensor,
    ) -> ComputeResult<DenseTensor>;
}

const _: Option<&dyn ParamOverlay> = None;

/// Zero-overhead identity [`ParamOverlay`] that returns base weights unchanged.
pub struct NoopParamOverlay;

impl ParamOverlay for NoopParamOverlay {
    #[inline]
    fn resolve(
        &self,
        _ctx: &ComputeContext,
        _rel_path: &str,
        base: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        Ok(base.clone())
    }
}

/// Core structural Module trait (0 associated types -> 100% dyn-compatible, `0 E0191`).
pub trait Module: Send + Sync {
    fn param_refs(&self) -> Vec<&DenseTensor>;
    fn param_muts(&mut self) -> Vec<&mut DenseTensor>;
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)>;
    /// Optional layer-declared mathematical space contracts (`(param_path, RiemannianSpace)`),
    /// automatically collected by `Sequential`, `ResidualBlock`, and `BoundModule::new_with_module_domains`.
    fn default_domain_specs(
        &self,
        _prefix: &str,
    ) -> Vec<(String, Box<dyn RiemannianSpace + Send + Sync>)> {
        Vec::new()
    }
    fn as_any(&self) -> Option<&dyn core::any::Any> {
        None
    }
}

/// Single-tensor forward Module trait enabling `Sequential` (`Vec<Box<dyn UnaryModule>>`),
/// `ResidualBlock`, and zero-downcast Layer 4 `ModelInstance` execution with live [`ParamOverlay`].
pub trait UnaryModule: Module {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor>;

    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor>;

    /// Zero-tape inference forward pass resolving every named parameter through `overlay`
    /// under `prefix` (0 concrete downcasting, 0 mutation of frozen base weights!).
    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let _ = (prefix, overlay);
        self.forward_infer(ctx, x)
    }
}

// Implement `Module` & `UnaryModule` for `Embedding`, `Linear`, and `RmsNorm`.
impl Module for Embedding {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.weight]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.weight]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![(join_param_path(prefix, "weight"), &self.weight)]
    }
    fn as_any(&self) -> Option<&dyn core::any::Any> {
        Some(self)
    }
}

impl UnaryModule for Embedding {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        Embedding::forward_train(self, tape, x.data(), param_leaves)
    }

    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        Embedding::forward_infer(self, ctx, x)
    }

    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let w = overlay.resolve(ctx, &join_param_path(prefix, "weight"), &self.weight)?;
        embedding(ctx, &w, x)
    }
}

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

    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let w = overlay.resolve(ctx, &join_param_path(prefix, "weight"), &self.weight)?;
        let b = match &self.bias {
            Some(bv) => Some(overlay.resolve(ctx, &join_param_path(prefix, "bias"), bv)?),
            None => None,
        };
        self.forward_infer_with_weights(ctx, x, &w, b.as_ref())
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

    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let w = overlay.resolve(ctx, &join_param_path(prefix, "weight"), &self.weight)?;
        Ok(synop_compute::rmsnorm(ctx, x, &w, self.eps)?.0)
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
    fn default_domain_specs(
        &self,
        prefix: &str,
    ) -> Vec<(String, Box<dyn RiemannianSpace + Send + Sync>)> {
        let mut out = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            let sub = if prefix.is_empty() {
                format!("{i}")
            } else {
                format!("{prefix}.{i}")
            };
            out.extend(l.default_domain_specs(&sub));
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

    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let mut cur = x.clone();
        for (i, l) in self.layers.iter().enumerate() {
            let sub = join_param_path(prefix, &i.to_string());
            cur = l.forward_infer_with_overlay(ctx, &cur, &sub, overlay)?;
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
    fn default_domain_specs(
        &self,
        prefix: &str,
    ) -> Vec<(String, Box<dyn RiemannianSpace + Send + Sync>)> {
        self.inner.default_domain_specs(prefix)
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

    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let fx = self.inner.forward_infer_with_overlay(ctx, x, prefix, overlay)?;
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

    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let w = overlay.resolve(ctx, &join_param_path(prefix, "weight"), &self.weight)?;
        synop_compute::prelu(ctx, x, &w)
    }
}

// ============================================================================
// Multi-Port Tensor Packet & Open `PortModule` SPI (`0 E0191`)
// Covers Causal LM, Enc-Dec Cross-Attention, Multimodal/Omni, Diffusion/Flow,
// Action-Conditioned World Models, and Physical AI / VLA Multi-Sensor DAGs!
// ============================================================================

/// Named multi-tensor packet routed along multi-input / multi-output DAG edges.
#[derive(Clone, Default)]
pub struct TensorPacket {
    ports: std::collections::BTreeMap<String, DenseTensor>,
}

impl TensorPacket {
    pub const PORT_INPUT: &'static str = "input";
    pub const PORT_OUTPUT: &'static str = "output";
    pub const PORT_TOKENS: &'static str = "tokens";
    pub const PORT_HIDDEN: &'static str = "hidden";
    pub const PORT_ENCODER_KV: &'static str = "encoder_kv";
    pub const PORT_MASK: &'static str = "mask";
    pub const PORT_POSITION_IDS: &'static str = "position_ids";
    pub const PORT_TIMESTEP: &'static str = "timestep";
    pub const PORT_COND: &'static str = "cond";
    pub const PORT_ACTION: &'static str = "action";
    pub const PORT_PROPRIO: &'static str = "proprio";
    pub const PORT_LATENT: &'static str = "latent";
    pub const PORT_LOGITS: &'static str = "logits";

    pub fn new() -> Self {
        Self::default()
    }

    pub fn single(port: impl Into<String>, tensor: DenseTensor) -> Self {
        let mut p = Self::new();
        p.insert(port, tensor);
        p
    }

    pub fn with_port(mut self, port: impl Into<String>, tensor: DenseTensor) -> Self {
        self.insert(port, tensor);
        self
    }

    pub fn insert(&mut self, port: impl Into<String>, tensor: DenseTensor) {
        self.ports.insert(port.into(), tensor);
    }

    pub fn get(&self, port: &str) -> Option<&DenseTensor> {
        self.ports.get(port)
    }

    pub fn require(&self, port: &str) -> ComputeResult<&DenseTensor> {
        self.ports.get(port).ok_or_else(|| {
            synop_compute::ComputeError::InvalidArgument(
                "missing required input port in TensorPacket",
            )
        })
    }

    pub fn len(&self) -> usize {
        self.ports.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ports.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &DenseTensor)> {
        self.ports.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn merge_from(&mut self, other: &TensorPacket) {
        for (k, v) in &other.ports {
            self.ports.insert(k.clone(), v.clone());
        }
    }
}

/// Dyn-compatible (`0 E0191`) multi-input / multi-output Module SPI enabling arbitrary
/// Language (Enc-Dec/Cross-Attn/Mask/RoPE), Multimodal/Omni, Diffusion/Flow (latent + timestep + cond),
/// World Model (latent + action -> next_latent + obs), and Physical AI / VLA DAG execution
/// with full Layer 3 [`ParamOverlay`] support and zero downcasting.
pub trait PortModule: Module {
    fn input_ports(&self) -> &[&'static str];
    fn output_ports(&self) -> &[&'static str];

    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket>;

    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let _ = (prefix, overlay);
        self.forward_ports(ctx, inputs)
    }
}

const _: Option<&dyn PortModule> = None;

/// Zero-duplication adapter lifting ANY `Arc<dyn UnaryModule>` (all 17/17 built-in modules
/// or custom user modules) into a [`PortModule`] with configurable input/output port names.
pub struct UnaryPortAdapter {
    inner: std::sync::Arc<dyn UnaryModule>,
    in_ports: [&'static str; 1],
    out_ports: [&'static str; 1],
}

impl UnaryPortAdapter {
    pub fn new(inner: std::sync::Arc<dyn UnaryModule>) -> Self {
        Self::with_ports(inner, TensorPacket::PORT_INPUT, TensorPacket::PORT_OUTPUT)
    }

    pub fn with_ports(
        inner: std::sync::Arc<dyn UnaryModule>,
        in_port: &'static str,
        out_port: &'static str,
    ) -> Self {
        Self {
            inner,
            in_ports: [in_port],
            out_ports: [out_port],
        }
    }

    pub fn inner(&self) -> &std::sync::Arc<dyn UnaryModule> {
        &self.inner
    }
}

impl Module for UnaryPortAdapter {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        self.inner.param_refs()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        Vec::new()
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        self.inner.named_parameters(prefix)
    }
    fn as_any(&self) -> Option<&dyn core::any::Any> {
        self.inner.as_any()
    }
}

impl PortModule for UnaryPortAdapter {
    fn input_ports(&self) -> &[&'static str] {
        &self.in_ports
    }

    fn output_ports(&self) -> &[&'static str] {
        &self.out_ports
    }

    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs
            .get(self.in_ports[0])
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(synop_compute::ComputeError::InvalidArgument(
                "UnaryPortAdapter missing input port",
            ))?;
        let y = self.inner.forward_infer(ctx, x)?;
        Ok(TensorPacket::single(self.out_ports[0], y))
    }

    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs
            .get(self.in_ports[0])
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(synop_compute::ComputeError::InvalidArgument(
                "UnaryPortAdapter missing input port",
            ))?;
        let y = self
            .inner
            .forward_infer_with_overlay(ctx, x, prefix, overlay)?;
        Ok(TensorPacket::single(self.out_ports[0], y))
    }
}

/// Real multi-input conditioning/fusion [`PortModule`] (`"hidden"` + `"cond"` -> `"output"`),
/// supporting Enc-Dec cross-conditioning, DiT conditioning, World action-latent transitions,
/// and VLA vision-language-proprio fusion with full [`ParamOverlay`] support.
pub struct PortCrossFusionBlock {
    pub hidden_proj: Linear,
    pub cond_proj: Linear,
    pub out_proj: Linear,
    in_ports: [&'static str; 2],
    out_ports: [&'static str; 1],
}

impl PortCrossFusionBlock {
    pub fn new(
        hidden_proj: Linear,
        cond_proj: Linear,
        out_proj: Linear,
        primary_port: &'static str,
        cond_port: &'static str,
        out_port: &'static str,
    ) -> Self {
        Self {
            hidden_proj,
            cond_proj,
            out_proj,
            in_ports: [primary_port, cond_port],
            out_ports: [out_port],
        }
    }
}

impl Module for PortCrossFusionBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.hidden_proj.param_refs();
        v.extend(self.cond_proj.param_refs());
        v.extend(self.out_proj.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.hidden_proj.param_muts();
        v.extend(self.cond_proj.param_muts());
        v.extend(self.out_proj.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self
            .hidden_proj
            .named_parameters(&join_param_path(prefix, "hidden_proj"));
        v.extend(
            self.cond_proj
                .named_parameters(&join_param_path(prefix, "cond_proj")),
        );
        v.extend(
            self.out_proj
                .named_parameters(&join_param_path(prefix, "out_proj")),
        );
        v
    }
}

impl PortModule for PortCrossFusionBlock {
    fn input_ports(&self) -> &[&'static str] {
        &self.in_ports
    }

    fn output_ports(&self) -> &[&'static str] {
        &self.out_ports
    }

    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        self.forward_ports_with_overlay(ctx, inputs, "", &NoopParamOverlay)
    }

    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let h_in = inputs.require(self.in_ports[0])?;
        let c_in = inputs.require(self.in_ports[1])?;
        let hp = self.hidden_proj.forward_infer_with_overlay(
            ctx,
            h_in,
            &join_param_path(prefix, "hidden_proj"),
            overlay,
        )?;
        let cp = self.cond_proj.forward_infer_with_overlay(
            ctx,
            c_in,
            &join_param_path(prefix, "cond_proj"),
            overlay,
        )?;
        // Broadcast-add conditioned representation (supports `[B, D] + [1, D]` or `[B, D] + [B, D]`)
        let fused = synop_compute::binary_broadcast(
            ctx,
            &hp,
            &cp,
            synop_compute::BinaryBroadcastOp::Add,
        )?;
        let act = activation(ctx, &fused, ActivationOp::Silu)?;
        let out = self.out_proj.forward_infer_with_overlay(
            ctx,
            &act,
            &join_param_path(prefix, "out_proj"),
            overlay,
        )?;
        Ok(TensorPacket::single(self.out_ports[0], out))
    }
}
