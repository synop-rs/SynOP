//! Unified `Layer` abstraction: single `forward` + optional custom `backward_fn` (`CustomVjp` boundary),
//! unified `ExecCtx` (inference / analytic `Tape` / `ParamOverlay`), and `LayerSeq` container.
//!
//! Design:
//! - A `Layer` is an atomic mathematical morphism $f_\theta : \mathcal{X} \to \mathcal{Y}$.
//! - By default (`backward_fn() == None`), `Tape` automatically differentiates ops inside `forward`.
//! - When a `Layer` overrides `forward_and_save` + `backward_fn` (e.g. FlashAttention, integral/ODE,
//!   Straight-Through Estimator, or custom geometric ops), [`dispatch_layer`] automatically wraps
//!   the entire layer as a single `Tape::register_boundary` (`OpRecord::CustomVjp`) node —
//!   eliminating PyTorch's forced split between `nn.Module` and `autograd.Function`.
//! - All existing [`UnaryModule`] implementations automatically implement [`Layer`] via a blanket impl.

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_math::{BoundaryVjpFn, RiemannianSpace, Tape, TrackedTensor};
use synop_tensor::{Tensor as L2Tensor, einsum as l2_einsum};

use crate::engine_bridge::Parameter;
use crate::module::{ExecMode, ForwardCtx, ParamOverlay, UnaryModule, join_param_path};

/// Tensor flowing through a unified [`Layer::forward`] call.
#[derive(Clone)]
pub enum ExecTensor {
    Raw(DenseTensor),
    Tracked(TrackedTensor),
}

impl ExecTensor {
    #[inline]
    pub fn as_raw(&self) -> &DenseTensor {
        match self {
            Self::Raw(t) => t,
            Self::Tracked(t) => t.data(),
        }
    }

    #[inline]
    pub fn into_raw(self) -> DenseTensor {
        match self {
            Self::Raw(t) => t,
            Self::Tracked(t) => t.data().clone(),
        }
    }

    #[inline]
    pub fn into_tracked(self) -> ComputeResult<TrackedTensor> {
        match self {
            Self::Tracked(t) => Ok(t),
            Self::Raw(_) => Err(ComputeError::InvalidArgument(
                "ExecTensor::into_tracked: expected TrackedTensor inside analytic training context",
            )),
        }
    }
}

/// Gradients returned by a [`Layer`]'s custom backward function.
#[derive(Clone)]
pub struct LayerGrads {
    /// Gradient w.r.t. the layer's input tensor (`dL / dx`).
    pub grad_input: DenseTensor,
    /// Gradients w.r.t. each parameter in `Layer::param_refs()` order (`dL / dtheta_i`).
    pub param_grads: Vec<DenseTensor>,
}

/// Custom layer-level backward closure `(ctx, saved_tensors, grad_output) -> LayerGrads`.
pub type LayerBackwardFn =
    Arc<dyn Fn(&ComputeContext, &[DenseTensor], &DenseTensor) -> ComputeResult<LayerGrads> + Send + Sync>;

/// Unified execution context passed to [`Layer::forward`].
pub struct ExecCtx<'a> {
    pub compute: &'a ComputeContext,
    pub mode: ExecMode,
    pub rng_seed: u64,
    tape: Option<&'a mut Tape>,
    param_leaves: Option<&'a mut Vec<TrackedTensor>>,
    overlay: Option<&'a dyn ParamOverlay>,
    prefix: String,
}

impl<'a> ExecCtx<'a> {
    pub fn infer(compute: &'a ComputeContext) -> Self {
        Self {
            compute,
            mode: ExecMode::Eval,
            rng_seed: 0,
            tape: None,
            param_leaves: None,
            overlay: None,
            prefix: String::new(),
        }
    }

    pub fn infer_with_overlay(
        compute: &'a ComputeContext,
        overlay: &'a dyn ParamOverlay,
    ) -> Self {
        Self {
            compute,
            mode: ExecMode::Eval,
            rng_seed: 0,
            tape: None,
            param_leaves: None,
            overlay: Some(overlay),
            prefix: String::new(),
        }
    }

    pub fn train(
        compute: &'a ComputeContext,
        tape: &'a mut Tape,
        param_leaves: &'a mut Vec<TrackedTensor>,
        rng_seed: u64,
    ) -> Self {
        Self {
            compute,
            mode: ExecMode::Train,
            rng_seed,
            tape: Some(tape),
            param_leaves: Some(param_leaves),
            overlay: None,
            prefix: String::new(),
        }
    }

    #[inline]
    pub fn is_analytic(&self) -> bool {
        self.tape.is_some()
    }

    #[inline]
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    pub fn resolve_param(&self, local_name: &str, base: &DenseTensor) -> ComputeResult<DenseTensor> {
        if let Some(ov) = self.overlay {
            ov.resolve(self.compute, &join_param_path(&self.prefix, local_name), base)
        } else {
            Ok(base.clone())
        }
    }

    pub fn with_child_prefix<R, F>(&mut self, child: &str, f: F) -> R
    where
        F: FnOnce(&mut ExecCtx<'_>) -> R,
    {
        let next = join_param_path(&self.prefix, child);
        let prev = core::mem::replace(&mut self.prefix, next);
        let res = f(self);
        self.prefix = prev;
        res
    }
}

/// Unified, dyn-compatible (`0 E0191`) neural network Layer trait combining:
/// - Single `forward(&mut self, ctx: &mut ExecCtx, x: ExecTensor)`
/// - Optional layer-level custom backward (`forward_and_save` + `backward_fn`)
/// - Parameter inspection and mathematical domain specs
pub trait Layer: Send + Sync {
    /// Executes this layer under `ctx` (zero-tape inference, analytic training, or overlay).
    fn forward(&mut self, ctx: &mut ExecCtx<'_>, x: ExecTensor) -> ComputeResult<ExecTensor>;

    /// Optional custom backward rule. Returning `Some(bwd)` turns this entire layer into a
    /// single `Tape::register_boundary` (`CustomVjp`) node during analytic training.
    fn backward_fn(&self) -> Option<LayerBackwardFn> {
        None
    }

    /// Forward pass returning `(output, saved_tensors_for_backward)` used when `backward_fn()` is `Some`.
    fn forward_and_save(
        &mut self,
        ctx: &ComputeContext,
        x: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, Vec<DenseTensor>)> {
        let mut ectx = ExecCtx::infer(ctx);
        let out = self.forward(&mut ectx, ExecTensor::Raw(x.clone()))?.into_raw();
        Ok((out, vec![x.clone()]))
    }

    fn param_refs(&self) -> Vec<&DenseTensor>;
    fn param_muts(&mut self) -> Vec<&mut DenseTensor>;
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)>;

    /// Returns mathematical space contracts declared for this layer's parameters
    /// (empty = unconstrained Euclidean space).
    fn domain_specs(
        &self,
        _prefix: &str,
    ) -> Vec<(String, Arc<dyn RiemannianSpace + Send + Sync>)> {
        Vec::new()
    }
}

const _: Option<&dyn Layer> = None;

/// Dispatches a `Layer` under `ctx`:
/// - If `ctx.is_analytic()` and `layer.backward_fn()` is `Some(bwd)`, automatically registers a
///   single `Tape::register_boundary` (`OpRecord::CustomVjp`) connecting `[x, params...]` to `bwd`.
/// - Otherwise invokes `layer.forward(ctx, x)` directly.
pub fn dispatch_layer<L: Layer + ?Sized>(
    layer: &mut L,
    ctx: &mut ExecCtx<'_>,
    x: ExecTensor,
) -> ComputeResult<ExecTensor> {
    if ctx.is_analytic() {
        if let Some(bwd) = layer.backward_fn() {
            let compute = ctx.compute;
            let (out_raw, saved) = layer.forward_and_save(compute, x.as_raw())?;
            let param_clones: Vec<DenseTensor> =
                layer.param_refs().into_iter().cloned().collect();
            let n_params = param_clones.len();

            let (tape, leaves) = match (ctx.tape.as_deref_mut(), ctx.param_leaves.as_deref_mut()) {
                (Some(t), Some(l)) => (t, l),
                _ => {
                    return Err(ComputeError::InvalidArgument(
                        "dispatch_layer: analytic context missing tape or param_leaves",
                    ));
                }
            };

            let tx = match x {
                ExecTensor::Tracked(t) => t,
                ExecTensor::Raw(raw) => tape.leaf(raw, false),
            };
            let mut input_nodes: Vec<TrackedTensor> = Vec::with_capacity(1 + n_params);
            input_nodes.push(tx);
            for p in param_clones {
                let leaf = tape.leaf(p, true);
                leaves.push(leaf.clone());
                input_nodes.push(leaf);
            }
            let input_refs: Vec<&TrackedTensor> = input_nodes.iter().collect();

            let vjp: BoundaryVjpFn = Box::new(move |c: &ComputeContext, grad_out: &DenseTensor| {
                let lg = bwd(c, &saved, grad_out)?;
                if lg.param_grads.len() != n_params {
                    return Err(ComputeError::InvalidArgument(
                        "Layer::backward_fn: param_grads count must match param_refs().len()",
                    ));
                }
                let mut grads = Vec::with_capacity(1 + n_params);
                grads.push(lg.grad_input);
                grads.extend(lg.param_grads);
                Ok(grads)
            });

            let tracked_out =
                tape.register_boundary(&input_refs, out_raw, "layer_custom_backward", vjp)?;
            return Ok(ExecTensor::Tracked(tracked_out));
        }
    }
    layer.forward(ctx, x)
}

/// Blanket bridge: every existing [`UnaryModule`] automatically implements [`Layer`].
impl<T: UnaryModule> Layer for T {
    fn forward(&mut self, ctx: &mut ExecCtx<'_>, x: ExecTensor) -> ComputeResult<ExecTensor> {
        if let (Some(tape), Some(leaves)) = (ctx.tape.as_deref_mut(), ctx.param_leaves.as_deref_mut()) {
            let tx = match x {
                ExecTensor::Tracked(t) => t,
                ExecTensor::Raw(raw) => tape.leaf(raw, false),
            };
            let fctx = ForwardCtx {
                mode: ctx.mode,
                rng_seed: ctx.rng_seed,
            };
            let out = UnaryModule::forward_train(self, tape, &tx, fctx, leaves)?;
            return Ok(ExecTensor::Tracked(out));
        }

        let raw = x.into_raw();
        let out = if let Some(ov) = ctx.overlay {
            UnaryModule::forward_infer_with_overlay(self, ctx.compute, &raw, &ctx.prefix, ov)?
        } else {
            UnaryModule::forward_infer(self, ctx.compute, &raw)?
        };
        Ok(ExecTensor::Raw(out))
    }

    fn param_refs(&self) -> Vec<&DenseTensor> {
        crate::module::Module::param_refs(self)
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        crate::module::Module::param_muts(self)
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        crate::module::Module::named_parameters(self, prefix)
    }

    fn domain_specs(
        &self,
        prefix: &str,
    ) -> Vec<(String, Arc<dyn RiemannianSpace + Send + Sync>)> {
        crate::module::Module::default_domain_specs(self, prefix)
            .into_iter()
            .map(|(k, v)| (k, Arc::from(v)))
            .collect()
    }
}

/// Parameterized Einstein-summation `Layer` (`out = einsum(equation, x, weight)`).
///
/// Supports arbitrary tensor contractions (e.g. `"bi,oi->bo"`, `"bid,od->bio"`, `"bhid,dhk->bhik"`),
/// unified single `forward` (zero-tape inference, `ParamOverlay` LoRA, and `Tape::einsum` autodiff),
/// and intrinsic mathematical space contracts via `weight: Parameter` (`Parameter::on_space(...)`).
pub struct EinsumLayer {
    pub equation: String,
    pub weight: Parameter,
}

impl EinsumLayer {
    pub fn new(equation: impl Into<String>, weight: Parameter) -> Self {
        Self {
            equation: equation.into(),
            weight,
        }
    }
}

impl Layer for EinsumLayer {
    fn forward(&mut self, ctx: &mut ExecCtx<'_>, x: ExecTensor) -> ComputeResult<ExecTensor> {
        if let (Some(tape), Some(leaves)) = (ctx.tape.as_deref_mut(), ctx.param_leaves.as_deref_mut()) {
            let tx = match x {
                ExecTensor::Tracked(t) => t,
                ExecTensor::Raw(raw) => tape.leaf(raw, false),
            };
            let tw = tape.leaf(self.weight.tensor.clone(), self.weight.requires_grad);
            leaves.push(tw.clone());
            let out = tape.einsum(&self.equation, &[&tx, &tw])?;
            return Ok(ExecTensor::Tracked(out));
        }

        let w = ctx.resolve_param("weight", &self.weight.tensor)?;
        let tx = L2Tensor::from_dense(x.into_raw());
        let tw = L2Tensor::from_dense(w);
        let out = l2_einsum(ctx.compute, &self.equation, &[&tx, &tw])
            .map_err(|_| ComputeError::InvalidArgument("EinsumLayer::forward: einsum failed"))?
            .into_dense();
        Ok(ExecTensor::Raw(out))
    }

    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.weight.tensor]
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.weight.tensor]
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![(join_param_path(prefix, "weight"), &self.weight.tensor)]
    }

    fn domain_specs(
        &self,
        prefix: &str,
    ) -> Vec<(String, Arc<dyn RiemannianSpace + Send + Sync>)> {
        match self.weight.space() {
            Some(sp) => vec![(join_param_path(prefix, "weight"), Arc::clone(sp))],
            None => Vec::new(),
        }
    }
}

/// Composable sequential container of heterogeneous [`Layer`]s (auto-dispatching custom backwards).
#[derive(Default)]
pub struct LayerSeq {
    layers: Vec<Box<dyn Layer>>,
}

impl LayerSeq {
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    pub fn push<L: Layer + 'static>(mut self, layer: L) -> Self {
        self.layers.push(Box::new(layer));
        self
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Layer for LayerSeq {
    fn forward(&mut self, ctx: &mut ExecCtx<'_>, mut x: ExecTensor) -> ComputeResult<ExecTensor> {
        let base_seed = ctx.rng_seed;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let sub = i.to_string();
            ctx.rng_seed = base_seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9));
            x = ctx.with_child_prefix(&sub, |sub_ctx| dispatch_layer(layer.as_mut(), sub_ctx, x))?;
        }
        ctx.rng_seed = base_seed;
        Ok(x)
    }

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
            let sub = join_param_path(prefix, &i.to_string());
            out.extend(l.named_parameters(&sub));
        }
        out
    }

    fn domain_specs(
        &self,
        prefix: &str,
    ) -> Vec<(String, Arc<dyn RiemannianSpace + Send + Sync>)> {
        let mut out = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            let sub = join_param_path(prefix, &i.to_string());
            out.extend(l.domain_specs(&sub));
        }
        out
    }
}
