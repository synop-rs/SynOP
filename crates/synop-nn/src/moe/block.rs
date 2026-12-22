use synop_compute::{
    add, i32_tensor_from_slice, moe_topk_permute_fwd, moe_unpermute_combine_fwd,
    row_sigmoid_scale_fwd, swiglu, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_dtype::ScalarDType;
use synop_hal::CopyEndpoint;

use crate::layers::{Linear, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};
use super::router::{
    AffinityKind, IdentityProjector, LatentBottleneckProjector, MoeBalancePolicy, MoeDispatchPolicy,
    MoeRoutingTelemetry, MoeTokenProjector, RoutingSelection, UniversalMoeRouter,
};

// ============================================================================
// SPI 5: SwiGLU Expert Bank + Shared Expert Branch
// ============================================================================

/// One SwiGLU FFN expert (`w_down(swiglu(w_gate(x), w_up(x)))`), operating in `d_io` (`d_model` or `d_latent`).
pub struct SwiGluExpert {
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
}

impl SwiGluExpert {
    pub fn new(ctx: &ComputeContext, d_io: usize, d_ffn: usize, rng: &mut SplitMix64) -> ComputeResult<Self> {
        Ok(Self {
            w_gate: Linear::new(ctx, d_io, d_ffn, rng)?,
            w_up: Linear::new(ctx, d_io, d_ffn, rng)?,
            w_down: Linear::new(ctx, d_ffn, d_io, rng)?,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.forward_with_overlay(ctx, x, "", &NoopParamOverlay)
    }

    pub fn forward_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let g = self.w_gate.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "w_gate"),
            overlay,
        )?;
        let u = self.w_up.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "w_up"),
            overlay,
        )?;
        let h = swiglu(ctx, &g, &u)?;
        self.w_down
            .forward_infer_with_overlay(ctx, &h, &join_param_path(prefix, "w_down"), overlay)
    }
}

/// Bank of `num_experts` fine-grained routed SwiGLU experts executed over expert-contiguous GPU slices.
pub struct SwiGluExpertBank {
    pub experts: Vec<SwiGluExpert>,
    pub d_io: usize,
    pub d_ffn: usize,
}

impl SwiGluExpertBank {
    pub fn new(
        ctx: &ComputeContext,
        num_experts: usize,
        d_io: usize,
        d_ffn: usize,
        seed: u64,
    ) -> ComputeResult<Self> {
        let mut rng = SplitMix64::new(seed);
        let mut experts = Vec::with_capacity(num_experts);
        for _ in 0..num_experts {
            experts.push(SwiGluExpert::new(ctx, d_io, d_ffn, &mut rng)?);
        }
        Ok(Self {
            experts,
            d_io,
            d_ffn,
        })
    }

    /// Executes each expert on its variable-length contiguous slice `[start..end, d_io]` on GPU/CPU!
    pub fn forward_grouped(
        &self,
        ctx: &ComputeContext,
        permuted_x: &DenseTensor,
        group_ends: &[usize],
    ) -> ComputeResult<DenseTensor> {
        self.forward_grouped_with_overlay(ctx, permuted_x, group_ends, "", &NoopParamOverlay)
    }

    pub fn forward_grouped_with_overlay(
        &self,
        ctx: &ComputeContext,
        permuted_x: &DenseTensor,
        group_ends: &[usize],
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let total = permuted_x.dims()[0];
        let d = self.d_io;
        if total == 0 {
            return DenseTensor::zeros_f32(ctx, &[0, d as i64]);
        }
        let out = DenseTensor::allocate(ctx, &[total as i64, d as i64], ScalarDType::F32)?;
        let mut start = 0usize;
        let row_bytes = d * 4;
        for (e, &end) in group_ends.iter().enumerate() {
            let count = end - start;
            if count > 0 {
                let slice_x = DenseTensor::allocate(ctx, &[count as i64, d as i64], ScalarDType::F32)?;
                ctx.device().copy_async(
                    ctx.stream().as_ref(),
                    CopyEndpoint::device_buf(permuted_x.buffer(), start * row_bytes),
                    CopyEndpoint::device_buf(slice_x.buffer(), 0),
                    count * row_bytes,
                )?;
                let exp_prefix = join_param_path(prefix, &format!("experts.{e}"));
                let y = self.experts[e].forward_with_overlay(ctx, &slice_x, &exp_prefix, overlay)?;
                ctx.device().copy_async(
                    ctx.stream().as_ref(),
                    CopyEndpoint::device_buf(y.buffer(), 0),
                    CopyEndpoint::device_buf(out.buffer(), start * row_bytes),
                    count * row_bytes,
                )?;
            }
            start = end;
        }
        Ok(out)
    }
}

/// Always-active Shared Expert branch (DeepSeekMoE / Qwen2-MoE / Qwen3-MoE / MiniMax-M4).
/// Runs independently of routed experts (enabling parallel Aux-Stream execution alongside EP!).
pub struct SharedExpertBranch {
    pub experts: Vec<SwiGluExpert>,
    pub shared_gate: Option<Linear>,
}

impl SharedExpertBranch {
    pub fn new(
        ctx: &ComputeContext,
        num_shared: usize,
        d_model: usize,
        d_ffn_shared: usize,
        gated: bool,
        seed: u64,
    ) -> ComputeResult<Self> {
        let mut rng = SplitMix64::new(seed);
        let mut experts = Vec::with_capacity(num_shared);
        for _ in 0..num_shared {
            experts.push(SwiGluExpert::new(ctx, d_model, d_ffn_shared, &mut rng)?);
        }
        let shared_gate = if gated {
            Some(Linear::new(ctx, d_model, 1, &mut rng)?)
        } else {
            None
        };
        Ok(Self {
            experts,
            shared_gate,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x_2d: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.forward_with_overlay(ctx, x_2d, "", &NoopParamOverlay)
    }

    pub fn forward_with_overlay(
        &self,
        ctx: &ComputeContext,
        x_2d: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let n_tok = x_2d.dims()[0];
        let d = x_2d.dims()[1];
        if self.experts.is_empty() {
            return DenseTensor::zeros_f32(ctx, &[n_tok as i64, d as i64]);
        }
        let mut acc = self.experts[0].forward_with_overlay(
            ctx,
            x_2d,
            &join_param_path(prefix, "shared_experts.0"),
            overlay,
        )?;
        for (i, exp) in self.experts.iter().enumerate().skip(1) {
            let y = exp.forward_with_overlay(
                ctx,
                x_2d,
                &join_param_path(prefix, &format!("shared_experts.{i}")),
                overlay,
            )?;
            acc = add(ctx, &acc, &y)?;
        }
        if let Some(ref sg) = self.shared_gate {
            // Device-resident GPU row sigmoid gate scaling (0 host readbacks!).
            let g_logits = sg.forward_infer_with_overlay(
                ctx,
                x_2d,
                &join_param_path(prefix, "shared_gate"),
                overlay,
            )?;
            let g_1d = g_logits.reshape(&[n_tok as i64])?;
            return row_sigmoid_scale_fwd(ctx, &acc, &g_1d);
        }
        Ok(acc)
    }
}

// ============================================================================
// SPI 6: UniversalMoeBlock (`impl PortModule`)
// ============================================================================

/// Configuration for [`UniversalMoeBlock`] covering Standard MoE, DeepSeek-V3/V4 MoE,
/// Qwen3-MoE, Mixtral, MiniMax-M4 MoE, and NVIDIA Nemotron Latent MoE.
#[derive(Debug, Clone)]
pub struct UniversalMoeConfig {
    pub d_model: usize,
    /// When `Some(d_lat)`, activates **Latent MoE** (`W_down: D -> d_lat`, Experts in `d_lat`, `W_up: d_lat -> D`)!
    pub latent_dim: Option<usize>,
    pub use_latent_norm: bool,
    pub num_routed_experts: usize,
    pub top_k: usize,
    pub d_ffn_routed: usize,
    pub num_shared_experts: usize,
    pub d_ffn_shared: usize,
    pub gated_shared_expert: bool,
    pub affinity: AffinityKind,
    pub selection: RoutingSelection,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub balance_policy: MoeBalancePolicy,
    pub dispatch_policy: MoeDispatchPolicy,
    pub bias_update_gamma: f32,
}

/// Composable Frontier MoE Block (`impl PortModule`) uniting all 6 orthogonal MoE SPIs.
pub struct UniversalMoeBlock {
    pub cfg: UniversalMoeConfig,
    pub projector: Box<dyn MoeTokenProjector>,
    pub router: UniversalMoeRouter,
    pub expert_bank: SwiGluExpertBank,
    pub shared_branch: Option<SharedExpertBranch>,
}

impl UniversalMoeBlock {
    pub fn new(ctx: &ComputeContext, cfg: UniversalMoeConfig, seed: u64) -> ComputeResult<Self> {
        let projector: Box<dyn MoeTokenProjector> = match cfg.latent_dim {
            Some(d_lat) => Box::new(LatentBottleneckProjector::new(
                ctx,
                cfg.d_model,
                d_lat,
                cfg.use_latent_norm,
                seed.wrapping_add(11),
            )?),
            None => Box::new(IdentityProjector::new(cfg.d_model)),
        };
        let expert_io_dim = projector.expert_dim();
        let router = UniversalMoeRouter::new(
            ctx,
            cfg.d_model,
            cfg.num_routed_experts,
            cfg.top_k,
            cfg.affinity,
            cfg.selection,
            cfg.norm_topk_prob,
            cfg.routed_scaling_factor,
            cfg.balance_policy,
            cfg.dispatch_policy,
            cfg.bias_update_gamma,
            seed.wrapping_add(23),
        )?;
        let expert_bank = SwiGluExpertBank::new(
            ctx,
            cfg.num_routed_experts,
            expert_io_dim,
            cfg.d_ffn_routed,
            seed.wrapping_add(37),
        )?;
        let shared_branch = if cfg.num_shared_experts > 0 {
            Some(SharedExpertBranch::new(
                ctx,
                cfg.num_shared_experts,
                cfg.d_model,
                cfg.d_ffn_shared,
                cfg.gated_shared_expert,
                seed.wrapping_add(53),
            )?)
        } else {
            None
        };
        Ok(Self {
            cfg,
            projector,
            router,
            expert_bank,
            shared_branch,
        })
    }

    /// Executes full MoE forward (`[B, T, d_model] -> ([B, T, d_model], MoeRoutingTelemetry)`):
    /// 1. Route in `d_model` (Softmax/Sigmoid + GroupLimited + Aux-Loss-Free Bias)
    /// 2. Compress tokens via `projector.compress` (`d_model -> d_latent` when Latent MoE!)
    /// 3. GPU `moe_topk_permute_fwd` -> Grouped SwiGLU Experts -> GPU `moe_unpermute_combine_fwd`
    /// 4. Expand via `projector.expand` (`d_latent -> d_model`)
    /// 5. Add always-active `SharedExpertBranch` (when enabled)
    pub fn forward_moe(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, MoeRoutingTelemetry)> {
        self.forward_moe_with_overlay(ctx, x, "", &NoopParamOverlay)
    }

    /// Overlay-aware MoE forward pass propagating live LoRA/QLoRA/Adapter overrides through
    /// Router, Latent Projector, Routed SwiGLU Experts, and Shared Expert Branch!
    pub fn forward_moe_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(DenseTensor, MoeRoutingTelemetry)> {
        if x.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "UniversalMoeBlock expects 3D input [B, T, d_model]",
            ));
        }
        let (b, t, d) = (x.dims()[0], x.dims()[1], x.dims()[2]);
        let n_tok = b * t;
        let x_2d = x.reshape(&[n_tok as i64, d as i64])?;

        // 1. Router
        let plan = self.router.route_with_overlay(
            ctx,
            &x_2d,
            b,
            t,
            &join_param_path(prefix, "router"),
            overlay,
        )?;

        // 2. Latent Compression (identity if standard MoE, `D -> d_latent` if Latent MoE!)
        let z_2d = self.projector.compress_with_overlay(
            ctx,
            &x_2d,
            &join_param_path(prefix, "projector"),
            overlay,
        )?;

        // 3. GPU Sparse Permute -> Grouped Expert SwiGLU -> GPU Weighted Unpermute-Combine
        let src_t = i32_tensor_from_slice(
            ctx,
            &[plan.packed_src_tokens.len() as i64],
            &plan.packed_src_tokens,
        )?;
        let w_t = DenseTensor::from_f32_slice(
            ctx,
            &[plan.packed_weights.len() as i64],
            &plan.packed_weights,
        )?;
        let permuted = moe_topk_permute_fwd(ctx, &z_2d, &src_t)?;
        let expert_out = self.expert_bank.forward_grouped_with_overlay(
            ctx,
            &permuted,
            &plan.group_ends,
            prefix,
            overlay,
        )?;
        let combined_latent = moe_unpermute_combine_fwd(ctx, &expert_out, &src_t, &w_t, n_tok)?;

        // 4. Latent Expansion (`d_latent -> D`)
        let mut routed_out = self.projector.expand_with_overlay(
            ctx,
            &combined_latent,
            &join_param_path(prefix, "projector"),
            overlay,
        )?;

        // 5. Add Shared Expert Branch
        if let Some(ref shared) = self.shared_branch {
            let sh_out = shared.forward_with_overlay(ctx, &x_2d, prefix, overlay)?;
            routed_out = add(ctx, &routed_out, &sh_out)?;
        }

        let out_3d = routed_out.reshape(&[b as i64, t as i64, d as i64])?;
        Ok((out_3d, plan.telemetry))
    }

    /// Applies DeepSeek-V3 non-differentiable Auxiliary-Loss-Free bias balancing update after a step.
    pub fn update_load_balance_bias(&mut self, telemetry: &MoeRoutingTelemetry) {
        if self.cfg.balance_policy.enable_aux_loss_free_bias {
            self.router
                .bias_state
                .update_from_loads(&telemetry.expert_loads);
        }
    }
}

impl Module for UniversalMoeBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.projector.param_refs();
        v.extend(self.router.gate.param_refs());
        for exp in &self.expert_bank.experts {
            v.extend(exp.w_gate.param_refs());
            v.extend(exp.w_up.param_refs());
            v.extend(exp.w_down.param_refs());
        }
        if let Some(ref sb) = self.shared_branch {
            for exp in &sb.experts {
                v.extend(exp.w_gate.param_refs());
                v.extend(exp.w_up.param_refs());
                v.extend(exp.w_down.param_refs());
            }
            if let Some(ref sg) = sb.shared_gate {
                v.extend(sg.param_refs());
            }
        }
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.projector.param_muts();
        v.extend(self.router.gate.param_muts());
        for exp in &mut self.expert_bank.experts {
            v.extend(exp.w_gate.param_muts());
            v.extend(exp.w_up.param_muts());
            v.extend(exp.w_down.param_muts());
        }
        if let Some(ref mut sb) = self.shared_branch {
            for exp in &mut sb.experts {
                v.extend(exp.w_gate.param_muts());
                v.extend(exp.w_up.param_muts());
                v.extend(exp.w_down.param_muts());
            }
            if let Some(ref mut sg) = sb.shared_gate {
                v.extend(sg.param_muts());
            }
        }
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let mut v = self.projector.named_parameters(&format!("{p}projector"));
        v.extend(self.router.gate.named_parameters(&format!("{p}router.gate")));
        for (i, exp) in self.expert_bank.experts.iter().enumerate() {
            v.extend(exp.w_gate.named_parameters(&format!("{p}experts.{i}.w_gate")));
            v.extend(exp.w_up.named_parameters(&format!("{p}experts.{i}.w_up")));
            v.extend(exp.w_down.named_parameters(&format!("{p}experts.{i}.w_down")));
        }
        if let Some(ref sb) = self.shared_branch {
            for (i, exp) in sb.experts.iter().enumerate() {
                v.extend(exp.w_gate.named_parameters(&format!("{p}shared_experts.{i}.w_gate")));
                v.extend(exp.w_up.named_parameters(&format!("{p}shared_experts.{i}.w_up")));
                v.extend(exp.w_down.named_parameters(&format!("{p}shared_experts.{i}.w_down")));
            }
            if let Some(ref sg) = sb.shared_gate {
                v.extend(sg.named_parameters(&format!("{p}shared_gate")));
            }
        }
        v
    }
}

impl PortModule for UniversalMoeBlock {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_HIDDEN]
    }

    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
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
        let x = inputs
            .get(TensorPacket::PORT_HIDDEN)
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "UniversalMoeBlock requires 'hidden' or 'input' port",
            ))?;
        let (out, _) = self.forward_moe_with_overlay(ctx, x, prefix, overlay)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, out))
    }
}

