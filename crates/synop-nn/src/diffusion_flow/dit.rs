use synop_compute::{
    activation, add, layernorm, slice_dim, swiglu, ActivationOp, ComputeContext, ComputeError,
    ComputeResult, DenseTensor,
};

use crate::layers::{Linear, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};
use crate::universal_attn::{
    gated_residual, modulate_adaln, AttentionMaskMode, PositionEncodingKind, UniversalAttention,
    UniversalAttentionConfig,
};

/// Configuration for [`ConditionedDiTBlock`] (Peebles & Xie 2023 / Flux / SD3 / Sora / Pi0).
#[derive(Clone, Copy, Debug)]
pub struct ConditionedDiTConfig {
    pub d_model: usize,
    pub d_cond: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    /// Optional cross-attention KV dimension (e.g. text encoder / VLM hidden dim).
    pub cross_attn_kv_dim: Option<usize>,
    pub qk_norm: bool,
    /// `true` = SwiGLU FFN (`w_gate`, `w_up`, `w_down`), `false` = GELU 2-layer FFN (`w_up`, `w_down`).
    pub use_swiglu: bool,
    pub mask_mode: AttentionMaskMode,
    pub pos_encoding: PositionEncodingKind,
    pub norm_eps: f32,
}

impl ConditionedDiTConfig {
    pub fn standard(d_model: usize, d_cond: usize, n_heads: usize, d_ff: usize) -> Self {
        Self {
            d_model,
            d_cond,
            n_heads,
            n_kv_heads: n_heads,
            d_ff,
            cross_attn_kv_dim: None,
            qk_norm: true,
            use_swiglu: true,
            mask_mode: AttentionMaskMode::Bidirectional,
            pos_encoding: PositionEncodingKind::None,
            norm_eps: 1e-6,
        }
    }
}

/// Diffusion Transformer (DiT) Block with AdaLN-Zero conditioning, optional Cross-Attention,
/// SwiGLU/GELU FFN, full Layer 3 [`PortModule`] SPI, and [`ParamOverlay`] propagation.
pub struct ConditionedDiTBlock {
    pub d_model: usize,
    pub d_cond: usize,
    pub norm_eps: f32,
    /// Unit affine buffers (`gamma=1, beta=0`) for elementwise-affine-free AdaLN LayerNorm.
    norm_gamma: DenseTensor,
    norm_beta: DenseTensor,
    /// AdaLN-Zero modulation projection: `SiLU(cond) -> [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]` (`6 * d_model`).
    /// Zero-initialized by default so the block starts as exact identity (`y == x`).
    pub ada_ln_proj: Linear,
    pub self_attn: UniversalAttention,
    pub cross_attn: Option<UniversalAttention>,
    pub mlp_gate: Option<Linear>,
    pub mlp_up: Linear,
    pub mlp_down: Linear,
    in_ports: [&'static str; 2],
    out_ports: [&'static str; 1],
}

impl ConditionedDiTBlock {
    pub fn new(
        ctx: &ComputeContext,
        cfg: &ConditionedDiTConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.d_model == 0 || cfg.d_cond == 0 || cfg.n_heads == 0 || cfg.d_ff == 0 {
            return Err(ComputeError::InvalidArgument(
                "ConditionedDiTBlock dimensions must be > 0",
            ));
        }
        let norm_gamma =
            DenseTensor::from_f32_slice(ctx, &[cfg.d_model as i64], &vec![1.0f32; cfg.d_model])?;
        let norm_beta = DenseTensor::zeros_f32(ctx, &[cfg.d_model as i64])?;

        // AdaLN-Zero: strictly zero-initialized weight & bias so initial residual gates = 0.
        let ada_ln_proj = Linear {
            weight: DenseTensor::zeros_f32(ctx, &[(6 * cfg.d_model) as i64, cfg.d_cond as i64])?,
            bias: Some(DenseTensor::zeros_f32(ctx, &[(6 * cfg.d_model) as i64])?),
            in_features: cfg.d_cond,
            out_features: 6 * cfg.d_model,
        };

        let attn_cfg = UniversalAttentionConfig {
            d_model: cfg.d_model,
            kv_in_dim: cfg.d_model,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.d_model / cfg.n_heads,
            mask_mode: cfg.mask_mode,
            pos_encoding: cfg.pos_encoding,
            qk_norm: cfg.qk_norm,
            qk_norm_eps: cfg.norm_eps,
            logit_softcap: None,
            use_bias: true,
        };
        let self_attn = UniversalAttention::new_gqa(ctx, &attn_cfg, rng)?;

        let cross_attn = if let Some(kv_dim) = cfg.cross_attn_kv_dim {
            let mut xcfg =
                UniversalAttentionConfig::cross_attention(cfg.d_model, kv_dim, cfg.n_heads, cfg.n_kv_heads);
            xcfg.qk_norm = cfg.qk_norm;
            xcfg.qk_norm_eps = cfg.norm_eps;
            Some(UniversalAttention::new_gqa(ctx, &xcfg, rng)?)
        } else {
            None
        };

        let mlp_gate = if cfg.use_swiglu {
            Some(Linear::new(ctx, cfg.d_model, cfg.d_ff, rng)?)
        } else {
            None
        };
        let mlp_up = Linear::new_with_bias(ctx, cfg.d_model, cfg.d_ff, rng)?;
        let mlp_down = Linear::new_with_bias(ctx, cfg.d_ff, cfg.d_model, rng)?;

        Ok(Self {
            d_model: cfg.d_model,
            d_cond: cfg.d_cond,
            norm_eps: cfg.norm_eps,
            norm_gamma,
            norm_beta,
            ada_ln_proj,
            self_attn,
            cross_attn,
            mlp_gate,
            mlp_up,
            mlp_down,
            in_ports: [TensorPacket::PORT_HIDDEN, TensorPacket::PORT_COND],
            out_ports: [TensorPacket::PORT_OUTPUT],
        })
    }

    /// Initializes `ada_ln_proj` with non-zero deterministic weights (useful when testing active
    /// modulation without a training loop).
    pub fn randomize_adaln_for_test(
        &mut self,
        ctx: &ComputeContext,
        rng: &mut SplitMix64,
    ) -> ComputeResult<()> {
        self.ada_ln_proj = Linear::new_with_bias(ctx, self.d_cond, 6 * self.d_model, rng)?;
        Ok(())
    }

    fn bare_layernorm(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let (y, _, _) = layernorm(ctx, x, &self.norm_gamma, &self.norm_beta, self.norm_eps)?;
        Ok(y)
    }

    /// Forward pass with explicit `hidden: [B, S, D]`, `cond: [B, D_cond]` (or `[B, 1, D_cond]`),
    /// optional `encoder_kv`, `mask`, `position_ids`, and `ParamOverlay`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dit_with_overlay(
        &self,
        ctx: &ComputeContext,
        hidden: &DenseTensor,
        cond: &DenseTensor,
        encoder_kv: Option<&DenseTensor>,
        mask: Option<&DenseTensor>,
        position_ids: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let hd = hidden.dims();
        if hidden.rank() != 3 || hd[2] != self.d_model {
            return Err(ComputeError::InvalidArgument(
                "ConditionedDiTBlock expects 3D [B, S, d_model] hidden input",
            ));
        }
        let b = hd[0];
        let cond_2d = match &cond.dims()[..cond.rank()] {
            [cb, cd] if *cb == b && *cd == self.d_cond => cond.clone(),
            [cb, 1, cd] if *cb == b && *cd == self.d_cond => {
                cond.reshape(&[b as i64, self.d_cond as i64])?
            }
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "ConditionedDiTBlock cond must be [B, d_cond] or [B, 1, d_cond]",
                ))
            }
        };

        // 1. AdaLN-Zero modulation: 6 chunks of [B, 1, D]
        let cond_act = activation(ctx, &cond_2d, ActivationOp::Silu)?;
        let mods = self.ada_ln_proj.forward_infer_with_overlay(
            ctx,
            &cond_act,
            &join_param_path(prefix, "ada_ln_proj"),
            overlay,
        )?;
        let d = self.d_model;
        let chunk = |i: usize| -> ComputeResult<DenseTensor> {
            let s = slice_dim(ctx, &mods, 1, i * d, (i + 1) * d)?;
            s.reshape(&[b as i64, 1, d as i64])
        };
        let shift_msa = chunk(0)?;
        let scale_msa = chunk(1)?;
        let gate_msa = chunk(2)?;
        let shift_mlp = chunk(3)?;
        let scale_mlp = chunk(4)?;
        let gate_mlp = chunk(5)?;

        // 2. Modulated Self-Attention + gated residual
        let h_norm1 = self.bare_layernorm(ctx, hidden)?;
        let h_mod1 = modulate_adaln(ctx, &h_norm1, &scale_msa, &shift_msa)?;
        let attn_out = self.self_attn.forward_attention_with_overlay(
            ctx,
            &h_mod1,
            None,
            mask,
            position_ids,
            &join_param_path(prefix, "self_attn"),
            overlay,
        )?;
        let mut h = gated_residual(ctx, hidden, &gate_msa, &attn_out)?;

        // 3. Optional Cross-Attention (e.g. text/VLM conditioning in SD3/PixArt/Pi0)
        if let (Some(xattn), Some(kv)) = (&self.cross_attn, encoder_kv) {
            let h_xnorm = self.bare_layernorm(ctx, &h)?;
            let x_out = xattn.forward_attention_with_overlay(
                ctx,
                &h_xnorm,
                Some(kv),
                None,
                None,
                &join_param_path(prefix, "cross_attn"),
                overlay,
            )?;
            h = add(ctx, &h, &x_out)?;
        }

        // 4. Modulated MLP (SwiGLU or GELU) + gated residual
        let h_norm2 = self.bare_layernorm(ctx, &h)?;
        let h_mod2 = modulate_adaln(ctx, &h_norm2, &scale_mlp, &shift_mlp)?;
        let mlp_hidden = if let Some(w_gate) = &self.mlp_gate {
            let g = w_gate.forward_infer_with_overlay(
                ctx,
                &h_mod2,
                &join_param_path(prefix, "mlp_gate"),
                overlay,
            )?;
            let u = self.mlp_up.forward_infer_with_overlay(
                ctx,
                &h_mod2,
                &join_param_path(prefix, "mlp_up"),
                overlay,
            )?;
            swiglu(ctx, &g, &u)?
        } else {
            let u = self.mlp_up.forward_infer_with_overlay(
                ctx,
                &h_mod2,
                &join_param_path(prefix, "mlp_up"),
                overlay,
            )?;
            activation(ctx, &u, ActivationOp::Gelu)?
        };
        let mlp_out = self.mlp_down.forward_infer_with_overlay(
            ctx,
            &mlp_hidden,
            &join_param_path(prefix, "mlp_down"),
            overlay,
        )?;
        gated_residual(ctx, &h, &gate_mlp, &mlp_out)
    }
}

impl Module for ConditionedDiTBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.ada_ln_proj.param_refs();
        v.extend(self.self_attn.param_refs());
        if let Some(xa) = &self.cross_attn {
            v.extend(xa.param_refs());
        }
        if let Some(g) = &self.mlp_gate {
            v.extend(g.param_refs());
        }
        v.extend(self.mlp_up.param_refs());
        v.extend(self.mlp_down.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.ada_ln_proj.param_muts();
        v.extend(self.self_attn.param_muts());
        if let Some(xa) = &mut self.cross_attn {
            v.extend(xa.param_muts());
        }
        if let Some(g) = &mut self.mlp_gate {
            v.extend(g.param_muts());
        }
        v.extend(self.mlp_up.param_muts());
        v.extend(self.mlp_down.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self
            .ada_ln_proj
            .named_parameters(&join_param_path(prefix, "ada_ln_proj"));
        v.extend(
            self.self_attn
                .named_parameters(&join_param_path(prefix, "self_attn")),
        );
        if let Some(xa) = &self.cross_attn {
            v.extend(xa.named_parameters(&join_param_path(prefix, "cross_attn")));
        }
        if let Some(g) = &self.mlp_gate {
            v.extend(g.named_parameters(&join_param_path(prefix, "mlp_gate")));
        }
        v.extend(
            self.mlp_up
                .named_parameters(&join_param_path(prefix, "mlp_up")),
        );
        v.extend(
            self.mlp_down
                .named_parameters(&join_param_path(prefix, "mlp_down")),
        );
        v
    }
}

impl PortModule for ConditionedDiTBlock {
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
        let hidden = inputs
            .get(TensorPacket::PORT_HIDDEN)
            .or_else(|| inputs.get(TensorPacket::PORT_LATENT))
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "ConditionedDiTBlock requires 'hidden', 'latent', or 'input' port",
            ))?;
        let cond = inputs
            .get(TensorPacket::PORT_COND)
            .or_else(|| inputs.get(TensorPacket::PORT_TIMESTEP))
            .ok_or(ComputeError::InvalidArgument(
                "ConditionedDiTBlock requires 'cond' or 'timestep' port",
            ))?;
        let enc_kv = inputs.get(TensorPacket::PORT_ENCODER_KV);
        let mask = inputs.get(TensorPacket::PORT_MASK);
        let pos_ids = inputs.get(TensorPacket::PORT_POSITION_IDS);
        let y = self.forward_dit_with_overlay(
            ctx, hidden, cond, enc_kv, mask, pos_ids, prefix, overlay,
        )?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}
