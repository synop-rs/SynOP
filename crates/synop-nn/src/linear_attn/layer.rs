use synop_compute::{
    activation, binary_broadcast, linear_attention_recurrence, mul, sum_dim, transpose_12,
    unary_math, ActivationOp, BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult,
    DenseTensor, LinearAttnRecurrenceMode, UnaryMathOp,
};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};
use super::mixer::{LinearAttentionVariant, SequenceMixer, SequenceMixerKind};

// ============================================================================
// Unified LinearAttention Configuration & Module
// ============================================================================

/// Configuration for [`LinearAttention`] covering all 8 sub-variants (`StandardLinear`,
/// `RetNet`, `Gla`, `Mamba2Ssd`, `DeltaNet`, `Gdn`, `Gdn2`, `Kda`).
#[derive(Clone, Copy, Debug)]
pub struct LinearAttentionConfig {
    pub variant: LinearAttentionVariant,
    pub d_model: usize,
    pub n_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    /// Optional low-rank bottleneck dimension for channel decay & output gate (used in `Kda` / `Gdn2`).
    pub low_rank_dim: usize,
    /// Enable L2 normalization on Q and K (mandatory for DeltaNet / GDN / GDN-2 / KDA stability).
    pub l2_norm_qk: bool,
    /// Enable gated RMSNorm output (`RMSNorm(y) * SiLU(g)`).
    pub gated_output: bool,
    pub norm_eps: f32,
}

impl LinearAttentionConfig {
    pub fn for_variant(
        variant: LinearAttentionVariant,
        d_model: usize,
        n_heads: usize,
    ) -> Self {
        let hd = (d_model / n_heads.max(1)).max(2);
        let l2_norm_qk = matches!(
            variant,
            LinearAttentionVariant::DeltaNet
                | LinearAttentionVariant::Gdn
                | LinearAttentionVariant::Gdn2
                | LinearAttentionVariant::Kda
        );
        let gated_output = matches!(
            variant,
            LinearAttentionVariant::Gla
                | LinearAttentionVariant::Mamba2Ssd
                | LinearAttentionVariant::Gdn
                | LinearAttentionVariant::Gdn2
                | LinearAttentionVariant::Kda
        );
        Self {
            variant,
            d_model,
            n_heads,
            head_k_dim: hd,
            head_v_dim: hd,
            low_rank_dim: (d_model / 2).max(4),
            l2_norm_qk,
            gated_output,
            norm_eps: 1e-6,
        }
    }
}

/// Unified Layer 3 `LinearAttention` block executing on Layer 1 CPU + fused CUDA NVRTC
/// (`linear_attention_recurrence`) and implementing [`SequenceMixer`] + [`PortModule`].
pub struct LinearAttention {
    pub variant: LinearAttentionVariant,
    pub d_model: usize,
    pub n_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub l2_norm_qk: bool,
    pub wq: Linear,
    pub wk: Linear,
    /// Decoupled erase key projection (populated for `Gdn2`; `None` reuses `k` with zero copy).
    pub wk_erase: Option<Linear>,
    pub wv: Linear,
    /// Decay gate projection(s):
    /// - `Gdn`/`Mamba2Ssd`: `w_alpha_out: [d_model -> n_heads]` (scalar per-head decay)
    /// - `Gla`/`Gdn2`: `w_alpha_out: [d_model -> n_heads * head_k_dim]` (channel-wise key decay)
    /// - `Kda`: low-rank bottleneck `w_alpha_in: [d_model -> r]` -> `w_alpha_out: [r -> n_heads * head_k_dim]`
    pub w_alpha_in: Option<Linear>,
    pub w_alpha_out: Option<Linear>,
    /// Delta / write step projection `[d_model -> n_heads]` (DeltaNet / GDN / GDN-2 / KDA / Mamba2Ssd).
    pub w_beta: Option<Linear>,
    /// Optional output gate (`[d_model -> n_heads * head_v_dim]` or low-rank `w_g_in -> w_g_out`).
    pub w_g_in: Option<Linear>,
    pub w_g_out: Option<Linear>,
    pub out_norm: Option<RmsNorm>,
    pub wo: Linear,
    in_ports: [&'static str; 1],
    out_ports: [&'static str; 2],
}

impl LinearAttention {
    pub const PORT_STATE_IN: &'static str = "state_in";
    pub const PORT_STATE_OUT: &'static str = "state_out";

    pub fn new(
        ctx: &ComputeContext,
        cfg: &LinearAttentionConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.d_model == 0 || cfg.n_heads == 0 || cfg.head_k_dim == 0 || cfg.head_v_dim == 0 {
            return Err(ComputeError::InvalidArgument(
                "LinearAttention dimensions must be > 0",
            ));
        }
        if cfg.head_k_dim > 256 {
            return Err(ComputeError::InvalidArgument(
                "LinearAttention head_k_dim must be <= 256 for CUDA register state",
            ));
        }
        let qk_dim = cfg.n_heads * cfg.head_k_dim;
        let v_dim = cfg.n_heads * cfg.head_v_dim;

        let wq = Linear::new(ctx, cfg.d_model, qk_dim, rng)?;
        let wk = Linear::new(ctx, cfg.d_model, qk_dim, rng)?;
        let wk_erase = if cfg.variant == LinearAttentionVariant::Gdn2 {
            Some(Linear::new(ctx, cfg.d_model, qk_dim, rng)?)
        } else {
            None
        };
        let wv = Linear::new(ctx, cfg.d_model, v_dim, rng)?;

        let (w_alpha_in, w_alpha_out) = match cfg.variant {
            LinearAttentionVariant::StandardLinear
            | LinearAttentionVariant::RetNet
            | LinearAttentionVariant::DeltaNet => (None, None),
            LinearAttentionVariant::Gdn | LinearAttentionVariant::Mamba2Ssd => (
                None,
                Some(Linear::new_with_bias(ctx, cfg.d_model, cfg.n_heads, rng)?),
            ),
            LinearAttentionVariant::Gla | LinearAttentionVariant::Gdn2 => (
                None,
                Some(Linear::new_with_bias(ctx, cfg.d_model, qk_dim, rng)?),
            ),
            LinearAttentionVariant::Kda => {
                let r = cfg.low_rank_dim.max(2);
                (
                    Some(Linear::new(ctx, cfg.d_model, r, rng)?),
                    Some(Linear::new_with_bias(ctx, r, qk_dim, rng)?),
                )
            }
        };

        let w_beta = match cfg.variant {
            LinearAttentionVariant::StandardLinear
            | LinearAttentionVariant::RetNet
            | LinearAttentionVariant::Gla => None,
            LinearAttentionVariant::Mamba2Ssd
            | LinearAttentionVariant::DeltaNet
            | LinearAttentionVariant::Gdn
            | LinearAttentionVariant::Gdn2
            | LinearAttentionVariant::Kda => {
                Some(Linear::new_with_bias(ctx, cfg.d_model, cfg.n_heads, rng)?)
            }
        };

        let (w_g_in, w_g_out, out_norm) = if cfg.gated_output {
            let norm = RmsNorm::new(ctx, cfg.head_v_dim, cfg.norm_eps)?;
            if cfg.variant == LinearAttentionVariant::Kda {
                let r = cfg.low_rank_dim.max(2);
                (
                    Some(Linear::new(ctx, cfg.d_model, r, rng)?),
                    Some(Linear::new(ctx, r, v_dim, rng)?),
                    Some(norm),
                )
            } else {
                (None, Some(Linear::new(ctx, cfg.d_model, v_dim, rng)?), Some(norm))
            }
        } else {
            (None, None, None)
        };

        let wo = Linear::new(ctx, v_dim, cfg.d_model, rng)?;

        Ok(Self {
            variant: cfg.variant,
            d_model: cfg.d_model,
            n_heads: cfg.n_heads,
            head_k_dim: cfg.head_k_dim,
            head_v_dim: cfg.head_v_dim,
            l2_norm_qk: cfg.l2_norm_qk,
            wq,
            wk,
            wk_erase,
            wv,
            w_alpha_in,
            w_alpha_out,
            w_beta,
            w_g_in,
            w_g_out,
            out_norm,
            wo,
            in_ports: [TensorPacket::PORT_HIDDEN],
            out_ports: [TensorPacket::PORT_OUTPUT, Self::PORT_STATE_OUT],
        })
    }

    /// L2-normalizes the last dimension of a 4D `[B, H, T, D]` tensor (with `eps = 1e-6`)
    /// using strictly device-resident Layer-1 ops (zero host D2H sync).
    fn l2_normalize_last_dim(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let sq = mul(ctx, x, x)?;
        let norm_sq = sum_dim(ctx, &sq, 3, true)?;
        let eps = DenseTensor::from_f32_slice(ctx, &[1, 1, 1, 1], &[1e-6f32])?;
        let denom_sq = binary_broadcast(ctx, &norm_sq, &eps, BinaryBroadcastOp::Add)?;
        let inv = unary_math(ctx, &denom_sq, UnaryMathOp::Rsqrt)?;
        binary_broadcast(ctx, x, &inv, BinaryBroadcastOp::Mul)
    }

    /// Computes `elu(x) + 1` feature map for vanilla `StandardLinear` attention.
    fn elu_plus_one(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let elu = activation(ctx, x, ActivationOp::Elu(1.0))?;
        let one = DenseTensor::from_f32_slice(ctx, &[1], &[1.0f32])?;
        binary_broadcast(ctx, &elu, &one, BinaryBroadcastOp::Add)
    }

    /// Computes `exp(-softplus(x)) = exp(-ln(1 + exp(x)))` cleanly in `(0, 1)` on-device (zero D2H).
    fn exp_neg_softplus(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let sp = activation(ctx, x, ActivationOp::Softplus(1.0, 20.0))?;
        let neg_sp = unary_math(ctx, &sp, UnaryMathOp::Neg)?;
        let decay = unary_math(ctx, &neg_sp, UnaryMathOp::Exp)?;
        unary_math(ctx, &decay, UnaryMathOp::Clamp(1e-5, 0.9999))
    }

    /// Computes `softplus(x)` cleanly on-device (zero D2H) for Mamba-2 SSD step size `dt`.
    fn softplus_pos(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        activation(ctx, x, ActivationOp::Softplus(1.0, 20.0))
    }

    /// Forward pass returning `(output: [B, T, d_model], final_state: [B, H, D_k, D_v])`.
    pub fn forward_linear_attn_with_state(
        &self,
        ctx: &ComputeContext,
        hidden: &DenseTensor,
        init_state: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(DenseTensor, DenseTensor)> {
        if hidden.rank() != 3 || hidden.dims()[2] != self.d_model {
            return Err(ComputeError::InvalidArgument(
                "LinearAttention expects 3D [B, T, d_model] hidden input",
            ));
        }
        let b = hidden.dims()[0];
        let t_len = hidden.dims()[1];
        let h = self.n_heads;
        let dk = self.head_k_dim;
        let dv = self.head_v_dim;

        // 1. Q, K, (optional K_erase for GDN-2), V projections -> [B, H, T, D]
        let q_raw = self.wq.forward_infer_with_overlay(
            ctx,
            hidden,
            &join_param_path(prefix, "q_proj"),
            overlay,
        )?;
        let k_raw = self.wk.forward_infer_with_overlay(
            ctx,
            hidden,
            &join_param_path(prefix, "k_proj"),
            overlay,
        )?;
        let v_raw = self.wv.forward_infer_with_overlay(
            ctx,
            hidden,
            &join_param_path(prefix, "v_proj"),
            overlay,
        )?;

        let mut q = transpose_12(
            ctx,
            &q_raw.reshape(&[b as i64, t_len as i64, h as i64, dk as i64])?,
        )?;
        let mut k = transpose_12(
            ctx,
            &k_raw.reshape(&[b as i64, t_len as i64, h as i64, dk as i64])?,
        )?;
        let v = transpose_12(
            ctx,
            &v_raw.reshape(&[b as i64, t_len as i64, h as i64, dv as i64])?,
        )?;

        let mut k_erase = if let Some(wke) = &self.wk_erase {
            let ke_raw = wke.forward_infer_with_overlay(
                ctx,
                hidden,
                &join_param_path(prefix, "k_erase_proj"),
                overlay,
            )?;
            Some(transpose_12(
                ctx,
                &ke_raw.reshape(&[b as i64, t_len as i64, h as i64, dk as i64])?,
            )?)
        } else {
            None
        };

        // 2. Feature map / L2 QK normalization
        if self.variant == LinearAttentionVariant::StandardLinear {
            q = Self::elu_plus_one(ctx, &q)?;
            k = Self::elu_plus_one(ctx, &k)?;
        } else if self.l2_norm_qk {
            q = Self::l2_normalize_last_dim(ctx, &q)?;
            k = Self::l2_normalize_last_dim(ctx, &k)?;
            if let Some(ke) = k_erase {
                k_erase = Some(Self::l2_normalize_last_dim(ctx, &ke)?);
            }
        }

        // 3. Variant-specific decay `alpha` ([B, H, T, 1] scalar OR [B, H, T, D_k] vector)
        let alpha = match self.variant {
            LinearAttentionVariant::StandardLinear | LinearAttentionVariant::DeltaNet => {
                DenseTensor::from_f32_slice(
                    ctx,
                    &[b as i64, h as i64, t_len as i64, 1],
                    &vec![1.0f32; b * h * t_len],
                )?
            }
            LinearAttentionVariant::RetNet => {
                // RetNet fixed geometric head retention: gamma_h = 1 - 2^(-5 - h)
                let mut gammas = Vec::with_capacity(b * h * t_len);
                for _bi in 0..b {
                    for hi in 0..h {
                        let g = 1.0f32 - 2.0f32.powf(-5.0 - (hi as f32));
                        for _ti in 0..t_len {
                            gammas.push(g);
                        }
                    }
                }
                DenseTensor::from_f32_slice(
                    ctx,
                    &[b as i64, h as i64, t_len as i64, 1],
                    &gammas,
                )?
            }
            LinearAttentionVariant::Gdn => {
                let raw = self
                    .w_alpha_out
                    .as_ref()
                    .ok_or(ComputeError::InvalidArgument(
                        "LinearAttention missing w_alpha_out projection",
                    ))?
                    .forward_infer_with_overlay(
                    ctx,
                    hidden,
                    &join_param_path(prefix, "a_proj"),
                    overlay,
                )?;
                let g_sig = activation(ctx, &raw, ActivationOp::Sigmoid)?; // [B, T, H]
                let g4 = transpose_12(ctx, &g_sig.reshape(&[b as i64, t_len as i64, h as i64, 1])?)?;
                g4
            }
            LinearAttentionVariant::Mamba2Ssd => {
                let raw = self
                    .w_alpha_out
                    .as_ref()
                    .ok_or(ComputeError::InvalidArgument(
                        "LinearAttention missing w_alpha_out projection",
                    ))?
                    .forward_infer_with_overlay(
                    ctx,
                    hidden,
                    &join_param_path(prefix, "a_proj"),
                    overlay,
                )?;
                let g_dec = Self::exp_neg_softplus(ctx, &raw)?;
                transpose_12(ctx, &g_dec.reshape(&[b as i64, t_len as i64, h as i64, 1])?)?
            }
            LinearAttentionVariant::Gla | LinearAttentionVariant::Gdn2 => {
                let raw = self
                    .w_alpha_out
                    .as_ref()
                    .ok_or(ComputeError::InvalidArgument(
                        "LinearAttention missing w_alpha_out projection",
                    ))?
                    .forward_infer_with_overlay(
                    ctx,
                    hidden,
                    &join_param_path(prefix, "a_proj"),
                    overlay,
                )?;
                let g_sig = activation(ctx, &raw, ActivationOp::Sigmoid)?;
                transpose_12(
                    ctx,
                    &g_sig.reshape(&[b as i64, t_len as i64, h as i64, dk as i64])?,
                )?
            }
            LinearAttentionVariant::Kda => {
                let low = self
                    .w_alpha_in
                    .as_ref()
                    .ok_or(ComputeError::InvalidArgument(
                        "LinearAttention missing w_alpha_in projection",
                    ))?
                    .forward_infer_with_overlay(
                    ctx,
                    hidden,
                    &join_param_path(prefix, "a_a_proj"),
                    overlay,
                )?;
                let low_act = activation(ctx, &low, ActivationOp::Silu)?;
                let raw = self
                    .w_alpha_out
                    .as_ref()
                    .ok_or(ComputeError::InvalidArgument(
                        "LinearAttention missing w_alpha_out projection",
                    ))?
                    .forward_infer_with_overlay(
                    ctx,
                    &low_act,
                    &join_param_path(prefix, "a_b_proj"),
                    overlay,
                )?;
                let g_dec = Self::exp_neg_softplus(ctx, &raw)?;
                transpose_12(
                    ctx,
                    &g_dec.reshape(&[b as i64, t_len as i64, h as i64, dk as i64])?,
                )?
            }
        };

        // 4. Variant-specific write / Householder step `beta` ([B, H, T])
        let beta = match self.variant {
            LinearAttentionVariant::StandardLinear
            | LinearAttentionVariant::RetNet
            | LinearAttentionVariant::Gla => DenseTensor::from_f32_slice(
                ctx,
                &[b as i64, h as i64, t_len as i64],
                &vec![1.0f32; b * h * t_len],
            )?,
            LinearAttentionVariant::Mamba2Ssd => {
                let raw = self
                    .w_beta
                    .as_ref()
                    .ok_or(ComputeError::InvalidArgument(
                        "LinearAttention missing w_beta projection",
                    ))?
                    .forward_infer_with_overlay(
                    ctx,
                    hidden,
                    &join_param_path(prefix, "b_proj"),
                    overlay,
                )?;
                let dt = Self::softplus_pos(ctx, &raw)?;
                let dt4 = transpose_12(ctx, &dt.reshape(&[b as i64, t_len as i64, h as i64, 1])?)?;
                dt4.reshape(&[b as i64, h as i64, t_len as i64])?
            }
            LinearAttentionVariant::DeltaNet
            | LinearAttentionVariant::Gdn
            | LinearAttentionVariant::Gdn2 => {
                // beta in (0, 2) enables full Householder reflections (`beta=2`) and erasure (`beta=1`)!
                let raw = self
                    .w_beta
                    .as_ref()
                    .ok_or(ComputeError::InvalidArgument(
                        "LinearAttention missing w_beta projection",
                    ))?
                    .forward_infer_with_overlay(
                    ctx,
                    hidden,
                    &join_param_path(prefix, "b_proj"),
                    overlay,
                )?;
                let sig = activation(ctx, &raw, ActivationOp::Sigmoid)?;
                let two = DenseTensor::from_f32_slice(ctx, &[1], &[2.0f32])?;
                let scaled = binary_broadcast(ctx, &sig, &two, BinaryBroadcastOp::Mul)?;
                let b4 =
                    transpose_12(ctx, &scaled.reshape(&[b as i64, t_len as i64, h as i64, 1])?)?;
                b4.reshape(&[b as i64, h as i64, t_len as i64])?
            }
            LinearAttentionVariant::Kda => {
                // KDA delta step beta in (0, 1)
                let raw = self
                    .w_beta
                    .as_ref()
                    .ok_or(ComputeError::InvalidArgument(
                        "LinearAttention missing w_beta projection",
                    ))?
                    .forward_infer_with_overlay(
                    ctx,
                    hidden,
                    &join_param_path(prefix, "b_proj"),
                    overlay,
                )?;
                let sig = activation(ctx, &raw, ActivationOp::Sigmoid)?;
                let b4 = transpose_12(ctx, &sig.reshape(&[b as i64, t_len as i64, h as i64, 1])?)?;
                b4.reshape(&[b as i64, h as i64, t_len as i64])?
            }
        };

        // 5. Dispatch unified Layer 1 CPU + CUDA NVRTC `linear_attention_recurrence` kernel!
        let mode = match self.variant {
            LinearAttentionVariant::StandardLinear
            | LinearAttentionVariant::RetNet
            | LinearAttentionVariant::Gla
            | LinearAttentionVariant::Mamba2Ssd => LinearAttnRecurrenceMode::Additive,
            LinearAttentionVariant::DeltaNet
            | LinearAttentionVariant::Gdn
            | LinearAttentionVariant::Gdn2
            | LinearAttentionVariant::Kda => LinearAttnRecurrenceMode::GatedDelta,
        };
        let (y4, final_state) = linear_attention_recurrence(
            ctx,
            &q,
            &k,
            k_erase.as_ref(),
            &v,
            &alpha,
            &beta,
            init_state,
            mode,
        )?;

        // 6. Optional per-head RMSNorm + SiLU output gate -> o_proj
        let y_t = transpose_12(ctx, &y4)?; // [B, T, H, D_v]
        let y_flat = if let (Some(norm), Some(wgo)) = (&self.out_norm, &self.w_g_out) {
            let flat_heads = y_t.reshape(&[(b * t_len * h) as i64, dv as i64])?;
            let normed = norm.forward_infer_with_overlay(
                ctx,
                &flat_heads,
                &join_param_path(prefix, "o_norm"),
                overlay,
            )?;
            let normed_3d = normed.reshape(&[b as i64, t_len as i64, (h * dv) as i64])?;
            let gate_raw = if let Some(wgi) = &self.w_g_in {
                let gl = wgi.forward_infer_with_overlay(
                    ctx,
                    hidden,
                    &join_param_path(prefix, "g_a_proj"),
                    overlay,
                )?;
                wgo.forward_infer_with_overlay(
                    ctx,
                    &gl,
                    &join_param_path(prefix, "g_b_proj"),
                    overlay,
                )?
            } else {
                wgo.forward_infer_with_overlay(
                    ctx,
                    hidden,
                    &join_param_path(prefix, "g_proj"),
                    overlay,
                )?
            };
            let gate = activation(ctx, &gate_raw, ActivationOp::Silu)?;
            binary_broadcast(ctx, &normed_3d, &gate, BinaryBroadcastOp::Mul)?
        } else {
            y_t.reshape(&[b as i64, t_len as i64, (h * dv) as i64])?
        };

        let out = self.wo.forward_infer_with_overlay(
            ctx,
            &y_flat,
            &join_param_path(prefix, "o_proj"),
            overlay,
        )?;
        Ok((out, final_state))
    }
}

impl Module for LinearAttention {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.wq.param_refs();
        v.extend(self.wk.param_refs());
        if let Some(wke) = &self.wk_erase {
            v.extend(wke.param_refs());
        }
        v.extend(self.wv.param_refs());
        if let Some(a) = &self.w_alpha_in {
            v.extend(a.param_refs());
        }
        if let Some(a) = &self.w_alpha_out {
            v.extend(a.param_refs());
        }
        if let Some(b) = &self.w_beta {
            v.extend(b.param_refs());
        }
        if let Some(g) = &self.w_g_in {
            v.extend(g.param_refs());
        }
        if let Some(g) = &self.w_g_out {
            v.extend(g.param_refs());
        }
        if let Some(n) = &self.out_norm {
            v.extend(n.param_refs());
        }
        v.extend(self.wo.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.wq.param_muts();
        v.extend(self.wk.param_muts());
        if let Some(wke) = &mut self.wk_erase {
            v.extend(wke.param_muts());
        }
        v.extend(self.wv.param_muts());
        if let Some(a) = &mut self.w_alpha_in {
            v.extend(a.param_muts());
        }
        if let Some(a) = &mut self.w_alpha_out {
            v.extend(a.param_muts());
        }
        if let Some(b) = &mut self.w_beta {
            v.extend(b.param_muts());
        }
        if let Some(g) = &mut self.w_g_in {
            v.extend(g.param_muts());
        }
        if let Some(g) = &mut self.w_g_out {
            v.extend(g.param_muts());
        }
        if let Some(n) = &mut self.out_norm {
            v.extend(n.param_muts());
        }
        v.extend(self.wo.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self.wq.named_parameters(&join_param_path(prefix, "q_proj"));
        v.extend(self.wk.named_parameters(&join_param_path(prefix, "k_proj")));
        if let Some(wke) = &self.wk_erase {
            v.extend(wke.named_parameters(&join_param_path(prefix, "k_erase_proj")));
        }
        v.extend(self.wv.named_parameters(&join_param_path(prefix, "v_proj")));
        if let Some(a) = &self.w_alpha_in {
            v.extend(a.named_parameters(&join_param_path(prefix, "a_a_proj")));
        }
        if let Some(a) = &self.w_alpha_out {
            let name = if self.w_alpha_in.is_some() {
                "a_b_proj"
            } else {
                "a_proj"
            };
            v.extend(a.named_parameters(&join_param_path(prefix, name)));
        }
        if let Some(b) = &self.w_beta {
            v.extend(b.named_parameters(&join_param_path(prefix, "b_proj")));
        }
        if let Some(g) = &self.w_g_in {
            v.extend(g.named_parameters(&join_param_path(prefix, "g_a_proj")));
        }
        if let Some(g) = &self.w_g_out {
            let name = if self.w_g_in.is_some() {
                "g_b_proj"
            } else {
                "g_proj"
            };
            v.extend(g.named_parameters(&join_param_path(prefix, name)));
        }
        if let Some(n) = &self.out_norm {
            v.extend(n.named_parameters(&join_param_path(prefix, "o_norm")));
        }
        v.extend(self.wo.named_parameters(&join_param_path(prefix, "o_proj")));
        v
    }
}

impl PortModule for LinearAttention {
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
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "LinearAttention requires 'hidden' or 'input' port",
            ))?;
        let state_in = inputs.get(Self::PORT_STATE_IN);
        let (out, next_state) =
            self.forward_linear_attn_with_state(ctx, hidden, state_in, prefix, overlay)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, out)
            .with_port(Self::PORT_STATE_OUT, next_state))
    }
}

impl SequenceMixer for LinearAttention {
    fn mixer_kind(&self) -> SequenceMixerKind {
        SequenceMixerKind::LinearAttention(self.variant)
    }

    fn d_model(&self) -> usize {
        self.d_model
    }

    fn is_recurrent_o1(&self) -> bool {
        true
    }

    fn recurrent_state_shape(&self) -> Option<[usize; 3]> {
        Some([self.n_heads, self.head_k_dim, self.head_v_dim])
    }

    fn forward_sequence_with_state(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prev_state: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(TensorPacket, Option<DenseTensor>)> {
        let hidden = inputs
            .get(TensorPacket::PORT_HIDDEN)
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "LinearAttention requires 'hidden' or 'input' port",
            ))?;
        let state_ref = prev_state.or_else(|| inputs.get(Self::PORT_STATE_IN));
        let (out, next_state) =
            self.forward_linear_attn_with_state(ctx, hidden, state_ref, prefix, overlay)?;
        let pkt = TensorPacket::single(TensorPacket::PORT_OUTPUT, out)
            .with_port(Self::PORT_STATE_OUT, next_state.clone());
        Ok((pkt, Some(next_state)))
    }
}

