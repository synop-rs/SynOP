use synop_compute::{
    activation, add, binary_broadcast, cat_dim, layernorm, permute_nd, sdpa, slice_dim, sub, swiglu,
    ActivationOp, BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::{Module, join_param_path};
use crate::universal_attn::{gated_residual, modulate_adaln};

// ============================================================================
// 1. Diffusion / Flow Timestep Embedding & Classifier-Free Guidance (CFG)
// ============================================================================

/// Sinusoidal timestep / noise-level embedding followed by a 2-layer SiLU MLP
/// (standard in DDPM / DiT / SD3 / Flux / Wan / AudioLDM).
pub struct SinusoidalTimestepEmbed {
    pub freq_dim: usize,
    pub d_out: usize,
    pub max_period: f32,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl SinusoidalTimestepEmbed {
    pub fn new(
        ctx: &ComputeContext,
        freq_dim: usize,
        d_out: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if freq_dim == 0 || freq_dim % 2 != 0 || d_out == 0 {
            return Err(ComputeError::InvalidArgument(
                "SinusoidalTimestepEmbed: freq_dim must be even > 0 and d_out > 0",
            ));
        }
        Ok(Self {
            freq_dim,
            d_out,
            max_period: 10_000.0,
            fc1: Linear::new_with_bias(ctx, freq_dim, d_out, rng)?,
            fc2: Linear::new_with_bias(ctx, d_out, d_out, rng)?,
        })
    }

    /// Encode batch of scalar timesteps `timesteps: &[f32]` (`[B]`) -> `[B, d_out]`.
    pub fn forward(&self, ctx: &ComputeContext, timesteps: &[f32]) -> ComputeResult<DenseTensor> {
        if timesteps.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "SinusoidalTimestepEmbed::forward: timesteps must be non-empty",
            ));
        }
        let b = timesteps.len();
        let half = self.freq_dim / 2;
        let ln_max = self.max_period.ln();
        let mut emb = vec![0.0f32; b * self.freq_dim];
        for (bi, &t) in timesteps.iter().enumerate() {
            let base = bi * self.freq_dim;
            for i in 0..half {
                let freq = (-ln_max * (i as f32) / (half as f32)).exp();
                let arg = t * freq;
                emb[base + i] = arg.cos();
                emb[base + half + i] = arg.sin();
            }
        }
        let e_t = DenseTensor::from_slice(ctx, &[b as i64, self.freq_dim as i64], &emb)?;
        let h1 = self.fc1.forward_infer(ctx, &e_t)?;
        let h1_act = activation(ctx, &h1, ActivationOp::Silu)?;
        self.fc2.forward_infer(ctx, &h1_act)
    }
}

impl Module for SinusoidalTimestepEmbed {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.fc1.param_refs();
        v.extend(self.fc2.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.fc1.param_muts();
        v.extend(self.fc2.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self.fc1.named_parameters(&join_param_path(prefix, "fc1"));
        v.extend(self.fc2.named_parameters(&join_param_path(prefix, "fc2")));
        v
    }
}

/// Standard Classifier-Free Guidance (CFG), 100% device-resident (zero D2H):
/// `out = uncond + guidance_scale * (cond - uncond)`.
pub fn cfg_combine(
    ctx: &ComputeContext,
    uncond: &DenseTensor,
    cond: &DenseTensor,
    guidance_scale: f32,
) -> ComputeResult<DenseTensor> {
    if uncond.rank() != cond.rank() || uncond.dims()[..uncond.rank()] != cond.dims()[..cond.rank()] {
        return Err(ComputeError::InvalidArgument("cfg_combine shape mismatch"));
    }
    let diff = sub(ctx, cond, uncond)?;
    let scale_t = DenseTensor::from_slice(ctx, &[1], &[guidance_scale])?;
    let scaled = binary_broadcast(ctx, &diff, &scale_t, BinaryBroadcastOp::Mul)?;
    add(ctx, uncond, &scaled)
}

/// Multi-Condition Classifier-Free Guidance (e.g. text + audio + image conditioning), 100% device-resident:
/// `out = uncond + sum_k scale_k * (cond_k - uncond)`.
pub fn multi_cfg_combine(
    ctx: &ComputeContext,
    uncond: &DenseTensor,
    conds_and_scales: &[(&DenseTensor, f32)],
) -> ComputeResult<DenseTensor> {
    let mut acc = uncond.clone();
    for &(cond, scale) in conds_and_scales {
        if cond.rank() != uncond.rank() || cond.dims()[..cond.rank()] != uncond.dims()[..uncond.rank()] {
            return Err(ComputeError::InvalidArgument(
                "multi_cfg_combine shape mismatch",
            ));
        }
        let diff = sub(ctx, cond, uncond)?;
        let scale_t = DenseTensor::from_slice(ctx, &[1], &[scale])?;
        let scaled = binary_broadcast(ctx, &diff, &scale_t, BinaryBroadcastOp::Mul)?;
        acc = add(ctx, &acc, &scaled)?;
    }
    Ok(acc)
}

// ============================================================================
// 2. MMDiTBlock — Dual-Stream Joint Multimodal DiT (SD3 / Flux / Veo / Audio-Video)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct MMDiTConfig {
    pub d_model: usize,
    pub d_cond: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub qk_norm: bool,
    pub norm_eps: f32,
}

/// Dual-Stream Multimodal Diffusion Transformer Block (`MMDiT`).
///
/// Stream A (e.g. Image/Video/Audio latents `[B, Sa, D]`) and Stream B (e.g. Text/Audio
/// conditioning `[B, Sb, D]`) each maintain independent AdaLN-Zero modulations, Q/K/V
/// projections, QK-RMSNorm, output projections, and SwiGLU FFNs, while sharing a single
/// **joint bidirectional attention** over the concatenated sequence `Sa + Sb`.
pub struct MMDiTBlock {
    pub cfg: MMDiTConfig,
    norm_gamma: DenseTensor,
    norm_beta: DenseTensor,
    // Stream A (Primary generative modality: Image / Video / Audio)
    pub ada_a: Linear,
    pub qkv_a: Linear,
    pub q_norm_a: Option<RmsNorm>,
    pub k_norm_a: Option<RmsNorm>,
    pub proj_a: Linear,
    pub mlp_gate_a: Linear,
    pub mlp_up_a: Linear,
    pub mlp_down_a: Linear,
    // Stream B (Conditioning / secondary modality: Text / Audio / Pose)
    pub ada_b: Linear,
    pub qkv_b: Linear,
    pub q_norm_b: Option<RmsNorm>,
    pub k_norm_b: Option<RmsNorm>,
    pub proj_b: Linear,
    pub mlp_gate_b: Linear,
    pub mlp_up_b: Linear,
    pub mlp_down_b: Linear,
}

impl MMDiTBlock {
    pub fn new(
        ctx: &ComputeContext,
        cfg: MMDiTConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.d_model == 0
            || cfg.d_cond == 0
            || cfg.n_heads == 0
            || cfg.d_ff == 0
            || cfg.d_model % cfg.n_heads != 0
        {
            return Err(ComputeError::InvalidArgument(
                "MMDiTConfig invalid dimensions (d_model must be divisible by n_heads)",
            ));
        }
        let d = cfg.d_model;
        let hd = d / cfg.n_heads;
        let norm_gamma = DenseTensor::from_slice(ctx, &[d as i64], &vec![1.0f32; d])?;
        let norm_beta = DenseTensor::zeros_f32(ctx, &[d as i64])?;

        let make_zero_ada = || -> ComputeResult<Linear> {
            Ok(Linear {
                weight: DenseTensor::zeros_f32(ctx, &[(6 * d) as i64, cfg.d_cond as i64])?,
                bias: Some(DenseTensor::zeros_f32(ctx, &[(6 * d) as i64])?),
                in_features: cfg.d_cond,
                out_features: 6 * d,
            })
        };

        Ok(Self {
            cfg,
            norm_gamma,
            norm_beta,
            ada_a: make_zero_ada()?,
            qkv_a: Linear::new_with_bias(ctx, d, 3 * d, rng)?,
            q_norm_a: if cfg.qk_norm { Some(RmsNorm::new(ctx, hd, cfg.norm_eps)?) } else { None },
            k_norm_a: if cfg.qk_norm { Some(RmsNorm::new(ctx, hd, cfg.norm_eps)?) } else { None },
            proj_a: Linear::new_with_bias(ctx, d, d, rng)?,
            mlp_gate_a: Linear::new(ctx, d, cfg.d_ff, rng)?,
            mlp_up_a: Linear::new_with_bias(ctx, d, cfg.d_ff, rng)?,
            mlp_down_a: Linear::new_with_bias(ctx, cfg.d_ff, d, rng)?,

            ada_b: make_zero_ada()?,
            qkv_b: Linear::new_with_bias(ctx, d, 3 * d, rng)?,
            q_norm_b: if cfg.qk_norm { Some(RmsNorm::new(ctx, hd, cfg.norm_eps)?) } else { None },
            k_norm_b: if cfg.qk_norm { Some(RmsNorm::new(ctx, hd, cfg.norm_eps)?) } else { None },
            proj_b: Linear::new_with_bias(ctx, d, d, rng)?,
            mlp_gate_b: Linear::new(ctx, d, cfg.d_ff, rng)?,
            mlp_up_b: Linear::new_with_bias(ctx, d, cfg.d_ff, rng)?,
            mlp_down_b: Linear::new_with_bias(ctx, cfg.d_ff, d, rng)?,
        })
    }

    fn norm_and_modulate(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,     // [B, S, D]
        shift: &DenseTensor, // [B, 1, D]
        scale: &DenseTensor, // [B, 1, D]
    ) -> ComputeResult<DenseTensor> {
        let b = x.dims()[0];
        let s = x.dims()[1];
        let d = self.cfg.d_model;
        let flat = x.reshape(&[(b * s) as i64, d as i64])?;
        let xn = layernorm(ctx, &flat, &self.norm_gamma, &self.norm_beta, self.cfg.norm_eps)?
            .0
            .reshape(&[b as i64, s as i64, d as i64])?;
        modulate_adaln(ctx, &xn, scale, shift)
    }

    fn split_ada_tensors(
        ctx: &ComputeContext,
        raw: &DenseTensor, // [B, 6*D]
        b: usize,
        d: usize,
    ) -> ComputeResult<[DenseTensor; 6]> {
        let c0 = slice_dim(ctx, raw, 1, 0, d)?.reshape(&[b as i64, 1, d as i64])?;
        let c1 = slice_dim(ctx, raw, 1, d, 2 * d)?.reshape(&[b as i64, 1, d as i64])?;
        let c2 = slice_dim(ctx, raw, 1, 2 * d, 3 * d)?.reshape(&[b as i64, 1, d as i64])?;
        let c3 = slice_dim(ctx, raw, 1, 3 * d, 4 * d)?.reshape(&[b as i64, 1, d as i64])?;
        let c4 = slice_dim(ctx, raw, 1, 4 * d, 5 * d)?.reshape(&[b as i64, 1, d as i64])?;
        let c5 = slice_dim(ctx, raw, 1, 5 * d, 6 * d)?.reshape(&[b as i64, 1, d as i64])?;
        Ok([c0, c1, c2, c3, c4, c5])
    }

    #[allow(clippy::too_many_arguments)]
    fn split_qkv_heads(
        ctx: &ComputeContext,
        qkv: &DenseTensor, // [B, S, 3*D]
        b: usize,
        s: usize,
        h: usize,
        hd: usize,
        q_norm: Option<&RmsNorm>,
        k_norm: Option<&RmsNorm>,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
        let d = h * hd;
        let q_raw = slice_dim(ctx, qkv, 2, 0, d)?;
        let k_raw = slice_dim(ctx, qkv, 2, d, 2 * d)?;
        let v_raw = slice_dim(ctx, qkv, 2, 2 * d, 3 * d)?;

        let q_n = if let Some(rn) = q_norm {
            rn.forward_infer(ctx, &q_raw.reshape(&[(b * s * h) as i64, hd as i64])?)?
                .reshape(&[b as i64, s as i64, h as i64, hd as i64])?
        } else {
            q_raw.reshape(&[b as i64, s as i64, h as i64, hd as i64])?
        };
        let k_n = if let Some(rn) = k_norm {
            rn.forward_infer(ctx, &k_raw.reshape(&[(b * s * h) as i64, hd as i64])?)?
                .reshape(&[b as i64, s as i64, h as i64, hd as i64])?
        } else {
            k_raw.reshape(&[b as i64, s as i64, h as i64, hd as i64])?
        };
        let v_4d = v_raw.reshape(&[b as i64, s as i64, h as i64, hd as i64])?;

        // [B, S, H, HD] -> [B, H, S, HD] for Layer-1 SDPA (CUDA FlashAttention / multi-core CPU)
        Ok((
            permute_nd(ctx, &q_n, &[0, 2, 1, 3])?,
            permute_nd(ctx, &k_n, &[0, 2, 1, 3])?,
            permute_nd(ctx, &v_4d, &[0, 2, 1, 3])?,
        ))
    }

    fn swiglu_ffn(
        ctx: &ComputeContext,
        x: &DenseTensor,
        w_gate: &Linear,
        w_up: &Linear,
        w_down: &Linear,
    ) -> ComputeResult<DenseTensor> {
        let g = w_gate.forward_infer(ctx, x)?;
        let u = w_up.forward_infer(ctx, x)?;
        let h = swiglu(ctx, &g, &u)?;
        w_down.forward_infer(ctx, &h)
    }

    /// Dual-stream forward pass (100% device-resident via Layer-1 `sdpa` + `cat_dim` + `modulate_adaln`, zero D2H):
    /// - `stream_a`: `[B, Sa, D]` (e.g. image/video/audio patch tokens)
    /// - `stream_b`: `[B, Sb, D]` (e.g. text/audio conditioning tokens)
    /// - `cond`: `[B, d_cond]` (pooled timestep + global conditioning embedding)
    ///
    /// Returns `(out_a [B, Sa, D], out_b [B, Sb, D])`.
    pub fn forward(
        &self,
        ctx: &ComputeContext,
        stream_a: &DenseTensor,
        stream_b: &DenseTensor,
        cond: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor)> {
        if stream_a.rank() != 3 || stream_b.rank() != 3 || cond.rank() != 2 {
            return Err(ComputeError::InvalidArgument(
                "MMDiTBlock::forward expects stream_a [B,Sa,D], stream_b [B,Sb,D], cond [B,d_cond]",
            ));
        }
        let (b, sa, d) = (stream_a.dims()[0], stream_a.dims()[1], stream_a.dims()[2]);
        let sb = stream_b.dims()[1];
        if stream_b.dims()[0] != b
            || stream_b.dims()[2] != d
            || d != self.cfg.d_model
            || cond.dims()[0] != b
            || cond.dims()[1] != self.cfg.d_cond
        {
            return Err(ComputeError::InvalidArgument("MMDiTBlock::forward shape mismatch"));
        }

        let h = self.cfg.n_heads;
        let hd = d / h;
        let s_tot = sa + sb;

        let cond_act = activation(ctx, cond, ActivationOp::Silu)?;
        let ada_a_raw = self.ada_a.forward_infer(ctx, &cond_act)?;
        let ada_b_raw = self.ada_b.forward_infer(ctx, &cond_act)?;
        let [sh_msa_a, sc_msa_a, gt_msa_a, sh_mlp_a, sc_mlp_a, gt_mlp_a] =
            Self::split_ada_tensors(ctx, &ada_a_raw, b, d)?;
        let [sh_msa_b, sc_msa_b, gt_msa_b, sh_mlp_b, sc_mlp_b, gt_mlp_b] =
            Self::split_ada_tensors(ctx, &ada_b_raw, b, d)?;

        let a_mod = self.norm_and_modulate(ctx, stream_a, &sh_msa_a, &sc_msa_a)?;
        let b_mod = self.norm_and_modulate(ctx, stream_b, &sh_msa_b, &sc_msa_b)?;

        let qkv_a = self.qkv_a.forward_infer(ctx, &a_mod)?;
        let qkv_b = self.qkv_b.forward_infer(ctx, &b_mod)?;

        let (qa, ka, va) = Self::split_qkv_heads(
            ctx,
            &qkv_a,
            b,
            sa,
            h,
            hd,
            self.q_norm_a.as_ref(),
            self.k_norm_a.as_ref(),
        )?;
        let (qb, kb, vb) = Self::split_qkv_heads(
            ctx,
            &qkv_b,
            b,
            sb,
            h,
            hd,
            self.q_norm_b.as_ref(),
            self.k_norm_b.as_ref(),
        )?;

        // Concatenate along sequence axis (dim=2 of [B, H, S, HD]) and execute native Layer-1 SDPA
        let q_cat = cat_dim(ctx, &[&qa, &qb], 2)?;
        let k_cat = cat_dim(ctx, &[&ka, &kb], 2)?;
        let v_cat = cat_dim(ctx, &[&va, &vb], 2)?;
        let (attn_bhsd, _lse) = sdpa(ctx, &q_cat, &k_cat, &v_cat, false)?;
        let attn_cat = permute_nd(ctx, &attn_bhsd, &[0, 2, 1, 3])?
            .reshape(&[b as i64, s_tot as i64, d as i64])?;

        // Split back into Stream A [0..sa] and Stream B [sa..s_tot]
        let attn_a_t = slice_dim(ctx, &attn_cat, 1, 0, sa)?;
        let attn_b_t = slice_dim(ctx, &attn_cat, 1, sa, s_tot)?;
        let proj_a_t = self.proj_a.forward_infer(ctx, &attn_a_t)?;
        let proj_b_t = self.proj_b.forward_infer(ctx, &attn_b_t)?;

        let a_res1 = gated_residual(ctx, stream_a, &gt_msa_a, &proj_a_t)?;
        let b_res1 = gated_residual(ctx, stream_b, &gt_msa_b, &proj_b_t)?;

        let a_mlp_in = self.norm_and_modulate(ctx, &a_res1, &sh_mlp_a, &sc_mlp_a)?;
        let b_mlp_in = self.norm_and_modulate(ctx, &b_res1, &sh_mlp_b, &sc_mlp_b)?;
        let a_mlp = Self::swiglu_ffn(ctx, &a_mlp_in, &self.mlp_gate_a, &self.mlp_up_a, &self.mlp_down_a)?;
        let b_mlp = Self::swiglu_ffn(ctx, &b_mlp_in, &self.mlp_gate_b, &self.mlp_up_b, &self.mlp_down_b)?;

        let a_final = gated_residual(ctx, &a_res1, &gt_mlp_a, &a_mlp)?;
        let b_final = gated_residual(ctx, &b_res1, &gt_mlp_b, &b_mlp)?;
        Ok((a_final, b_final))
    }
}

impl Module for MMDiTBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.ada_a.param_refs());
        v.extend(self.qkv_a.param_refs());
        if let Some(n) = &self.q_norm_a { v.extend(n.param_refs()); }
        if let Some(n) = &self.k_norm_a { v.extend(n.param_refs()); }
        v.extend(self.proj_a.param_refs());
        v.extend(self.mlp_gate_a.param_refs());
        v.extend(self.mlp_up_a.param_refs());
        v.extend(self.mlp_down_a.param_refs());
        v.extend(self.ada_b.param_refs());
        v.extend(self.qkv_b.param_refs());
        if let Some(n) = &self.q_norm_b { v.extend(n.param_refs()); }
        if let Some(n) = &self.k_norm_b { v.extend(n.param_refs()); }
        v.extend(self.proj_b.param_refs());
        v.extend(self.mlp_gate_b.param_refs());
        v.extend(self.mlp_up_b.param_refs());
        v.extend(self.mlp_down_b.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.ada_a.param_muts());
        v.extend(self.qkv_a.param_muts());
        if let Some(n) = &mut self.q_norm_a { v.extend(n.param_muts()); }
        if let Some(n) = &mut self.k_norm_a { v.extend(n.param_muts()); }
        v.extend(self.proj_a.param_muts());
        v.extend(self.mlp_gate_a.param_muts());
        v.extend(self.mlp_up_a.param_muts());
        v.extend(self.mlp_down_a.param_muts());
        v.extend(self.ada_b.param_muts());
        v.extend(self.qkv_b.param_muts());
        if let Some(n) = &mut self.q_norm_b { v.extend(n.param_muts()); }
        if let Some(n) = &mut self.k_norm_b { v.extend(n.param_muts()); }
        v.extend(self.proj_b.param_muts());
        v.extend(self.mlp_gate_b.param_muts());
        v.extend(self.mlp_up_b.param_muts());
        v.extend(self.mlp_down_b.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = Vec::new();
        v.extend(self.ada_a.named_parameters(&join_param_path(prefix, "ada_a")));
        v.extend(self.qkv_a.named_parameters(&join_param_path(prefix, "qkv_a")));
        if let Some(n) = &self.q_norm_a { v.extend(n.named_parameters(&join_param_path(prefix, "q_norm_a"))); }
        if let Some(n) = &self.k_norm_a { v.extend(n.named_parameters(&join_param_path(prefix, "k_norm_a"))); }
        v.extend(self.proj_a.named_parameters(&join_param_path(prefix, "proj_a")));
        v.extend(self.mlp_gate_a.named_parameters(&join_param_path(prefix, "mlp_gate_a")));
        v.extend(self.mlp_up_a.named_parameters(&join_param_path(prefix, "mlp_up_a")));
        v.extend(self.mlp_down_a.named_parameters(&join_param_path(prefix, "mlp_down_a")));
        v.extend(self.ada_b.named_parameters(&join_param_path(prefix, "ada_b")));
        v.extend(self.qkv_b.named_parameters(&join_param_path(prefix, "qkv_b")));
        if let Some(n) = &self.q_norm_b { v.extend(n.named_parameters(&join_param_path(prefix, "q_norm_b"))); }
        if let Some(n) = &self.k_norm_b { v.extend(n.named_parameters(&join_param_path(prefix, "k_norm_b"))); }
        v.extend(self.proj_b.named_parameters(&join_param_path(prefix, "proj_b")));
        v.extend(self.mlp_gate_b.named_parameters(&join_param_path(prefix, "mlp_gate_b")));
        v.extend(self.mlp_up_b.named_parameters(&join_param_path(prefix, "mlp_up_b")));
        v.extend(self.mlp_down_b.named_parameters(&join_param_path(prefix, "mlp_down_b")));
        v
    }
}

