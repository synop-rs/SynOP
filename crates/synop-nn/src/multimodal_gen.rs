//! Multimodal Image / Video / Audio Generative Primitives.
//!
//! Pure-Rust `#![forbid(unsafe_code)]` implementations of:
//! - [`SinusoidalTimestepEmbed`], [`cfg_combine`], [`multi_cfg_combine`]: Diffusion/Flow timestep
//!   conditioning & Classifier-Free Guidance (single- and multi-condition).
//! - [`MMDiTBlock`] (`SD3` / `Flux` / `Sora` / `Veo` / Audio-Video DiT): Dual-stream joint
//!   multimodal attention with independent AdaLN-Zero modulations, per-stream QKV + QK-RMSNorm,
//!   concatenated joint attention, and separate SwiGLU FFNs.
//! - [`CausalConv3d`] & [`ConvTranspose3d`]: Temporal-causal 3D convolution (for Wan-VAE /
//!   CogVideoX / Sora 3D Causal Video VAEs) and 3D transposed convolution for volumetric decoding.
//! - [`PatchEmbed3d`] & [`Unpatchify3d`]: 3D spatio-temporal tubelet patchify/unpatchify with
//!   `(t, h, w)` grid coordinate emission for `MultiAxisRope` (`3D M-RoPE`).
//! - [`ConvTranspose1d`] & [`SnakeActivation`]: Neural audio codec / vocoder decoder primitives
//!   (`HiFi-GAN` / `EnCodec` / `BigVGAN` / `DAC`).
//! - [`AudioVisualSyncBlock`]: Bidirectional cross-modal temporal alignment between video frames
//!   and audio latent sequences.

use synop_compute::{
    activation, add, binary_broadcast, cat_dim, conv3d, conv_transpose2d, layernorm, matmul, mul,
    permute_nd, sdpa, slice_dim, softmax, sub, swiglu, unary_math, ActivationOp, BinaryBroadcastOp,
    ComputeContext, ComputeError, ComputeResult, DenseTensor, UnaryMathOp,
};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::{Module, join_param_path};
use crate::specialized::Conv3d;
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

// ============================================================================
// 3. CausalConv3d (Wan-VAE / CogVideoX / Sora 3D Causal Video VAE) & ConvTranspose3d
// ============================================================================

/// Temporal-Causal 3D Convolution (`[N, C_in, T, H, W] -> [N, C_out, T_out, H_out, W_out]`).
/// Pads `(kT - 1)` frames strictly on the **past** (left) side of the temporal axis so output
/// at frame `t` depends exclusively on input frames `<= t` (zero future leakage).
pub struct CausalConv3d {
    pub conv: Conv3d,
    pub kernel_t: usize,
    pub spatial_padding: [usize; 2],
}

impl CausalConv3d {
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        spatial_padding: [usize; 2],
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if kernel_size[0] == 0 || kernel_size[1] == 0 || kernel_size[2] == 0 {
            return Err(ComputeError::InvalidArgument(
                "CausalConv3d kernel_size components must be > 0",
            ));
        }
        let conv = Conv3d::new(
            ctx,
            in_channels,
            out_channels,
            kernel_size,
            stride,
            [0, spatial_padding[0], spatial_padding[1]],
            with_bias,
            rng,
        )?;
        Ok(Self {
            conv,
            kernel_t: kernel_size[0],
            spatial_padding,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if x.rank() != 5 {
            return Err(ComputeError::InvalidArgument(
                "CausalConv3d::forward expects 5D [N, C, T, H, W]",
            ));
        }
        let d = x.dims();
        let (n, c, _t, h, w) = (d[0], d[1], d[2], d[3], d[4]);
        let pad_t = self.kernel_t - 1;
        if pad_t == 0 {
            return conv3d(
                ctx,
                x,
                &self.conv.weight,
                self.conv.bias.as_ref(),
                self.conv.stride,
                self.conv.padding,
            );
        }
        // Pure device-resident temporal left-padding via zeros + cat_dim (zero D2H)
        let pad_zeros = DenseTensor::zeros_f32(
            ctx,
            &[n as i64, c as i64, pad_t as i64, h as i64, w as i64],
        )?;
        let x_pad = cat_dim(ctx, &[&pad_zeros, x], 2)?;
        conv3d(
            ctx,
            &x_pad,
            &self.conv.weight,
            self.conv.bias.as_ref(),
            self.conv.stride,
            self.conv.padding,
        )
    }
}

impl Module for CausalConv3d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        self.conv.param_refs()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        self.conv.param_muts()
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        self.conv.named_parameters(&join_param_path(prefix, "conv"))
    }
}

/// 3D Transposed Convolution (`[N, C_in, D, H, W] -> [N, C_out, D_out, H_out, W_out]`)
/// for 3D Video VAE decoders and volumetric 3D U-Net upsampling.
pub struct ConvTranspose3d {
    pub weight: DenseTensor, // [C_in, C_out, kD, kH, kW]
    pub bias: Option<DenseTensor>,
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub output_padding: [usize; 3],
}

impl ConvTranspose3d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        output_padding: [usize; 3],
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let fan_in = in_channels * kernel_size[0] * kernel_size[1] * kernel_size[2];
        let std = (2.0 / fan_in.max(1) as f32).sqrt();
        let data = rng.normal_vec(out_channels * fan_in, std);
        let weight = DenseTensor::from_slice(
            ctx,
            &[
                in_channels as i64,
                out_channels as i64,
                kernel_size[0] as i64,
                kernel_size[1] as i64,
                kernel_size[2] as i64,
            ],
            &data,
        )?;
        let bias = if with_bias {
            Some(DenseTensor::zeros_f32(ctx, &[out_channels as i64])?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            output_padding,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if x.rank() != 5 {
            return Err(ComputeError::InvalidArgument(
                "ConvTranspose3d::forward expects 5D [N, C_in, D, H, W]",
            ));
        }
        let xd = x.dims();
        let wd = self.weight.dims();
        let (n, c_in, d_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
        let (c_out, kd, kh, kw) = (wd[1], wd[2], wd[3], wd[4]);
        if c_in != wd[0] {
            return Err(ComputeError::InvalidArgument("ConvTranspose3d channel mismatch"));
        }
        let [sd, sh, sw] = self.stride;
        let [pd, ph, pw] = self.padding;
        let [opd, oph, opw] = self.output_padding;
        let d_out = (d_in - 1) * sd + kd + opd - 2 * pd;
        let h_out = (h_in - 1) * sh + kh + oph - 2 * ph;
        let w_out = (w_in - 1) * sw + kw + opw - 2 * pw;

        let xv = x.to_f32_vec(ctx)?;
        let wv = self.weight.to_f32_vec(ctx)?;
        let bv = match &self.bias {
            Some(b) => Some(b.to_f32_vec(ctx)?),
            None => None,
        };
        let out_vol = d_out * h_out * w_out;
        let mut out = vec![0.0f32; n * c_out * out_vol];
        let run_nco = |nco: usize, dst: &mut [f32]| {
            let ni = nco / c_out;
            let co = nco % c_out;
            if let Some(ref b_vec) = bv {
                dst.fill(b_vec[co]);
            }
            for ci in 0..c_in {
                for di in 0..d_in {
                    for hi in 0..h_in {
                        for wi in 0..w_in {
                            let x_val = xv[(((ni * c_in + ci) * d_in + di) * h_in + hi) * w_in + wi];
                            for kdi in 0..kd {
                                let od = (di * sd + kdi) as isize - pd as isize;
                                if od < 0 || od >= d_out as isize {
                                    continue;
                                }
                                for khi in 0..kh {
                                    let oh = (hi * sh + khi) as isize - ph as isize;
                                    if oh < 0 || oh >= h_out as isize {
                                        continue;
                                    }
                                    for kwi in 0..kw {
                                        let ow = (wi * sw + kwi) as isize - pw as isize;
                                        if ow < 0 || ow >= w_out as isize {
                                            continue;
                                        }
                                        let w_idx =
                                            ((((ci * c_out + co) * kd + kdi) * kh + khi) * kw)
                                                + kwi;
                                        let o_idx =
                                            ((od as usize) * h_out + oh as usize) * w_out
                                                + ow as usize;
                                        dst[o_idx] += x_val * wv[w_idx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        if let Some(cpu) = ctx.cpu_device() {
            cpu.pool()
                .parallel_for_chunks_mut(&mut out, out_vol, 2, run_nco);
        } else {
            for (nco, dst) in out.chunks_exact_mut(out_vol).enumerate() {
                run_nco(nco, dst);
            }
        }
        DenseTensor::from_slice(
            ctx,
            &[n as i64, c_out as i64, d_out as i64, h_out as i64, w_out as i64],
            &out,
        )
    }
}

impl Module for ConvTranspose3d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = vec![&self.weight];
        if let Some(b) = &self.bias { v.push(b); }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = vec![&mut self.weight];
        if let Some(b) = &mut self.bias { v.push(b); }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = vec![(join_param_path(prefix, "weight"), &self.weight)];
        if let Some(b) = &self.bias { v.push((join_param_path(prefix, "bias"), b)); }
        v
    }
}

// ============================================================================
// 4. PatchEmbed3d & Unpatchify3d (Video Spatio-Temporal Tubelet Patchify + 3D M-RoPE IDs)
// ============================================================================

/// 3D Spatio-Temporal Video Tubelet Patch Embedding:
/// `[B, C, T, H, W] -> (tokens [B, (T/pt)*(H/ph)*(W/pw), D], grid_thw [(t, h, w); N_tok])`.
pub struct PatchEmbed3d {
    pub in_channels: usize,
    pub d_model: usize,
    pub patch_size: [usize; 3], // [pt, ph, pw]
    pub proj: Linear,
}

impl PatchEmbed3d {
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        d_model: usize,
        patch_size: [usize; 3],
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let patch_dim = in_channels * patch_size[0] * patch_size[1] * patch_size[2];
        if patch_dim == 0 || d_model == 0 {
            return Err(ComputeError::InvalidArgument(
                "PatchEmbed3d dimensions must be > 0",
            ));
        }
        Ok(Self {
            in_channels,
            d_model,
            patch_size,
            proj: Linear::new_with_bias(ctx, patch_dim, d_model, rng)?,
        })
    }

    pub fn forward(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, Vec<[usize; 3]>)> {
        if x.rank() != 5 {
            return Err(ComputeError::InvalidArgument(
                "PatchEmbed3d::forward expects 5D [B, C, T, H, W]",
            ));
        }
        let d = x.dims();
        let (b, c, t, h, w) = (d[0], d[1], d[2], d[3], d[4]);
        let [pt, ph, pw] = self.patch_size;
        if c != self.in_channels || t % pt != 0 || h % ph != 0 || w % pw != 0 {
            return Err(ComputeError::InvalidArgument(
                "PatchEmbed3d: T, H, W must be divisible by patch_size and C must match",
            ));
        }
        let (gt, gh, gw) = (t / pt, h / ph, w / pw);
        let n_tok = gt * gh * gw;
        let patch_dim = c * pt * ph * pw;

        let mut coords = Vec::with_capacity(n_tok);
        for ti in 0..gt {
            for hi in 0..gh {
                for wi in 0..gw {
                    coords.push([ti, hi, wi]);
                }
            }
        }

        // Pure device-resident rank-8 reshape + permute_nd (zero D2H):
        // [B, C, gt, pt, gh, ph, gw, pw] -> [B, gt, gh, gw, C, pt, ph, pw] -> [B, n_tok, patch_dim]
        let x_8d = x.reshape(&[
            b as i64,
            c as i64,
            gt as i64,
            pt as i64,
            gh as i64,
            ph as i64,
            gw as i64,
            pw as i64,
        ])?;
        let p_t = permute_nd(ctx, &x_8d, &[0, 2, 4, 6, 1, 3, 5, 7])?
            .reshape(&[b as i64, n_tok as i64, patch_dim as i64])?;
        let tokens = self.proj.forward_infer(ctx, &p_t)?;
        Ok((tokens, coords))
    }
}

impl Module for PatchEmbed3d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        self.proj.param_refs()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        self.proj.param_muts()
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        self.proj.named_parameters(&join_param_path(prefix, "proj"))
    }
}

/// Inverse of [`PatchEmbed3d`]: projects DiT video tokens `[B, gt*gh*gw, D]` back into
/// 5D video latents `[B, out_channels, gt*pt, gh*ph, gw*pw]`.
pub struct Unpatchify3d {
    pub out_channels: usize,
    pub d_model: usize,
    pub patch_size: [usize; 3],
    pub proj: Linear,
}

impl Unpatchify3d {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        out_channels: usize,
        patch_size: [usize; 3],
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let patch_dim = out_channels * patch_size[0] * patch_size[1] * patch_size[2];
        if patch_dim == 0 || d_model == 0 {
            return Err(ComputeError::InvalidArgument(
                "Unpatchify3d dimensions must be > 0",
            ));
        }
        Ok(Self {
            out_channels,
            d_model,
            patch_size,
            proj: Linear::new_with_bias(ctx, d_model, patch_dim, rng)?,
        })
    }

    pub fn forward(
        &self,
        ctx: &ComputeContext,
        tokens: &DenseTensor,
        grid: [usize; 3], // [gt, gh, gw]
    ) -> ComputeResult<DenseTensor> {
        if tokens.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "Unpatchify3d::forward expects 3D [B, N_tok, D]",
            ));
        }
        let (b, n_tok, d) = (tokens.dims()[0], tokens.dims()[1], tokens.dims()[2]);
        let [gt, gh, gw] = grid;
        let [pt, ph, pw] = self.patch_size;
        if d != self.d_model || n_tok != gt * gh * gw {
            return Err(ComputeError::InvalidArgument("Unpatchify3d shape mismatch"));
        }
        let raw = self.proj.forward_infer(ctx, tokens)?;
        let (c, t, h, w) = (self.out_channels, gt * pt, gh * ph, gw * pw);
        // Pure device-resident rank-8 reshape + permute_nd (zero D2H):
        // [B, gt, gh, gw, C, pt, ph, pw] -> [B, C, gt, pt, gh, ph, gw, pw] -> [B, C, T, H, W]
        let raw_8d = raw.reshape(&[
            b as i64,
            gt as i64,
            gh as i64,
            gw as i64,
            c as i64,
            pt as i64,
            ph as i64,
            pw as i64,
        ])?;
        permute_nd(ctx, &raw_8d, &[0, 4, 1, 5, 2, 6, 3, 7])?
            .reshape(&[b as i64, c as i64, t as i64, h as i64, w as i64])
    }
}

impl Module for Unpatchify3d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        self.proj.param_refs()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        self.proj.param_muts()
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        self.proj.named_parameters(&join_param_path(prefix, "proj"))
    }
}

// ============================================================================
// 5. Neural Audio Waveform Generation: ConvTranspose1d & SnakeActivation
// ============================================================================

/// 1D Transposed Convolution (`[N, C_in, L] -> [N, C_out, L_out]`) for neural audio
/// vocoders & codec decoders (`HiFi-GAN` / `EnCodec` / `BigVGAN` / `DAC`).
pub struct ConvTranspose1d {
    pub weight: DenseTensor, // [C_in, C_out, K]
    pub bias: Option<DenseTensor>,
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
}

impl ConvTranspose1d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let fan_in = in_channels * kernel_size;
        let std = (2.0 / fan_in.max(1) as f32).sqrt();
        let data = rng.normal_vec(out_channels * fan_in, std);
        let weight = DenseTensor::from_slice(
            ctx,
            &[in_channels as i64, out_channels as i64, kernel_size as i64],
            &data,
        )?;
        let bias = if with_bias {
            Some(DenseTensor::zeros_f32(ctx, &[out_channels as i64])?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            output_padding,
        })
    }

    /// 100% device-resident 1D transposed convolution via Layer-1 `conv_transpose2d` (H=1, kH=1;
    /// runs on multi-core CPU threadpool or CUDA GPU with zero D2H).
    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if x.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "ConvTranspose1d::forward expects 3D [N, C_in, L]",
            ));
        }
        let xd = x.dims();
        let wd = self.weight.dims();
        let (n, c_in, l_in) = (xd[0], xd[1], xd[2]);
        let (c_out, k) = (wd[1], wd[2]);
        if c_in != wd[0] {
            return Err(ComputeError::InvalidArgument("ConvTranspose1d channel mismatch"));
        }
        let x4 = x.reshape(&[n as i64, c_in as i64, 1, l_in as i64])?;
        let w4 = self
            .weight
            .reshape(&[c_in as i64, c_out as i64, 1, k as i64])?;
        let y4 = conv_transpose2d(ctx, &x4, &w4, None, [1, self.stride], [0, self.padding])?;
        let l_base = y4.dims()[3];
        let mut y3 = y4.reshape(&[n as i64, c_out as i64, l_base as i64])?;
        if self.output_padding > 0 {
            let pad = DenseTensor::zeros_f32(
                ctx,
                &[n as i64, c_out as i64, self.output_padding as i64],
            )?;
            y3 = cat_dim(ctx, &[&y3, &pad], 2)?;
        }
        if let Some(ref b) = self.bias {
            let b3 = b.reshape(&[1, c_out as i64, 1])?;
            y3 = binary_broadcast(ctx, &y3, &b3, BinaryBroadcastOp::Add)?;
        }
        Ok(y3)
    }
}

impl Module for ConvTranspose1d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = vec![&self.weight];
        if let Some(b) = &self.bias { v.push(b); }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = vec![&mut self.weight];
        if let Some(b) = &mut self.bias { v.push(b); }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = vec![(join_param_path(prefix, "weight"), &self.weight)];
        if let Some(b) = &self.bias { v.push((join_param_path(prefix, "bias"), b)); }
        v
    }
}

/// Periodic Snake activation (`BigVGAN` / `Descript Audio Codec`):
/// `Snake(x) = x + (1 / alpha) * sin^2(alpha * x)` with per-channel learnable frequency `alpha`.
pub struct SnakeActivation {
    pub channels: usize,
    pub alpha: DenseTensor, // [C]
}

impl SnakeActivation {
    pub fn new(ctx: &ComputeContext, channels: usize) -> ComputeResult<Self> {
        if channels == 0 {
            return Err(ComputeError::InvalidArgument("SnakeActivation channels must be > 0"));
        }
        Ok(Self {
            channels,
            alpha: DenseTensor::from_slice(ctx, &[channels as i64], &vec![1.0f32; channels])?,
        })
    }

    /// Applies Snake activation on `[N, C, L]` audio feature maps (100% device-resident, zero D2H).
    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if x.rank() != 3 || x.dims()[1] != self.channels {
            return Err(ComputeError::InvalidArgument(
                "SnakeActivation::forward expects [N, C, L]",
            ));
        }
        let a_abs = unary_math(ctx, &self.alpha, UnaryMathOp::Abs)?;
        let a_safe = unary_math(ctx, &a_abs, UnaryMathOp::Clamp(1e-6, 1e30))?
            .reshape(&[1, self.channels as i64, 1])?;
        let ax = binary_broadcast(ctx, x, &a_safe, BinaryBroadcastOp::Mul)?;
        let s = unary_math(ctx, &ax, UnaryMathOp::Sin)?;
        let s2 = mul(ctx, &s, &s)?;
        let scaled = binary_broadcast(ctx, &s2, &a_safe, BinaryBroadcastOp::Div)?;
        add(ctx, x, &scaled)
    }
}

impl Module for SnakeActivation {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.alpha]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.alpha]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![(join_param_path(prefix, "alpha"), &self.alpha)]
    }
}

// ============================================================================
// 6. AudioVisualSyncBlock — Bidirectional Cross-Modal Audio-Video Temporal Alignment
// ============================================================================

/// Bidirectional Cross-Attention Sync Block aligning Video tokens `[B, T_v, D]` and
/// Audio tokens `[B, T_a, D]` with temporal-proximity bias (for synchronized Audio-Video
/// generation such as Veo / Foley / Audio-Video DiT).
pub struct AudioVisualSyncBlock {
    pub d_model: usize,
    pub n_heads: usize,
    pub v_norm: RmsNorm,
    pub a_norm: RmsNorm,
    pub v2a_q: Linear,
    pub v2a_k: Linear,
    pub v2a_v: Linear,
    pub v2a_o: Linear,
    pub a2v_q: Linear,
    pub a2v_k: Linear,
    pub a2v_v: Linear,
    pub a2v_o: Linear,
    /// Learned temporal alignment sharpness (positive decay for mismatched normalized timestamps).
    pub temporal_sigma: f32,
}

impl AudioVisualSyncBlock {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        n_heads: usize,
        temporal_sigma: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0 || n_heads == 0 || d_model % n_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "AudioVisualSyncBlock: d_model must be divisible by n_heads",
            ));
        }
        Ok(Self {
            d_model,
            n_heads,
            v_norm: RmsNorm::new(ctx, d_model, 1e-6)?,
            a_norm: RmsNorm::new(ctx, d_model, 1e-6)?,
            v2a_q: Linear::new(ctx, d_model, d_model, rng)?,
            v2a_k: Linear::new(ctx, d_model, d_model, rng)?,
            v2a_v: Linear::new(ctx, d_model, d_model, rng)?,
            v2a_o: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            a2v_q: Linear::new(ctx, d_model, d_model, rng)?,
            a2v_k: Linear::new(ctx, d_model, d_model, rng)?,
            a2v_v: Linear::new(ctx, d_model, d_model, rng)?,
            a2v_o: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            temporal_sigma: temporal_sigma.max(1e-3),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn cross_attn(
        &self,
        ctx: &ComputeContext,
        q_in: &DenseTensor,
        kv_in: &DenseTensor,
        wq: &Linear,
        wk: &Linear,
        wv: &Linear,
        wo: &Linear,
    ) -> ComputeResult<DenseTensor> {
        let (b, sq, d) = (q_in.dims()[0], q_in.dims()[1], q_in.dims()[2]);
        let sk = kv_in.dims()[1];
        let h = self.n_heads;
        let hd = d / h;
        let bh = b * h;

        let q = permute_nd(
            ctx,
            &wq.forward_infer(ctx, q_in)?.reshape(&[b as i64, sq as i64, h as i64, hd as i64])?,
            &[0, 2, 1, 3],
        )?
        .reshape(&[bh as i64, sq as i64, hd as i64])?;
        let k = permute_nd(
            ctx,
            &wk.forward_infer(ctx, kv_in)?.reshape(&[b as i64, sk as i64, h as i64, hd as i64])?,
            &[0, 2, 1, 3],
        )?
        .reshape(&[bh as i64, sk as i64, hd as i64])?;
        let v = permute_nd(
            ctx,
            &wv.forward_infer(ctx, kv_in)?.reshape(&[b as i64, sk as i64, h as i64, hd as i64])?,
            &[0, 2, 1, 3],
        )?
        .reshape(&[bh as i64, sk as i64, hd as i64])?;

        // Batched device-resident attention: Q @ K^T * scale + temporal_bias -> softmax -> @ V
        let scores = matmul(ctx, &q, &k, true)?;
        let scale_t = DenseTensor::from_slice(ctx, &[1], &[1.0f32 / (hd as f32).sqrt()])?;
        let scores_scaled = binary_broadcast(ctx, &scores, &scale_t, BinaryBroadcastOp::Mul)?;

        let inv_2sig2 = 0.5 / (self.temporal_sigma * self.temporal_sigma);
        let mut t_bias = vec![0.0f32; sq * sk];
        for qi in 0..sq {
            let t_q = (qi as f32 + 0.5) / (sq as f32);
            for ki in 0..sk {
                let t_k = (ki as f32 + 0.5) / (sk as f32);
                let dt = t_q - t_k;
                t_bias[qi * sk + ki] = -dt * dt * inv_2sig2;
            }
        }
        let bias_t = DenseTensor::from_slice(ctx, &[1, sq as i64, sk as i64], &t_bias)?;
        let logits = binary_broadcast(ctx, &scores_scaled, &bias_t, BinaryBroadcastOp::Add)?;
        let probs = softmax(ctx, &logits)?;
        let attn_bh = matmul(ctx, &probs, &v, false)?
            .reshape(&[b as i64, h as i64, sq as i64, hd as i64])?;
        let o_t = permute_nd(ctx, &attn_bh, &[0, 2, 1, 3])?
            .reshape(&[b as i64, sq as i64, d as i64])?;
        wo.forward_infer(ctx, &o_t)
    }

    /// Synchronize video `[B, T_v, D]` and audio `[B, T_a, D]` via residual bidirectional cross-attention.
    pub fn forward(
        &self,
        ctx: &ComputeContext,
        video: &DenseTensor,
        audio: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor)> {
        if video.rank() != 3 || audio.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "AudioVisualSyncBlock::forward expects video [B,Tv,D] and audio [B,Ta,D]",
            ));
        }
        let vn = self.v_norm.forward_infer(ctx, video)?;
        let an = self.a_norm.forward_infer(ctx, audio)?;
        let dv = self.cross_attn(ctx, &vn, &an, &self.v2a_q, &self.v2a_k, &self.v2a_v, &self.v2a_o)?;
        let da = self.cross_attn(ctx, &an, &vn, &self.a2v_q, &self.a2v_k, &self.a2v_v, &self.a2v_o)?;
        Ok((add(ctx, video, &dv)?, add(ctx, audio, &da)?))
    }
}

impl Module for AudioVisualSyncBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.v_norm.param_refs());
        v.extend(self.a_norm.param_refs());
        v.extend(self.v2a_q.param_refs());
        v.extend(self.v2a_k.param_refs());
        v.extend(self.v2a_v.param_refs());
        v.extend(self.v2a_o.param_refs());
        v.extend(self.a2v_q.param_refs());
        v.extend(self.a2v_k.param_refs());
        v.extend(self.a2v_v.param_refs());
        v.extend(self.a2v_o.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.v_norm.param_muts());
        v.extend(self.a_norm.param_muts());
        v.extend(self.v2a_q.param_muts());
        v.extend(self.v2a_k.param_muts());
        v.extend(self.v2a_v.param_muts());
        v.extend(self.v2a_o.param_muts());
        v.extend(self.a2v_q.param_muts());
        v.extend(self.a2v_k.param_muts());
        v.extend(self.a2v_v.param_muts());
        v.extend(self.a2v_o.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = Vec::new();
        v.extend(self.v_norm.named_parameters(&join_param_path(prefix, "v_norm")));
        v.extend(self.a_norm.named_parameters(&join_param_path(prefix, "a_norm")));
        v.extend(self.v2a_q.named_parameters(&join_param_path(prefix, "v2a_q")));
        v.extend(self.v2a_k.named_parameters(&join_param_path(prefix, "v2a_k")));
        v.extend(self.v2a_v.named_parameters(&join_param_path(prefix, "v2a_v")));
        v.extend(self.v2a_o.named_parameters(&join_param_path(prefix, "v2a_o")));
        v.extend(self.a2v_q.named_parameters(&join_param_path(prefix, "a2v_q")));
        v.extend(self.a2v_k.named_parameters(&join_param_path(prefix, "a2v_k")));
        v.extend(self.a2v_v.named_parameters(&join_param_path(prefix, "a2v_v")));
        v.extend(self.a2v_o.named_parameters(&join_param_path(prefix, "a2v_o")));
        v
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmdit_identity_at_init_and_joint_cross_modal_flow() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let mut rng = SplitMix64::new(2026);
        let mut blk = MMDiTBlock::new(
            &ctx,
            MMDiTConfig {
                d_model: 8,
                d_cond: 8,
                n_heads: 2,
                d_ff: 16,
                qk_norm: true,
                norm_eps: 1e-6,
            },
            &mut rng,
        )
        .unwrap();

        let a_data: Vec<f32> = (0..1 * 4 * 8).map(|i| ((i as f32) * 0.19).sin()).collect();
        let b_data: Vec<f32> = (0..1 * 3 * 8).map(|i| ((i as f32) * 0.23).cos()).collect();
        let a = DenseTensor::from_slice(&ctx, &[1, 4, 8], &a_data).unwrap();
        let b = DenseTensor::from_slice(&ctx, &[1, 3, 8], &b_data).unwrap();
        let t_emb = SinusoidalTimestepEmbed::new(&ctx, 8, 8, &mut rng).unwrap();
        let cond = t_emb.forward(&ctx, &[0.5]).unwrap();

        // AdaLN-Zero: at init, block must be exact identity
        let (oa0, ob0) = blk.forward(&ctx, &a, &b, &cond).unwrap();
        let diff_a = oa0
            .to_f32_vec(&ctx)
            .unwrap()
            .iter()
            .zip(a_data.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_a < 1e-6, "MMDiT AdaLN-Zero init not identity: {diff_a}");
        assert_eq!(&ob0.dims()[..3], &[1, 3, 8]);

        // Activate AdaLN gates and verify Stream B affects Stream A (joint attention)
        blk.ada_a.bias = Some(DenseTensor::from_slice(&ctx, &[48], &vec![0.5f32; 48]).unwrap());
        let (oa1, _) = blk.forward(&ctx, &a, &b, &cond).unwrap();
        let b_alt = DenseTensor::from_slice(&ctx, &[1, 3, 8], &vec![2.0f32; 24]).unwrap();
        let (oa2, _) = blk.forward(&ctx, &a, &b_alt, &cond).unwrap();
        let cross_diff = oa1
            .to_f32_vec(&ctx)
            .unwrap()
            .iter()
            .zip(oa2.to_f32_vec(&ctx).unwrap().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(cross_diff > 1e-4, "MMDiT Stream B did not influence Stream A");

        // CFG combine sanity
        let cfg_out = cfg_combine(&ctx, &oa1, &oa2, 7.5).unwrap();
        assert_eq!(&cfg_out.dims()[..3], &[1, 4, 8]);
    }

    #[test]
    fn causal_conv3d_has_zero_future_leakage_and_3d_patch_roundtrip() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let mut rng = SplitMix64::new(303);
        let cconv = CausalConv3d::new(&ctx, 2, 3, [3, 3, 3], [1, 1, 1], [1, 1], true, &mut rng)
            .unwrap();

        let v1: Vec<f32> = (0..1 * 2 * 4 * 4 * 4).map(|i| ((i as f32) * 0.07).sin()).collect();
        let mut v2 = v1.clone();
        // Perturb ONLY the last temporal frame (t = 3)
        for ci in 0..2 {
            for hi in 0..4 {
                for wi in 0..4 {
                    let idx = ((((0 * 2 + ci) * 4 + 3) * 4 + hi) * 4) + wi;
                    v2[idx] += 50.0;
                }
            }
        }
        let x1 = DenseTensor::from_slice(&ctx, &[1, 2, 4, 4, 4], &v1).unwrap();
        let x2 = DenseTensor::from_slice(&ctx, &[1, 2, 4, 4, 4], &v2).unwrap();
        let y1 = cconv.forward(&ctx, &x1).unwrap().to_f32_vec(&ctx).unwrap();
        let y2 = cconv.forward(&ctx, &x2).unwrap().to_f32_vec(&ctx).unwrap();

        // Output frames t = 0, 1, 2 MUST be bit-for-bit identical (zero future leakage!)
        for co in 0..3 {
            for ti in 0..3 {
                for hi in 0..4 {
                    for wi in 0..4 {
                        let idx = ((((0 * 3 + co) * 4 + ti) * 4 + hi) * 4) + wi;
                        assert!(
                            (y1[idx] - y2[idx]).abs() < 1e-6,
                            "CausalConv3d leaked future frame t=3 into t={ti}"
                        );
                    }
                }
            }
        }

        // ConvTranspose3d + PatchEmbed3d + Unpatchify3d shapes
        let ct3 = ConvTranspose3d::new(&ctx, 2, 3, [2, 2, 2], [2, 2, 2], [0, 0, 0], [0, 0, 0], true, &mut rng).unwrap();
        let up = ct3.forward(&ctx, &x1).unwrap();
        assert_eq!(&up.dims()[..5], &[1, 3, 8, 8, 8]);

        let pe3 = PatchEmbed3d::new(&ctx, 2, 16, [2, 2, 2], &mut rng).unwrap();
        let (toks, coords) = pe3.forward(&ctx, &x1).unwrap();
        assert_eq!(&toks.dims()[..3], &[1, 8, 16]);
        assert_eq!(coords.len(), 8);
        let unp = Unpatchify3d::new(&ctx, 16, 2, [2, 2, 2], &mut rng).unwrap();
        let rec = unp.forward(&ctx, &toks, [2, 2, 2]).unwrap();
        assert_eq!(&rec.dims()[..5], &[1, 2, 4, 4, 4]);
    }

    #[test]
    fn audio_decoder_and_audiovisual_sync_shapes_and_finite() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let mut rng = SplitMix64::new(404);

        let ct1 = ConvTranspose1d::new(&ctx, 4, 2, 4, 2, 1, 0, true, &mut rng).unwrap();
        let snake = SnakeActivation::new(&ctx, 2).unwrap();
        let a_in = DenseTensor::from_slice(&ctx, &[1, 4, 8], &vec![0.25f32; 32]).unwrap();
        let up = ct1.forward(&ctx, &a_in).unwrap();
        assert_eq!(&up.dims()[..3], &[1, 2, 16]);
        let act = snake.forward(&ctx, &up).unwrap();
        assert_eq!(&act.dims()[..3], &[1, 2, 16]);
        assert!(act.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));

        let sync = AudioVisualSyncBlock::new(&ctx, 8, 2, 0.25, &mut rng).unwrap();
        let vid = DenseTensor::from_slice(&ctx, &[1, 4, 8], &vec![0.2f32; 32]).unwrap();
        let aud = DenseTensor::from_slice(&ctx, &[1, 10, 8], &vec![-0.1f32; 80]).unwrap();
        let (v_out, a_out) = sync.forward(&ctx, &vid, &aud).unwrap();
        assert_eq!(&v_out.dims()[..3], &[1, 4, 8]);
        assert_eq!(&a_out.dims()[..3], &[1, 10, 8]);
        assert!(v_out.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));
        assert!(a_out.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));
    }
}
