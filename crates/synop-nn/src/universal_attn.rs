//! Phase 2 Universal Attention Block (`UniversalAttention`) covering the entire HuggingFace
//! Language, Multilingual, Multimodal/Omni, Diffusion, World Model, and Physical AI/VLA spectrum:
//! - MHA / GQA / MQA (`AttentionProjectionKind::StandardGqa`)
//! - DeepSeek-V2/V3/R1 Multi-Head Latent Attention (`AttentionProjectionKind::MultiHeadLatent`)
//! - Causal, Bidirectional, Sliding-Window (Mistral/Gemma2), and Cross-Attention (T5/Whisper/DiT/VLA)
//! - Positional Encodings: None, 1D RoPE, 3D Multimodal M-RoPE (Qwen2-VL/Video-DiT), ALiBi (BLOOM/MPT)
//! - Qwen3/Gemma3/Flux QK-RMSNorm + Gemma2/3 Logit Soft-Capping + Additive Padding Mask
//! - Full Layer 3 `PortModule` SPI + `ParamOverlay` (LoRA/Quant/Adapter) support, zero HAL leaks.

use synop_compute::{
    add, binary_broadcast, block_diffusion_attn_fwd, rope, sdpa, softmax, transpose_12,
    BinaryBroadcastOp, BlockDiffMaskTag, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

/// Positional encoding strategy for [`UniversalAttention`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PositionEncodingKind {
    /// No rotary/bias positional encoding inside attention (e.g. BERT/ViT/DiT with pre-added pos emb).
    None,
    /// Standard 1D NeoX half-split RoPE (LLaMA, Qwen, Mistral, Gemma, Yi, DeepSeek).
    Rope { theta: f32, pos_offset: usize },
    /// 3D Multimodal / Video M-RoPE splitting `head_dim` into `(t_dim, h_dim, w_dim)` sections
    /// (each even, summing to `head_dim`). Reads `[3, S]` or `[B, 3, S]` coordinates from
    /// `TensorPacket::PORT_POSITION_IDS` (or falls back to `[0..S]` on all 3 axes if absent).
    MultiAxisRope {
        theta: f32,
        axis_dims: [usize; 3],
    },
    /// ALiBi (Attention with Linear Biases — BLOOM, MPT, multilingual long-context LMs).
    Alibi,
}

/// Masking & query/key topology for [`UniversalAttention`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionMaskMode {
    /// Lower-triangular autoregressive mask (`k_pos <= q_pos`).
    Causal,
    /// Full unmasked self-attention (LLaDA, BERT, XLM-R, T5 Encoder, ViT, DiT, World Encoder).
    Bidirectional,
    /// Causal sliding-window attention (`q_pos - window_size < k_pos <= q_pos`, Mistral/Gemma2).
    SlidingWindow { window_size: usize },
    /// Cross-attention: queries from `PORT_HIDDEN`/`PORT_INPUT`, keys & values from
    /// `PORT_ENCODER_KV` (or `PORT_COND`).
    CrossAttention,
    /// Block-Diffusion attention (DiffusionGemma / BD3-LM / DFlash):
    /// causal across blocks (`k_pos / block_size <= q_pos / block_size`), bidirectional inside each block!
    BlockDiffusion { block_size: usize },
    /// TiDAR Hybrid Prefix-Causal + Block-Bidirectional attention:
    /// causal inside clean prefix `[0..prefix_len)`, bidirectional inside suffix draft/verify blocks
    /// of size `block_len` while attending to the entire clean prefix in ONE forward pass!
    HybridPrefixBidirectional { prefix_len: usize, block_len: usize },
}

/// Attention Q/K/V projection architecture.
pub enum AttentionProjectionKind {
    /// Standard MHA (`n_kv_heads == n_heads`), GQA (`1 < n_kv_heads < n_heads`), or MQA (`n_kv_heads == 1`).
    StandardGqa {
        wq: Linear,
        wk: Linear,
        wv: Linear,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    },
    /// DeepSeek-V2/V3/R1 Multi-Head Latent Attention (MLA):
    /// compresses Q via `wq_a -> wq_b` and compresses KV into a low-rank latent via `wkv_a`
    /// before up-projecting `wk_b` and `wv_b`.
    MultiHeadLatent {
        wq_a: Linear,
        wq_b: Linear,
        wkv_a: Linear,
        wk_b: Linear,
        wv_b: Linear,
        n_heads: usize,
        q_lora_rank: usize,
        kv_lora_rank: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
    },
}

/// Configuration for building a [`UniversalAttention`] block.
#[derive(Clone, Copy, Debug)]
pub struct UniversalAttentionConfig {
    pub d_model: usize,
    /// Key/value source hidden dimension (equals `d_model` for self-attention; may differ for cross-attention).
    pub kv_in_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub mask_mode: AttentionMaskMode,
    pub pos_encoding: PositionEncodingKind,
    /// Enable per-head QK-RMSNorm (Qwen3, Gemma 3, Flux, SD3, DiT stability).
    pub qk_norm: bool,
    pub qk_norm_eps: f32,
    /// Optional Gemma 2 / 3 attention logit soft-capping (`cap * tanh(logits / cap)`).
    pub logit_softcap: Option<f32>,
    /// Optional explicit output bias (`true` for BERT/T5/DiT/ViT, `false` for LLaMA/Qwen).
    pub use_bias: bool,
}

impl UniversalAttentionConfig {
    /// Standard causal GQA config (LLaMA / Qwen / Mistral / Gemma).
    pub fn causal_gqa(d_model: usize, n_heads: usize, n_kv_heads: usize, rope_theta: f32) -> Self {
        Self {
            d_model,
            kv_in_dim: d_model,
            n_heads,
            n_kv_heads,
            head_dim: d_model / n_heads,
            mask_mode: AttentionMaskMode::Causal,
            pos_encoding: PositionEncodingKind::Rope {
                theta: rope_theta,
                pos_offset: 0,
            },
            qk_norm: false,
            qk_norm_eps: 1e-6,
            logit_softcap: None,
            use_bias: false,
        }
    }

    /// Bidirectional encoder / DiT / ViT self-attention config.
    pub fn bidirectional(d_model: usize, n_heads: usize, qk_norm: bool) -> Self {
        Self {
            d_model,
            kv_in_dim: d_model,
            n_heads,
            n_kv_heads: n_heads,
            head_dim: d_model / n_heads,
            mask_mode: AttentionMaskMode::Bidirectional,
            pos_encoding: PositionEncodingKind::None,
            qk_norm,
            qk_norm_eps: 1e-6,
            logit_softcap: None,
            use_bias: true,
        }
    }

    /// Cross-attention config (T5 / Whisper / Multimodal / DiT / VLA).
    pub fn cross_attention(d_model: usize, kv_in_dim: usize, n_heads: usize, n_kv_heads: usize) -> Self {
        Self {
            d_model,
            kv_in_dim,
            n_heads,
            n_kv_heads,
            head_dim: d_model / n_heads,
            mask_mode: AttentionMaskMode::CrossAttention,
            pos_encoding: PositionEncodingKind::None,
            qk_norm: false,
            qk_norm_eps: 1e-6,
            logit_softcap: None,
            use_bias: false,
        }
    }
}

/// Universal Attention Layer implementing Layer 3 [`Module`] + [`PortModule`] with full
/// [`ParamOverlay`] (LoRA / Adapter / Quantization) propagation and zero HAL leaks.
pub struct UniversalAttention {
    pub proj: AttentionProjectionKind,
    pub wo: Linear,
    pub q_norm: Option<RmsNorm>,
    pub k_norm: Option<RmsNorm>,
    pub d_model: usize,
    pub mask_mode: AttentionMaskMode,
    pub pos_encoding: PositionEncodingKind,
    pub logit_softcap: Option<f32>,
    in_ports: Vec<&'static str>,
    out_ports: [&'static str; 1],
}

impl UniversalAttention {
    /// Builds a standard MHA / GQA / MQA [`UniversalAttention`] block.
    pub fn new_gqa(
        ctx: &ComputeContext,
        cfg: &UniversalAttentionConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.d_model == 0 || cfg.n_heads == 0 || cfg.n_kv_heads == 0 || cfg.head_dim == 0 {
            return Err(ComputeError::InvalidArgument(
                "UniversalAttention dimensions must be > 0",
            ));
        }
        if cfg.n_heads % cfg.n_kv_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "UniversalAttention n_heads must be divisible by n_kv_heads",
            ));
        }
        Self::validate_pos_encoding(cfg.pos_encoding, cfg.head_dim)?;

        let q_out = cfg.n_heads * cfg.head_dim;
        let kv_out = cfg.n_kv_heads * cfg.head_dim;
        let mk = |in_f, out_f, r: &mut SplitMix64| -> ComputeResult<Linear> {
            if cfg.use_bias {
                Linear::new_with_bias(ctx, in_f, out_f, r)
            } else {
                Linear::new(ctx, in_f, out_f, r)
            }
        };
        let wq = mk(cfg.d_model, q_out, rng)?;
        let wk = mk(cfg.kv_in_dim, kv_out, rng)?;
        let wv = mk(cfg.kv_in_dim, kv_out, rng)?;
        let wo = mk(q_out, cfg.d_model, rng)?;

        let (q_norm, k_norm) = if cfg.qk_norm {
            (
                Some(RmsNorm::new(ctx, cfg.head_dim, cfg.qk_norm_eps)?),
                Some(RmsNorm::new(ctx, cfg.head_dim, cfg.qk_norm_eps)?),
            )
        } else {
            (None, None)
        };

        let in_ports = match cfg.mask_mode {
            AttentionMaskMode::CrossAttention => {
                vec![TensorPacket::PORT_HIDDEN, TensorPacket::PORT_ENCODER_KV]
            }
            _ => vec![TensorPacket::PORT_HIDDEN],
        };

        Ok(Self {
            proj: AttentionProjectionKind::StandardGqa {
                wq,
                wk,
                wv,
                n_heads: cfg.n_heads,
                n_kv_heads: cfg.n_kv_heads,
                head_dim: cfg.head_dim,
            },
            wo,
            q_norm,
            k_norm,
            d_model: cfg.d_model,
            mask_mode: cfg.mask_mode,
            pos_encoding: cfg.pos_encoding,
            logit_softcap: cfg.logit_softcap,
            in_ports,
            out_ports: [TensorPacket::PORT_OUTPUT],
        })
    }

    /// Builds a DeepSeek-V2/V3/R1 Multi-Head Latent Attention (MLA) block.
    #[allow(clippy::too_many_arguments)]
    pub fn new_mla(
        ctx: &ComputeContext,
        d_model: usize,
        n_heads: usize,
        q_lora_rank: usize,
        kv_lora_rank: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
        mask_mode: AttentionMaskMode,
        pos_encoding: PositionEncodingKind,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0
            || n_heads == 0
            || q_lora_rank == 0
            || kv_lora_rank == 0
            || qk_head_dim == 0
            || v_head_dim == 0
        {
            return Err(ComputeError::InvalidArgument(
                "MLA dimensions and ranks must be > 0",
            ));
        }
        Self::validate_pos_encoding(pos_encoding, qk_head_dim)?;

        let wq_a = Linear::new(ctx, d_model, q_lora_rank, rng)?;
        let wq_b = Linear::new(ctx, q_lora_rank, n_heads * qk_head_dim, rng)?;
        let wkv_a = Linear::new(ctx, d_model, kv_lora_rank, rng)?;
        let wk_b = Linear::new(ctx, kv_lora_rank, n_heads * qk_head_dim, rng)?;
        let wv_b = Linear::new(ctx, kv_lora_rank, n_heads * v_head_dim, rng)?;
        let wo = Linear::new(ctx, n_heads * v_head_dim, d_model, rng)?;

        let in_ports = match mask_mode {
            AttentionMaskMode::CrossAttention => {
                vec![TensorPacket::PORT_HIDDEN, TensorPacket::PORT_ENCODER_KV]
            }
            _ => vec![TensorPacket::PORT_HIDDEN],
        };

        Ok(Self {
            proj: AttentionProjectionKind::MultiHeadLatent {
                wq_a,
                wq_b,
                wkv_a,
                wk_b,
                wv_b,
                n_heads,
                q_lora_rank,
                kv_lora_rank,
                qk_head_dim,
                v_head_dim,
            },
            wo,
            q_norm: None,
            k_norm: None,
            d_model,
            mask_mode,
            pos_encoding,
            logit_softcap: None,
            in_ports,
            out_ports: [TensorPacket::PORT_OUTPUT],
        })
    }

    fn validate_pos_encoding(pos: PositionEncodingKind, qk_head_dim: usize) -> ComputeResult<()> {
        match pos {
            PositionEncodingKind::None | PositionEncodingKind::Alibi => Ok(()),
            PositionEncodingKind::Rope { .. } => {
                if qk_head_dim % 2 != 0 {
                    return Err(ComputeError::InvalidArgument(
                        "RoPE requires even qk_head_dim",
                    ));
                }
                Ok(())
            }
            PositionEncodingKind::MultiAxisRope { axis_dims, .. } => {
                if axis_dims.iter().any(|&d| d % 2 != 0)
                    || axis_dims.iter().sum::<usize>() != qk_head_dim
                {
                    return Err(ComputeError::InvalidArgument(
                        "MultiAxisRope axis_dims must be even and sum to qk_head_dim",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Computes ALiBi per-head geometric slopes (Press et al., 2022).
    pub fn alibi_slopes(n_heads: usize) -> Vec<f32> {
        let closest_pow2 = 1usize << (usize::BITS - 1 - n_heads.leading_zeros());
        let base = 2.0f32.powf(-8.0 / (closest_pow2 as f32));
        let mut slopes = Vec::with_capacity(n_heads);
        for i in 1..=closest_pow2.min(n_heads) {
            slopes.push(base.powi(i as i32));
        }
        if n_heads > closest_pow2 {
            let extra_base = 2.0f32.powf(-4.0 / (closest_pow2 as f32));
            let extra = n_heads - closest_pow2;
            for i in 0..extra {
                slopes.push(extra_base.powi((2 * i + 1) as i32));
            }
        }
        slopes
    }

    /// Applies 3D Multimodal M-RoPE on `[B, H, S, D]` tensor using `[3, S]` or `[B, 3, S]` position IDs.
    fn apply_multiaxis_rope(
        ctx: &ComputeContext,
        x: &DenseTensor,
        pos_ids: Option<&DenseTensor>,
        theta: f32,
        axis_dims: [usize; 3],
    ) -> ComputeResult<DenseTensor> {
        let dims = x.dims();
        let (b, h, s, d) = (dims[0], dims[1], dims[2], dims[3]);
        let mut data = x.to_f32_vec(ctx)?;

        // Parse 3-axis coordinates [B][3][S]; default to sequential [0..S] if omitted.
        let coords: Vec<f32> = if let Some(pid) = pos_ids {
            let p_vec = pid.to_f32_vec(ctx)?;
            match &pid.dims()[..pid.rank()] {
                [3, ps] if *ps == s => {
                    let mut expanded = Vec::with_capacity(b * 3 * s);
                    for _ in 0..b {
                        expanded.extend_from_slice(&p_vec);
                    }
                    expanded
                }
                [pb, 3, ps] if *pb == b && *ps == s => p_vec,
                _ => {
                    return Err(ComputeError::InvalidArgument(
                        "MultiAxisRope position_ids must be [3, S] or [B, 3, S]",
                    ))
                }
            }
        } else {
            let mut def = Vec::with_capacity(b * 3 * s);
            for _ in 0..b {
                for _axis in 0..3 {
                    for pos in 0..s {
                        def.push(pos as f32);
                    }
                }
            }
            def
        };

        // Precompute inverse frequencies per axis section.
        let mut inv_freqs: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (ax, &ad) in axis_dims.iter().enumerate() {
            let half = ad / 2;
            inv_freqs[ax] = (0..half)
                .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / (ad.max(2) as f32)))
                .collect();
        }

        for bi in 0..b {
            for hi in 0..h {
                for si in 0..s {
                    let row_base = ((bi * h + hi) * s + si) * d;
                    let mut dim_offset = 0usize;
                    for ax in 0..3 {
                        let ad = axis_dims[ax];
                        let half = ad / 2;
                        let pos_val = coords[(bi * 3 + ax) * s + si];
                        for i in 0..half {
                            let angle = pos_val * inv_freqs[ax][i];
                            let (sin_a, cos_a) = angle.sin_cos();
                            let idx0 = row_base + dim_offset + i;
                            let idx1 = row_base + dim_offset + half + i;
                            let x0 = data[idx0];
                            let x1 = data[idx1];
                            data[idx0] = x0 * cos_a - x1 * sin_a;
                            data[idx1] = x0 * sin_a + x1 * cos_a;
                        }
                        dim_offset += ad;
                    }
                }
            }
        }

        DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, s as i64, d as i64], &data)
    }

    fn apply_qk_norm(
        ctx: &ComputeContext,
        t4: &DenseTensor,
        norm: &RmsNorm,
        path: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let d = t4.dims();
        let (b, h, s, hd) = (d[0], d[1], d[2], d[3]);
        let flat = t4.reshape(&[(b * h * s) as i64, hd as i64])?;
        let normed = norm.forward_infer_with_overlay(ctx, &flat, path, overlay)?;
        normed.reshape(&[b as i64, h as i64, s as i64, hd as i64])
    }

    /// General exact attention kernel supporting arbitrary GQA/MQA, asymmetric V dim (MLA),
    /// Causal / Bidirectional / SlidingWindow / CrossAttention, ALiBi, Gemma logit soft-capping,
    /// and arbitrary additive `[B, 1, Sq, Sk]` / `[Sq, Sk]` masks, executed via Layer 1 `DenseTensor` ops.
    #[allow(clippy::too_many_arguments)]
    fn general_sdpa(
        ctx: &ComputeContext,
        q: &DenseTensor, // [B, Hq, Sq, Dk]
        k: &DenseTensor, // [B, Hkv, Sk, Dk]
        v: &DenseTensor, // [B, Hkv, Sk, Dv]
        mask: Option<&DenseTensor>,
        mask_mode: AttentionMaskMode,
        alibi: bool,
        logit_softcap: Option<f32>,
    ) -> ComputeResult<DenseTensor> {
        let qd = q.dims();
        let kd = k.dims();
        let vd = v.dims();
        let (b, hq, sq, dk) = (qd[0], qd[1], qd[2], qd[3]);
        let (hkv, sk, dv) = (kd[1], kd[2], vd[3]);
        if kd[0] != b || vd[0] != b || vd[1] != hkv || vd[2] != sk || kd[3] != dk {
            return Err(ComputeError::InvalidArgument(
                "UniversalAttention Q/K/V shape mismatch",
            ));
        }

        // Fast path: directly use Layer 1 Flash/fused `sdpa` when shapes & mode match natively.
        let can_fast_sdpa = mask.is_none()
            && !alibi
            && logit_softcap.is_none()
            && dk == dv
            && matches!(
                mask_mode,
                AttentionMaskMode::Causal
                    | AttentionMaskMode::Bidirectional
                    | AttentionMaskMode::CrossAttention
            );
        if can_fast_sdpa {
            let is_causal = matches!(mask_mode, AttentionMaskMode::Causal);
            let (out, _lse) = sdpa(ctx, q, k, v, is_causal)?;
            return Ok(out);
        }

        // Device-resident L1 GPU fast path for SWA, Softcap, BlockDiffusion (DiffusionGemma/DFlash),
        // and TiDAR HybridPrefixBidirectional when no custom additive mask or ALiBi is active!
        if mask.is_none() && !alibi {
            let (tag, p0, p1) = match mask_mode {
                AttentionMaskMode::Causal => (BlockDiffMaskTag::Causal, 0, 0),
                AttentionMaskMode::Bidirectional | AttentionMaskMode::CrossAttention => {
                    (BlockDiffMaskTag::Bidirectional, 0, 0)
                }
                AttentionMaskMode::SlidingWindow { window_size } => {
                    (BlockDiffMaskTag::SlidingWindow, window_size, 0)
                }
                AttentionMaskMode::BlockDiffusion { block_size } => {
                    (BlockDiffMaskTag::BlockDiffusion, block_size, 0)
                }
                AttentionMaskMode::HybridPrefixBidirectional {
                    prefix_len,
                    block_len,
                } => (
                    BlockDiffMaskTag::HybridPrefixBidirectional,
                    prefix_len,
                    block_len,
                ),
            };
            let (out, _lse) = block_diffusion_attn_fwd(
                ctx,
                q,
                k,
                v,
                tag,
                p0,
                p1,
                logit_softcap.unwrap_or(0.0),
            )?;
            return Ok(out);
        }

        // General Layer-1 tensor-op attention path (works identically on CPU and CUDA GPU).
        let scale = 1.0f32 / (dk as f32).sqrt();
        let q_vec = q.to_f32_vec(ctx)?;
        let k_vec = k.to_f32_vec(ctx)?;
        let v_vec = v.to_f32_vec(ctx)?;
        let mask_vec = if let Some(m) = mask {
            Some((m.dims()[..m.rank()].to_vec(), m.to_f32_vec(ctx)?))
        } else {
            None
        };
        let slopes = if alibi {
            Self::alibi_slopes(hq)
        } else {
            Vec::new()
        };

        let group = hq / hkv;
        // Build [B * Hq, Sq, Sk] scores, run Layer 1 softmax, then weighted sum over V.
        let mut scores = vec![0.0f32; b * hq * sq * sk];
        for bi in 0..b {
            for hi in 0..hq {
                let kv_hi = hi / group;
                let slope = if alibi { slopes[hi] } else { 0.0 };
                for qi in 0..sq {
                    let q_off = ((bi * hq + hi) * sq + qi) * dk;
                    for ki in 0..sk {
                        let masked_out = match mask_mode {
                            AttentionMaskMode::Causal => ki > qi,
                            AttentionMaskMode::SlidingWindow { window_size } => {
                                ki > qi || qi.saturating_sub(ki) >= window_size
                            }
                            AttentionMaskMode::BlockDiffusion { block_size } => {
                                let b = block_size.max(1);
                                (ki / b) > (qi / b)
                            }
                            AttentionMaskMode::HybridPrefixBidirectional {
                                prefix_len,
                                block_len,
                            } => {
                                let b = block_len.max(1);
                                if qi < prefix_len {
                                    ki > qi
                                } else if ki < prefix_len {
                                    false
                                } else {
                                    ((ki - prefix_len) / b) > ((qi - prefix_len) / b)
                                }
                            }
                            AttentionMaskMode::Bidirectional
                            | AttentionMaskMode::CrossAttention => false,
                        };
                        let s_idx = ((bi * hq + hi) * sq + qi) * sk + ki;
                        if masked_out {
                            scores[s_idx] = -1.0e9;
                            continue;
                        }
                        let k_off = ((bi * hkv + kv_hi) * sk + ki) * dk;
                        let mut dot = 0.0f32;
                        for di in 0..dk {
                            dot += q_vec[q_off + di] * k_vec[k_off + di];
                        }
                        let mut logit = dot * scale;
                        if let Some(cap) = logit_softcap {
                            if cap > 0.0 {
                                logit = cap * (logit / cap).tanh();
                            }
                        }
                        if alibi {
                            let dist = (qi as i64 - ki as i64).abs() as f32;
                            logit -= slope * dist;
                        }
                        if let Some((ref mdims, ref mv)) = mask_vec {
                            let m_val = match mdims.as_slice() {
                                [msq, msk] if *msq == sq && *msk == sk => mv[qi * sk + ki],
                                [mb, 1, msq, msk] if *mb == b && *msq == sq && *msk == sk => {
                                    mv[(bi * sq + qi) * sk + ki]
                                }
                                [mb, mh, msq, msk]
                                    if *mb == b && *mh == hq && *msq == sq && *msk == sk =>
                                {
                                    mv[((bi * hq + hi) * sq + qi) * sk + ki]
                                }
                                [mb, msk] if *mb == b && *msk == sk => mv[bi * sk + ki],
                                _ => {
                                    return Err(ComputeError::InvalidArgument(
                                        "UniversalAttention unsupported mask shape",
                                    ))
                                }
                            };
                            logit += m_val;
                        }
                        scores[s_idx] = logit;
                    }
                }
            }
        }

        // Dispatch Layer 1 `softmax` over the last axis (`sk`).
        let scores_t =
            DenseTensor::from_f32_slice(ctx, &[(b * hq * sq) as i64, sk as i64], &scores)?;
        let probs_t = softmax(ctx, &scores_t)?;
        let probs = probs_t.to_f32_vec(ctx)?;

        let mut out = vec![0.0f32; b * hq * sq * dv];
        for bi in 0..b {
            for hi in 0..hq {
                let kv_hi = hi / group;
                for qi in 0..sq {
                    let p_off = ((bi * hq + hi) * sq + qi) * sk;
                    let o_off = ((bi * hq + hi) * sq + qi) * dv;
                    for ki in 0..sk {
                        let p = probs[p_off + ki];
                        let v_off = ((bi * hkv + kv_hi) * sk + ki) * dv;
                        for di in 0..dv {
                            out[o_off + di] += p * v_vec[v_off + di];
                        }
                    }
                }
            }
        }
        DenseTensor::from_f32_slice(ctx, &[b as i64, hq as i64, sq as i64, dv as i64], &out)
    }

    /// Direct inference helper accepting explicit query, optional key/value context, mask, and pos_ids.
    pub fn forward_attention_with_overlay(
        &self,
        ctx: &ComputeContext,
        hidden: &DenseTensor,
        encoder_kv: Option<&DenseTensor>,
        mask: Option<&DenseTensor>,
        position_ids: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let hd_dims = hidden.dims();
        if hidden.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "UniversalAttention expects 3D [B, S, D] hidden input",
            ));
        }
        let (b, sq, _d_in) = (hd_dims[0], hd_dims[1], hd_dims[2]);
        let kv_src = match self.mask_mode {
            AttentionMaskMode::CrossAttention => encoder_kv.unwrap_or(hidden),
            _ => hidden,
        };
        let kvd = kv_src.dims();
        if kv_src.rank() != 3 || kvd[0] != b {
            return Err(ComputeError::InvalidArgument(
                "UniversalAttention encoder_kv must be 3D [B, Sk, D_kv] matching batch",
            ));
        }
        let sk = kvd[1];

        let (mut qt, mut kt, vt, n_heads, v_head_dim) = match &self.proj {
            AttentionProjectionKind::StandardGqa {
                wq,
                wk,
                wv,
                n_heads,
                n_kv_heads,
                head_dim,
            } => {
                let q = wq.forward_infer_with_overlay(
                    ctx,
                    hidden,
                    &join_param_path(prefix, "q_proj"),
                    overlay,
                )?;
                let k = wk.forward_infer_with_overlay(
                    ctx,
                    kv_src,
                    &join_param_path(prefix, "k_proj"),
                    overlay,
                )?;
                let v = wv.forward_infer_with_overlay(
                    ctx,
                    kv_src,
                    &join_param_path(prefix, "v_proj"),
                    overlay,
                )?;
                let q4 = q.reshape(&[b as i64, sq as i64, *n_heads as i64, *head_dim as i64])?;
                let k4 =
                    k.reshape(&[b as i64, sk as i64, *n_kv_heads as i64, *head_dim as i64])?;
                let v4 =
                    v.reshape(&[b as i64, sk as i64, *n_kv_heads as i64, *head_dim as i64])?;
                (
                    transpose_12(ctx, &q4)?,
                    transpose_12(ctx, &k4)?,
                    transpose_12(ctx, &v4)?,
                    *n_heads,
                    *head_dim,
                )
            }
            AttentionProjectionKind::MultiHeadLatent {
                wq_a,
                wq_b,
                wkv_a,
                wk_b,
                wv_b,
                n_heads,
                qk_head_dim,
                v_head_dim,
                ..
            } => {
                let q_lat = wq_a.forward_infer_with_overlay(
                    ctx,
                    hidden,
                    &join_param_path(prefix, "q_a_proj"),
                    overlay,
                )?;
                let q = wq_b.forward_infer_with_overlay(
                    ctx,
                    &q_lat,
                    &join_param_path(prefix, "q_b_proj"),
                    overlay,
                )?;
                let kv_lat = wkv_a.forward_infer_with_overlay(
                    ctx,
                    kv_src,
                    &join_param_path(prefix, "kv_a_proj"),
                    overlay,
                )?;
                let k = wk_b.forward_infer_with_overlay(
                    ctx,
                    &kv_lat,
                    &join_param_path(prefix, "k_b_proj"),
                    overlay,
                )?;
                let v = wv_b.forward_infer_with_overlay(
                    ctx,
                    &kv_lat,
                    &join_param_path(prefix, "v_b_proj"),
                    overlay,
                )?;
                let q4 =
                    q.reshape(&[b as i64, sq as i64, *n_heads as i64, *qk_head_dim as i64])?;
                let k4 =
                    k.reshape(&[b as i64, sk as i64, *n_heads as i64, *qk_head_dim as i64])?;
                let v4 =
                    v.reshape(&[b as i64, sk as i64, *n_heads as i64, *v_head_dim as i64])?;
                (
                    transpose_12(ctx, &q4)?,
                    transpose_12(ctx, &k4)?,
                    transpose_12(ctx, &v4)?,
                    *n_heads,
                    *v_head_dim,
                )
            }
        };

        // Optional QK-RMSNorm (Qwen3 / Gemma 3 / Flux / DiT)
        if let Some(qn) = &self.q_norm {
            qt = Self::apply_qk_norm(ctx, &qt, qn, &join_param_path(prefix, "q_norm"), overlay)?;
        }
        if let Some(kn) = &self.k_norm {
            kt = Self::apply_qk_norm(ctx, &kt, kn, &join_param_path(prefix, "k_norm"), overlay)?;
        }

        // Positional encoding
        let mut alibi = false;
        match self.pos_encoding {
            PositionEncodingKind::None => {}
            PositionEncodingKind::Rope { theta, pos_offset } => {
                qt = rope(ctx, &qt, theta, pos_offset)?;
                if !matches!(self.mask_mode, AttentionMaskMode::CrossAttention) {
                    kt = rope(ctx, &kt, theta, pos_offset)?;
                }
            }
            PositionEncodingKind::MultiAxisRope { theta, axis_dims } => {
                qt = Self::apply_multiaxis_rope(ctx, &qt, position_ids, theta, axis_dims)?;
                if !matches!(self.mask_mode, AttentionMaskMode::CrossAttention) {
                    kt = Self::apply_multiaxis_rope(ctx, &kt, position_ids, theta, axis_dims)?;
                }
            }
            PositionEncodingKind::Alibi => {
                alibi = true;
            }
        }

        // Attention core
        let attn = Self::general_sdpa(
            ctx,
            &qt,
            &kt,
            &vt,
            mask,
            self.mask_mode,
            alibi,
            self.logit_softcap,
        )?;
        let attn_t = transpose_12(ctx, &attn)?;
        let attn_flat = attn_t.reshape(&[b as i64, sq as i64, (n_heads * v_head_dim) as i64])?;
        self.wo.forward_infer_with_overlay(
            ctx,
            &attn_flat,
            &join_param_path(prefix, "o_proj"),
            overlay,
        )
    }
}

impl Module for UniversalAttention {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        match &self.proj {
            AttentionProjectionKind::StandardGqa { wq, wk, wv, .. } => {
                v.extend(wq.param_refs());
                v.extend(wk.param_refs());
                v.extend(wv.param_refs());
            }
            AttentionProjectionKind::MultiHeadLatent {
                wq_a,
                wq_b,
                wkv_a,
                wk_b,
                wv_b,
                ..
            } => {
                v.extend(wq_a.param_refs());
                v.extend(wq_b.param_refs());
                v.extend(wkv_a.param_refs());
                v.extend(wk_b.param_refs());
                v.extend(wv_b.param_refs());
            }
        }
        v.extend(self.wo.param_refs());
        if let Some(qn) = &self.q_norm {
            v.extend(qn.param_refs());
        }
        if let Some(kn) = &self.k_norm {
            v.extend(kn.param_refs());
        }
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        match &mut self.proj {
            AttentionProjectionKind::StandardGqa { wq, wk, wv, .. } => {
                v.extend(wq.param_muts());
                v.extend(wk.param_muts());
                v.extend(wv.param_muts());
            }
            AttentionProjectionKind::MultiHeadLatent {
                wq_a,
                wq_b,
                wkv_a,
                wk_b,
                wv_b,
                ..
            } => {
                v.extend(wq_a.param_muts());
                v.extend(wq_b.param_muts());
                v.extend(wkv_a.param_muts());
                v.extend(wk_b.param_muts());
                v.extend(wv_b.param_muts());
            }
        }
        v.extend(self.wo.param_muts());
        if let Some(qn) = &mut self.q_norm {
            v.extend(qn.param_muts());
        }
        if let Some(kn) = &mut self.k_norm {
            v.extend(kn.param_muts());
        }
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = Vec::new();
        match &self.proj {
            AttentionProjectionKind::StandardGqa { wq, wk, wv, .. } => {
                v.extend(wq.named_parameters(&join_param_path(prefix, "q_proj")));
                v.extend(wk.named_parameters(&join_param_path(prefix, "k_proj")));
                v.extend(wv.named_parameters(&join_param_path(prefix, "v_proj")));
            }
            AttentionProjectionKind::MultiHeadLatent {
                wq_a,
                wq_b,
                wkv_a,
                wk_b,
                wv_b,
                ..
            } => {
                v.extend(wq_a.named_parameters(&join_param_path(prefix, "q_a_proj")));
                v.extend(wq_b.named_parameters(&join_param_path(prefix, "q_b_proj")));
                v.extend(wkv_a.named_parameters(&join_param_path(prefix, "kv_a_proj")));
                v.extend(wk_b.named_parameters(&join_param_path(prefix, "k_b_proj")));
                v.extend(wv_b.named_parameters(&join_param_path(prefix, "v_b_proj")));
            }
        }
        v.extend(self.wo.named_parameters(&join_param_path(prefix, "o_proj")));
        if let Some(qn) = &self.q_norm {
            v.extend(qn.named_parameters(&join_param_path(prefix, "q_norm")));
        }
        if let Some(kn) = &self.k_norm {
            v.extend(kn.named_parameters(&join_param_path(prefix, "k_norm")));
        }
        v
    }
}

impl PortModule for UniversalAttention {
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
                "UniversalAttention requires 'hidden' or 'input' port",
            ))?;
        let enc_kv = inputs
            .get(TensorPacket::PORT_ENCODER_KV)
            .or_else(|| inputs.get(TensorPacket::PORT_COND));
        let mask = inputs.get(TensorPacket::PORT_MASK);
        let pos_ids = inputs.get(TensorPacket::PORT_POSITION_IDS);
        let y = self.forward_attention_with_overlay(
            ctx,
            hidden,
            enc_kv,
            mask,
            pos_ids,
            prefix,
            overlay,
        )?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}

/// Helper: broadcast-modulate a `[B, S, D]` normalized tensor by `[B, 1, D]` `scale` and `shift`:
/// `x * (1 + scale) + shift`, using pure Layer 1 ops (works on CPU & GPU).
pub(crate) fn modulate_adaln(
    ctx: &ComputeContext,
    x: &DenseTensor,
    scale: &DenseTensor,
    shift: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let ones = DenseTensor::from_f32_slice(ctx, &[1, 1, 1], &[1.0f32])?;
    let one_plus_scale = binary_broadcast(ctx, scale, &ones, BinaryBroadcastOp::Add)?;
    let scaled = binary_broadcast(ctx, x, &one_plus_scale, BinaryBroadcastOp::Mul)?;
    binary_broadcast(ctx, &scaled, shift, BinaryBroadcastOp::Add)
}

/// Helper: residual gated addition `residual + gate * branch` where `gate` is `[B, 1, D]`.
pub(crate) fn gated_residual(
    ctx: &ComputeContext,
    residual: &DenseTensor,
    gate: &DenseTensor,
    branch: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let gated = binary_broadcast(ctx, branch, gate, BinaryBroadcastOp::Mul)?;
    add(ctx, residual, &gated)
}
