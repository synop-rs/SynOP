//! Phase 2 Universal Attention Block (`UniversalAttention`) covering the entire HuggingFace
//! Language, Multilingual, Multimodal/Omni, Diffusion, World Model, and Physical AI/VLA spectrum:
//! - MHA / GQA / MQA (`AttentionProjectionKind::StandardGqa`)
//! - DeepSeek-V2/V3/R1 Multi-Head Latent Attention (`AttentionProjectionKind::MultiHeadLatent`)
//! - Causal, Bidirectional, Sliding-Window (Mistral/Gemma2), and Cross-Attention (T5/Whisper/DiT/VLA)
//! - Positional Encodings: None, 1D RoPE, 3D Multimodal M-RoPE (Qwen2-VL/Video-DiT), ALiBi (BLOOM/MPT)
//! - Qwen3/Gemma3/Flux QK-RMSNorm + Gemma2/3 Logit Soft-Capping + Additive Padding Mask
//! - Full Layer 3 `PortModule` SPI + `ParamOverlay` (LoRA/Quant/Adapter) support, zero HAL leaks.

use synop_compute::{
    activation, add, binary_broadcast, block_diffusion_attn_fwd, cat_dim, index_select, matmul,
    permute_nd, rope, sdpa, slice_dim, softmax, sub, transpose_12, unary_math, ActivationOp,
    BinaryBroadcastOp, BlockDiffMaskTag, ComputeContext, ComputeError, ComputeResult, DenseTensor,
    UnaryMathOp,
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
    /// Swin Transformer 2D relative position bias table of shape `[(2*window_h - 1) * (2*window_w - 1), n_heads]`.
    RelativeBias2D { window_h: usize, window_w: usize },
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
    /// Optional Swin 2D relative position bias table `[(2*Wh - 1) * (2*Ww - 1), n_heads]`.
    pub rel_pos_bias_table: Option<DenseTensor>,
    rel_pos_index: Vec<usize>,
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

        let (rel_pos_bias_table, rel_pos_index) = match cfg.pos_encoding {
            PositionEncodingKind::RelativeBias2D { window_h, window_w } => {
                let table_rows = (2 * window_h - 1) * (2 * window_w - 1);
                let table = DenseTensor::zeros_f32(ctx, &[table_rows as i64, cfg.n_heads as i64])?;
                let idx = Self::build_relative_position_index_2d(window_h, window_w);
                (Some(table), idx)
            }
            _ => (None, Vec::new()),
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
            rel_pos_bias_table,
            rel_pos_index,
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

        let (rel_pos_bias_table, rel_pos_index) = match pos_encoding {
            PositionEncodingKind::RelativeBias2D { window_h, window_w } => {
                let table_rows = (2 * window_h - 1) * (2 * window_w - 1);
                let table = DenseTensor::zeros_f32(ctx, &[table_rows as i64, n_heads as i64])?;
                let idx = Self::build_relative_position_index_2d(window_h, window_w);
                (Some(table), idx)
            }
            _ => (None, Vec::new()),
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
            rel_pos_bias_table,
            rel_pos_index,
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
            PositionEncodingKind::RelativeBias2D { window_h, window_w } => {
                if window_h == 0 || window_w == 0 {
                    return Err(ComputeError::InvalidArgument(
                        "RelativeBias2D requires window_h > 0 and window_w > 0",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Precomputes Swin Transformer 2D relative position index of length `(Wh * Ww) * (Wh * Ww)`.
    ///
    /// For query coordinate `(yq, xq)` and key coordinate `(yk, xk)`:
    /// `idx = ((yq - yk) + (Wh - 1)) * (2 * Ww - 1) + ((xq - xk) + (Ww - 1))`.
    pub fn build_relative_position_index_2d(window_h: usize, window_w: usize) -> Vec<usize> {
        let n = window_h * window_w;
        let stride_x = 2 * window_w - 1;
        let mut out = Vec::with_capacity(n * n);
        for qi in 0..n {
            let yq = (qi / window_w) as isize;
            let xq = (qi % window_w) as isize;
            for ki in 0..n {
                let yk = (ki / window_w) as isize;
                let xk = (ki % window_w) as isize;
                let dy = (yq - yk + (window_h as isize - 1)) as usize;
                let dx = (xq - xk + (window_w as isize - 1)) as usize;
                out.push(dy * stride_x + dx);
            }
        }
        out
    }

    /// Returns a reference to the precomputed 2D relative position index (empty unless `RelativeBias2D`).
    pub fn relative_position_index(&self) -> &[usize] {
        &self.rel_pos_index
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
    /// 100% device-resident via `slice_dim` + `binary_broadcast` + `unary_math(Cos/Sin)` + `cat_dim` (zero D2H).
    fn apply_multiaxis_rope(
        ctx: &ComputeContext,
        x: &DenseTensor,
        pos_ids: Option<&DenseTensor>,
        theta: f32,
        axis_dims: [usize; 3],
    ) -> ComputeResult<DenseTensor> {
        let dims = x.dims();
        let (b, _h, s, _d) = (dims[0], dims[1], dims[2], dims[3]);

        // Device-resident 3-axis coordinates `[cb, 3, S]` where `cb` is `1` (broadcastable) or `b`.
        let (coords_t, cb) = if let Some(pid) = pos_ids {
            match &pid.dims()[..pid.rank()] {
                [3, ps] if *ps == s => (pid.reshape(&[1, 3, s as i64])?, 1usize),
                [pb, 3, ps] if *pb == b && *ps == s => (pid.clone(), b),
                _ => {
                    return Err(ComputeError::InvalidArgument(
                        "MultiAxisRope position_ids must be [3, S] or [B, 3, S]",
                    ))
                }
            }
        } else {
            let mut def = Vec::with_capacity(3 * s);
            for _axis in 0..3 {
                for pos in 0..s {
                    def.push(pos as f32);
                }
            }
            (DenseTensor::from_f32_slice(ctx, &[1, 3, s as i64], &def)?, 1usize)
        };

        let mut rotated_parts: Vec<DenseTensor> = Vec::with_capacity(6);
        let mut dim_offset = 0usize;
        for (ax, &ad) in axis_dims.iter().enumerate() {
            if ad == 0 {
                continue;
            }
            let half = ad / 2;
            let inv_freqs: Vec<f32> = (0..half)
                .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / (ad.max(2) as f32)))
                .collect();
            let inv_t = DenseTensor::from_f32_slice(ctx, &[1, 1, 1, half as i64], &inv_freqs)?;
            let pos_ax = slice_dim(ctx, &coords_t, 1, ax, ax + 1)?
                .reshape(&[cb as i64, 1, s as i64, 1])?;
            let angles = binary_broadcast(ctx, &pos_ax, &inv_t, BinaryBroadcastOp::Mul)?;
            let cos_a = unary_math(ctx, &angles, UnaryMathOp::Cos)?;
            let sin_a = unary_math(ctx, &angles, UnaryMathOp::Sin)?;

            let x0 = slice_dim(ctx, x, 3, dim_offset, dim_offset + half)?;
            let x1 = slice_dim(ctx, x, 3, dim_offset + half, dim_offset + ad)?;

            let x0_cos = binary_broadcast(ctx, &x0, &cos_a, BinaryBroadcastOp::Mul)?;
            let x1_sin = binary_broadcast(ctx, &x1, &sin_a, BinaryBroadcastOp::Mul)?;
            let y0 = sub(ctx, &x0_cos, &x1_sin)?;

            let x0_sin = binary_broadcast(ctx, &x0, &sin_a, BinaryBroadcastOp::Mul)?;
            let x1_cos = binary_broadcast(ctx, &x1, &cos_a, BinaryBroadcastOp::Mul)?;
            let y1 = add(ctx, &x0_sin, &x1_cos)?;

            rotated_parts.push(y0);
            rotated_parts.push(y1);
            dim_offset += ad;
        }

        let refs: Vec<&DenseTensor> = rotated_parts.iter().collect();
        cat_dim(ctx, &refs, 3)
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
        rel_pos_bias: Option<(&DenseTensor, &[usize])>,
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
            && rel_pos_bias.is_none()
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
        // and TiDAR HybridPrefixBidirectional when no custom additive mask, ALiBi, or 2D rel bias is active!
        if mask.is_none() && !alibi && rel_pos_bias.is_none() {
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

        // General Layer-1 device-resident attention path (zero D2H of Q/K/V/mask/rel_bias;
        // runs on multi-core CPU threadpool or CUDA GPU natively via batched matmul + softmax).
        let scale = 1.0f32 / (dk as f32).sqrt();
        let group = hq / hkv;
        let bh = b * hq;

        // Expand KV heads for GQA/MQA on-device via cat_dim
        let k_exp = if group == 1 {
            k.clone()
        } else {
            let k5 = k.reshape(&[b as i64, hkv as i64, 1, sk as i64, dk as i64])?;
            let refs: Vec<&DenseTensor> = (0..group).map(|_| &k5).collect();
            cat_dim(ctx, &refs, 2)?.reshape(&[b as i64, hq as i64, sk as i64, dk as i64])?
        };
        let v_exp = if group == 1 {
            v.clone()
        } else {
            let v5 = v.reshape(&[b as i64, hkv as i64, 1, sk as i64, dv as i64])?;
            let refs: Vec<&DenseTensor> = (0..group).map(|_| &v5).collect();
            cat_dim(ctx, &refs, 2)?.reshape(&[b as i64, hq as i64, sk as i64, dv as i64])?
        };

        let q_3d = q.reshape(&[bh as i64, sq as i64, dk as i64])?;
        let k_3d = k_exp.reshape(&[bh as i64, sk as i64, dk as i64])?;
        let v_3d = v_exp.reshape(&[bh as i64, sk as i64, dv as i64])?;

        // [B*Hq, Sq, Sk] = (Q @ K^T) * scale
        let raw_scores = matmul(ctx, &q_3d, &k_3d, true)?;
        let scale_t = DenseTensor::from_f32_slice(ctx, &[1], &[scale])?;
        let mut scores = binary_broadcast(ctx, &raw_scores, &scale_t, BinaryBroadcastOp::Mul)?
            .reshape(&[b as i64, hq as i64, sq as i64, sk as i64])?;

        if let Some(cap) = logit_softcap {
            if cap > 0.0 {
                let cap_t = DenseTensor::from_f32_slice(ctx, &[1], &[cap])?;
                let div = binary_broadcast(ctx, &scores, &cap_t, BinaryBroadcastOp::Div)?;
                let th = activation(ctx, &div, ActivationOp::Tanh)?;
                scores = binary_broadcast(ctx, &th, &cap_t, BinaryBroadcastOp::Mul)?;
            }
        }

        if alibi {
            let slopes = Self::alibi_slopes(hq);
            let mut alibi_buf = vec![0.0f32; hq * sq * sk];
            for hi in 0..hq {
                let slope = slopes[hi];
                for qi in 0..sq {
                    for ki in 0..sk {
                        let dist = (qi as i64 - ki as i64).abs() as f32;
                        alibi_buf[(hi * sq + qi) * sk + ki] = -slope * dist;
                    }
                }
            }
            let alibi_t =
                DenseTensor::from_f32_slice(ctx, &[1, hq as i64, sq as i64, sk as i64], &alibi_buf)?;
            scores = binary_broadcast(ctx, &scores, &alibi_t, BinaryBroadcastOp::Add)?;
        }

        if let Some((table, idx)) = rel_pos_bias {
            if idx.len() != sq * sk {
                return Err(ComputeError::InvalidArgument(
                    "RelativeBias2D window size (Wh * Ww) does not match sequence length Sq/Sk",
                ));
            }
            let idx_u32: Vec<u32> = idx.iter().map(|&v| v as u32).collect();
            let idx_t = DenseTensor::from_u32_slice(ctx, &[idx_u32.len() as i64], &idx_u32)?;
            // table: [num_rel, Hq] -> gathered: [Sq*Sk, Hq] -> [Hq, Sq*Sk] -> [1, Hq, Sq, Sk]
            let gathered = index_select(ctx, table, 0, &idx_t)?;
            let rbias = permute_nd(ctx, &gathered, &[1, 0])?
                .reshape(&[1, hq as i64, sq as i64, sk as i64])?;
            scores = binary_broadcast(ctx, &scores, &rbias, BinaryBroadcastOp::Add)?;
        }

        if let Some(m) = mask {
            let mdims = &m.dims()[..m.rank()];
            let m4d = match mdims {
                [msq, msk] if *msq == sq && *msk == sk => {
                    m.reshape(&[1, 1, sq as i64, sk as i64])?
                }
                [mb, 1, msq, msk] if *mb == b && *msq == sq && *msk == sk => m.clone(),
                [mb, mh, msq, msk] if *mb == b && *mh == hq && *msq == sq && *msk == sk => {
                    m.clone()
                }
                [mb, msk] if *mb == b && *msk == sk => {
                    m.reshape(&[b as i64, 1, 1, sk as i64])?
                }
                _ => {
                    return Err(ComputeError::InvalidArgument(
                        "UniversalAttention unsupported mask shape",
                    ))
                }
            };
            scores = binary_broadcast(ctx, &scores, &m4d, BinaryBroadcastOp::Add)?;
        }

        // Structural attention topology mask (applied last so masked positions stay -1e9)
        if !matches!(
            mask_mode,
            AttentionMaskMode::Bidirectional | AttentionMaskMode::CrossAttention
        ) {
            let mut topo = vec![0.0f32; sq * sk];
            for qi in 0..sq {
                for ki in 0..sk {
                    let masked_out = match mask_mode {
                        AttentionMaskMode::Causal => ki > qi,
                        AttentionMaskMode::SlidingWindow { window_size } => {
                            ki > qi || qi.saturating_sub(ki) >= window_size
                        }
                        AttentionMaskMode::BlockDiffusion { block_size } => {
                            let bs = block_size.max(1);
                            (ki / bs) > (qi / bs)
                        }
                        AttentionMaskMode::HybridPrefixBidirectional {
                            prefix_len,
                            block_len,
                        } => {
                            let bs = block_len.max(1);
                            if qi < prefix_len {
                                ki > qi
                            } else if ki < prefix_len {
                                false
                            } else {
                                ((ki - prefix_len) / bs) > ((qi - prefix_len) / bs)
                            }
                        }
                        AttentionMaskMode::Bidirectional | AttentionMaskMode::CrossAttention => {
                            false
                        }
                    };
                    if masked_out {
                        topo[qi * sk + ki] = -1.0e9;
                    }
                }
            }
            let topo_t = DenseTensor::from_f32_slice(ctx, &[1, 1, sq as i64, sk as i64], &topo)?;
            scores = binary_broadcast(ctx, &scores, &topo_t, BinaryBroadcastOp::Add)?;
        }

        let probs_3d = softmax(ctx, &scores.reshape(&[bh as i64, sq as i64, sk as i64])?)?;
        let out_3d = matmul(ctx, &probs_3d, &v_3d, false)?;
        out_3d.reshape(&[b as i64, hq as i64, sq as i64, dv as i64])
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
            PositionEncodingKind::RelativeBias2D { .. } => {}
        }

        let rel_pos_bias = self
            .rel_pos_bias_table
            .as_ref()
            .map(|t| (t, self.rel_pos_index.as_slice()));

        // Attention core
        let attn = Self::general_sdpa(
            ctx,
            &qt,
            &kt,
            &vt,
            mask,
            self.mask_mode,
            alibi,
            rel_pos_bias,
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
        if let Some(rpb) = &self.rel_pos_bias_table {
            v.push(rpb);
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
        if let Some(rpb) = &mut self.rel_pos_bias_table {
            v.push(rpb);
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
        if let Some(rpb) = &self.rel_pos_bias_table {
            v.push((join_param_path(prefix, "relative_position_bias_table"), rpb));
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
