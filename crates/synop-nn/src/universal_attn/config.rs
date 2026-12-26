use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::TensorPacket;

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
#[allow(clippy::large_enum_variant)]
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
    pub(super) rel_pos_index: Vec<usize>,
    pub d_model: usize,
    pub mask_mode: AttentionMaskMode,
    pub pos_encoding: PositionEncodingKind,
    pub logit_softcap: Option<f32>,
    pub(super) in_ports: Vec<&'static str>,
    pub(super) out_ports: [&'static str; 1],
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

}
