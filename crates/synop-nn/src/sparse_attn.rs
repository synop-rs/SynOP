//! Pillar 2: Unified Sparse & Compressed Attention Suite (`MSA2` / `DSA` / `CSA` / `HCA` / `QSA` / `GatedMla`)
//!
//! Unifies 2026 frontier sparse/compressed attention families behind two composable SPIs:
//! 1. [`KvSequenceCompressor`] — compresses token-level index/KV sequences:
//!    - [`IdentityCompressor`] (DeepSeek `DSA` 1:1 token indexer)
//!    - [`AvgPoolCompressor`] (Qwen `QSA` micro-block average pooling)
//!    - [`SoftmaxPoolCompressor`] (MiniMax `MSA2` Eq. 17 learned-probe Softmax Pool + calibration init `E[q^I]`)
//!    - [`FpsL2KMeansCompressor`] (MiniMax `MSA2` Appendix G Unbalanced FPS L2 K-Means)
//!    - [`HeavyKvCompressor`] (DeepSeek `CSA`/`HCA` heavy-hitter/centroid KV compression)
//! 2. [`SparseAttentionBlock`] (`impl Module + PortModule + SequenceMixer`):
//!    - Shared-KV MQA with Rotary-Free Value (`k = [R c^R; c^N]`, `v = c^N`)
//!    - Exp-Free Max-Max Multi-Head Indexer + order-preserving `u32` packed Top-k
//!    - 2-Layer Lookahead (`PORT_LOOKAHEAD_HIDDEN` $x'_{n-2} \to \text{RMSNorm}_n$) & precomputed Top-k (`PORT_PRECOMPUTED_TOPK`)
//!    - Shared-LSE Window KL Distillation Loss (`PORT_AUX_KL_LOSS`)
//!    - Optional Kimi K3 `GatedMla` SiLU output gating

use std::sync::Arc;

use synop_compute::{
    activation, add, binary_broadcast, msa2_exp_free_block_score_topk,
    msa2_shared_kv_sparse_attn_fwd, msa2_shared_lse_window_kl_loss, msa2_softmax_pool_keys_fwd,
    transpose_12, ActivationOp, BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult,
    DenseTensor,
};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::linear_attn::{SequenceMixer, SequenceMixerKind};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

/// Optional packet port carrying 2-layer lookahead hidden state $x'_{n-2}$ `[B, S, D]`
/// (MSA2 Sec 4.1: fed through layer $n$'s RMSNorm + Indexer to prefetch Top-k blocks 2 layers early).
pub const PORT_LOOKAHEAD_HIDDEN: &str = "lookahead_hidden";
/// Optional packet port carrying precomputed Top-k block indices `[B, S, K]` (`I32`).
pub const PORT_PRECOMPUTED_TOPK: &str = "precomputed_topk";
/// Output packet port exposing the selected Top-k block indices `[B, S, K]` (`I32`).
pub const PORT_SELECTED_TOPK: &str = "selected_topk";
/// Output packet port exposing the scalar `[1]` Shared-LSE Window KL auxiliary loss when enabled.
pub const PORT_AUX_KL_LOSS: &str = "aux_kl_loss";

// ============================================================================
// 1. Open `KvSequenceCompressor` SPI
// ============================================================================

/// Dyn-compatible SPI for compressing key/index sequences `[B, S, D] -> [B, S_c, D]`.
pub trait KvSequenceCompressor: Send + Sync {
    fn compressor_name(&self) -> &'static str;
    /// Nominal token-to-compressed-slot ratio (`1` for identity, `4` for MSA2 SoftmaxPool, etc.).
    fn compression_ratio(&self) -> usize;
    fn compress_keys(&self, ctx: &ComputeContext, keys: &DenseTensor) -> ComputeResult<DenseTensor>;
}

const _: Option<&dyn KvSequenceCompressor> = None;

/// 1:1 Identity compressor (DeepSeek `DSA` token-level indexer).
#[derive(Debug, Clone, Default)]
pub struct IdentityCompressor;

impl KvSequenceCompressor for IdentityCompressor {
    fn compressor_name(&self) -> &'static str {
        "identity"
    }

    fn compression_ratio(&self) -> usize {
        1
    }

    fn compress_keys(
        &self,
        _ctx: &ComputeContext,
        keys: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        Ok(keys.clone())
    }
}

/// Micro-block average pooling compressor (Qwen `QSA` / coarse block pooling).
#[derive(Debug, Clone)]
pub struct AvgPoolCompressor {
    pub window: usize,
}

impl AvgPoolCompressor {
    pub fn new(window: usize) -> ComputeResult<Self> {
        if window == 0 {
            return Err(ComputeError::InvalidArgument(
                "AvgPoolCompressor window must be >= 1",
            ));
        }
        Ok(Self { window })
    }
}

impl KvSequenceCompressor for AvgPoolCompressor {
    fn compressor_name(&self) -> &'static str {
        "avg_pool"
    }

    fn compression_ratio(&self) -> usize {
        self.window
    }

    fn compress_keys(&self, ctx: &ComputeContext, keys: &DenseTensor) -> ComputeResult<DenseTensor> {
        if keys.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "AvgPoolCompressor expects keys[B, S, D]",
            ));
        }
        let (b, s, d) = (keys.dims()[0], keys.dims()[1], keys.dims()[2]);
        let s_c = s.div_ceil(self.window);
        let data = keys.to_f32_vec(ctx)?;
        let mut out = vec![0.0f32; b * s_c * d];
        for bi in 0..b {
            for g in 0..s_c {
                let start = g * self.window;
                let end = (start + self.window).min(s);
                let inv = 1.0 / ((end - start) as f32);
                let o_off = (bi * s_c + g) * d;
                for t in start..end {
                    let i_off = (bi * s + t) * d;
                    for j in 0..d {
                        out[o_off + j] += data[i_off + j] * inv;
                    }
                }
            }
        }
        DenseTensor::from_f32_slice(ctx, &[b as i64, s_c as i64, d as i64], &out)
    }
}

/// MiniMax `MSA2` Eq. 17 Learned-Probe Softmax Pool (`4x` index-key compression).
///
/// Compresses every `window` consecutive post-RoPE index keys via a learned probe vector
/// $\hat{q} \in \mathbb{R}^{d_I}$ initialized from calibration query expectations $\mathbb{E}[q^I]$
/// and dispatched to Layer 1 `msa2_softmax_pool_keys_fwd` (CPU + CUDA NVRTC).
#[derive(Clone)]
pub struct SoftmaxPoolCompressor {
    pub window: usize,
    pub d_idx: usize,
    pub probe_q: DenseTensor,
}

impl SoftmaxPoolCompressor {
    pub fn new(ctx: &ComputeContext, window: usize, d_idx: usize, seed: u64) -> ComputeResult<Self> {
        if window == 0 || window > 16 || d_idx == 0 {
            return Err(ComputeError::InvalidArgument(
                "SoftmaxPoolCompressor requires 1 <= window <= 16 and d_idx >= 1",
            ));
        }
        let mut rng = SplitMix64::new(seed);
        let scale = 1.0 / (d_idx as f32).sqrt();
        let init: Vec<f32> = (0..d_idx)
            .map(|_| (rng.next_f32_open() * 2.0 - 1.0) * scale)
            .collect();
        let probe_q = DenseTensor::from_f32_slice(ctx, &[d_idx as i64], &init)?;
        Ok(Self {
            window,
            d_idx,
            probe_q,
        })
    }

    /// MSA2 Sec 3.4 Calibration Initialization: sets $\hat{q} = \mathbb{E}[q^I]$ over a batch of
    /// calibration indexer queries `q_calib[B, H_I, S, d_I]` so untrained softmax pooling starts aligned.
    pub fn calibrate_from_queries(
        &mut self,
        ctx: &ComputeContext,
        q_calib: &DenseTensor,
    ) -> ComputeResult<()> {
        if q_calib.rank() != 4 || q_calib.dims()[3] != self.d_idx {
            return Err(ComputeError::InvalidArgument(
                "calibrate_from_queries expects q_calib[B, H_I, S, d_I]",
            ));
        }
        let v = q_calib.to_f32_vec(ctx)?;
        let n_vecs = q_calib.dims()[0] * q_calib.dims()[1] * q_calib.dims()[2];
        if n_vecs == 0 {
            return Ok(());
        }
        let inv = 1.0 / (n_vecs as f32);
        let mut mean = vec![0.0f32; self.d_idx];
        for r in 0..n_vecs {
            let off = r * self.d_idx;
            for d in 0..self.d_idx {
                mean[d] += v[off + d] * inv;
            }
        }
        self.probe_q = DenseTensor::from_f32_slice(ctx, &[self.d_idx as i64], &mean)?;
        Ok(())
    }
}

impl KvSequenceCompressor for SoftmaxPoolCompressor {
    fn compressor_name(&self) -> &'static str {
        "softmax_pool"
    }

    fn compression_ratio(&self) -> usize {
        self.window
    }

    fn compress_keys(&self, ctx: &ComputeContext, keys: &DenseTensor) -> ComputeResult<DenseTensor> {
        msa2_softmax_pool_keys_fwd(ctx, keys, &self.probe_q, self.window)
    }
}

/// MiniMax `MSA2` Appendix G Unbalanced Farthest-Point-Sampling (FPS) L2 K-Means Compressor.
///
/// Inside each block of `block_tokens`, selects `centroids_per_block` initial centers via
/// Farthest-Point Sampling in L2 distance and runs `iters` Lloyd K-Means iterations (preserving
/// outlier keys without artificial balance constraints).
#[derive(Debug, Clone)]
pub struct FpsL2KMeansCompressor {
    pub block_tokens: usize,
    pub centroids_per_block: usize,
    pub iters: usize,
}

impl FpsL2KMeansCompressor {
    pub fn new(
        block_tokens: usize,
        centroids_per_block: usize,
        iters: usize,
    ) -> ComputeResult<Self> {
        if block_tokens == 0 || centroids_per_block == 0 || centroids_per_block > block_tokens {
            return Err(ComputeError::InvalidArgument(
                "FpsL2KMeansCompressor requires 1 <= centroids_per_block <= block_tokens",
            ));
        }
        Ok(Self {
            block_tokens,
            centroids_per_block,
            iters: iters.max(1),
        })
    }
}

impl KvSequenceCompressor for FpsL2KMeansCompressor {
    fn compressor_name(&self) -> &'static str {
        "fps_l2_kmeans"
    }

    fn compression_ratio(&self) -> usize {
        (self.block_tokens / self.centroids_per_block).max(1)
    }

    fn compress_keys(&self, ctx: &ComputeContext, keys: &DenseTensor) -> ComputeResult<DenseTensor> {
        if keys.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "FpsL2KMeansCompressor expects keys[B, S, D]",
            ));
        }
        let (b, s, d) = (keys.dims()[0], keys.dims()[1], keys.dims()[2]);
        let num_blocks = s.div_ceil(self.block_tokens);
        let s_c = num_blocks * self.centroids_per_block;
        let data = keys.to_f32_vec(ctx)?;
        let mut out = vec![0.0f32; b * s_c * d];

        let sq_dist = |a: &[f32], c: &[f32]| -> f32 {
            a.iter()
                .zip(c.iter())
                .map(|(x, y)| {
                    let diff = x - y;
                    diff * diff
                })
                .sum()
        };

        for bi in 0..b {
            for blk in 0..num_blocks {
                let start = blk * self.block_tokens;
                let end = (start + self.block_tokens).min(s);
                let n = end - start;
                let k_c = self.centroids_per_block;

                // 1. Farthest-Point Sampling initialization (first point = max L2 norm key).
                let mut chosen = Vec::with_capacity(k_c);
                let mut first = 0usize;
                let mut best_norm = -1.0f32;
                for i in 0..n {
                    let v = &data[(bi * s + start + i) * d..(bi * s + start + i + 1) * d];
                    let norm2: f32 = v.iter().map(|x| x * x).sum();
                    if norm2 > best_norm {
                        best_norm = norm2;
                        first = i;
                    }
                }
                chosen.push(first);
                let mut min_dist = vec![f32::INFINITY; n];
                while chosen.len() < k_c {
                    let last = *chosen.last().unwrap();
                    let lv = &data[(bi * s + start + last) * d..(bi * s + start + last + 1) * d];
                    let mut far_idx = 0usize;
                    let mut far_d = -1.0f32;
                    for i in 0..n {
                        let iv = &data[(bi * s + start + i) * d..(bi * s + start + i + 1) * d];
                        let dd = sq_dist(iv, lv);
                        if dd < min_dist[i] {
                            min_dist[i] = dd;
                        }
                        if min_dist[i] > far_d {
                            far_d = min_dist[i];
                            far_idx = i;
                        }
                    }
                    chosen.push(far_idx);
                }

                let mut centroids = vec![0.0f32; k_c * d];
                for (ci, &idx) in chosen.iter().enumerate() {
                    let src = &data[(bi * s + start + idx) * d..(bi * s + start + idx + 1) * d];
                    centroids[ci * d..(ci + 1) * d].copy_from_slice(src);
                }

                // 2. Unbalanced Lloyd L2 K-Means iterations.
                let mut assign = vec![0usize; n];
                for _ in 0..self.iters {
                    for i in 0..n {
                        let iv = &data[(bi * s + start + i) * d..(bi * s + start + i + 1) * d];
                        let mut best_c = 0usize;
                        let mut best_d = f32::INFINITY;
                        for ci in 0..k_c {
                            let dd = sq_dist(iv, &centroids[ci * d..(ci + 1) * d]);
                            if dd < best_d {
                                best_d = dd;
                                best_c = ci;
                            }
                        }
                        assign[i] = best_c;
                    }
                    let mut sums = vec![0.0f32; k_c * d];
                    let mut counts = vec![0usize; k_c];
                    for i in 0..n {
                        let ci = assign[i];
                        counts[ci] += 1;
                        let iv = &data[(bi * s + start + i) * d..(bi * s + start + i + 1) * d];
                        for j in 0..d {
                            sums[ci * d + j] += iv[j];
                        }
                    }
                    for ci in 0..k_c {
                        if counts[ci] > 0 {
                            let inv = 1.0 / (counts[ci] as f32);
                            for j in 0..d {
                                centroids[ci * d + j] = sums[ci * d + j] * inv;
                            }
                        }
                    }
                }

                let dst_base = (bi * s_c + blk * k_c) * d;
                out[dst_base..dst_base + k_c * d].copy_from_slice(&centroids);
            }
        }
        DenseTensor::from_f32_slice(ctx, &[b as i64, s_c as i64, d as i64], &out)
    }
}

/// DeepSeek `CSA`/`HCA` Heavy-Hitter Key Compressor: selects the highest-norm salient keys per
/// window and merges residual keys into an energy-weighted summary centroid.
#[derive(Debug, Clone)]
pub struct HeavyKvCompressor {
    pub window: usize,
    pub residual_blend: f32,
}

impl HeavyKvCompressor {
    pub fn new(window: usize, residual_blend: f32) -> ComputeResult<Self> {
        if window == 0 || !(0.0..=1.0).contains(&residual_blend) {
            return Err(ComputeError::InvalidArgument(
                "HeavyKvCompressor requires window >= 1 and 0 <= residual_blend <= 1",
            ));
        }
        Ok(Self {
            window,
            residual_blend,
        })
    }
}

impl KvSequenceCompressor for HeavyKvCompressor {
    fn compressor_name(&self) -> &'static str {
        "heavy_kv"
    }

    fn compression_ratio(&self) -> usize {
        self.window
    }

    fn compress_keys(&self, ctx: &ComputeContext, keys: &DenseTensor) -> ComputeResult<DenseTensor> {
        if keys.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "HeavyKvCompressor expects keys[B, S, D]",
            ));
        }
        let (b, s, d) = (keys.dims()[0], keys.dims()[1], keys.dims()[2]);
        let s_c = s.div_ceil(self.window);
        let data = keys.to_f32_vec(ctx)?;
        let mut out = vec![0.0f32; b * s_c * d];
        for bi in 0..b {
            for g in 0..s_c {
                let start = g * self.window;
                let end = (start + self.window).min(s);
                let mut best_t = start;
                let mut best_n = -1.0f32;
                let mut avg = vec![0.0f32; d];
                let inv = 1.0 / ((end - start) as f32);
                for t in start..end {
                    let sl = &data[(bi * s + t) * d..(bi * s + t + 1) * d];
                    let n2: f32 = sl.iter().map(|x| x * x).sum();
                    if n2 > best_n {
                        best_n = n2;
                        best_t = t;
                    }
                    for j in 0..d {
                        avg[j] += sl[j] * inv;
                    }
                }
                let heavy = &data[(bi * s + best_t) * d..(bi * s + best_t + 1) * d];
                let dst = (bi * s_c + g) * d;
                let w_h = 1.0 - self.residual_blend;
                for j in 0..d {
                    out[dst + j] = w_h * heavy[j] + self.residual_blend * avg[j];
                }
            }
        }
        DenseTensor::from_f32_slice(ctx, &[b as i64, s_c as i64, d as i64], &out)
    }
}

// ============================================================================
// 2. Unified Sparse Attention Variants & Config
// ============================================================================

/// Frontier sparse/compressed attention family selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SparseAttentionVariant {
    /// MiniMax Sparse Attention 2 (Shared-KV MQA + Rotary-Free Value + Exp-Free Max-Max Indexer
    /// + 4x SoftmaxPool + 2-Layer Lookahead + Shared-LSE KL distillation).
    Msa2,
    /// DeepSeek Sparse Attention (Lightning Indexer with 1:1 token-level identity keys).
    Dsa,
    /// DeepSeek Compressed Sparse Attention (compressed block keys + sparse selection).
    Csa,
    /// DeepSeek Hierarchical/Heavy-Hitter Compressed Attention.
    Hca,
    /// Qwen Sparse Attention (micro-block AvgPool indexer + block-sparse attention).
    Qsa,
    /// Moonshot Kimi K3 Gated Multi-Head Latent / Shared-KV Attention (SiLU output gate).
    GatedMla,
}

#[derive(Debug, Clone)]
pub struct SparseAttentionConfig {
    pub variant: SparseAttentionVariant,
    pub d_model: usize,
    pub num_q_heads: usize,
    /// Total shared-KV head dim (`d_h = d_r + d_v`; e.g. MSA2 `256 = 64 + 192`).
    pub head_dim: usize,
    /// Rotary prefix dimension (`d_r`; value uses the rotary-free suffix `d_v = head_dim - d_r`).
    pub rotary_dim: usize,
    pub num_indexer_heads: usize,
    pub indexer_dim: usize,
    pub block_tokens: usize,
    pub top_k_blocks: usize,
    pub rope_theta: f32,
    pub emit_kl_loss: bool,
    pub use_output_gate: bool,
}

impl SparseAttentionConfig {
    pub fn msa2(
        d_model: usize,
        num_q_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        num_indexer_heads: usize,
        indexer_dim: usize,
        block_tokens: usize,
        top_k_blocks: usize,
    ) -> Self {
        Self {
            variant: SparseAttentionVariant::Msa2,
            d_model,
            num_q_heads,
            head_dim,
            rotary_dim,
            num_indexer_heads,
            indexer_dim,
            block_tokens,
            top_k_blocks,
            rope_theta: 10_000.0,
            emit_kl_loss: true,
            use_output_gate: false,
        }
    }

    pub fn gated_mla(
        d_model: usize,
        num_q_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        block_tokens: usize,
        top_k_blocks: usize,
    ) -> Self {
        Self {
            variant: SparseAttentionVariant::GatedMla,
            d_model,
            num_q_heads,
            head_dim,
            rotary_dim,
            num_indexer_heads: (num_q_heads / 2).max(1),
            indexer_dim: rotary_dim.max(8),
            block_tokens,
            top_k_blocks,
            rope_theta: 10_000.0,
            emit_kl_loss: false,
            use_output_gate: true,
        }
    }

    pub fn value_dim(&self) -> usize {
        self.head_dim.saturating_sub(self.rotary_dim)
    }
}

/// Applies partial RoPE in-place to the first `d_r` dims of `[B, H, S, D]` (must have even `d_r`).
fn apply_partial_rope(
    ctx: &ComputeContext,
    x: &DenseTensor,
    d_r: usize,
    theta: f32,
) -> ComputeResult<DenseTensor> {
    if d_r < 2 {
        return Ok(x.clone());
    }
    let dims = x.dims()[..x.rank()].to_vec();
    let (b, h, s, d) = if dims.len() == 4 {
        (dims[0], dims[1], dims[2], dims[3])
    } else if dims.len() == 3 {
        (dims[0], 1, dims[1], dims[2])
    } else {
        return Err(ComputeError::InvalidArgument(
            "apply_partial_rope expects rank 3 or 4",
        ));
    };
    let half = (d_r / 2).min(d / 2);
    let mut v = x.to_f32_vec(ctx)?;
    for bi in 0..b {
        for hi in 0..h {
            for ti in 0..s {
                let off = (((bi * h + hi) * s) + ti) * d;
                for p in 0..half {
                    let freq = 1.0f32 / theta.powf((2 * p) as f32 / (2 * half) as f32);
                    let ang = (ti as f32) * freq;
                    let (sa, ca) = ang.sin_cos();
                    let x0 = v[off + 2 * p];
                    let x1 = v[off + 2 * p + 1];
                    v[off + 2 * p] = x0 * ca - x1 * sa;
                    v[off + 2 * p + 1] = x0 * sa + x1 * ca;
                }
            }
        }
    }
    let shape_i64: Vec<i64> = dims.iter().map(|&u| u as i64).collect();
    DenseTensor::from_f32_slice(ctx, &shape_i64, &v)
}

// ============================================================================
// 3. `SparseAttentionBlock` (`Module + PortModule + SequenceMixer`)
// ============================================================================

/// Unified Sparse & Compressed Attention module covering `MSA2`, `DSA`, `CSA`, `HCA`, `QSA`, and
/// `GatedMla`, with pluggable [`KvSequenceCompressor`] and 2-Layer Lookahead port wiring.
pub struct SparseAttentionBlock {
    pub cfg: SparseAttentionConfig,
    pub lookahead_norm: RmsNorm,
    pub q_proj: Linear,
    pub kv_shared_proj: Linear,
    pub q_idx_proj: Linear,
    pub k_idx_proj: Linear,
    pub o_proj: Linear,
    pub o_gate_proj: Option<Linear>,
    pub compressor: Arc<dyn KvSequenceCompressor>,
}

impl SparseAttentionBlock {
    pub fn new(
        ctx: &ComputeContext,
        cfg: SparseAttentionConfig,
        compressor: Option<Arc<dyn KvSequenceCompressor>>,
        seed: u64,
    ) -> ComputeResult<Self> {
        if cfg.d_model == 0
            || cfg.num_q_heads == 0
            || cfg.rotary_dim >= cfg.head_dim
            || cfg.num_indexer_heads == 0
            || cfg.indexer_dim == 0
            || cfg.block_tokens == 0
            || cfg.top_k_blocks == 0
        {
            return Err(ComputeError::InvalidArgument(
                "SparseAttentionBlock invalid configuration dimensions",
            ));
        }
        let d_v = cfg.value_dim();
        let mut rng = SplitMix64::new(seed);
        let lookahead_norm = RmsNorm::new(ctx, cfg.d_model, 1e-6)?;
        let q_proj = Linear::new(ctx, cfg.d_model, cfg.num_q_heads * cfg.head_dim, &mut rng)?;
        let kv_shared_proj = Linear::new(ctx, cfg.d_model, cfg.head_dim, &mut rng)?;
        let q_idx_proj = Linear::new(
            ctx,
            cfg.d_model,
            cfg.num_indexer_heads * cfg.indexer_dim,
            &mut rng,
        )?;
        let k_idx_proj = Linear::new(ctx, cfg.d_model, cfg.indexer_dim, &mut rng)?;
        let o_proj = Linear::new(ctx, cfg.num_q_heads * d_v, cfg.d_model, &mut rng)?;
        let o_gate_proj = if cfg.use_output_gate || cfg.variant == SparseAttentionVariant::GatedMla {
            Some(Linear::new(ctx, cfg.d_model, cfg.d_model, &mut rng)?)
        } else {
            None
        };

        let compressor: Arc<dyn KvSequenceCompressor> = match compressor {
            Some(c) => c,
            None => match cfg.variant {
                SparseAttentionVariant::Msa2 => {
                    Arc::new(SoftmaxPoolCompressor::new(ctx, 4.min(cfg.block_tokens), cfg.indexer_dim, seed ^ 0x77)?)
                }
                SparseAttentionVariant::Dsa => Arc::new(IdentityCompressor),
                SparseAttentionVariant::Csa => {
                    Arc::new(FpsL2KMeansCompressor::new(cfg.block_tokens, (cfg.block_tokens / 4).max(1), 4)?)
                }
                SparseAttentionVariant::Hca => {
                    Arc::new(HeavyKvCompressor::new(4.min(cfg.block_tokens), 0.25)?)
                }
                SparseAttentionVariant::Qsa => {
                    Arc::new(AvgPoolCompressor::new(4.min(cfg.block_tokens))?)
                }
                SparseAttentionVariant::GatedMla => Arc::new(IdentityCompressor),
            },
        };

        Ok(Self {
            cfg,
            lookahead_norm,
            q_proj,
            kv_shared_proj,
            q_idx_proj,
            k_idx_proj,
            o_proj,
            o_gate_proj,
            compressor,
        })
    }

    /// Computes `(q_idx[B, H_I, S, d_I], k_comp[B, S_c, d_I], block_scores, topk_blocks)` from
    /// either the current hidden state or a 2-layer lookahead state $x'_{n-2}$ (MSA2 Sec 4.1).
    pub fn compute_indexer_topk(
        &self,
        ctx: &ComputeContext,
        indexer_input: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
        let b = indexer_input.dims()[0];
        let s = indexer_input.dims()[1];
        let normed = self.lookahead_norm.forward_infer_with_overlay(
            ctx,
            indexer_input,
            &join_param_path(prefix, "lookahead_norm"),
            overlay,
        )?;
        let q_raw = self.q_idx_proj.forward_infer_with_overlay(
            ctx,
            &normed,
            &join_param_path(prefix, "q_idx_proj"),
            overlay,
        )?;
        let q_4d = q_raw.reshape(&[
            b as i64,
            s as i64,
            self.cfg.num_indexer_heads as i64,
            self.cfg.indexer_dim as i64,
        ])?;
        let q_bhsd = transpose_12(ctx, &q_4d)?;
        let q_rope = apply_partial_rope(ctx, &q_bhsd, self.cfg.indexer_dim, self.cfg.rope_theta)?;

        let k_raw = self.k_idx_proj.forward_infer_with_overlay(
            ctx,
            &normed,
            &join_param_path(prefix, "k_idx_proj"),
            overlay,
        )?;
        let k_rope = apply_partial_rope(ctx, &k_raw, self.cfg.indexer_dim, self.cfg.rope_theta)?;
        let k_comp = self.compressor.compress_keys(ctx, &k_rope)?;

        let (scores, topk) = msa2_exp_free_block_score_topk(
            ctx,
            &q_rope,
            &k_comp,
            self.cfg.block_tokens,
            self.compressor.compression_ratio(),
            self.cfg.top_k_blocks,
        )?;
        Ok((q_rope, k_comp, scores, topk))
    }

    /// Executes full forward returning `(output[B, S, D], topk_blocks[B, S, K], optional_kl_loss)`.
    pub fn forward_detailed(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        lookahead_hidden: Option<&DenseTensor>,
        precomputed_topk: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(DenseTensor, DenseTensor, Option<f32>)> {
        if x.rank() != 3 || x.dims()[2] != self.cfg.d_model {
            return Err(ComputeError::InvalidArgument(
                "SparseAttentionBlock expects x[B, S, d_model]",
            ));
        }
        let (b, s) = (x.dims()[0], x.dims()[1]);
        let d_v = self.cfg.value_dim();

        // 1. Main branch projections: Q[B, H_q, S, d_h] and Shared-KV c[B, S, d_h] = [R c^R; c^N].
        let q_flat = self.q_proj.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "q_proj"),
            overlay,
        )?;
        let q_4d = q_flat.reshape(&[
            b as i64,
            s as i64,
            self.cfg.num_q_heads as i64,
            self.cfg.head_dim as i64,
        ])?;
        let q_bhsd = transpose_12(ctx, &q_4d)?;
        let q_rope = apply_partial_rope(ctx, &q_bhsd, self.cfg.rotary_dim, self.cfg.rope_theta)?;

        let kv_raw = self.kv_shared_proj.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "kv_shared_proj"),
            overlay,
        )?;
        // Rotary-Free Value invariant: RoPE is applied ONLY to [0..rotary_dim]; suffix [rotary_dim..head_dim] is untouched!
        let kv_shared = apply_partial_rope(ctx, &kv_raw, self.cfg.rotary_dim, self.cfg.rope_theta)?;

        // 2. Indexer / 2-Layer Lookahead / Precomputed Top-K resolution.
        let (topk, kl_loss) = if let Some(tk) = precomputed_topk {
            (tk.clone(), None)
        } else {
            let idx_in = lookahead_hidden.unwrap_or(x);
            let (q_idx, k_comp, _scores, tk) =
                self.compute_indexer_topk(ctx, idx_in, prefix, overlay)?;
            let kl = if self.cfg.emit_kl_loss {
                let win_c = self.compressor.compression_ratio();
                let (l_distill, l_head) = msa2_shared_lse_window_kl_loss(
                    ctx,
                    &q_rope,
                    &kv_shared,
                    &q_idx,
                    &k_comp,
                    &tk,
                    self.cfg.block_tokens,
                    win_c,
                )?;
                Some(l_distill + l_head)
            } else {
                None
            };
            (tk, kl)
        };

        // 3. Shared-KV Sparse MQA Forward (`out[B, H_q, S, d_v]`).
        let (attn_out, _lse) = msa2_shared_kv_sparse_attn_fwd(
            ctx,
            &q_rope,
            &kv_shared,
            &topk,
            self.cfg.rotary_dim,
            self.cfg.block_tokens,
        )?;

        let out_bshd = transpose_12(ctx, &attn_out)?;
        let out_flat = out_bshd.reshape(&[b as i64, s as i64, (self.cfg.num_q_heads * d_v) as i64])?;
        let mut proj = self.o_proj.forward_infer_with_overlay(
            ctx,
            &out_flat,
            &join_param_path(prefix, "o_proj"),
            overlay,
        )?;

        // Optional Kimi K3 GatedMla SiLU output gate.
        if let Some(ref gate_lin) = self.o_gate_proj {
            let g_raw = gate_lin.forward_infer_with_overlay(
                ctx,
                x,
                &join_param_path(prefix, "o_gate_proj"),
                overlay,
            )?;
            let g = activation(ctx, &g_raw, ActivationOp::Silu)?;
            proj = binary_broadcast(ctx, &proj, &g, BinaryBroadcastOp::Mul)?;
        }

        // Residual connection when invoked directly as a standalone block? No — caller (or Connections SPI)
        // applies residual mixing, matching `UniversalAttention` and `LinearAttention`.
        let _ = add;
        Ok((proj, topk, kl_loss))
    }
}

impl Module for SparseAttentionBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut out = Vec::new();
        out.extend(self.lookahead_norm.param_refs());
        out.extend(self.q_proj.param_refs());
        out.extend(self.kv_shared_proj.param_refs());
        out.extend(self.q_idx_proj.param_refs());
        out.extend(self.k_idx_proj.param_refs());
        out.extend(self.o_proj.param_refs());
        if let Some(ref g) = self.o_gate_proj {
            out.extend(g.param_refs());
        }
        out
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut out = Vec::new();
        out.extend(self.lookahead_norm.param_muts());
        out.extend(self.q_proj.param_muts());
        out.extend(self.kv_shared_proj.param_muts());
        out.extend(self.q_idx_proj.param_muts());
        out.extend(self.k_idx_proj.param_muts());
        out.extend(self.o_proj.param_muts());
        if let Some(ref mut g) = self.o_gate_proj {
            out.extend(g.param_muts());
        }
        out
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut out = Vec::new();
        out.extend(
            self.lookahead_norm
                .named_parameters(&join_param_path(prefix, "lookahead_norm")),
        );
        out.extend(
            self.q_proj
                .named_parameters(&join_param_path(prefix, "q_proj")),
        );
        out.extend(
            self.kv_shared_proj
                .named_parameters(&join_param_path(prefix, "kv_shared_proj")),
        );
        out.extend(
            self.q_idx_proj
                .named_parameters(&join_param_path(prefix, "q_idx_proj")),
        );
        out.extend(
            self.k_idx_proj
                .named_parameters(&join_param_path(prefix, "k_idx_proj")),
        );
        out.extend(
            self.o_proj
                .named_parameters(&join_param_path(prefix, "o_proj")),
        );
        if let Some(ref g) = self.o_gate_proj {
            out.extend(g.named_parameters(&join_param_path(prefix, "o_gate_proj")));
        }
        out
    }
}

impl PortModule for SparseAttentionBlock {
    fn input_ports(&self) -> &[&'static str] {
        &[
            TensorPacket::PORT_INPUT,
            PORT_LOOKAHEAD_HIDDEN,
            PORT_PRECOMPUTED_TOPK,
        ]
    }

    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT, PORT_SELECTED_TOPK, PORT_AUX_KL_LOSS]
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
            .get(TensorPacket::PORT_INPUT)
            .or_else(|| inputs.get(TensorPacket::PORT_HIDDEN))
            .or_else(|| inputs.get("x"))
            .ok_or(ComputeError::InvalidArgument(
                "SparseAttentionBlock requires port 'input', 'hidden', or 'x'",
            ))?;
        let lookahead = inputs.get(PORT_LOOKAHEAD_HIDDEN);
        let precomputed = inputs.get(PORT_PRECOMPUTED_TOPK);
        let (out, topk, kl_opt) =
            self.forward_detailed(ctx, x, lookahead, precomputed, prefix, overlay)?;
        let mut pkt = TensorPacket::single(TensorPacket::PORT_OUTPUT, out);
        pkt.insert(PORT_SELECTED_TOPK, topk);
        if let Some(kl) = kl_opt {
            let kl_t = DenseTensor::from_f32_slice(ctx, &[1], &[kl])?;
            pkt.insert(PORT_AUX_KL_LOSS, kl_t);
        }
        Ok(pkt)
    }
}

impl SequenceMixer for SparseAttentionBlock {
    fn mixer_kind(&self) -> SequenceMixerKind {
        match self.cfg.variant {
            SparseAttentionVariant::Msa2 => SequenceMixerKind::Custom("msa2"),
            SparseAttentionVariant::Dsa => SequenceMixerKind::Custom("dsa"),
            SparseAttentionVariant::Csa => SequenceMixerKind::Custom("csa"),
            SparseAttentionVariant::Hca => SequenceMixerKind::Custom("hca"),
            SparseAttentionVariant::Qsa => SequenceMixerKind::Custom("qsa"),
            SparseAttentionVariant::GatedMla => SequenceMixerKind::Custom("gated_mla"),
        }
    }

    fn d_model(&self) -> usize {
        self.cfg.d_model
    }

    fn is_recurrent_o1(&self) -> bool {
        false
    }

    fn recurrent_state_shape(&self) -> Option<[usize; 3]> {
        None
    }

    fn forward_sequence_with_state(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        _prev_state: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(TensorPacket, Option<DenseTensor>)> {
        let pkt = self.forward_ports_with_overlay(ctx, inputs, prefix, overlay)?;
        Ok((pkt, None))
    }
}

/// Convenience helper invoking `SparseAttentionBlock` with a no-op overlay.
pub fn sparse_attn_forward(
    ctx: &ComputeContext,
    block: &SparseAttentionBlock,
    x: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let (out, _, _) = block.forward_detailed(ctx, x, None, None, "sparse_attn", &NoopParamOverlay)?;
    Ok(out)
}
