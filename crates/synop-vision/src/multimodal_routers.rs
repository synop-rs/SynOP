//! L3 Multimodal Vision & Video Building Blocks:
//! - [`VisualResolutionRouter`] (InternVL3.5 ViR): adaptive 2×2 patch complexity router keeping
//!   top-`high_res_ratio` high-detail regions at full 1× resolution and compressing smooth
//!   background regions to 1 mean-pooled token.
//! - [`HierarchicalVideoCompressor`] (InternVideo 2.5 / 3 HiCo): multi-tier spatiotemporal video
//!   token compressor preserving keyframes at higher spatial granularity while pooling
//!   inter-keyframe clips across `(temporal_stride, spatial_stride)`.
//! - [`Vjepa3dPredictorBlock`] (Meta V-JEPA 2 / V-JEPA 2-AC): action-conditioned spatiotemporal
//!   latent predictor with 3D-RoPE (`partial_mrope`), self-attention, SwiGLU FFN, and multi-step
//!   autoregressive latent rollout (`rollout_latent_plan`) for zero-shot goal-conditioned MPC.

use synop_compute::{
    activation, add, binary_broadcast, i32_tensor_from_slice, partial_mrope, sdpa, slice_dim,
    swiglu, transpose_12, ActivationOp, BinaryBroadcastOp, ComputeContext, ComputeError,
    ComputeResult, DenseTensor,
};
use synop_dtype::ScalarDType;
use synop_nn::layers::{Linear, RmsNorm, SplitMix64};
use synop_nn::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

#[inline]
fn require_dense_f32(t: &DenseTensor, msg: &'static str) -> ComputeResult<()> {
    if !t.is_dense() || t.dtype() != ScalarDType::F32 {
        return Err(ComputeError::InvalidArgument(msg));
    }
    Ok(())
}

// ============================================================================
// 1. VisualResolutionRouter (ViR — InternVL3.5)
// ============================================================================

/// Output of [`VisualResolutionRouter::forward_route`] (InternVL3.5 ViR).
pub struct VisualRoutingOutput {
    /// Routed visual tokens `[B, S_routed, D]`.
    pub tokens: DenseTensor,
    /// Flattened per-group routing decisions of length `B * G_h * G_w`
    /// (`true` => kept at full `merge_stride × merge_stride` resolution; `false` => 1 mean-pooled token).
    pub group_high_res_flags: Vec<bool>,
    /// Unrouted input patch count per sample (`H * W`).
    pub raw_token_count: usize,
    /// Routed output token count per sample (`S_routed`).
    pub routed_token_count: usize,
    /// Token compression ratio (`raw_token_count / routed_token_count`).
    pub compression_ratio: f32,
}

/// InternVL3.5 Visual Resolution Router (ViR).
///
/// Partitions a 4D visual patch grid `[B, H, W, D]` into `merge_stride × merge_stride`
/// spatial groups (default 2×2, edge-replicated if `H` or `W` is not divisible by `merge_stride`),
/// scores each group via a learned linear router gate plus local spatial variance, keeps the
/// top-`high_res_ratio` most complex groups at full 1× resolution (`merge_stride²` tokens), and
/// compresses the remaining smooth background groups into 1 mean-pooled token each.
pub struct VisualResolutionRouter {
    pub d_model: usize,
    pub merge_stride: usize,
    pub high_res_ratio: f32,
    pub variance_weight: f32,
    pub router_gate: Linear,
}

impl VisualResolutionRouter {
    /// Constructs a standard 2×2 ViR router (`merge_stride = 2`, `variance_weight = 1.0`).
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        high_res_ratio: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Self::new_with_config(ctx, d_model, 2, high_res_ratio, 1.0, rng)
    }

    /// Constructs a configurable ViR router.
    pub fn new_with_config(
        ctx: &ComputeContext,
        d_model: usize,
        merge_stride: usize,
        high_res_ratio: f32,
        variance_weight: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0 {
            return Err(ComputeError::InvalidArgument(
                "VisualResolutionRouter: d_model must be > 0",
            ));
        }
        if merge_stride < 2 {
            return Err(ComputeError::InvalidArgument(
                "VisualResolutionRouter: merge_stride must be >= 2",
            ));
        }
        if !high_res_ratio.is_finite() || !(0.0..=1.0).contains(&high_res_ratio) {
            return Err(ComputeError::InvalidArgument(
                "VisualResolutionRouter: high_res_ratio must be finite and in [0.0, 1.0]",
            ));
        }
        if !variance_weight.is_finite() || variance_weight < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "VisualResolutionRouter: variance_weight must be finite and >= 0.0",
            ));
        }
        Ok(Self {
            d_model,
            merge_stride,
            high_res_ratio,
            variance_weight,
            router_gate: Linear::new_with_bias(ctx, d_model, 1, rng)?,
        })
    }

    /// Routes `[B, H, W, D]` visual patch tokens into adaptive-resolution `[B, S_routed, D]`.
    pub fn forward_route(
        &self,
        ctx: &ComputeContext,
        patch_grid: &DenseTensor,
    ) -> ComputeResult<VisualRoutingOutput> {
        require_dense_f32(
            patch_grid,
            "VisualResolutionRouter expects dense F32 [B, H, W, D] patch grid",
        )?;
        if patch_grid.rank() != 4 {
            return Err(ComputeError::InvalidArgument(
                "VisualResolutionRouter expects 4D [B, H, W, D] patch grid",
            ));
        }
        let dims = patch_grid.dims();
        let (batch, h, w, d) = (dims[0], dims[1], dims[2], dims[3]);
        if batch == 0 || h == 0 || w == 0 || d != self.d_model {
            return Err(ComputeError::InvalidArgument(
                "VisualResolutionRouter: invalid [B, H, W, D] dimensions or d_model mismatch",
            ));
        }

        let host = patch_grid.to_f32_vec(ctx)?;
        if !host.iter().all(|v| v.is_finite()) {
            return Err(ComputeError::InvalidArgument(
                "VisualResolutionRouter: input contains non-finite values",
            ));
        }

        let s = self.merge_stride;
        let g_area = s * s;
        let gh = h.div_ceil(s);
        let gw = w.div_ceil(s);
        let n_groups = gh * gw;
        let k_high = ((n_groups as f32) * self.high_res_ratio)
            .round()
            .clamp(0.0, n_groups as f32) as usize;
        let s_routed = k_high * g_area + (n_groups - k_high);

        // 1. Compute per-group mean embeddings and local spatial variance across [B, G_h, G_w].
        let mut group_means = vec![0.0f32; batch * n_groups * d];
        let mut group_vars = vec![0.0f32; batch * n_groups];
        let inv_area = 1.0f64 / (g_area as f64);
        let inv_area_d = 1.0f64 / ((g_area * d) as f64);

        for bi in 0..batch {
            let b_base = bi * h * w * d;
            for gy in 0..gh {
                for gx in 0..gw {
                    let g_idx = bi * n_groups + gy * gw + gx;
                    let mu_off = g_idx * d;
                    let mut sum_d = vec![0.0f64; d];
                    for dy in 0..s {
                        let py = (gy * s + dy).min(h - 1);
                        for dx in 0..s {
                            let px = (gx * s + dx).min(w - 1);
                            let p_off = b_base + (py * w + px) * d;
                            for c in 0..d {
                                sum_d[c] += host[p_off + c] as f64;
                            }
                        }
                    }
                    for c in 0..d {
                        group_means[mu_off + c] = (sum_d[c] * inv_area) as f32;
                    }

                    let mut var_acc = 0.0f64;
                    for dy in 0..s {
                        let py = (gy * s + dy).min(h - 1);
                        for dx in 0..s {
                            let px = (gx * s + dx).min(w - 1);
                            let p_off = b_base + (py * w + px) * d;
                            for c in 0..d {
                                let diff = (host[p_off + c] as f64) - (group_means[mu_off + c] as f64);
                                var_acc += diff * diff;
                            }
                        }
                    }
                    group_vars[g_idx] = (var_acc * inv_area_d) as f32;
                }
            }
        }

        // 2. Evaluate learned linear router gate over all group means in one batched GEMM.
        let means_t =
            DenseTensor::from_f32_slice(ctx, &[(batch * n_groups) as i64, d as i64], &group_means)?;
        let gate_logits = self.router_gate.forward_infer(ctx, &means_t)?.to_f32_vec(ctx)?;
        if !gate_logits.iter().all(|v| v.is_finite()) {
            return Err(ComputeError::InvalidArgument(
                "VisualResolutionRouter: non-finite router gate logits",
            ));
        }

        // 3. Select top-k_high groups per batch item and pack routed tokens in spatial order.
        let mut group_high_res_flags = vec![false; batch * n_groups];
        let mut routed = Vec::with_capacity(batch * s_routed * d);
        let mut order: Vec<(usize, f32)> = Vec::with_capacity(n_groups);

        for bi in 0..batch {
            order.clear();
            let g_base = bi * n_groups;
            for g in 0..n_groups {
                let score = gate_logits[g_base + g] + self.variance_weight * group_vars[g_base + g];
                order.push((g, score));
            }
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(g, _) in order.iter().take(k_high) {
                group_high_res_flags[g_base + g] = true;
            }

            let b_base = bi * h * w * d;
            for gy in 0..gh {
                for gx in 0..gw {
                    let g = gy * gw + gx;
                    if group_high_res_flags[g_base + g] {
                        for dy in 0..s {
                            let py = (gy * s + dy).min(h - 1);
                            for dx in 0..s {
                                let px = (gx * s + dx).min(w - 1);
                                let p_off = b_base + (py * w + px) * d;
                                routed.extend_from_slice(&host[p_off..p_off + d]);
                            }
                        }
                    } else {
                        let mu_off = (g_base + g) * d;
                        routed.extend_from_slice(&group_means[mu_off..mu_off + d]);
                    }
                }
            }
        }

        let tokens = DenseTensor::from_f32_slice(
            ctx,
            &[batch as i64, s_routed as i64, d as i64],
            &routed,
        )?;
        let raw_token_count = h * w;
        let routed_token_count = s_routed;
        let compression_ratio = raw_token_count as f32 / routed_token_count as f32;

        Ok(VisualRoutingOutput {
            tokens,
            group_high_res_flags,
            raw_token_count,
            routed_token_count,
            compression_ratio,
        })
    }
}

impl Module for VisualResolutionRouter {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        self.router_gate.param_refs()
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        self.router_gate.param_muts()
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        self.router_gate
            .named_parameters(&join_param_path(prefix, "router_gate"))
    }
}

// ============================================================================
// 2. HierarchicalVideoCompressor (HiCo — InternVideo 2.5 / 3)
// ============================================================================

/// Spatiotemporal compression statistics returned by [`HierarchicalVideoCompressor`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HiCoCompressionStats {
    /// Original unpooled video patch count per sample (`T * H * W`).
    pub raw_tokens: usize,
    /// Compressed output token count per sample (`S_compressed`).
    pub compressed_tokens: usize,
    /// Number of tokens originating from high-resolution keyframes.
    pub keyframe_tokens: usize,
    /// Number of tokens originating from spatiotemporally pooled non-keyframe segments.
    pub non_keyframe_tokens: usize,
    /// Number of keyframes kept across `T`.
    pub keyframe_count: usize,
    /// Effective spatiotemporal compression ratio (`raw_tokens / compressed_tokens`).
    pub compression_ratio: f32,
}

/// InternVideo 2.5 / 3 Hierarchical Video Token Compressor (HiCo).
///
/// Compresses a 5D video patch grid `[B, T, H, W, D]` in chronological order using two
/// spatiotemporal granularity tiers:
/// - **Keyframe tier** (`t % temporal_keyframe_stride == 0`): spatially pooled with
///   `keyframe_spatial_stride` (default 1 or finer than `spatial_stride`).
/// - **Context tier** (inter-keyframe segments): pooled temporally by `temporal_stride` and
///   spatially by `spatial_stride × spatial_stride`.
///
/// Each tier adds a learned tier embedding (`keyframe_tier_emb` / `context_tier_emb`) before
/// applying a shared `RmsNorm` + residual linear projection.
pub struct HierarchicalVideoCompressor {
    pub d_model: usize,
    pub temporal_keyframe_stride: usize,
    pub keyframe_spatial_stride: usize,
    pub temporal_stride: usize,
    pub spatial_stride: usize,
    pub keyframe_tier_emb: DenseTensor,
    pub context_tier_emb: DenseTensor,
    pub out_norm: RmsNorm,
    pub out_proj: Linear,
}

impl HierarchicalVideoCompressor {
    /// Constructs a [`HierarchicalVideoCompressor`] keeping keyframes at full spatial resolution
    /// (`keyframe_spatial_stride = 1`) and pooling non-keyframes across `(temporal_stride, spatial_stride)`.
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        temporal_keyframe_stride: usize,
        temporal_stride: usize,
        spatial_stride: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Self::new_with_keyframe_stride(
            ctx,
            d_model,
            temporal_keyframe_stride,
            1,
            temporal_stride,
            spatial_stride,
            rng,
        )
    }

    /// Constructs a [`HierarchicalVideoCompressor`] with explicit `keyframe_spatial_stride`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_keyframe_stride(
        ctx: &ComputeContext,
        d_model: usize,
        temporal_keyframe_stride: usize,
        keyframe_spatial_stride: usize,
        temporal_stride: usize,
        spatial_stride: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0 {
            return Err(ComputeError::InvalidArgument(
                "HierarchicalVideoCompressor: d_model must be > 0",
            ));
        }
        if temporal_keyframe_stride == 0
            || keyframe_spatial_stride == 0
            || temporal_stride == 0
            || spatial_stride == 0
        {
            return Err(ComputeError::InvalidArgument(
                "HierarchicalVideoCompressor: all strides must be >= 1",
            ));
        }
        let kf_init = rng.normal_vec(d_model, 0.02);
        let ctx_init = rng.normal_vec(d_model, 0.02);
        Ok(Self {
            d_model,
            temporal_keyframe_stride,
            keyframe_spatial_stride,
            temporal_stride,
            spatial_stride,
            keyframe_tier_emb: DenseTensor::from_f32_slice(ctx, &[d_model as i64], &kf_init)?,
            context_tier_emb: DenseTensor::from_f32_slice(ctx, &[d_model as i64], &ctx_init)?,
            out_norm: RmsNorm::new(ctx, d_model, 1e-6)?,
            out_proj: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
        })
    }

    /// Compresses 5D `[B, T, H, W, D]` video patches into `[B, S_compressed, D]` + [`HiCoCompressionStats`].
    pub fn forward_compress(
        &self,
        ctx: &ComputeContext,
        video_grid: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, HiCoCompressionStats)> {
        require_dense_f32(
            video_grid,
            "HierarchicalVideoCompressor expects dense F32 [B, T, H, W, D] video grid",
        )?;
        if video_grid.rank() != 5 {
            return Err(ComputeError::InvalidArgument(
                "HierarchicalVideoCompressor expects 5D [B, T, H, W, D] video grid",
            ));
        }
        let dims = video_grid.dims();
        let (batch, t_len, h, w, d) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        if batch == 0 || t_len == 0 || h == 0 || w == 0 || d != self.d_model {
            return Err(ComputeError::InvalidArgument(
                "HierarchicalVideoCompressor: invalid [B, T, H, W, D] dimensions or d_model mismatch",
            ));
        }

        let host = video_grid.to_f32_vec(ctx)?;
        if !host.iter().all(|v| v.is_finite()) {
            return Err(ComputeError::InvalidArgument(
                "HierarchicalVideoCompressor: input contains non-finite values",
            ));
        }
        let kf_emb = self.keyframe_tier_emb.to_f32_vec(ctx)?;
        let ctx_emb = self.context_tier_emb.to_f32_vec(ctx)?;

        let kf_h = h.div_ceil(self.keyframe_spatial_stride);
        let kf_w = w.div_ceil(self.keyframe_spatial_stride);
        let nk_h = h.div_ceil(self.spatial_stride);
        let nk_w = w.div_ceil(self.spatial_stride);

        // Build chronological tier plan: (t_start, t_end, is_keyframe).
        let mut segments: Vec<(usize, usize, bool)> = Vec::new();
        let mut t = 0usize;
        while t < t_len {
            if t % self.temporal_keyframe_stride == 0 {
                segments.push((t, t + 1, true));
                t += 1;
            } else {
                let next_kf = ((t / self.temporal_keyframe_stride) + 1)
                    * self.temporal_keyframe_stride;
                let seg_end = next_kf.min(t_len);
                let mut cur = t;
                while cur < seg_end {
                    let bin_end = (cur + self.temporal_stride).min(seg_end);
                    segments.push((cur, bin_end, false));
                    cur = bin_end;
                }
                t = seg_end;
            }
        }

        let mut keyframe_count = 0usize;
        let mut keyframe_tokens = 0usize;
        let mut non_keyframe_tokens = 0usize;
        for &(_, _, is_kf) in &segments {
            if is_kf {
                keyframe_count += 1;
                keyframe_tokens += kf_h * kf_w;
            } else {
                non_keyframe_tokens += nk_h * nk_w;
            }
        }
        let s_compressed = keyframe_tokens + non_keyframe_tokens;
        let mut pooled = vec![0.0f32; batch * s_compressed * d];

        let frame_stride = h * w * d;
        let batch_stride = t_len * frame_stride;

        for bi in 0..batch {
            let b_off = bi * batch_stride;
            let mut out_tok = bi * s_compressed;

            for &(t_start, t_end, is_kf) in &segments {
                let (s_stride, out_h, out_w, tier_emb) = if is_kf {
                    (self.keyframe_spatial_stride, kf_h, kf_w, &kf_emb)
                } else {
                    (self.spatial_stride, nk_h, nk_w, &ctx_emb)
                };

                for gy in 0..out_h {
                    let y0 = gy * s_stride;
                    let y1 = (y0 + s_stride).min(h);
                    for gx in 0..out_w {
                        let x0 = gx * s_stride;
                        let x1 = (x0 + s_stride).min(w);
                        let count = ((t_end - t_start) * (y1 - y0) * (x1 - x0)) as f64;
                        let inv_count = 1.0f64 / count;

                        let dst = &mut pooled[out_tok * d..(out_tok + 1) * d];
                        let mut acc = vec![0.0f64; d];
                        for ti in t_start..t_end {
                            let t_off = b_off + ti * frame_stride;
                            for py in y0..y1 {
                                for px in x0..x1 {
                                    let p_off = t_off + (py * w + px) * d;
                                    for c in 0..d {
                                        acc[c] += host[p_off + c] as f64;
                                    }
                                }
                            }
                        }
                        for c in 0..d {
                            dst[c] = (acc[c] * inv_count) as f32 + tier_emb[c];
                        }
                        out_tok += 1;
                    }
                }
            }
        }

        let pooled_t = DenseTensor::from_f32_slice(
            ctx,
            &[(batch * s_compressed) as i64, d as i64],
            &pooled,
        )?;
        let normed = self.out_norm.forward_infer(ctx, &pooled_t)?;
        let proj = self.out_proj.forward_infer(ctx, &normed)?;
        let out_2d = add(ctx, &pooled_t, &proj)?;
        let out_3d = out_2d.reshape(&[batch as i64, s_compressed as i64, d as i64])?;

        let raw_tokens = t_len * h * w;
        let stats = HiCoCompressionStats {
            raw_tokens,
            compressed_tokens: s_compressed,
            keyframe_tokens,
            non_keyframe_tokens,
            keyframe_count,
            compression_ratio: raw_tokens as f32 / s_compressed as f32,
        };
        Ok((out_3d, stats))
    }
}

impl Module for HierarchicalVideoCompressor {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = vec![&self.keyframe_tier_emb, &self.context_tier_emb];
        p.extend(self.out_norm.param_refs());
        p.extend(self.out_proj.param_refs());
        p
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = vec![&mut self.keyframe_tier_emb, &mut self.context_tier_emb];
        p.extend(self.out_norm.param_muts());
        p.extend(self.out_proj.param_muts());
        p
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = vec![
            (
                join_param_path(prefix, "keyframe_tier_emb"),
                &self.keyframe_tier_emb,
            ),
            (
                join_param_path(prefix, "context_tier_emb"),
                &self.context_tier_emb,
            ),
        ];
        p.extend(
            self.out_norm
                .named_parameters(&join_param_path(prefix, "out_norm")),
        );
        p.extend(
            self.out_proj
                .named_parameters(&join_param_path(prefix, "out_proj")),
        );
        p
    }
}

// ============================================================================
// 3. Vjepa3dPredictorBlock (Meta V-JEPA 2 / V-JEPA 2-AC)
// ============================================================================

/// Action-Conditioned Spatiotemporal Latent Predictor Block (Meta V-JEPA 2 / V-JEPA 2-AC).
///
/// Conditions context latent tokens `[B, T_ctx, D]` on a continuous robot/camera action vector
/// `[B, action_dim]` via `action_proj` -> SiLU -> `action_gate`, applies 3D-RoPE (`partial_mrope`),
/// multi-head self-attention (`sdpa`), and SwiGLU FFN (`swiglu`) to predict the future latent state
/// `[B, T_ctx, D]`. Supports multi-step autoregressive rollout ([`Self::rollout_latent_plan`]) for
/// zero-shot goal-conditioned MPC planning.
pub struct Vjepa3dPredictorBlock {
    pub d_model: usize,
    pub action_dim: usize,
    pub num_heads: usize,
    pub d_ff: usize,
    pub rope_theta: f32,
    pub causal: bool,
    pub action_proj: Linear,
    pub action_gate: Linear,
    pub norm1: RmsNorm,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub norm2: RmsNorm,
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl Vjepa3dPredictorBlock {
    /// Creates a causal action-conditioned V-JEPA 2-AC 3D predictor block (`rope_theta = 10000.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        action_dim: usize,
        num_heads: usize,
        d_ff: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Self::new_with_config(ctx, d_model, action_dim, num_heads, d_ff, 10_000.0, true, rng)
    }

    /// Creates a V-JEPA 2-AC 3D predictor block with explicit RoPE base and causality flag.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_config(
        ctx: &ComputeContext,
        d_model: usize,
        action_dim: usize,
        num_heads: usize,
        d_ff: usize,
        rope_theta: f32,
        causal: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0 || action_dim == 0 || num_heads == 0 || d_ff == 0 {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock: d_model, action_dim, num_heads, d_ff must be > 0",
            ));
        }
        if d_model % num_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock: d_model must be divisible by num_heads",
            ));
        }
        let head_dim = d_model / num_heads;
        if head_dim % 2 != 0 {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock: head_dim must be even for 3D-RoPE",
            ));
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock: rope_theta must be finite and > 0",
            ));
        }

        Ok(Self {
            d_model,
            action_dim,
            num_heads,
            d_ff,
            rope_theta,
            causal,
            action_proj: Linear::new_with_bias(ctx, action_dim, d_model, rng)?,
            action_gate: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            norm1: RmsNorm::new(ctx, d_model, 1e-6)?,
            q_proj: Linear::new(ctx, d_model, d_model, rng)?,
            k_proj: Linear::new(ctx, d_model, d_model, rng)?,
            v_proj: Linear::new(ctx, d_model, d_model, rng)?,
            o_proj: Linear::new(ctx, d_model, d_model, rng)?,
            norm2: RmsNorm::new(ctx, d_model, 1e-6)?,
            gate_proj: Linear::new(ctx, d_model, d_ff, rng)?,
            up_proj: Linear::new(ctx, d_model, d_ff, rng)?,
            down_proj: Linear::new(ctx, d_ff, d_model, rng)?,
        })
    }

    fn build_pos_thw(
        ctx: &ComputeContext,
        batch: usize,
        seq_len: usize,
        step_offset: usize,
        grid_hw: Option<(usize, usize)>,
    ) -> ComputeResult<DenseTensor> {
        let mut pos = vec![0i32; 3 * batch * seq_len];
        let plane = batch * seq_len;
        if let Some((gh, gw)) = grid_hw {
            if gh == 0 || gw == 0 {
                return Err(ComputeError::InvalidArgument(
                    "Vjepa3dPredictorBlock: grid_hw dimensions must be > 0",
                ));
            }
            let sp = gh * gw;
            for bi in 0..batch {
                for s in 0..seq_len {
                    let t_pos = (step_offset + s / sp) as i32;
                    let rem = s % sp;
                    let h_pos = (rem / gw) as i32;
                    let w_pos = (rem % gw) as i32;
                    let idx = bi * seq_len + s;
                    pos[idx] = t_pos;
                    pos[plane + idx] = h_pos;
                    pos[2 * plane + idx] = w_pos;
                }
            }
        } else {
            for bi in 0..batch {
                for s in 0..seq_len {
                    let idx = bi * seq_len + s;
                    let t_pos = (step_offset + s) as i32;
                    pos[idx] = t_pos;
                    pos[plane + idx] = 0;
                    pos[2 * plane + idx] = 0;
                }
            }
        }
        i32_tensor_from_slice(ctx, &[3, batch as i64, seq_len as i64], &pos)
    }

    /// Predicts next spatiotemporal latent state `[B, T_ctx, D]` given context latent
    /// `[B, T_ctx, D]` and continuous action `[B, action_dim]`.
    pub fn forward_predict(
        &self,
        ctx: &ComputeContext,
        context_latent: &DenseTensor,
        action: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        self.forward_predict_at_step(ctx, context_latent, action, 0, None)
    }

    /// Predicts next latent state at explicit temporal `step_offset` and optional 2D spatial grid
    /// `(H_grid, W_grid)` for 3D-RoPE `(T, H, W)` coordinate assignment.
    pub fn forward_predict_at_step(
        &self,
        ctx: &ComputeContext,
        context_latent: &DenseTensor,
        action: &DenseTensor,
        step_offset: usize,
        grid_hw: Option<(usize, usize)>,
    ) -> ComputeResult<DenseTensor> {
        self.forward_predict_with_overlay(
            ctx,
            context_latent,
            action,
            step_offset,
            grid_hw,
            "",
            &NoopParamOverlay,
        )
    }

    /// Predicts next latent state with live Layer 3 [`ParamOverlay`] support.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_predict_with_overlay(
        &self,
        ctx: &ComputeContext,
        context_latent: &DenseTensor,
        action: &DenseTensor,
        step_offset: usize,
        grid_hw: Option<(usize, usize)>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        require_dense_f32(
            context_latent,
            "Vjepa3dPredictorBlock expects dense F32 [B, T_ctx, D] context_latent",
        )?;
        require_dense_f32(
            action,
            "Vjepa3dPredictorBlock expects dense F32 [B, action_dim] action",
        )?;
        if context_latent.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock expects 3D [B, T_ctx, D] context_latent",
            ));
        }
        if action.rank() != 2 {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock expects 2D [B, action_dim] action",
            ));
        }
        let ld = context_latent.dims();
        let ad = action.dims();
        let (batch, t_ctx, d) = (ld[0], ld[1], ld[2]);
        if batch == 0 || t_ctx == 0 || d != self.d_model {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock: invalid context_latent shape or d_model mismatch",
            ));
        }
        if ad[0] != batch || ad[1] != self.action_dim {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock: action shape must be [B, action_dim]",
            ));
        }

        // 1. Continuous action conditioning: action_proj -> SiLU -> action_gate -> broadcast add.
        let act_h = self.action_proj.forward_infer_with_overlay(
            ctx,
            action,
            &join_param_path(prefix, "action_proj"),
            overlay,
        )?;
        let act_silu = activation(ctx, &act_h, ActivationOp::Silu)?;
        let act_cond = self
            .action_gate
            .forward_infer_with_overlay(
                ctx,
                &act_silu,
                &join_param_path(prefix, "action_gate"),
                overlay,
            )?
            .reshape(&[batch as i64, 1, d as i64])?;
        let x_cond = binary_broadcast(ctx, context_latent, &act_cond, BinaryBroadcastOp::Add)?;

        // 2. Pre-Norm + Q/K/V projections + 3D-RoPE (`partial_mrope`).
        let head_dim = self.d_model / self.num_heads;
        let x2 = x_cond.reshape(&[(batch * t_ctx) as i64, d as i64])?;
        let n1 = self.norm1.forward_infer_with_overlay(
            ctx,
            &x2,
            &join_param_path(prefix, "norm1"),
            overlay,
        )?;
        let q = self.q_proj.forward_infer_with_overlay(
            ctx,
            &n1,
            &join_param_path(prefix, "q_proj"),
            overlay,
        )?;
        let k = self.k_proj.forward_infer_with_overlay(
            ctx,
            &n1,
            &join_param_path(prefix, "k_proj"),
            overlay,
        )?;
        let v = self.v_proj.forward_infer_with_overlay(
            ctx,
            &n1,
            &join_param_path(prefix, "v_proj"),
            overlay,
        )?;

        let qh = transpose_12(
            ctx,
            &q.reshape(&[
                batch as i64,
                t_ctx as i64,
                self.num_heads as i64,
                head_dim as i64,
            ])?,
        )?;
        let kh = transpose_12(
            ctx,
            &k.reshape(&[
                batch as i64,
                t_ctx as i64,
                self.num_heads as i64,
                head_dim as i64,
            ])?,
        )?;
        let vh = transpose_12(
            ctx,
            &v.reshape(&[
                batch as i64,
                t_ctx as i64,
                self.num_heads as i64,
                head_dim as i64,
            ])?,
        )?;

        let pos_thw = Self::build_pos_thw(ctx, batch, t_ctx, step_offset, grid_hw)?;
        let half = head_dim / 2;
        let hw_sec = half / 3;
        let t_sec = half - 2 * hw_sec;
        let (q_rot, k_rot) = partial_mrope(
            ctx,
            &qh,
            &kh,
            &pos_thw,
            head_dim,
            self.rope_theta,
            [t_sec, hw_sec, hw_sec],
        )?;

        // 3. Spatiotemporal self-attention + residual.
        let (attn_h, _) = sdpa(ctx, &q_rot, &k_rot, &vh, self.causal)?;
        let attn_flat = transpose_12(ctx, &attn_h)?.reshape(&[(batch * t_ctx) as i64, d as i64])?;
        let attn_out = self.o_proj.forward_infer_with_overlay(
            ctx,
            &attn_flat,
            &join_param_path(prefix, "o_proj"),
            overlay,
        )?;
        let h_mid = add(ctx, &x2, &attn_out)?;

        // 4. Pre-Norm + SwiGLU FFN + residual.
        let n2 = self.norm2.forward_infer_with_overlay(
            ctx,
            &h_mid,
            &join_param_path(prefix, "norm2"),
            overlay,
        )?;
        let gate = self.gate_proj.forward_infer_with_overlay(
            ctx,
            &n2,
            &join_param_path(prefix, "gate_proj"),
            overlay,
        )?;
        let up = self.up_proj.forward_infer_with_overlay(
            ctx,
            &n2,
            &join_param_path(prefix, "up_proj"),
            overlay,
        )?;
        let swi = swiglu(ctx, &gate, &up)?;
        let ff_out = self.down_proj.forward_infer_with_overlay(
            ctx,
            &swi,
            &join_param_path(prefix, "down_proj"),
            overlay,
        )?;
        let out = add(ctx, &h_mid, &ff_out)?;
        out.reshape(&[batch as i64, t_ctx as i64, d as i64])
    }

    /// Multi-step autoregressive latent rollout for zero-shot goal-conditioned MPC planning.
    ///
    /// - `init_latent`: `[B, T_ctx, D]` initial visual context latent
    /// - `action_seq`: `[B, H_plan, action_dim]` candidate open-loop action plan
    ///
    /// Returns a `Vec<DenseTensor>` of length `H_plan`, where entry `step` is the predicted latent
    /// state `[B, T_ctx, D]` after executing actions `0..=step`.
    pub fn rollout_latent_plan(
        &self,
        ctx: &ComputeContext,
        init_latent: &DenseTensor,
        action_seq: &DenseTensor,
    ) -> ComputeResult<Vec<DenseTensor>> {
        require_dense_f32(
            init_latent,
            "Vjepa3dPredictorBlock::rollout_latent_plan expects F32 [B, T_ctx, D] init_latent",
        )?;
        require_dense_f32(
            action_seq,
            "Vjepa3dPredictorBlock::rollout_latent_plan expects F32 [B, H_plan, action_dim] action_seq",
        )?;
        if init_latent.rank() != 3 || action_seq.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock::rollout_latent_plan expects 3D init_latent and 3D action_seq",
            ));
        }
        let ld = init_latent.dims();
        let ad = action_seq.dims();
        let (batch, h_plan, act_d) = (ad[0], ad[1], ad[2]);
        if batch == 0 || h_plan == 0 || ld[0] != batch || act_d != self.action_dim {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock::rollout_latent_plan shape mismatch",
            ));
        }

        let mut trajectory = Vec::with_capacity(h_plan);
        let mut cur_latent = init_latent.clone();
        for step in 0..h_plan {
            let act_step = slice_dim(ctx, action_seq, 1, step, step + 1)?
                .reshape(&[batch as i64, self.action_dim as i64])?;
            let next_latent =
                self.forward_predict_at_step(ctx, &cur_latent, &act_step, step, None)?;
            trajectory.push(next_latent.clone());
            cur_latent = next_latent;
        }
        Ok(trajectory)
    }

    /// Evaluates mean L1 latent distance between the terminal rolled-out latent and `goal_latent`
    /// (`[B, T_ctx, D]`), matching V-JEPA 2-AC energy-based MPC plan scoring.
    pub fn mpc_goal_l1_energy(
        &self,
        ctx: &ComputeContext,
        init_latent: &DenseTensor,
        goal_latent: &DenseTensor,
        action_seq: &DenseTensor,
    ) -> ComputeResult<f32> {
        let traj = self.rollout_latent_plan(ctx, init_latent, action_seq)?;
        let Some(final_latent) = traj.last() else {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock::mpc_goal_l1_energy received empty horizon",
            ));
        };
        if goal_latent.rank() != 3 || goal_latent.dims()[..3] != final_latent.dims()[..3] {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock::mpc_goal_l1_energy goal_latent shape mismatch",
            ));
        }
        let pred_v = final_latent.to_f32_vec(ctx)?;
        let goal_v = goal_latent.to_f32_vec(ctx)?;
        if pred_v.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "Vjepa3dPredictorBlock::mpc_goal_l1_energy empty latent",
            ));
        }
        let mut l1 = 0.0f64;
        for (&p, &g) in pred_v.iter().zip(goal_v.iter()) {
            l1 += ((p - g) as f64).abs();
        }
        Ok((l1 / pred_v.len() as f64) as f32)
    }
}

impl Module for Vjepa3dPredictorBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.action_proj.param_refs();
        p.extend(self.action_gate.param_refs());
        p.extend(self.norm1.param_refs());
        p.extend(self.q_proj.param_refs());
        p.extend(self.k_proj.param_refs());
        p.extend(self.v_proj.param_refs());
        p.extend(self.o_proj.param_refs());
        p.extend(self.norm2.param_refs());
        p.extend(self.gate_proj.param_refs());
        p.extend(self.up_proj.param_refs());
        p.extend(self.down_proj.param_refs());
        p
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.action_proj.param_muts();
        p.extend(self.action_gate.param_muts());
        p.extend(self.norm1.param_muts());
        p.extend(self.q_proj.param_muts());
        p.extend(self.k_proj.param_muts());
        p.extend(self.v_proj.param_muts());
        p.extend(self.o_proj.param_muts());
        p.extend(self.norm2.param_muts());
        p.extend(self.gate_proj.param_muts());
        p.extend(self.up_proj.param_muts());
        p.extend(self.down_proj.param_muts());
        p
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self
            .action_proj
            .named_parameters(&join_param_path(prefix, "action_proj"));
        p.extend(
            self.action_gate
                .named_parameters(&join_param_path(prefix, "action_gate")),
        );
        p.extend(
            self.norm1
                .named_parameters(&join_param_path(prefix, "norm1")),
        );
        p.extend(
            self.q_proj
                .named_parameters(&join_param_path(prefix, "q_proj")),
        );
        p.extend(
            self.k_proj
                .named_parameters(&join_param_path(prefix, "k_proj")),
        );
        p.extend(
            self.v_proj
                .named_parameters(&join_param_path(prefix, "v_proj")),
        );
        p.extend(
            self.o_proj
                .named_parameters(&join_param_path(prefix, "o_proj")),
        );
        p.extend(
            self.norm2
                .named_parameters(&join_param_path(prefix, "norm2")),
        );
        p.extend(
            self.gate_proj
                .named_parameters(&join_param_path(prefix, "gate_proj")),
        );
        p.extend(
            self.up_proj
                .named_parameters(&join_param_path(prefix, "up_proj")),
        );
        p.extend(
            self.down_proj
                .named_parameters(&join_param_path(prefix, "down_proj")),
        );
        p
    }
}

impl PortModule for Vjepa3dPredictorBlock {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_LATENT, TensorPacket::PORT_ACTION]
    }

    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_LATENT, TensorPacket::PORT_OUTPUT]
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
        let latent = inputs.require(TensorPacket::PORT_LATENT)?;
        let action = inputs.require(TensorPacket::PORT_ACTION)?;
        let next = self.forward_predict_with_overlay(ctx, latent, action, 0, None, prefix, overlay)?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_LATENT, next.clone());
        pkt.insert(TensorPacket::PORT_OUTPUT, next);
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_visual_resolution_router_compression_complexity_and_padding() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut rng = SplitMix64::new(202_601);
        let d = 16usize;

        // 1. Construct a [2, 8, 8, 16] patch grid where 4 of the 16 2x2 groups have high spatial
        //    checkerboard variance and the other 12 groups are smooth constant patches.
        let (b, h, w) = (2usize, 8usize, 8usize);
        let mut grid = vec![0.0f32; b * h * w * d];
        let complex_groups = [(0usize, 0usize), (1, 2), (2, 1), (3, 3)];
        for bi in 0..b {
            for gy in 0..4 {
                for gx in 0..4 {
                    let is_complex = complex_groups.contains(&(gy, gx));
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let py = gy * 2 + dy;
                            let px = gx * 2 + dx;
                            let off = ((bi * h + py) * w + px) * d;
                            if is_complex {
                                let sign = if (dy + dx) % 2 == 0 { 4.0f32 } else { -4.0f32 };
                                for c in 0..d {
                                    grid[off + c] = sign * (1.0 + 0.05 * c as f32);
                                }
                            } else {
                                let base = 0.25f32 + 0.01 * (gy * 4 + gx) as f32;
                                for c in 0..d {
                                    grid[off + c] = base;
                                }
                            }
                        }
                    }
                }
            }
        }
        let grid_t =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, h as i64, w as i64, d as i64], &grid)
                .unwrap();

        // Keep top 25% (4 of 16 groups) at 1x (4 tokens each) and compress 12 groups to 1 token => 28 tokens.
        let router = VisualResolutionRouter::new(&ctx, d, 0.25, &mut rng).unwrap();
        let out = router.forward_route(&ctx, &grid_t).unwrap();
        assert_eq!(out.raw_token_count, 64);
        assert_eq!(out.routed_token_count, 4 * 4 + 12);
        assert_eq!(&out.tokens.dims()[..3], &[b, 28, d]);
        assert!((out.compression_ratio - (64.0 / 28.0)).abs() < 1e-5);
        assert_eq!(out.group_high_res_flags.len(), b * 16);

        // All 4 complex high-variance groups must be routed to high-res for every batch element.
        for bi in 0..b {
            let flags = &out.group_high_res_flags[bi * 16..(bi + 1) * 16];
            let high_count = flags.iter().filter(|&&f| f).count();
            assert_eq!(high_count, 4);
            for &(gy, gx) in &complex_groups {
                assert!(
                    flags[gy * 4 + gx],
                    "complex group ({gy},{gx}) in batch {bi} should be selected as high-res"
                );
            }
        }
        let toks = out.tokens.to_f32_vec(&ctx).unwrap();
        assert!(toks.iter().all(|v| v.is_finite()));

        // Verify exact 1x and 4x boundary compression ratios.
        let router_full = VisualResolutionRouter::new(&ctx, d, 1.0, &mut rng).unwrap();
        let out_full = router_full.forward_route(&ctx, &grid_t).unwrap();
        assert_eq!(out_full.routed_token_count, 64);
        assert!((out_full.compression_ratio - 1.0).abs() < 1e-6);

        let router_min = VisualResolutionRouter::new(&ctx, d, 0.0, &mut rng).unwrap();
        let out_min = router_min.forward_route(&ctx, &grid_t).unwrap();
        assert_eq!(out_min.routed_token_count, 16);
        assert!((out_min.compression_ratio - 4.0).abs() < 1e-6);
        // Smooth group (0, 1) is constant 0.26 across all 4 patches => mean-pooled token equals 0.26.
        let min_toks = out_min.tokens.to_f32_vec(&ctx).unwrap();
        for c in 0..d {
            assert!((min_toks[d + c] - 0.26).abs() < 1e-5);
        }

        // Verify odd spatial dimensions [1, 5, 5, 16] are safely edge-padded for merge_stride=2.
        let odd_grid = DenseTensor::from_f32_slice(&ctx, &[1, 5, 5, d as i64], &vec![0.5f32; 25 * d])
            .unwrap();
        let out_odd = router_min.forward_route(&ctx, &odd_grid).unwrap();
        assert_eq!(out_odd.raw_token_count, 25);
        assert_eq!(out_odd.routed_token_count, 9);
        assert!(out_odd.compression_ratio > 2.5);
        assert!(out_odd.tokens.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));

        // Validation rejections
        assert!(VisualResolutionRouter::new(&ctx, d, 1.2, &mut rng).is_err());
        assert!(VisualResolutionRouter::new(&ctx, 0, 0.5, &mut rng).is_err());
    }

    #[test]
    fn test_hierarchical_video_compressor_spatiotemporal_reduction() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut rng = SplitMix64::new(202_602);
        let (b, t, h, w, d) = (2usize, 8usize, 8usize, 8usize, 16usize);

        let data = rng.normal_vec(b * t * h * w * d, 0.5);
        let video = DenseTensor::from_f32_slice(
            &ctx,
            &[b as i64, t as i64, h as i64, w as i64, d as i64],
            &data,
        )
        .unwrap();

        // Keyframes at t in {0, 4} kept at 1x spatial (64 tokens each = 128).
        // Non-keyframe segments {1,2,3} and {5,6,7} pooled by temporal_stride=2 -> 2 bins each (4 bins)
        // and spatial_stride=4 -> 2x2 = 4 tokens per bin => 16 non-keyframe tokens.
        // Total compressed = 144 vs raw 512 -> compression_ratio = 512 / 144 ≈ 3.556x.
        let hico = HierarchicalVideoCompressor::new(&ctx, d, 4, 2, 4, &mut rng).unwrap();
        let (out, stats) = hico.forward_compress(&ctx, &video).unwrap();
        assert_eq!(stats.raw_tokens, 512);
        assert_eq!(stats.keyframe_count, 2);
        assert_eq!(stats.keyframe_tokens, 128);
        assert_eq!(stats.non_keyframe_tokens, 16);
        assert_eq!(stats.compressed_tokens, 144);
        assert!((stats.compression_ratio - (512.0 / 144.0)).abs() < 1e-5);
        assert_eq!(&out.dims()[..3], &[b, 144, d]);
        assert!(out.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));

        // Two-tier spatial pooling (keyframe_spatial_stride=2, non-keyframe spatial_stride=4):
        // keyframes: 2 * 16 = 32, non-keyframes: 4 * 4 = 16 -> 48 tokens (~10.67x compression!).
        let hico_2tier =
            HierarchicalVideoCompressor::new_with_keyframe_stride(&ctx, d, 4, 2, 2, 4, &mut rng)
                .unwrap();
        let (out2, stats2) = hico_2tier.forward_compress(&ctx, &video).unwrap();
        assert_eq!(stats2.compressed_tokens, 48);
        assert!(stats2.compression_ratio > 10.0);
        assert_eq!(&out2.dims()[..3], &[b, 48, d]);
        assert!(out2.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));

        // Non-divisible temporal & spatial shapes [1, 7, 5, 6, 16] handled cleanly.
        let irreg_data = rng.normal_vec(7 * 5 * 6 * d, 0.3);
        let irreg = DenseTensor::from_f32_slice(&ctx, &[1, 7, 5, 6, d as i64], &irreg_data).unwrap();
        let (out_irreg, stats_irreg) = hico_2tier.forward_compress(&ctx, &irreg).unwrap();
        assert!(stats_irreg.compressed_tokens < stats_irreg.raw_tokens);
        assert!(stats_irreg.compression_ratio > 1.0);
        assert!(out_irreg.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));
        assert!(!hico.named_parameters("hico").is_empty());

        // Validation rejections
        assert!(HierarchicalVideoCompressor::new(&ctx, d, 0, 2, 2, &mut rng).is_err());
        assert!(HierarchicalVideoCompressor::new(&ctx, d, 4, 0, 2, &mut rng).is_err());
    }

    #[test]
    fn test_vjepa3d_predictor_block_action_conditioned_rollout_and_mpc() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut rng = SplitMix64::new(202_603);
        let (b, t_ctx, d, act_dim, n_heads, d_ff) = (2usize, 8usize, 32usize, 7usize, 4usize, 64usize);

        let pred = Vjepa3dPredictorBlock::new(&ctx, d, act_dim, n_heads, d_ff, &mut rng).unwrap();
        let init_v = rng.normal_vec(b * t_ctx * d, 0.5);
        let init_latent =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, t_ctx as i64, d as i64], &init_v)
                .unwrap();

        let act_a = DenseTensor::from_f32_slice(
            &ctx,
            &[b as i64, act_dim as i64],
            &vec![0.5f32; b * act_dim],
        )
        .unwrap();
        let act_b = DenseTensor::from_f32_slice(
            &ctx,
            &[b as i64, act_dim as i64],
            &vec![-0.75f32; b * act_dim],
        )
        .unwrap();

        // 1. Single-step prediction + action sensitivity.
        let next_a = pred.forward_predict(&ctx, &init_latent, &act_a).unwrap();
        let next_b = pred.forward_predict(&ctx, &init_latent, &act_b).unwrap();
        assert_eq!(&next_a.dims()[..3], &[b, t_ctx, d]);
        let va = next_a.to_f32_vec(&ctx).unwrap();
        let vb = next_b.to_f32_vec(&ctx).unwrap();
        assert!(va.iter().all(|v| v.is_finite()));
        assert!(vb.iter().all(|v| v.is_finite()));
        let max_act_diff = va
            .iter()
            .zip(vb.iter())
            .fold(0.0f32, |acc, (&x, &y)| acc.max((x - y).abs()));
        assert!(
            max_act_diff > 1e-3,
            "different continuous actions must drive distinct latent predictions, got diff={max_act_diff}"
        );

        // 2. Explicit 3D (T=2, H=2, W=2) coordinate 3D-RoPE step.
        let next_grid = pred
            .forward_predict_at_step(&ctx, &init_latent, &act_a, 1, Some((2, 2)))
            .unwrap();
        assert_eq!(&next_grid.dims()[..3], &[b, t_ctx, d]);
        assert!(next_grid.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));

        // 3. Multi-step autoregressive rollout over horizon H_plan = 4 + MPC goal L1 scoring.
        let h_plan = 4usize;
        let plan_a_v = rng.normal_vec(b * h_plan * act_dim, 0.6);
        let plan_b_v = rng.normal_vec(b * h_plan * act_dim, 0.6);
        let plan_a = DenseTensor::from_f32_slice(
            &ctx,
            &[b as i64, h_plan as i64, act_dim as i64],
            &plan_a_v,
        )
        .unwrap();
        let plan_b = DenseTensor::from_f32_slice(
            &ctx,
            &[b as i64, h_plan as i64, act_dim as i64],
            &plan_b_v,
        )
        .unwrap();

        let traj_a = pred.rollout_latent_plan(&ctx, &init_latent, &plan_a).unwrap();
        assert_eq!(traj_a.len(), h_plan);
        for (step, state) in traj_a.iter().enumerate() {
            assert_eq!(&state.dims()[..3], &[b, t_ctx, d]);
            assert!(
                state.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()),
                "rollout step {step} produced non-finite latent"
            );
        }

        // Using plan_a's terminal latent as the MPC goal gives ~0 energy for plan_a and > 0 for plan_b.
        let goal_latent = traj_a.last().unwrap();
        let e_a = pred
            .mpc_goal_l1_energy(&ctx, &init_latent, goal_latent, &plan_a)
            .unwrap();
        let e_b = pred
            .mpc_goal_l1_energy(&ctx, &init_latent, goal_latent, &plan_b)
            .unwrap();
        assert!(e_a < 1e-5, "exact plan should achieve ~0 MPC energy, got {e_a}");
        assert!(e_b > 1e-3, "alternative plan should have strictly higher MPC energy, got {e_b}");

        // 4. PortModule interface parity.
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_LATENT, init_latent.clone());
        pkt.insert(TensorPacket::PORT_ACTION, act_a.clone());
        let port_out = pred.forward_ports(&ctx, &pkt).unwrap();
        let out_t = port_out.require(TensorPacket::PORT_LATENT).unwrap();
        let pv = out_t.to_f32_vec(&ctx).unwrap();
        for (&x, &y) in va.iter().zip(pv.iter()) {
            assert!((x - y).abs() < 1e-6);
        }
        assert!(!pred.named_parameters("vjepa").is_empty());
    }
}
