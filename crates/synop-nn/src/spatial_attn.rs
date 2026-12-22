//! Generalized Spatial & Multi-Scale Attention Modules (`#![forbid(unsafe_code)]`):
//!
//! 1. [`AxialAttention`]: 2D (`[B, H, W, C]`) and 3D (`[B, T, H, W, C]`) factorized axial
//!    attention decomposing $O((HW)^2)$ into $O(HW(H + W))$ (and $O((THW)^2)$ into
//!    $O(THW(T + H + W))$) over [`UniversalAttention`] blocks.
//! 2. [`MultiScaleDeformableAttention`] (`MSDeformAttn`, Deformable DETR): multi-scale
//!    bilinear grid sampling at learnable reference points + sampling offsets + softmax
//!    attention weights, backed by exact analytical forward [`ms_deform_attn_core_f32`]
//!    and backward [`ms_deform_attn_core_bwd_f32`] kernels.
//! 3. [`SwinWindowAttention`]: Swin Transformer `W-MSA` / `SW-MSA` block combining
//!    `synop-compute` 2D window partition/reverse/cyclic-shift with [`UniversalAttention`]
//!    using [`PositionEncodingKind::RelativeBias2D`].

#![forbid(unsafe_code)]

use synop_compute::{
    add, cyclic_shift_2d_tensor, permute_nd, window_partition_2d_tensor,
    window_reverse_2d_tensor, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};

use crate::layers::{Linear, SplitMix64};
use crate::module::{join_param_path, Module, NoopParamOverlay};
use crate::universal_attn::{
    AttentionMaskMode, PositionEncodingKind, UniversalAttention, UniversalAttentionConfig,
};

// ============================================================================
// 1. AxialAttention (2D [B, H, W, C] and 3D [B, T, H, W, C])
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct AxialAttentionConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    /// When `true`, allocates a temporal-axis `UniversalAttention` for 3D `[B, T, H, W, C]` inputs.
    pub include_time_axis: bool,
    /// When `true` and `include_time_axis` is set, uses `Causal` masking along the time axis.
    pub causal_time: bool,
    /// Adds residual skip connection around each axis pass (`x = x + attn(x)`).
    pub residual: bool,
    pub qk_norm: bool,
    pub use_bias: bool,
}

impl AxialAttentionConfig {
    pub fn new_2d(d_model: usize, n_heads: usize) -> Self {
        Self {
            d_model,
            n_heads,
            head_dim: d_model / n_heads.max(1),
            include_time_axis: false,
            causal_time: false,
            residual: true,
            qk_norm: false,
            use_bias: true,
        }
    }

    pub fn new_3d(d_model: usize, n_heads: usize, causal_time: bool) -> Self {
        Self {
            d_model,
            n_heads,
            head_dim: d_model / n_heads.max(1),
            include_time_axis: true,
            causal_time,
            residual: true,
            qk_norm: false,
            use_bias: true,
        }
    }
}

/// Factorized 2D/3D Axial Attention built on [`UniversalAttention`].
pub struct AxialAttention {
    pub cfg: AxialAttentionConfig,
    pub time_attn: Option<UniversalAttention>,
    pub height_attn: UniversalAttention,
    pub width_attn: UniversalAttention,
}

impl AxialAttention {
    pub fn new(
        ctx: &ComputeContext,
        cfg: AxialAttentionConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.d_model == 0 || cfg.n_heads == 0 || cfg.head_dim == 0 {
            return Err(ComputeError::InvalidArgument(
                "AxialAttention dimensions must be > 0",
            ));
        }
        let mk_cfg = |mask_mode: AttentionMaskMode| UniversalAttentionConfig {
            d_model: cfg.d_model,
            kv_in_dim: cfg.d_model,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_heads,
            head_dim: cfg.head_dim,
            mask_mode,
            pos_encoding: PositionEncodingKind::None,
            qk_norm: cfg.qk_norm,
            qk_norm_eps: 1e-6,
            logit_softcap: None,
            use_bias: cfg.use_bias,
        };
        let time_attn = if cfg.include_time_axis {
            let mode = if cfg.causal_time {
                AttentionMaskMode::Causal
            } else {
                AttentionMaskMode::Bidirectional
            };
            Some(UniversalAttention::new_gqa(ctx, &mk_cfg(mode), rng)?)
        } else {
            None
        };
        let height_attn =
            UniversalAttention::new_gqa(ctx, &mk_cfg(AttentionMaskMode::Bidirectional), rng)?;
        let width_attn =
            UniversalAttention::new_gqa(ctx, &mk_cfg(AttentionMaskMode::Bidirectional), rng)?;
        Ok(Self {
            cfg,
            time_attn,
            height_attn,
            width_attn,
        })
    }

    /// Runs 2D factorized axial attention on `[B, H, W, C]` (Height pass -> Width pass).
    pub fn forward_2d(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if x.rank() != 4 {
            return Err(ComputeError::InvalidArgument(
                "AxialAttention::forward_2d expects 4D tensor [B, H, W, C]",
            ));
        }
        let dims = x.dims();
        let (b, h, w, c) = (dims[0], dims[1], dims[2], dims[3]);
        if c != self.cfg.d_model {
            return Err(ComputeError::InvalidArgument(
                "AxialAttention::forward_2d channel mismatch",
            ));
        }

        // 1. Height-axis attention (100% device-resident via permute_nd, zero D2H):
        // [B, H, W, C] -> [B, W, H, C] -> [B*W, H, C]
        let h_in = permute_nd(ctx, x, &[0, 2, 1, 3])?;
        let h_t = h_in.reshape(&[(b * w) as i64, h as i64, c as i64])?;
        let h_out = self.height_attn.forward_attention_with_overlay(
            ctx,
            &h_t,
            None,
            None,
            None,
            "height_attn",
            &NoopParamOverlay,
        )?;
        let h_out_4d = h_out.reshape(&[b as i64, w as i64, h as i64, c as i64])?;
        let h_restored = permute_nd(ctx, &h_out_4d, &[0, 2, 1, 3])?;
        let mid_4d = if self.cfg.residual {
            add(ctx, x, &h_restored)?
        } else {
            h_restored
        };

        // 2. Width-axis attention: [B, H, W, C] -> [B*H, W, C] (already contiguous along W!)
        let mid_t = mid_4d.reshape(&[(b * h) as i64, w as i64, c as i64])?;
        let w_out = self.width_attn.forward_attention_with_overlay(
            ctx,
            &mid_t,
            None,
            None,
            None,
            "width_attn",
            &NoopParamOverlay,
        )?;
        let w_out_4d = w_out.reshape(&[b as i64, h as i64, w as i64, c as i64])?;
        if self.cfg.residual {
            add(ctx, &mid_4d, &w_out_4d)
        } else {
            Ok(w_out_4d)
        }
    }

    /// Runs 3D factorized axial attention on `[B, T, H, W, C]` (Time -> Height -> Width).
    pub fn forward_3d(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if x.rank() != 5 {
            return Err(ComputeError::InvalidArgument(
                "AxialAttention::forward_3d expects 5D tensor [B, T, H, W, C]",
            ));
        }
        let dims = x.dims();
        let (b, t, h, w, c) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        if c != self.cfg.d_model {
            return Err(ComputeError::InvalidArgument(
                "AxialAttention::forward_3d channel mismatch",
            ));
        }

        // 1. Optional Time-axis pass (100% device-resident via permute_nd, zero D2H):
        // [B, T, H, W, C] -> [B, H, W, T, C] -> [B*H*W, T, C]
        let cur = if let Some(ta) = &self.time_attn {
            let hw = h * w;
            let t_perm = permute_nd(ctx, x, &[0, 2, 3, 1, 4])?;
            let t_tensor = t_perm.reshape(&[(b * hw) as i64, t as i64, c as i64])?;
            let t_out = ta.forward_attention_with_overlay(
                ctx,
                &t_tensor,
                None,
                None,
                None,
                "time_attn",
                &NoopParamOverlay,
            )?;
            let t_out_5d = t_out.reshape(&[b as i64, h as i64, w as i64, t as i64, c as i64])?;
            let t_restored = permute_nd(ctx, &t_out_5d, &[0, 3, 1, 2, 4])?;
            let merged = if self.cfg.residual {
                add(ctx, x, &t_restored)?
            } else {
                t_restored
            };
            merged.reshape(&[(b * t) as i64, h as i64, w as i64, c as i64])?
        } else {
            x.reshape(&[(b * t) as i64, h as i64, w as i64, c as i64])?
        };

        // 2. Height + Width passes over flattened [B*T, H, W, C]
        let hw_out = self.forward_2d(ctx, &cur)?;
        hw_out.reshape(&[b as i64, t as i64, h as i64, w as i64, c as i64])
    }
}

impl Module for AxialAttention {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        if let Some(ta) = &self.time_attn {
            v.extend(ta.param_refs());
        }
        v.extend(self.height_attn.param_refs());
        v.extend(self.width_attn.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        if let Some(ta) = &mut self.time_attn {
            v.extend(ta.param_muts());
        }
        v.extend(self.height_attn.param_muts());
        v.extend(self.width_attn.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = Vec::new();
        if let Some(ta) = &self.time_attn {
            v.extend(ta.named_parameters(&join_param_path(prefix, "time_attn")));
        }
        v.extend(
            self.height_attn
                .named_parameters(&join_param_path(prefix, "height_attn")),
        );
        v.extend(
            self.width_attn
                .named_parameters(&join_param_path(prefix, "width_attn")),
        );
        v
    }
}

// ============================================================================
// 2. Multi-Scale Deformable Attention (MSDeformAttn — Deformable DETR)
// ============================================================================

/// Exact functional Multi-Scale Deformable Attention core (PyTorch `align_corners=False`, zero-padded).
///
/// Shapes:
/// - `value`: `[B, SumHW, H, D]` flattened row-major
/// - `spatial_shapes`: `&[(H_l, W_l)]` of length `L` with `sum(H_l * W_l) == SumHW`
/// - `sampling_locations`: `[B, LenQ, H, L, P, 2]` normalized `(x, y)` in `[0, 1]`
/// - `attention_weights`: `[B, LenQ, H, L, P]` (softmax-normalized across `L * P`)
///
/// Returns `output` of shape `[B, LenQ, H, D]` flattened row-major.
#[allow(clippy::too_many_arguments)]
pub fn ms_deform_attn_core_f32(
    value: &[f32],
    spatial_shapes: &[(usize, usize)],
    sampling_locations: &[f32],
    attention_weights: &[f32],
    batch: usize,
    len_q: usize,
    n_heads: usize,
    head_dim: usize,
    n_points: usize,
) -> ComputeResult<Vec<f32>> {
    let n_levels = spatial_shapes.len();
    if n_levels == 0 || batch == 0 || len_q == 0 || n_heads == 0 || head_dim == 0 || n_points == 0 {
        return Err(ComputeError::InvalidArgument(
            "ms_deform_attn_core_f32 requires all dimensions > 0",
        ));
    }
    let mut level_starts = Vec::with_capacity(n_levels);
    let mut sum_hw = 0usize;
    for &(hl, wl) in spatial_shapes {
        if hl == 0 || wl == 0 {
            return Err(ComputeError::InvalidArgument(
                "ms_deform_attn_core_f32 spatial_shapes must be > 0",
            ));
        }
        level_starts.push(sum_hw);
        sum_hw += hl * wl;
    }
    if value.len() != batch * sum_hw * n_heads * head_dim {
        return Err(ComputeError::InvalidArgument(
            "ms_deform_attn_core_f32 value length mismatch",
        ));
    }
    if sampling_locations.len() != batch * len_q * n_heads * n_levels * n_points * 2 {
        return Err(ComputeError::InvalidArgument(
            "ms_deform_attn_core_f32 sampling_locations length mismatch",
        ));
    }
    if attention_weights.len() != batch * len_q * n_heads * n_levels * n_points {
        return Err(ComputeError::InvalidArgument(
            "ms_deform_attn_core_f32 attention_weights length mismatch",
        ));
    }

    let mut out = vec![0.0f32; batch * len_q * n_heads * head_dim];
    for bi in 0..batch {
        for qi in 0..len_q {
            for hi in 0..n_heads {
                let out_base = ((bi * len_q + qi) * n_heads + hi) * head_dim;
                for (li, &(hl, wl)) in spatial_shapes.iter().enumerate() {
                    let lvl_start = level_starts[li];
                    for pi in 0..n_points {
                        let lp_idx = (((bi * len_q + qi) * n_heads + hi) * n_levels + li)
                            * n_points
                            + pi;
                        let w_attn = attention_weights[lp_idx];
                        let loc_x = sampling_locations[lp_idx * 2];
                        let loc_y = sampling_locations[lp_idx * 2 + 1];

                        // align_corners = False mapping: [-1, 1] -> [0, W-1] via loc * W - 0.5
                        let ix = loc_x * (wl as f32) - 0.5;
                        let iy = loc_y * (hl as f32) - 0.5;
                        let x0 = ix.floor() as isize;
                        let y0 = iy.floor() as isize;
                        let x1 = x0 + 1;
                        let y1 = y0 + 1;
                        let dx = ix - (x0 as f32);
                        let dy = iy - (y0 as f32);

                        let corners = [
                            (y0, x0, (1.0 - dy) * (1.0 - dx)),
                            (y0, x1, (1.0 - dy) * dx),
                            (y1, x0, dy * (1.0 - dx)),
                            (y1, x1, dy * dx),
                        ];
                        for &(cy, cx, cw) in &corners {
                            if cy >= 0 && cy < hl as isize && cx >= 0 && cx < wl as isize {
                                let spatial_idx = lvl_start + (cy as usize) * wl + (cx as usize);
                                let v_base =
                                    ((bi * sum_hw + spatial_idx) * n_heads + hi) * head_dim;
                                let scale = w_attn * cw;
                                for di in 0..head_dim {
                                    out[out_base + di] += scale * value[v_base + di];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Exact analytical backward pass for [`ms_deform_attn_core_f32`].
///
/// Returns `(d_value, d_sampling_locations, d_attention_weights)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn ms_deform_attn_core_bwd_f32(
    value: &[f32],
    spatial_shapes: &[(usize, usize)],
    sampling_locations: &[f32],
    attention_weights: &[f32],
    grad_output: &[f32],
    batch: usize,
    len_q: usize,
    n_heads: usize,
    head_dim: usize,
    n_points: usize,
) -> ComputeResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let n_levels = spatial_shapes.len();
    let mut level_starts = Vec::with_capacity(n_levels);
    let mut sum_hw = 0usize;
    for &(hl, wl) in spatial_shapes {
        level_starts.push(sum_hw);
        sum_hw += hl * wl;
    }
    if grad_output.len() != batch * len_q * n_heads * head_dim {
        return Err(ComputeError::InvalidArgument(
            "ms_deform_attn_core_bwd_f32 grad_output length mismatch",
        ));
    }

    let mut d_value = vec![0.0f32; value.len()];
    let mut d_locs = vec![0.0f32; sampling_locations.len()];
    let mut d_attn = vec![0.0f32; attention_weights.len()];

    for bi in 0..batch {
        for qi in 0..len_q {
            for hi in 0..n_heads {
                let go_base = ((bi * len_q + qi) * n_heads + hi) * head_dim;
                for (li, &(hl, wl)) in spatial_shapes.iter().enumerate() {
                    let lvl_start = level_starts[li];
                    for pi in 0..n_points {
                        let lp_idx = (((bi * len_q + qi) * n_heads + hi) * n_levels + li)
                            * n_points
                            + pi;
                        let w_attn = attention_weights[lp_idx];
                        let loc_x = sampling_locations[lp_idx * 2];
                        let loc_y = sampling_locations[lp_idx * 2 + 1];

                        let ix = loc_x * (wl as f32) - 0.5;
                        let iy = loc_y * (hl as f32) - 0.5;
                        let x0 = ix.floor() as isize;
                        let y0 = iy.floor() as isize;
                        let x1 = x0 + 1;
                        let y1 = y0 + 1;
                        let dx = ix - (x0 as f32);
                        let dy = iy - (y0 as f32);

                        // Corners: (y, x, weight, dweight/dx, dweight/dy)
                        let corners = [
                            (y0, x0, (1.0 - dy) * (1.0 - dx), -(1.0 - dy), -(1.0 - dx)),
                            (y0, x1, (1.0 - dy) * dx, 1.0 - dy, -dx),
                            (y1, x0, dy * (1.0 - dx), -dy, 1.0 - dx),
                            (y1, x1, dy * dx, dy, dx),
                        ];

                        let mut g_attn = 0.0f32;
                        let mut g_ix = 0.0f32;
                        let mut g_iy = 0.0f32;
                        for &(cy, cx, cw, dwdx, dwdy) in &corners {
                            if cy >= 0 && cy < hl as isize && cx >= 0 && cx < wl as isize {
                                let spatial_idx = lvl_start + (cy as usize) * wl + (cx as usize);
                                let v_base =
                                    ((bi * sum_hw + spatial_idx) * n_heads + hi) * head_dim;
                                let mut dot_go_v = 0.0f32;
                                for di in 0..head_dim {
                                    let go = grad_output[go_base + di];
                                    let vv = value[v_base + di];
                                    dot_go_v += go * vv;
                                    d_value[v_base + di] += go * w_attn * cw;
                                }
                                g_attn += dot_go_v * cw;
                                g_ix += dot_go_v * w_attn * dwdx;
                                g_iy += dot_go_v * w_attn * dwdy;
                            }
                        }
                        d_attn[lp_idx] = g_attn;
                        d_locs[lp_idx * 2] = g_ix * (wl as f32);
                        d_locs[lp_idx * 2 + 1] = g_iy * (hl as f32);
                    }
                }
            }
        }
    }
    Ok((d_value, d_locs, d_attn))
}

#[derive(Clone, Copy, Debug)]
pub struct MSDeformAttnConfig {
    pub d_model: usize,
    pub n_levels: usize,
    pub n_heads: usize,
    pub n_points: usize,
}

/// Deformable DETR Multi-Scale Deformable Attention module (`MSDeformAttn`).
pub struct MultiScaleDeformableAttention {
    pub cfg: MSDeformAttnConfig,
    pub value_proj: Linear,
    pub sampling_offsets: Linear,
    pub attention_weights: Linear,
    pub output_proj: Linear,
}

impl MultiScaleDeformableAttention {
    pub fn new(
        ctx: &ComputeContext,
        cfg: MSDeformAttnConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.d_model == 0
            || cfg.n_levels == 0
            || cfg.n_heads == 0
            || cfg.n_points == 0
            || cfg.d_model % cfg.n_heads != 0
        {
            return Err(ComputeError::InvalidArgument(
                "MSDeformAttnConfig requires positive dims and d_model % n_heads == 0",
            ));
        }
        let value_proj = Linear::new_with_bias(ctx, cfg.d_model, cfg.d_model, rng)?;
        let sampling_offsets = Linear::new_with_bias(
            ctx,
            cfg.d_model,
            cfg.n_heads * cfg.n_levels * cfg.n_points * 2,
            rng,
        )?;
        let attention_weights = Linear::new_with_bias(
            ctx,
            cfg.d_model,
            cfg.n_heads * cfg.n_levels * cfg.n_points,
            rng,
        )?;
        let output_proj = Linear::new_with_bias(ctx, cfg.d_model, cfg.d_model, rng)?;
        Ok(Self {
            cfg,
            value_proj,
            sampling_offsets,
            attention_weights,
            output_proj,
        })
    }

    /// Forward pass:
    /// - `query`: `[B, LenQ, D]`
    /// - `reference_points`: `[B, LenQ, L, 2]` normalized `(x, y)` in `[0, 1]`
    /// - `input_flatten`: `[B, SumHW, D]`
    /// - `spatial_shapes`: `&[(H_l, W_l)]` of length `L`
    pub fn forward(
        &self,
        ctx: &ComputeContext,
        query: &DenseTensor,
        reference_points: &DenseTensor,
        input_flatten: &DenseTensor,
        spatial_shapes: &[(usize, usize)],
    ) -> ComputeResult<DenseTensor> {
        if query.rank() != 3 || reference_points.rank() != 4 || input_flatten.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "MSDeformAttn::forward expects query [B,LenQ,D], ref [B,LenQ,L,2], value [B,SumHW,D]",
            ));
        }
        let qd = query.dims();
        let rd = reference_points.dims();
        let vd = input_flatten.dims();
        let (b, len_q, d) = (qd[0], qd[1], qd[2]);
        let sum_hw = vd[1];
        let expected_hw: usize = spatial_shapes.iter().map(|&(sh, sw)| sh * sw).sum();
        if expected_hw != sum_hw {
            return Err(ComputeError::InvalidArgument(
                "MSDeformAttn::forward spatial_shapes sum(H*W) != input_flatten.dims()[1]",
            ));
        }
        let l = self.cfg.n_levels;
        let h = self.cfg.n_heads;
        let p = self.cfg.n_points;
        let head_dim = d / h;

        if d != self.cfg.d_model
            || vd[0] != b
            || vd[2] != d
            || rd[0] != b
            || rd[1] != len_q
            || rd[2] != l
            || rd[3] != 2
            || spatial_shapes.len() != l
        {
            return Err(ComputeError::InvalidArgument(
                "MSDeformAttn::forward shape mismatch",
            ));
        }

        let val_proj = self.value_proj.forward_infer(ctx, input_flatten)?;
        let offsets = self.sampling_offsets.forward_infer(ctx, query)?;
        let attn_raw = self.attention_weights.forward_infer(ctx, query)?;

        let val_vec = val_proj.to_f32_vec(ctx)?;
        let off_vec = offsets.to_f32_vec(ctx)?;
        let ref_vec = reference_points.to_f32_vec(ctx)?;
        let attn_raw_vec = attn_raw.to_f32_vec(ctx)?;

        // Softmax across `L * P` for each `(b, q, h)`
        let lp = l * p;
        let mut attn_probs = vec![0.0f32; b * len_q * h * lp];
        for i in 0..(b * len_q * h) {
            let row = &attn_raw_vec[i * lp..(i + 1) * lp];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0f32;
            for j in 0..lp {
                let e = (row[j] - max_v).exp();
                attn_probs[i * lp + j] = e;
                sum_e += e;
            }
            let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            for j in 0..lp {
                attn_probs[i * lp + j] *= inv;
            }
        }

        // Compute sampling_locations = reference_points + offsets / (W_l, H_l)
        let mut samp_locs = vec![0.0f32; b * len_q * h * l * p * 2];
        for bi in 0..b {
            for qi in 0..len_q {
                for hi in 0..h {
                    for (li, &(hl, wl)) in spatial_shapes.iter().enumerate() {
                        let ref_base = ((bi * len_q + qi) * l + li) * 2;
                        let rx = ref_vec[ref_base];
                        let ry = ref_vec[ref_base + 1];
                        let inv_w = 1.0f32 / (wl as f32);
                        let inv_h = 1.0f32 / (hl as f32);
                        for pi in 0..p {
                            let idx = (((bi * len_q + qi) * h + hi) * l + li) * p + pi;
                            samp_locs[idx * 2] = rx + off_vec[idx * 2] * inv_w;
                            samp_locs[idx * 2 + 1] = ry + off_vec[idx * 2 + 1] * inv_h;
                        }
                    }
                }
            }
        }

        let core_out = ms_deform_attn_core_f32(
            &val_vec,
            spatial_shapes,
            &samp_locs,
            &attn_probs,
            b,
            len_q,
            h,
            head_dim,
            p,
        )?;
        let out_t = DenseTensor::from_slice(ctx, &[b as i64, len_q as i64, d as i64], &core_out)?;
        self.output_proj.forward_infer(ctx, &out_t)
    }
}

impl Module for MultiScaleDeformableAttention {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.value_proj.param_refs());
        v.extend(self.sampling_offsets.param_refs());
        v.extend(self.attention_weights.param_refs());
        v.extend(self.output_proj.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.value_proj.param_muts());
        v.extend(self.sampling_offsets.param_muts());
        v.extend(self.attention_weights.param_muts());
        v.extend(self.output_proj.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = Vec::new();
        v.extend(
            self.value_proj
                .named_parameters(&join_param_path(prefix, "value_proj")),
        );
        v.extend(
            self.sampling_offsets
                .named_parameters(&join_param_path(prefix, "sampling_offsets")),
        );
        v.extend(
            self.attention_weights
                .named_parameters(&join_param_path(prefix, "attention_weights")),
        );
        v.extend(
            self.output_proj
                .named_parameters(&join_param_path(prefix, "output_proj")),
        );
        v
    }
}

// ============================================================================
// 3. SwinWindowAttention (W-MSA / SW-MSA with 2D Relative Position Bias)
// ============================================================================

/// Swin Transformer Windowed / Shifted-Window Multi-Head Self-Attention block (`[B, H, W, C]`).
pub struct SwinWindowAttention {
    pub window_size: usize,
    pub shift_size: usize,
    pub attn: UniversalAttention,
}

impl SwinWindowAttention {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        n_heads: usize,
        window_size: usize,
        shift_size: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if window_size == 0 || d_model == 0 || n_heads == 0 || d_model % n_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "SwinWindowAttention requires positive window_size and d_model % n_heads == 0",
            ));
        }
        let cfg = UniversalAttentionConfig {
            d_model,
            kv_in_dim: d_model,
            n_heads,
            n_kv_heads: n_heads,
            head_dim: d_model / n_heads,
            mask_mode: AttentionMaskMode::Bidirectional,
            pos_encoding: PositionEncodingKind::RelativeBias2D {
                window_h: window_size,
                window_w: window_size,
            },
            qk_norm: false,
            qk_norm_eps: 1e-6,
            logit_softcap: None,
            use_bias: true,
        };
        let attn = UniversalAttention::new_gqa(ctx, &cfg, rng)?;
        Ok(Self {
            window_size,
            shift_size,
            attn,
        })
    }

    /// Runs `W-MSA` (`shift_size == 0`) or `SW-MSA` (`shift_size > 0`) on `[B, H, W, C]`.
    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if x.rank() != 4 {
            return Err(ComputeError::InvalidArgument(
                "SwinWindowAttention::forward expects [B, H, W, C]",
            ));
        }
        let dims = x.dims();
        let (b, h, w, c) = (dims[0], dims[1], dims[2], dims[3]);
        let shifted = if self.shift_size > 0 {
            let s = -(self.shift_size as isize);
            cyclic_shift_2d_tensor(ctx, x, b, h, w, c, s, s)?
        } else {
            x.clone()
        };
        let windows = window_partition_2d_tensor(ctx, &shifted, b, h, w, c, self.window_size)?;
        let attn_windows = self.attn.forward_attention_with_overlay(
            ctx,
            &windows,
            None,
            None,
            None,
            "window_attn",
            &NoopParamOverlay,
        )?;
        let merged = window_reverse_2d_tensor(ctx, &attn_windows, b, h, w, c, self.window_size)?;
        if self.shift_size > 0 {
            let s = self.shift_size as isize;
            cyclic_shift_2d_tensor(ctx, &merged, b, h, w, c, s, s)
        } else {
            Ok(merged)
        }
    }
}

impl Module for SwinWindowAttention {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        self.attn.param_refs()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        self.attn.param_muts()
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        self.attn
            .named_parameters(&join_param_path(prefix, "window_attn"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axial_attention_2d_and_3d_shapes_and_finite() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let mut rng = SplitMix64::new(7);
        let ax2d = AxialAttention::new(&ctx, AxialAttentionConfig::new_2d(8, 2), &mut rng).unwrap();
        let x2d = DenseTensor::from_slice(&ctx, &[2, 3, 4, 8], &vec![0.25f32; 2 * 3 * 4 * 8]).unwrap();
        let y2d = ax2d.forward_2d(&ctx, &x2d).unwrap();
        assert_eq!(&y2d.dims()[..4], &[2, 3, 4, 8]);
        assert!(y2d.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));

        let ax3d =
            AxialAttention::new(&ctx, AxialAttentionConfig::new_3d(8, 2, true), &mut rng).unwrap();
        let x3d =
            DenseTensor::from_slice(&ctx, &[1, 2, 3, 2, 8], &vec![0.15f32; 2 * 3 * 2 * 8]).unwrap();
        let y3d = ax3d.forward_3d(&ctx, &x3d).unwrap();
        assert_eq!(&y3d.dims()[..5], &[1, 2, 3, 2, 8]);
        assert!(y3d.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn ms_deform_attn_forward_and_central_fd_backward() {
        let spatial = [(3usize, 4usize), (2usize, 2usize)];
        let (b, len_q, h, d, p) = (1, 2, 2, 2, 2);
        let l = spatial.len();
        let sum_hw: usize = spatial.iter().map(|(hh, ww)| hh * ww).sum();

        let value: Vec<f32> = (0..(b * sum_hw * h * d))
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        // Interior coordinates strictly away from integer grid discontinuities for smooth FD check
        let locs: Vec<f32> = (0..(b * len_q * h * l * p * 2))
            .map(|i| 0.23 + 0.05 * ((i % 7) as f32))
            .collect();
        let attn: Vec<f32> = vec![1.0 / ((l * p) as f32); b * len_q * h * l * p];
        let go: Vec<f32> = (0..(b * len_q * h * d))
            .map(|i| ((i as f32) * 0.37).cos())
            .collect();

        let out = ms_deform_attn_core_f32(&value, &spatial, &locs, &attn, b, len_q, h, d, p)
            .unwrap();
        assert_eq!(out.len(), b * len_q * h * d);
        assert!(out.iter().all(|v| v.is_finite()));

        let (dv, dlocs, dattn) =
            ms_deform_attn_core_bwd_f32(&value, &spatial, &locs, &attn, &go, b, len_q, h, d, p)
                .unwrap();

        let loss = |v: &[f32], lc: &[f32], aw: &[f32]| -> f64 {
            let y = ms_deform_attn_core_f32(v, &spatial, lc, aw, b, len_q, h, d, p).unwrap();
            y.iter()
                .zip(go.iter())
                .map(|(&a, &g)| (a as f64) * (g as f64))
                .sum()
        };
        let eps = 1e-3f32;
        for i in 0..locs.len() {
            let mut lp = locs.clone();
            let mut lm = locs.clone();
            lp[i] += eps;
            lm[i] -= eps;
            let num = (loss(&value, &lp, &attn) - loss(&value, &lm, &attn)) / (2.0 * eps as f64);
            assert!(
                (num - dlocs[i] as f64).abs() < 1e-2,
                "loc grad mismatch at {i}: num={num}, ana={}",
                dlocs[i]
            );
        }
        for i in 0..attn.len() {
            let mut ap = attn.clone();
            let mut am = attn.clone();
            ap[i] += eps;
            am[i] -= eps;
            let num = (loss(&value, &locs, &ap) - loss(&value, &locs, &am)) / (2.0 * eps as f64);
            assert!(
                (num - dattn[i] as f64).abs() < 1e-3,
                "attn grad mismatch at {i}: num={num}, ana={}",
                dattn[i]
            );
        }
        for i in 0..value.len().min(16) {
            let mut vp = value.clone();
            let mut vm = value.clone();
            vp[i] += eps;
            vm[i] -= eps;
            let num = (loss(&vp, &locs, &attn) - loss(&vm, &locs, &attn)) / (2.0 * eps as f64);
            assert!(
                (num - dv[i] as f64).abs() < 1e-3,
                "value grad mismatch at {i}: num={num}, ana={}",
                dv[i]
            );
        }

        // End-to-end module forward test
        let ctx = ComputeContext::cpu(1).unwrap();
        let mut rng = SplitMix64::new(11);
        let mod_ms = MultiScaleDeformableAttention::new(
            &ctx,
            MSDeformAttnConfig {
                d_model: 8,
                n_levels: 2,
                n_heads: 2,
                n_points: 2,
            },
            &mut rng,
        )
        .unwrap();
        let q = DenseTensor::from_slice(&ctx, &[1, 3, 8], &vec![0.1f32; 24]).unwrap();
        let r = DenseTensor::from_slice(&ctx, &[1, 3, 2, 2], &vec![0.5f32; 12]).unwrap();
        let v = DenseTensor::from_slice(&ctx, &[1, sum_hw as i64, 8], &vec![0.2f32; sum_hw * 8])
            .unwrap();
        let y = mod_ms.forward(&ctx, &q, &r, &v, &spatial).unwrap();
        assert_eq!(&y.dims()[..3], &[1, 3, 8]);
        assert!(y.to_f32_vec(&ctx).unwrap().iter().all(|x| x.is_finite()));
    }

    #[test]
    fn swin_window_attention_wmsa_and_swmsa_with_rel_bias_2d() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let mut rng = SplitMix64::new(42);
        let wmsa = SwinWindowAttention::new(&ctx, 8, 2, 2, 0, &mut rng).unwrap();
        assert_eq!(wmsa.attn.relative_position_index().len(), 16);
        assert!(wmsa.attn.rel_pos_bias_table.is_some());

        let x_data: Vec<f32> = (0..4 * 4 * 8).map(|i| ((i as f32) * 0.13).sin()).collect();
        let x = DenseTensor::from_slice(&ctx, &[1, 4, 4, 8], &x_data).unwrap();
        let y0 = wmsa.forward(&ctx, &x).unwrap();
        assert_eq!(&y0.dims()[..4], &[1, 4, 4, 8]);
        assert!(y0.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));

        // Modify relative_position_bias_table and confirm output changes (proves bias is active!)
        let mut swmsa = SwinWindowAttention::new(&ctx, 8, 2, 2, 1, &mut rng).unwrap();
        let y1 = swmsa.forward(&ctx, &x).unwrap().to_f32_vec(&ctx).unwrap();
        swmsa.attn.rel_pos_bias_table = Some(
            DenseTensor::from_slice(&ctx, &[9, 2], &(0..18).map(|i| i as f32 * 0.5).collect::<Vec<_>>())
                .unwrap(),
        );
        let y2 = swmsa.forward(&ctx, &x).unwrap().to_f32_vec(&ctx).unwrap();
        let max_diff = y1
            .iter()
            .zip(y2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-4, "2D relative position bias had no effect");
    }
}
