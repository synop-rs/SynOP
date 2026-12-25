//! Native Qwen3.5 Vision Encoder (`Qwen35VisionModel`, 24-layer ViT + 2D Vision RoPE + PatchMerger).

use synop_compute::{
    activation, add, binary_broadcast, flash_attn_varlen, i32_tensor_from_slice, layernorm,
    slice_dim, ActivationOp, BinaryBroadcastOp, ComputeContext, ComputeError,
    ComputeResult, DenseTensor, VarlenFlashAttnParams,
};
use synop_dtype::ScalarDType;

use crate::layers::SplitMix64;
use crate::qwen35::config::Qwen35VisionConfig;
use crate::qwen35::layers::{qwen35_linear, rand_weight};

#[inline]
fn add_bias_2d(ctx: &ComputeContext, x: &DenseTensor, bias: &DenseTensor) -> ComputeResult<DenseTensor> {
    binary_broadcast(ctx, x, bias, BinaryBroadcastOp::Add)
}

/// Single Vision Transformer Block (LayerNorm + Bidirectional Varlen FlashAttn with 2D RoPE + GELU-tanh MLP).
pub struct Qwen35VisionBlock {
    pub norm1_w: DenseTensor,
    pub norm1_b: DenseTensor,
    pub norm2_w: DenseTensor,
    pub norm2_b: DenseTensor,
    pub qkv_w: DenseTensor, // [3*D, D]
    pub qkv_b: DenseTensor, // [3*D]
    pub proj_w: DenseTensor, // [D, D]
    pub proj_b: DenseTensor, // [D]
    pub fc1_w: DenseTensor, // [inter, D]
    pub fc1_b: DenseTensor, // [inter]
    pub fc2_w: DenseTensor, // [D, inter]
    pub fc2_b: DenseTensor, // [D]
    pub num_heads: usize,
    pub head_dim: usize,
}

impl Qwen35VisionBlock {
    pub fn new_random(
        ctx: &ComputeContext,
        cfg: &Qwen35VisionConfig,
        weight_dtype: ScalarDType,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let d = cfg.hidden_size as i64;
        let inter = cfg.intermediate_size as i64;
        let sc = (1.0f32 / (cfg.hidden_size as f32).sqrt()) * 0.5;
        let ones = vec![1.0f32; cfg.hidden_size];
        let zeros = vec![0.0f32; cfg.hidden_size];
        let zeros3 = vec![0.0f32; cfg.hidden_size * 3];
        let zeros_i = vec![0.0f32; cfg.intermediate_size];
        Ok(Self {
            norm1_w: DenseTensor::from_f32_slice(ctx, &[d], &ones)?,
            norm1_b: DenseTensor::from_f32_slice(ctx, &[d], &zeros)?,
            norm2_w: DenseTensor::from_f32_slice(ctx, &[d], &ones)?,
            norm2_b: DenseTensor::from_f32_slice(ctx, &[d], &zeros)?,
            qkv_w: rand_weight(ctx, &[3 * d, d], sc, weight_dtype, rng)?,
            qkv_b: DenseTensor::from_f32_slice(ctx, &[3 * d], &zeros3)?,
            proj_w: rand_weight(ctx, &[d, d], sc, weight_dtype, rng)?,
            proj_b: DenseTensor::from_f32_slice(ctx, &[d], &zeros)?,
            fc1_w: rand_weight(ctx, &[inter, d], sc, weight_dtype, rng)?,
            fc1_b: DenseTensor::from_f32_slice(ctx, &[inter], &zeros_i)?,
            fc2_w: rand_weight(ctx, &[d, inter], sc, weight_dtype, rng)?,
            fc2_b: DenseTensor::from_f32_slice(ctx, &[d], &zeros)?,
            num_heads: cfg.num_heads,
            head_dim: cfg.head_dim(),
        })
    }

    pub fn forward(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        cu_seqlens: &DenseTensor,
        cos: &DenseTensor,
        sin: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let seq_len = x.dims()[0];
        let d = self.num_heads * self.head_dim;

        // 1. Pre-LayerNorm + QKV projection
        let (n1, _, _) = layernorm(ctx, x, &self.norm1_w, &self.norm1_b, 1e-6)?;
        let qkv = add_bias_2d(ctx, &qwen35_linear(ctx, &n1, &self.qkv_w)?, &self.qkv_b)?;
        let qkv_4 = qkv.reshape(&[seq_len as i64, 3, self.num_heads as i64, self.head_dim as i64])?;
        let q_raw = slice_dim(ctx, &qkv_4, 1, 0, 1)?.reshape(&[seq_len as i64, self.num_heads as i64, self.head_dim as i64])?;
        let k_raw = slice_dim(ctx, &qkv_4, 1, 1, 2)?.reshape(&[seq_len as i64, self.num_heads as i64, self.head_dim as i64])?;
        let v = slice_dim(ctx, &qkv_4, 1, 2, 3)?.reshape(&[seq_len as i64, self.num_heads as i64, self.head_dim as i64])?;

        // 2. Apply 2D Vision RoPE: `(x * cos) + (rotate_half(x) * sin)`
        let q = apply_vision_rope(ctx, &q_raw, cos, sin)?;
        let k = apply_vision_rope(ctx, &k_raw, cos, sin)?;

        // 3. Bidirectional variable-length FlashAttention
        let params = VarlenFlashAttnParams::bidirectional(self.head_dim);
        let (attn_out, _) = flash_attn_varlen(ctx, &q, &k, &v, cu_seqlens, cu_seqlens, &params)?;
        let attn_2d = attn_out.reshape(&[seq_len as i64, d as i64])?;
        let proj = add_bias_2d(ctx, &qwen35_linear(ctx, &attn_2d, &self.proj_w)?, &self.proj_b)?;
        let h1 = add(ctx, x, &proj)?;

        // 4. Pre-LayerNorm + GELU-tanh MLP
        let (n2, _, _) = layernorm(ctx, &h1, &self.norm2_w, &self.norm2_b, 1e-6)?;
        let h_fc1 = add_bias_2d(ctx, &qwen35_linear(ctx, &n2, &self.fc1_w)?, &self.fc1_b)?;
        let act = activation(ctx, &h_fc1, ActivationOp::Gelu)?;
        let h_fc2 = add_bias_2d(ctx, &qwen35_linear(ctx, &act, &self.fc2_w)?, &self.fc2_b)?;
        add(ctx, &h1, &h_fc2)
    }
}

fn apply_vision_rope(
    ctx: &ComputeContext,
    x: &DenseTensor,
    cos: &DenseTensor,
    sin: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let (s, _h, d) = (xd[0], xd[1], xd[2]);
    let half = d / 2;
    let x1 = slice_dim(ctx, x, 2, 0, half)?;
    let x2 = slice_dim(ctx, x, 2, half, d)?;
    let neg_x2 = binary_broadcast(
        ctx,
        &DenseTensor::from_f32_slice(ctx, &[1], &[0.0])?,
        &x2,
        BinaryBroadcastOp::Sub,
    )?;
    let rot_half = synop_compute::cat_dim(ctx, &[&neg_x2, &x1], 2)?;
    let cos_b = cos.reshape(&[s as i64, 1, d as i64])?;
    let sin_b = sin.reshape(&[s as i64, 1, d as i64])?;
    let t1 = binary_broadcast(ctx, x, &cos_b, BinaryBroadcastOp::Mul)?;
    let t2 = binary_broadcast(ctx, &rot_half, &sin_b, BinaryBroadcastOp::Mul)?;
    binary_broadcast(ctx, &t1, &t2, BinaryBroadcastOp::Add)
}

/// Complete Qwen3.5 Vision Encoder (`model.visual.*`).
pub struct Qwen35VisionModel {
    pub cfg: Qwen35VisionConfig,
    /// Flattened Conv3d patch projection weight `[hidden, in_c * t_patch * p * p]`
    pub patch_embed_w: DenseTensor,
    pub patch_embed_b: DenseTensor,
    /// Learned square position embedding grid `[num_pos_embed, hidden]` (F32)
    pub pos_embed: DenseTensor,
    pub blocks: Vec<Qwen35VisionBlock>,
    // PatchMerger (spatial_merge_size=2 -> 4 patches -> out_hidden_size)
    pub merger_norm_w: DenseTensor,
    pub merger_norm_b: DenseTensor,
    pub merger_fc1_w: DenseTensor,
    pub merger_fc1_b: DenseTensor,
    pub merger_fc2_w: DenseTensor,
    pub merger_fc2_b: DenseTensor,
}

impl Qwen35VisionModel {
    pub fn new_random(
        ctx: &ComputeContext,
        cfg: &Qwen35VisionConfig,
        weight_dtype: ScalarDType,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let d = cfg.hidden_size;
        let merged_d = d * cfg.spatial_merge_size * cfg.spatial_merge_size;
        let sc = (1.0f32 / (d as f32).sqrt()) * 0.5;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for _ in 0..cfg.depth {
            blocks.push(Qwen35VisionBlock::new_random(ctx, cfg, weight_dtype, rng)?);
        }
        Ok(Self {
            cfg: cfg.clone(),
            patch_embed_w: rand_weight(ctx, &[d as i64, cfg.patch_input_dim() as i64], sc, weight_dtype, rng)?,
            patch_embed_b: DenseTensor::zeros(ctx, &[d as i64], ScalarDType::F32)?,
            pos_embed: rand_weight(ctx, &[cfg.num_position_embeddings as i64, d as i64], 0.02, ScalarDType::F32, rng)?,
            blocks,
            merger_norm_w: DenseTensor::from_f32_slice(ctx, &[d as i64], &vec![1.0f32; d])?,
            merger_norm_b: DenseTensor::zeros(ctx, &[d as i64], ScalarDType::F32)?,
            merger_fc1_w: rand_weight(ctx, &[merged_d as i64, merged_d as i64], sc, weight_dtype, rng)?,
            merger_fc1_b: DenseTensor::zeros(ctx, &[merged_d as i64], ScalarDType::F32)?,
            merger_fc2_w: rand_weight(ctx, &[cfg.out_hidden_size as i64, merged_d as i64], sc, weight_dtype, rng)?,
            merger_fc2_b: DenseTensor::zeros(ctx, &[cfg.out_hidden_size as i64], ScalarDType::F32)?,
        })
    }

    /// Encodes flattened video/image patches `pixel_values: [num_patches, patch_input_dim]` with
    /// `grid_thw: &[[usize; 3]]` (`[T, H, W]` per image/video) -> merged LLM embeddings
    /// `[num_patches / merge^2, out_hidden_size]`.
    pub fn forward(
        &self,
        ctx: &ComputeContext,
        pixel_values: &DenseTensor,
        grid_thw: &[[usize; 3]],
    ) -> ComputeResult<DenseTensor> {
        let total_patches = pixel_values.dims()[0];
        let merge = self.cfg.spatial_merge_size;
        let expected: usize = grid_thw.iter().map(|g| g[0] * g[1] * g[2]).sum();
        if total_patches != expected {
            return Err(ComputeError::InvalidArgument(
                "Qwen35VisionModel pixel_values patch count != sum(T*H*W)",
            ));
        }

        // 1. Patch projection (exact linear equivalence of stride=kernel Conv3d)
        let mut hidden = add_bias_2d(
            ctx,
            &qwen35_linear(ctx, pixel_values, &self.patch_embed_w)?,
            &self.patch_embed_b,
        )?;

        // 2. Bilinearly interpolated learned 2D position embeddings
        let pos_emb = self.compute_interpolated_pos_embed(ctx, grid_thw)?;
        hidden = add(ctx, &hidden, &pos_emb)?;

        // 3. Build 2D Vision RoPE cos/sin & `cu_seqlens`
        let (cos, sin, cu_seqlens) = self.compute_vision_rope_and_cu_seqlens(ctx, grid_thw)?;

        // 4. 24 Vision Transformer blocks
        for blk in &self.blocks {
            hidden = blk.forward(ctx, &hidden, &cu_seqlens, &cos, &sin)?;
        }

        // 5. PatchMerger: LayerNorm (pre-shuffle) -> reshape(-1, merge^2 * D) -> fc1 -> GELU(exact) -> fc2
        let (norm_h, _, _) = layernorm(ctx, &hidden, &self.merger_norm_w, &self.merger_norm_b, 1e-6)?;
        let merged_d = self.cfg.hidden_size * merge * merge;
        let out_tokens = total_patches / (merge * merge);
        let grouped = norm_h.reshape(&[out_tokens as i64, merged_d as i64])?;
        let h1 = add_bias_2d(ctx, &qwen35_linear(ctx, &grouped, &self.merger_fc1_w)?, &self.merger_fc1_b)?;
        let act = activation(ctx, &h1, ActivationOp::GeluExact)?;
        add_bias_2d(ctx, &qwen35_linear(ctx, &act, &self.merger_fc2_w)?, &self.merger_fc2_b)
    }

    fn compute_interpolated_pos_embed(
        &self,
        ctx: &ComputeContext,
        grid_thw: &[[usize; 3]],
    ) -> ComputeResult<DenseTensor> {
        let d = self.cfg.hidden_size;
        let side = (self.cfg.num_position_embeddings as f64).sqrt().round() as usize;
        let merge = self.cfg.spatial_merge_size;
        let pe_host = self.pos_embed.to_f32_vec(ctx)?;

        let mut out = Vec::new();
        for &[t, h, w] in grid_thw {
            // Bilinear interpolation (align_corners=true) of [side, side] -> [h, w], ordered by merge blocks
            let mut hw_pos = vec![0.0f32; h * w * d];
            for r in 0..h {
                let y = if h > 1 { (r as f32) * ((side - 1) as f32) / ((h - 1) as f32) } else { 0.0 };
                let y0 = (y.floor() as usize).min(side - 1);
                let y1 = (y0 + 1).min(side - 1);
                let dy = y - y0 as f32;
                for c in 0..w {
                    let x = if w > 1 { (c as f32) * ((side - 1) as f32) / ((w - 1) as f32) } else { 0.0 };
                    let x0 = (x.floor() as usize).min(side - 1);
                    let x1 = (x0 + 1).min(side - 1);
                    let dx = x - x0 as f32;
                    let w00 = (1.0 - dy) * (1.0 - dx);
                    let w01 = (1.0 - dy) * dx;
                    let w10 = dy * (1.0 - dx);
                    let w11 = dy * dx;
                    let i00 = (y0 * side + x0) * d;
                    let i01 = (y0 * side + x1) * d;
                    let i10 = (y1 * side + x0) * d;
                    let i11 = (y1 * side + x1) * d;
                    let dst = (r * w + c) * d;
                    for k in 0..d {
                        hw_pos[dst + k] = w00 * pe_host[i00 + k]
                            + w01 * pe_host[i01 + k]
                            + w10 * pe_host[i10 + k]
                            + w11 * pe_host[i11 + k];
                    }
                }
            }
            // Reorder into merge blocks `(h/merge, w/merge, merge, merge)` repeated for `t` frames
            let mut ordered = Vec::with_capacity(h * w * d);
            for bh in 0..(h / merge) {
                for bw in 0..(w / merge) {
                    for mh in 0..merge {
                        for mw in 0..merge {
                            let src = ((bh * merge + mh) * w + (bw * merge + mw)) * d;
                            ordered.extend_from_slice(&hw_pos[src..src + d]);
                        }
                    }
                }
            }
            for _ in 0..t {
                out.extend_from_slice(&ordered);
            }
        }
        let total = out.len() / d;
        DenseTensor::from_f32_slice(ctx, &[total as i64, d as i64], &out)
    }

    fn compute_vision_rope_and_cu_seqlens(
        &self,
        ctx: &ComputeContext,
        grid_thw: &[[usize; 3]],
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
        let head_dim = self.cfg.head_dim();
        let half = head_dim / 2;
        let quarter = half / 2;
        let merge = self.cfg.spatial_merge_size;
        let theta = 10_000.0f32;
        let inv_freq: Vec<f32> = (0..quarter)
            .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / half as f32))
            .collect();

        let mut cos_v = Vec::new();
        let mut sin_v = Vec::new();
        let mut cu = vec![0i32];
        let mut running = 0i32;

        for &[t, h, w] in grid_thw {
            let mut coords = Vec::with_capacity(h * w);
            for bh in 0..(h / merge) {
                for bw in 0..(w / merge) {
                    for mh in 0..merge {
                        for mw in 0..merge {
                            coords.push(((bh * merge + mh) as f32, (bw * merge + mw) as f32));
                        }
                    }
                }
            }
            for _ in 0..t {
                running += (h * w) as i32;
                cu.push(running);
                for &(ry, rx) in &coords {
                    let mut freqs = Vec::with_capacity(half);
                    for &f in &inv_freq { freqs.push(ry * f); }
                    for &f in &inv_freq { freqs.push(rx * f); }
                    // Duplicate `[freqs, freqs]` -> `head_dim`
                    for _ in 0..2 {
                        for &ang in &freqs {
                            cos_v.push(ang.cos());
                            sin_v.push(ang.sin());
                        }
                    }
                }
            }
        }
        let total = running as usize;
        let cos_t = DenseTensor::from_f32_slice(ctx, &[total as i64, head_dim as i64], &cos_v)?;
        let sin_t = DenseTensor::from_f32_slice(ctx, &[total as i64, head_dim as i64], &sin_v)?;
        let cu_t = i32_tensor_from_slice(ctx, &[cu.len() as i64], &cu)?;
        Ok((cos_t, sin_t, cu_t))
    }
}
