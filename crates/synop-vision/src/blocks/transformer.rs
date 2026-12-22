use synop_compute::{
    activation, add, binary_broadcast, cyclic_shift_2d_tensor, index_select, matmul, permute_nd,
    sdpa, slice_dim, softmax, transpose_12, window_partition_2d_tensor, window_reverse_2d_tensor,
    ActivationOp, BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_nn::layers::{Linear, SplitMix64};
use synop_nn::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};
use synop_nn::vision_norm::{Conv2d, LayerNorm};

use super::conv::LayerScale2d;

// ============================================================================
// 4. SwinTransformerBlock (`timm.models.swin_transformer`, W-MSA / SW-MSA)
// ============================================================================

/// Swin Transformer block with optional cyclic shift (`shift_size > 0` for SW-MSA) and
/// learnable 2D relative position bias table `[(2*Ws - 1)^2, num_heads]`.
pub struct SwinTransformerBlock {
    pub dim: usize,
    pub num_heads: usize,
    pub window_size: usize,
    pub shift_size: usize,
    pub norm1: LayerNorm,
    pub qkv: Linear,
    pub proj: Linear,
    pub rel_pos_bias_table: DenseTensor,
    pub norm2: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl SwinTransformerBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        dim: usize,
        num_heads: usize,
        window_size: usize,
        shift_size: usize,
        mlp_ratio: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if dim % num_heads != 0 {
            return Err(ComputeError::InvalidArgument("SwinTransformerBlock: dim % num_heads != 0"));
        }
        let table_len = (2 * window_size - 1) * (2 * window_size - 1);
        let rel_init = rng.normal_vec(table_len * num_heads, 0.02);
        Ok(Self {
            dim,
            num_heads,
            window_size,
            shift_size,
            norm1: LayerNorm::new(ctx, dim, 1e-5)?,
            qkv: Linear::new_with_bias(ctx, dim, dim * 3, rng)?,
            proj: Linear::new_with_bias(ctx, dim, dim, rng)?,
            rel_pos_bias_table: DenseTensor::from_f32_slice(
                ctx,
                &[table_len as i64, num_heads as i64],
                &rel_init,
            )?,
            norm2: LayerNorm::new(ctx, dim, 1e-5)?,
            fc1: Linear::new_with_bias(ctx, dim, dim * mlp_ratio.max(1), rng)?,
            fc2: Linear::new_with_bias(ctx, dim * mlp_ratio.max(1), dim, rng)?,
        })
    }

    /// Forward on `[B, H, W, C]` spatial token grid.
    pub fn forward_nhwc(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        b: usize,
        h: usize,
        w: usize,
    ) -> ComputeResult<DenseTensor> {
        let c = self.dim;
        let ws = self.window_size;
        let ws2 = ws * ws;
        let head_dim = c / self.num_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let x_flat = x.reshape(&[(b * h * w) as i64, c as i64])?;
        let n1_t = self
            .norm1
            .forward_infer(ctx, &x_flat)?
            .reshape(&[b as i64, h as i64, w as i64, c as i64])?;

        let shifted_t = if self.shift_size > 0 {
            let s = self.shift_size as isize;
            cyclic_shift_2d_tensor(ctx, &n1_t, b, h, w, c, -s, -s)?
        } else {
            n1_t
        };
        let wins_t = window_partition_2d_tensor(ctx, &shifted_t, b, h, w, c, ws)?;
        let n_wins = (b * (h / ws) * (w / ws)).max(1);
        let win_2d = wins_t.reshape(&[(n_wins * ws2) as i64, c as i64])?;
        let qkv_3d = self
            .qkv
            .forward_infer(ctx, &win_2d)?
            .reshape(&[n_wins as i64, ws2 as i64, (3 * c) as i64])?;
        let rel_w = 2 * ws - 1;
        let num_heads = self.num_heads;
        let nh = n_wins * num_heads;

        // 100% device-resident Swin Window Attention (zero D2H)
        let q_b = permute_nd(
            ctx,
            &slice_dim(ctx, &qkv_3d, 2, 0, c)?
                .reshape(&[n_wins as i64, ws2 as i64, num_heads as i64, head_dim as i64])?,
            &[0, 2, 1, 3],
        )?
        .reshape(&[nh as i64, ws2 as i64, head_dim as i64])?;
        let k_b = permute_nd(
            ctx,
            &slice_dim(ctx, &qkv_3d, 2, c, 2 * c)?
                .reshape(&[n_wins as i64, ws2 as i64, num_heads as i64, head_dim as i64])?,
            &[0, 2, 1, 3],
        )?
        .reshape(&[nh as i64, ws2 as i64, head_dim as i64])?;
        let v_b = permute_nd(
            ctx,
            &slice_dim(ctx, &qkv_3d, 2, 2 * c, 3 * c)?
                .reshape(&[n_wins as i64, ws2 as i64, num_heads as i64, head_dim as i64])?,
            &[0, 2, 1, 3],
        )?
        .reshape(&[nh as i64, ws2 as i64, head_dim as i64])?;

        let scale_t = DenseTensor::from_f32_slice(ctx, &[1], &[scale])?;
        let scores = binary_broadcast(ctx, &matmul(ctx, &q_b, &k_b, true)?, &scale_t, BinaryBroadcastOp::Mul)?
            .reshape(&[n_wins as i64, num_heads as i64, ws2 as i64, ws2 as i64])?;

        let mut rel_idx = Vec::with_capacity(ws2 * ws2);
        for qi in 0..ws2 {
            let (qy, qx) = (qi / ws, qi % ws);
            for ki in 0..ws2 {
                let (ky, kx) = (ki / ws, ki % ws);
                let ry = (qy + ws - 1) - ky;
                let rx = (qx + ws - 1) - kx;
                rel_idx.push((ry * rel_w + rx) as u32);
            }
        }
        let rel_idx_t = DenseTensor::from_u32_slice(ctx, &[rel_idx.len() as i64], &rel_idx)?;
        let rbias_gathered = index_select(ctx, &self.rel_pos_bias_table, 0, &rel_idx_t)?;
        let rbias = permute_nd(ctx, &rbias_gathered, &[1, 0])?
            .reshape(&[1, num_heads as i64, ws2 as i64, ws2 as i64])?;
        let logits = binary_broadcast(ctx, &scores, &rbias, BinaryBroadcastOp::Add)?
            .reshape(&[nh as i64, ws2 as i64, ws2 as i64])?;
        let probs = softmax(ctx, &logits)?;
        let ao_4d = matmul(ctx, &probs, &v_b, false)?
            .reshape(&[n_wins as i64, num_heads as i64, ws2 as i64, head_dim as i64])?;
        let ao_t = permute_nd(ctx, &ao_4d, &[0, 2, 1, 3])?
            .reshape(&[(n_wins * ws2) as i64, c as i64])?;
        let proj_t = self
            .proj
            .forward_infer(ctx, &ao_t)?
            .reshape(&[n_wins as i64, ws2 as i64, c as i64])?;
        let rev_t = window_reverse_2d_tensor(ctx, &proj_t, b, h, w, c, ws)?;
        let unshifted_t = if self.shift_size > 0 {
            let s = self.shift_size as isize;
            cyclic_shift_2d_tensor(ctx, &rev_t, b, h, w, c, s, s)?
        } else {
            rev_t
        };

        let unshifted_flat = unshifted_t.reshape(&[(b * h * w) as i64, c as i64])?;
        let h1_t = add(ctx, &x_flat, &unshifted_flat)?;
        let n2 = self.norm2.forward_infer(ctx, &h1_t)?;
        let fc1_out = self.fc1.forward_infer(ctx, &n2)?;
        let m1_t = activation(ctx, &fc1_out, ActivationOp::Gelu)?;
        let m2_t = self.fc2.forward_infer(ctx, &m1_t)?;
        let out_flat = add(ctx, &h1_t, &m2_t)?;
        out_flat.reshape(&[b as i64, h as i64, w as i64, c as i64])
    }
}

impl Module for SwinTransformerBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.norm1.param_refs();
        p.extend(self.qkv.param_refs());
        p.extend(self.proj.param_refs());
        p.push(&self.rel_pos_bias_table);
        p.extend(self.norm2.param_refs());
        p.extend(self.fc1.param_refs());
        p.extend(self.fc2.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.norm1.param_muts();
        p.extend(self.qkv.param_muts());
        p.extend(self.proj.param_muts());
        p.push(&mut self.rel_pos_bias_table);
        p.extend(self.norm2.param_muts());
        p.extend(self.fc1.param_muts());
        p.extend(self.fc2.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.norm1.named_parameters(&join_param_path(prefix, "norm1"));
        p.extend(self.qkv.named_parameters(&join_param_path(prefix, "qkv")));
        p.extend(self.proj.named_parameters(&join_param_path(prefix, "proj")));
        p.push((join_param_path(prefix, "rel_pos_bias_table"), &self.rel_pos_bias_table));
        p.extend(self.norm2.named_parameters(&join_param_path(prefix, "norm2")));
        p.extend(self.fc1.named_parameters(&join_param_path(prefix, "fc1")));
        p.extend(self.fc2.named_parameters(&join_param_path(prefix, "fc2")));
        p
    }
}

impl PortModule for SwinTransformerBlock {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_INPUT]
    }
    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
    }
    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        let d = x.dims();
        if x.rank() != 4 {
            return Err(ComputeError::InvalidArgument(
                "SwinTransformerBlock::forward_ports expects 4D [B, H, W, C] input",
            ));
        }
        Ok(TensorPacket::single(
            TensorPacket::PORT_OUTPUT,
            self.forward_nhwc(ctx, x, d[0], d[1], d[2])?,
        ))
    }
}

// ============================================================================
// 5. PatchEmbed2d & VitVisionBlock (`timm.models.vision_transformer`)
// ============================================================================

/// 2D strided patch embedding `[N, C_in, H, W] -> [N, (H/P)*(W/P), embed_dim]`.
pub struct PatchEmbed2d {
    pub patch_size: usize,
    pub embed_dim: usize,
    pub proj: Conv2d,
}

impl PatchEmbed2d {
    pub fn new(
        ctx: &ComputeContext,
        in_chans: usize,
        embed_dim: usize,
        patch_size: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            patch_size,
            embed_dim,
            proj: Conv2d::new(
                ctx,
                in_chans,
                embed_dim,
                [patch_size, patch_size],
                [patch_size, patch_size],
                [0, 0],
                [1, 1],
                1,
                true,
                rng,
            )?,
        })
    }

    pub fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let y = self.proj.forward_infer(ctx, x)?;
        let d = y.dims();
        let (n, c, gh, gw) = (d[0], d[1], d[2], d[3]);
        let nhwc = permute_nd(ctx, &y, &[0, 2, 3, 1])?;
        nhwc.reshape(&[n as i64, (gh * gw) as i64, c as i64])
    }
}

impl Module for PatchEmbed2d {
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

/// Pre-Norm ViT / DINOv2 / EVA-02 Vision Transformer block with `LayerScale2d`.
pub struct VitVisionBlock {
    pub dim: usize,
    pub num_heads: usize,
    pub norm1: LayerNorm,
    pub qkv: Linear,
    pub proj: Linear,
    pub ls1: LayerScale2d,
    pub norm2: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
    pub ls2: LayerScale2d,
}

impl VitVisionBlock {
    pub fn new(
        ctx: &ComputeContext,
        dim: usize,
        num_heads: usize,
        mlp_ratio: usize,
        layer_scale_init: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if dim % num_heads != 0 {
            return Err(ComputeError::InvalidArgument("VitVisionBlock: dim % num_heads != 0"));
        }
        Ok(Self {
            dim,
            num_heads,
            norm1: LayerNorm::new(ctx, dim, 1e-6)?,
            qkv: Linear::new_with_bias(ctx, dim, dim * 3, rng)?,
            proj: Linear::new_with_bias(ctx, dim, dim, rng)?,
            ls1: LayerScale2d::new(ctx, dim, layer_scale_init)?,
            norm2: LayerNorm::new(ctx, dim, 1e-6)?,
            fc1: Linear::new_with_bias(ctx, dim, dim * mlp_ratio.max(1), rng)?,
            fc2: Linear::new_with_bias(ctx, dim * mlp_ratio.max(1), dim, rng)?,
            ls2: LayerScale2d::new(ctx, dim, layer_scale_init)?,
        })
    }

    pub fn forward_tokens(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.forward_tokens_with_overlay(ctx, x, "", &NoopParamOverlay)
    }

    /// Device-resident ViT forward pass using L1 `sdpa`, `activation(Gelu)`, `add` and live [`ParamOverlay`].
    pub fn forward_tokens_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let d = x.dims();
        let (b, seq, c) = if x.rank() == 3 {
            (d[0], d[1], d[2])
        } else {
            (1, d[0], d[1])
        };
        let head_dim = c / self.num_heads;
        let x2 = x.reshape(&[(b * seq) as i64, c as i64])?;
        let n1 = self.norm1.forward_infer_with_overlay(
            ctx,
            &x2,
            &join_param_path(prefix, "norm1"),
            overlay,
        )?;
        let qkv = self.qkv.forward_infer_with_overlay(
            ctx,
            &n1,
            &join_param_path(prefix, "qkv"),
            overlay,
        )?;
        let qkv3 = qkv.reshape(&[b as i64, seq as i64, (3 * c) as i64])?;
        let q = slice_dim(ctx, &qkv3, 2, 0, c)?;
        let k = slice_dim(ctx, &qkv3, 2, c, 2 * c)?;
        let v = slice_dim(ctx, &qkv3, 2, 2 * c, 3 * c)?;
        let qh = transpose_12(ctx, &q.reshape(&[b as i64, seq as i64, self.num_heads as i64, head_dim as i64])?)?;
        let kh = transpose_12(ctx, &k.reshape(&[b as i64, seq as i64, self.num_heads as i64, head_dim as i64])?)?;
        let vh = transpose_12(ctx, &v.reshape(&[b as i64, seq as i64, self.num_heads as i64, head_dim as i64])?)?;
        let (attn_h, _) = sdpa(ctx, &qh, &kh, &vh, false)?;
        let a_t = transpose_12(ctx, &attn_h)?.reshape(&[(b * seq) as i64, c as i64])?;
        let p1 = self.proj.forward_infer_with_overlay(
            ctx,
            &a_t,
            &join_param_path(prefix, "proj"),
            overlay,
        )?;
        let ls1_tmp = LayerScale2d {
            channels: c,
            gamma: overlay.resolve(
                ctx,
                &join_param_path(&join_param_path(prefix, "ls1"), "gamma"),
                &self.ls1.gamma,
            )?,
        };
        let s1 = ls1_tmp.forward_last_dim(ctx, &p1)?;
        let h1 = add(ctx, &x2, &s1)?;
        let n2 = self.norm2.forward_infer_with_overlay(
            ctx,
            &h1,
            &join_param_path(prefix, "norm2"),
            overlay,
        )?;
        let m1 = self.fc1.forward_infer_with_overlay(
            ctx,
            &n2,
            &join_param_path(prefix, "fc1"),
            overlay,
        )?;
        let m1_g = activation(ctx, &m1, ActivationOp::Gelu)?;
        let m2 = self.fc2.forward_infer_with_overlay(
            ctx,
            &m1_g,
            &join_param_path(prefix, "fc2"),
            overlay,
        )?;
        let ls2_tmp = LayerScale2d {
            channels: c,
            gamma: overlay.resolve(
                ctx,
                &join_param_path(&join_param_path(prefix, "ls2"), "gamma"),
                &self.ls2.gamma,
            )?,
        };
        let s2 = ls2_tmp.forward_last_dim(ctx, &m2)?;
        let out = add(ctx, &h1, &s2)?;
        if x.rank() == 3 {
            out.reshape(&[b as i64, seq as i64, c as i64])
        } else {
            out.reshape(&[seq as i64, c as i64])
        }
    }
}

impl Module for VitVisionBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.norm1.param_refs();
        p.extend(self.qkv.param_refs());
        p.extend(self.proj.param_refs());
        p.extend(self.ls1.param_refs());
        p.extend(self.norm2.param_refs());
        p.extend(self.fc1.param_refs());
        p.extend(self.fc2.param_refs());
        p.extend(self.ls2.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.norm1.param_muts();
        p.extend(self.qkv.param_muts());
        p.extend(self.proj.param_muts());
        p.extend(self.ls1.param_muts());
        p.extend(self.norm2.param_muts());
        p.extend(self.fc1.param_muts());
        p.extend(self.fc2.param_muts());
        p.extend(self.ls2.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.norm1.named_parameters(&join_param_path(prefix, "norm1"));
        p.extend(self.qkv.named_parameters(&join_param_path(prefix, "qkv")));
        p.extend(self.proj.named_parameters(&join_param_path(prefix, "proj")));
        p.extend(self.ls1.named_parameters(&join_param_path(prefix, "ls1")));
        p.extend(self.norm2.named_parameters(&join_param_path(prefix, "norm2")));
        p.extend(self.fc1.named_parameters(&join_param_path(prefix, "fc1")));
        p.extend(self.fc2.named_parameters(&join_param_path(prefix, "fc2")));
        p.extend(self.ls2.named_parameters(&join_param_path(prefix, "ls2")));
        p
    }
}

impl PortModule for VitVisionBlock {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_INPUT]
    }
    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
    }
    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        Ok(TensorPacket::single(
            TensorPacket::PORT_OUTPUT,
            self.forward_tokens(ctx, x)?,
        ))
    }
    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        Ok(TensorPacket::single(
            TensorPacket::PORT_OUTPUT,
            self.forward_tokens_with_overlay(ctx, x, prefix, overlay)?,
        ))
    }
}

