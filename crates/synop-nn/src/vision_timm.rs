//! `torchvision` & `timm` Vision Ecosystem Modules (`synop-nn::vision_timm`).
//!
//! Modern CNN, Hierarchical Vision Transformer, Detection FPN, and Augmentation primitives:
//! - [`LayerScale2d`]: Channel-wise learnable `gamma` scaling (`timm`).
//! - [`SqueezeExcite2d`]: Global-pool channel attention (`timm.layers.SqueezeExcite`).
//! - [`MbConvBlock`]: MobileNetV3 / EfficientNet inverted residual (expand -> DW -> SE -> project).
//! - [`ConvNeXtBlock`]: Depthwise 7x7 -> channels-last LayerNorm -> 4x GELU MLP -> LayerScale (`PortModule`).
//! - [`SwinTransformerBlock`]: Cyclic shift -> Window Partition -> W-MSA / SW-MSA with 2D relative
//!   position bias -> Window Reverse -> MLP (`PortModule`).
//! - [`PatchEmbed2d`] & [`VitVisionBlock`]: Patchify + pre-norm MHSA + LayerScale + MLP (`PortModule`).
//! - [`FeaturePyramidNetwork`]: `torchvision.ops.FeaturePyramidNetwork` top-down lateral 1x1 +
//!   2x bilinear upsample + 3x3 smooth pyramid (`P2..P5`).
//! - [`VisionTransforms`]: `normalize_image_nchw`, `random_resized_crop_nchw`, and Philox Beta
//!   `mixup_cutmix_batch` (`timm.data.mixup`).

use synop_compute::{
    activation, add, cyclic_shift_2d, interpolate_2d, permute_nd, sdpa, slice_dim, transpose_12,
    window_partition_2d, window_reverse_2d, ActivationOp, ComputeContext, ComputeError,
    ComputeResult, DenseTensor, InterpolateMode, PhiloxSampler,
};
use synop_dtype::{PhiloxKey, RngDomain};

use crate::layers::{Linear, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};
use crate::vision_norm::{Conv2d, LayerNorm};

#[inline]
fn gelu_f32(x: f32) -> f32 {
    let c = (0.797_884_56 * (x + 0.044_715 * x * x * x)).tanh();
    0.5 * x * (1.0 + c)
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ============================================================================
// 1. LayerScale2d & SqueezeExcite2d (`timm.layers`)
// ============================================================================

/// Learnable per-channel LayerScale (`gamma`, initialized to `init_value`, e.g. `1e-6`).
pub struct LayerScale2d {
    pub channels: usize,
    pub gamma: DenseTensor,
}

impl LayerScale2d {
    pub fn new(ctx: &ComputeContext, channels: usize, init_value: f32) -> ComputeResult<Self> {
        Ok(Self {
            channels,
            gamma: DenseTensor::from_f32_slice(ctx, &[channels as i64], &vec![init_value; channels])?,
        })
    }

    pub fn forward_nchw(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let d = x.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        let xh = x.to_vec::<f32>(ctx)?;
        let gh = self.gamma.to_vec::<f32>(ctx)?;
        let hw = h * w;
        let mut out = vec![0.0f32; xh.len()];
        for b in 0..n {
            for ch in 0..c {
                let g = gh[ch];
                let base = (b * c + ch) * hw;
                for p in 0..hw {
                    out[base + p] = xh[base + p] * g;
                }
            }
        }
        DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, h as i64, w as i64], &out)
    }

    pub fn forward_last_dim(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let r = x.rank();
        let dims = &x.dims()[..r];
        let c = self.channels;
        let rows = x.numel() / c;
        let xh = x.to_vec::<f32>(ctx)?;
        let gh = self.gamma.to_vec::<f32>(ctx)?;
        let mut out = vec![0.0f32; xh.len()];
        for row in 0..rows {
            let base = row * c;
            for ch in 0..c {
                out[base + ch] = xh[base + ch] * gh[ch];
            }
        }
        let i64_d: Vec<i64> = dims.iter().map(|&v| v as i64).collect();
        DenseTensor::from_f32_slice(ctx, &i64_d, &out)
    }
}

impl Module for LayerScale2d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.gamma]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.gamma]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![(join_param_path(prefix, "gamma"), &self.gamma)]
    }
}

/// Squeeze-and-Excitation channel attention (`timm.layers.SqueezeExcite`).
pub struct SqueezeExcite2d {
    pub channels: usize,
    pub rd_channels: usize,
    pub fc_reduce: Linear,
    pub fc_expand: Linear,
}

impl SqueezeExcite2d {
    pub fn new(
        ctx: &ComputeContext,
        channels: usize,
        rd_ratio: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let rd = ((channels as f32) * rd_ratio).round().max(1.0) as usize;
        Ok(Self {
            channels,
            rd_channels: rd,
            fc_reduce: Linear::new_with_bias(ctx, channels, rd, rng)?,
            fc_expand: Linear::new_with_bias(ctx, rd, channels, rng)?,
        })
    }

    pub fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let d = x.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        let hw = h * w;
        let xh = x.to_vec::<f32>(ctx)?;

        let mut gap = vec![0.0f32; n * c];
        let inv_hw = 1.0 / (hw as f32);
        for b in 0..n {
            for ch in 0..c {
                let base = (b * c + ch) * hw;
                let sum: f32 = xh[base..base + hw].iter().copied().sum();
                gap[b * c + ch] = sum * inv_hw;
            }
        }
        let gap_t = DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64], &gap)?;
        let h1 = self.fc_reduce.forward_infer(ctx, &gap_t)?.to_vec::<f32>(ctx)?;
        let h1_act: Vec<f32> = h1.into_iter().map(silu_f32).collect();
        let h1_t = DenseTensor::from_f32_slice(ctx, &[n as i64, self.rd_channels as i64], &h1_act)?;
        let gates: Vec<f32> = self
            .fc_expand
            .forward_infer(ctx, &h1_t)?
            .to_vec::<f32>(ctx)?
            .into_iter()
            .map(sigmoid_f32)
            .collect();

        let mut out = vec![0.0f32; xh.len()];
        for b in 0..n {
            for ch in 0..c {
                let g = gates[b * c + ch];
                let base = (b * c + ch) * hw;
                for p in 0..hw {
                    out[base + p] = xh[base + p] * g;
                }
            }
        }
        DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, h as i64, w as i64], &out)
    }
}

impl Module for SqueezeExcite2d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.fc_reduce.param_refs();
        p.extend(self.fc_expand.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.fc_reduce.param_muts();
        p.extend(self.fc_expand.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.fc_reduce.named_parameters(&join_param_path(prefix, "fc_reduce"));
        p.extend(self.fc_expand.named_parameters(&join_param_path(prefix, "fc_expand")));
        p
    }
}

// ============================================================================
// 2. MbConvBlock (EfficientNet / MobileNetV3 Inverted Residual + SE)
// ============================================================================

/// Inverted Residual Block with Depthwise Convolution & Squeeze-and-Excitation (`timm` / `torchvision`).
pub struct MbConvBlock {
    pub in_channels: usize,
    pub out_channels: usize,
    pub stride: usize,
    pub conv_expand: Conv2d,
    pub conv_dw: Conv2d,
    pub se: SqueezeExcite2d,
    pub conv_project: Conv2d,
}

impl MbConvBlock {
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        expand_ratio: usize,
        kernel_size: usize,
        stride: usize,
        se_ratio: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let mid = in_channels * expand_ratio.max(1);
        let pad = kernel_size / 2;
        Ok(Self {
            in_channels,
            out_channels,
            stride,
            conv_expand: Conv2d::new(ctx, in_channels, mid, [1, 1], [1, 1], [0, 0], [1, 1], 1, true, rng)?,
            conv_dw: Conv2d::new(
                ctx,
                mid,
                mid,
                [kernel_size, kernel_size],
                [stride, stride],
                [pad, pad],
                [1, 1],
                mid,
                true,
                rng,
            )?,
            se: SqueezeExcite2d::new(ctx, mid, se_ratio, rng)?,
            conv_project: Conv2d::new(ctx, mid, out_channels, [1, 1], [1, 1], [0, 0], [1, 1], 1, true, rng)?,
        })
    }

    pub fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.forward_infer_with_overlay(ctx, x, "", &NoopParamOverlay)
    }

    /// Device-resident MBConv forward pass with live [`ParamOverlay`] support.
    pub fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let e = self.conv_expand.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "conv_expand"),
            overlay,
        )?;
        let e_act = activation(ctx, &e, ActivationOp::Silu)?;
        let dw = self.conv_dw.forward_infer_with_overlay(
            ctx,
            &e_act,
            &join_param_path(prefix, "conv_dw"),
            overlay,
        )?;
        let dw_act = activation(ctx, &dw, ActivationOp::Silu)?;
        let se_out = self.se.forward_infer(ctx, &dw_act)?;
        let proj = self.conv_project.forward_infer_with_overlay(
            ctx,
            &se_out,
            &join_param_path(prefix, "conv_project"),
            overlay,
        )?;

        if self.stride == 1 && self.in_channels == self.out_channels {
            add(ctx, x, &proj)
        } else {
            Ok(proj)
        }
    }
}

impl Module for MbConvBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.conv_expand.param_refs();
        p.extend(self.conv_dw.param_refs());
        p.extend(self.se.param_refs());
        p.extend(self.conv_project.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.conv_expand.param_muts();
        p.extend(self.conv_dw.param_muts());
        p.extend(self.se.param_muts());
        p.extend(self.conv_project.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.conv_expand.named_parameters(&join_param_path(prefix, "conv_expand"));
        p.extend(self.conv_dw.named_parameters(&join_param_path(prefix, "conv_dw")));
        p.extend(self.se.named_parameters(&join_param_path(prefix, "se")));
        p.extend(self.conv_project.named_parameters(&join_param_path(prefix, "conv_project")));
        p
    }
}

impl PortModule for MbConvBlock {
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
            self.forward_infer(ctx, x)?,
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
            self.forward_infer_with_overlay(ctx, x, prefix, overlay)?,
        ))
    }
}

// ============================================================================
// 3. ConvNeXtBlock (`timm.models.convnext`, DW 7x7 + LN + 4x GELU + LayerScale)
// ============================================================================

/// ConvNeXt block operating on 4D NCHW `[B, C, H, W]` (or reshaped 2D token grids via `PortModule`).
pub struct ConvNeXtBlock {
    pub channels: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub dwconv: Conv2d,
    pub norm: LayerNorm,
    pub pwconv1: Linear,
    pub pwconv2: Linear,
    pub layer_scale: LayerScale2d,
}

impl ConvNeXtBlock {
    pub fn new(
        ctx: &ComputeContext,
        channels: usize,
        grid_h: usize,
        grid_w: usize,
        kernel_size: usize,
        mlp_ratio: usize,
        layer_scale_init: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let pad = kernel_size / 2;
        let hidden = channels * mlp_ratio.max(1);
        Ok(Self {
            channels,
            grid_h,
            grid_w,
            dwconv: Conv2d::new(
                ctx,
                channels,
                channels,
                [kernel_size, kernel_size],
                [1, 1],
                [pad, pad],
                [1, 1],
                channels,
                true,
                rng,
            )?,
            norm: LayerNorm::new(ctx, channels, 1e-6)?,
            pwconv1: Linear::new_with_bias(ctx, channels, hidden, rng)?,
            pwconv2: Linear::new_with_bias(ctx, hidden, channels, rng)?,
            layer_scale: LayerScale2d::new(ctx, channels, layer_scale_init)?,
        })
    }

    pub fn forward_nchw(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.forward_nchw_with_overlay(ctx, x, "", &NoopParamOverlay)
    }

    /// Device-resident ConvNeXt forward pass using L1 `permute_nd`, `activation(GELU)`, `add`, and live [`ParamOverlay`].
    pub fn forward_nchw_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let d = x.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        let hw = h * w;
        let dw = self.dwconv.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "dwconv"),
            overlay,
        )?;
        let nhwc = permute_nd(ctx, &dw, &[0, 2, 3, 1])?;
        let t_flat = nhwc.reshape(&[(n * hw) as i64, c as i64])?;
        let normed = self.norm.forward_infer_with_overlay(
            ctx,
            &t_flat,
            &join_param_path(prefix, "norm"),
            overlay,
        )?;
        let h1 = self.pwconv1.forward_infer_with_overlay(
            ctx,
            &normed,
            &join_param_path(prefix, "pwconv1"),
            overlay,
        )?;
        let h1_g = activation(ctx, &h1, ActivationOp::Gelu)?;
        let h2 = self.pwconv2.forward_infer_with_overlay(
            ctx,
            &h1_g,
            &join_param_path(prefix, "pwconv2"),
            overlay,
        )?;
        let gamma_ov = overlay.resolve(
            ctx,
            &join_param_path(&join_param_path(prefix, "layer_scale"), "gamma"),
            &self.layer_scale.gamma,
        )?;
        let ls_tmp = LayerScale2d {
            channels: c,
            gamma: gamma_ov,
        };
        let scaled_flat = ls_tmp.forward_last_dim(ctx, &h2)?;
        let scaled_nhwc = scaled_flat.reshape(&[n as i64, h as i64, w as i64, c as i64])?;
        let scaled_nchw = permute_nd(ctx, &scaled_nhwc, &[0, 3, 1, 2])?;
        add(ctx, x, &scaled_nchw)
    }
}

impl Module for ConvNeXtBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.dwconv.param_refs();
        p.extend(self.norm.param_refs());
        p.extend(self.pwconv1.param_refs());
        p.extend(self.pwconv2.param_refs());
        p.extend(self.layer_scale.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.dwconv.param_muts();
        p.extend(self.norm.param_muts());
        p.extend(self.pwconv1.param_muts());
        p.extend(self.pwconv2.param_muts());
        p.extend(self.layer_scale.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.dwconv.named_parameters(&join_param_path(prefix, "dwconv"));
        p.extend(self.norm.named_parameters(&join_param_path(prefix, "norm")));
        p.extend(self.pwconv1.named_parameters(&join_param_path(prefix, "pwconv1")));
        p.extend(self.pwconv2.named_parameters(&join_param_path(prefix, "pwconv2")));
        p.extend(self.layer_scale.named_parameters(&join_param_path(prefix, "layer_scale")));
        p
    }
}

impl PortModule for ConvNeXtBlock {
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
        self.forward_ports_with_overlay(ctx, inputs, "", &NoopParamOverlay)
    }

    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        if x.rank() == 4 {
            return Ok(TensorPacket::single(
                TensorPacket::PORT_OUTPUT,
                self.forward_nchw_with_overlay(ctx, x, prefix, overlay)?,
            ));
        }
        let hw = self.grid_h * self.grid_w;
        let rows = x.dims()[0];
        let b = (rows / hw).max(1);
        let c = self.channels;
        if rows == b * hw {
            let nhwc = x.reshape(&[b as i64, self.grid_h as i64, self.grid_w as i64, c as i64])?;
            let nchw = permute_nd(ctx, &nhwc, &[0, 3, 1, 2])?;
            let y4 = self.forward_nchw_with_overlay(ctx, &nchw, prefix, overlay)?;
            let y_nhwc = permute_nd(ctx, &y4, &[0, 2, 3, 1])?;
            return Ok(TensorPacket::single(
                TensorPacket::PORT_OUTPUT,
                y_nhwc.reshape(&[rows as i64, c as i64])?,
            ));
        }
        let xh = x.to_vec::<f32>(ctx)?;
        let mut nchw = vec![0.0f32; b * c * hw];
        for bi in 0..b {
            for pos in 0..hw {
                let r = (bi * hw + pos).min(rows - 1);
                for ch in 0..c {
                    nchw[(bi * c + ch) * hw + pos] = xh[r * c + ch];
                }
            }
        }
        let t4 = DenseTensor::from_f32_slice(
            ctx,
            &[b as i64, c as i64, self.grid_h as i64, self.grid_w as i64],
            &nchw,
        )?;
        let y4 = self.forward_nchw_with_overlay(ctx, &t4, prefix, overlay)?.to_vec::<f32>(ctx)?;
        let mut y2 = vec![0.0f32; rows * c];
        for bi in 0..b {
            for pos in 0..hw {
                let r = bi * hw + pos;
                if r < rows {
                    for ch in 0..c {
                        y2[r * c + ch] = y4[(bi * c + ch) * hw + pos];
                    }
                }
            }
        }
        Ok(TensorPacket::single(
            TensorPacket::PORT_OUTPUT,
            DenseTensor::from_f32_slice(ctx, &[rows as i64, c as i64], &y2)?,
        ))
    }
}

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
        let xh = x_flat.to_vec::<f32>(ctx)?;
        let n1 = self.norm1.forward_infer(ctx, &x_flat)?.to_vec::<f32>(ctx)?;

        let shifted = if self.shift_size > 0 {
            let s = self.shift_size as isize;
            cyclic_shift_2d(&n1, b, h, w, c, -s, -s)
        } else {
            n1
        };
        let wins = window_partition_2d(&shifted, b, h, w, c, ws)?;
        let n_wins = (b * (h / ws) * (w / ws)).max(1);
        let win_t = DenseTensor::from_f32_slice(ctx, &[(n_wins * ws2) as i64, c as i64], &wins)?;
        let qkv = self.qkv.forward_infer(ctx, &win_t)?.to_vec::<f32>(ctx)?;
        let rpb = self.rel_pos_bias_table.to_vec::<f32>(ctx)?;
        let rel_w = 2 * ws - 1;

        let mut attn_out = vec![0.0f32; n_wins * ws2 * c];
        for wi in 0..n_wins {
            for hd in 0..self.num_heads {
                for qi in 0..ws2 {
                    let qy = qi / ws;
                    let qx = qi % ws;
                    let q_off = (wi * ws2 + qi) * 3 * c + hd * head_dim;
                    let mut scores = vec![0.0f32; ws2];
                    let mut max_s = f32::NEG_INFINITY;
                    for ki in 0..ws2 {
                        let ky = ki / ws;
                        let kx = ki % ws;
                        let k_off = (wi * ws2 + ki) * 3 * c + c + hd * head_dim;
                        let mut dot = 0.0f32;
                        for d_i in 0..head_dim {
                            dot += qkv[q_off + d_i] * qkv[k_off + d_i];
                        }
                        let ry = (qy + ws - 1) - ky;
                        let rx = (qx + ws - 1) - kx;
                        let bias = rpb[(ry * rel_w + rx) * self.num_heads + hd];
                        let s = dot * scale + bias;
                        scores[ki] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0f32;
                    for s in scores.iter_mut() {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    }
                    let inv = 1.0 / denom.max(1e-9);
                    let out_off = (wi * ws2 + qi) * c + hd * head_dim;
                    for ki in 0..ws2 {
                        let p = scores[ki] * inv;
                        let v_off = (wi * ws2 + ki) * 3 * c + 2 * c + hd * head_dim;
                        for d_i in 0..head_dim {
                            attn_out[out_off + d_i] += p * qkv[v_off + d_i];
                        }
                    }
                }
            }
        }

        let ao_t = DenseTensor::from_f32_slice(ctx, &[(n_wins * ws2) as i64, c as i64], &attn_out)?;
        let proj_w = self.proj.forward_infer(ctx, &ao_t)?.to_vec::<f32>(ctx)?;
        let rev = window_reverse_2d(&proj_w, b, h, w, c, ws)?;
        let unshifted = if self.shift_size > 0 {
            let s = self.shift_size as isize;
            cyclic_shift_2d(&rev, b, h, w, c, s, s)
        } else {
            rev
        };

        let h1: Vec<f32> = xh.iter().zip(unshifted.iter()).map(|(a, b)| a + b).collect();
        let h1_t = DenseTensor::from_f32_slice(ctx, &[(b * h * w) as i64, c as i64], &h1)?;
        let n2 = self.norm2.forward_infer(ctx, &h1_t)?;
        let m1: Vec<f32> = self
            .fc1
            .forward_infer(ctx, &n2)?
            .to_vec::<f32>(ctx)?
            .into_iter()
            .map(gelu_f32)
            .collect();
        let m1_t = DenseTensor::from_f32_slice(ctx, &[(b * h * w) as i64, self.fc1.out_features as i64], &m1)?;
        let m2 = self.fc2.forward_infer(ctx, &m1_t)?.to_vec::<f32>(ctx)?;
        let out: Vec<f32> = h1.iter().zip(m2.iter()).map(|(a, b)| a + b).collect();
        DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, w as i64, c as i64], &out)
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

// ============================================================================
// 6. FeaturePyramidNetwork (`torchvision.ops.FeaturePyramidNetwork`)
// ============================================================================

/// Top-down multi-scale Feature Pyramid Network (lateral 1x1 + 2x bilinear upsample + 3x3 smooth).
pub struct FeaturePyramidNetwork {
    pub out_channels: usize,
    pub lateral_convs: Vec<Conv2d>,
    pub output_convs: Vec<Conv2d>,
}

impl FeaturePyramidNetwork {
    pub fn new(
        ctx: &ComputeContext,
        in_channels_list: &[usize],
        out_channels: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let mut lateral_convs = Vec::with_capacity(in_channels_list.len());
        let mut output_convs = Vec::with_capacity(in_channels_list.len());
        for &c_in in in_channels_list {
            lateral_convs.push(Conv2d::new(ctx, c_in, out_channels, [1, 1], [1, 1], [0, 0], [1, 1], 1, true, rng)?);
            output_convs.push(Conv2d::new(ctx, out_channels, out_channels, [3, 3], [1, 1], [1, 1], [1, 1], 1, true, rng)?);
        }
        Ok(Self {
            out_channels,
            lateral_convs,
            output_convs,
        })
    }

    /// Takes multi-scale feature maps `[C2, C3, ...]` (finest to coarsest) and returns `[P2, P3, ...]`.
    pub fn forward_pyramid(
        &self,
        ctx: &ComputeContext,
        features: &[&DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        self.forward_pyramid_with_overlay(ctx, features, "", &NoopParamOverlay)
    }

    pub fn forward_pyramid_with_overlay(
        &self,
        ctx: &ComputeContext,
        features: &[&DenseTensor],
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<Vec<DenseTensor>> {
        if features.len() != self.lateral_convs.len() || features.is_empty() {
            return Err(ComputeError::InvalidArgument("FeaturePyramidNetwork: feature count mismatch"));
        }
        let n_lvls = features.len();
        let mut laterals = Vec::with_capacity(n_lvls);
        for i in 0..n_lvls {
            laterals.push(self.lateral_convs[i].forward_infer_with_overlay(
                ctx,
                features[i],
                &join_param_path(prefix, &format!("lateral.{i}")),
                overlay,
            )?);
        }
        for i in (0..(n_lvls - 1)).rev() {
            let td = laterals[i].dims();
            let up = interpolate_2d(ctx, &laterals[i + 1], [td[2], td[3]], InterpolateMode::Bilinear, false)?;
            laterals[i] = add(ctx, &laterals[i], &up)?;
        }
        let mut outputs = Vec::with_capacity(n_lvls);
        for i in 0..n_lvls {
            outputs.push(self.output_convs[i].forward_infer_with_overlay(
                ctx,
                &laterals[i],
                &join_param_path(prefix, &format!("output.{i}")),
                overlay,
            )?);
        }
        Ok(outputs)
    }
}

impl Module for FeaturePyramidNetwork {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = Vec::new();
        for c in &self.lateral_convs {
            p.extend(c.param_refs());
        }
        for c in &self.output_convs {
            p.extend(c.param_refs());
        }
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = Vec::new();
        for c in &mut self.lateral_convs {
            p.extend(c.param_muts());
        }
        for c in &mut self.output_convs {
            p.extend(c.param_muts());
        }
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = Vec::new();
        for (i, c) in self.lateral_convs.iter().enumerate() {
            p.extend(c.named_parameters(&join_param_path(prefix, &format!("lateral.{i}"))));
        }
        for (i, c) in self.output_convs.iter().enumerate() {
            p.extend(c.named_parameters(&join_param_path(prefix, &format!("output.{i}"))));
        }
        p
    }
}

impl PortModule for FeaturePyramidNetwork {
    fn input_ports(&self) -> &[&'static str] {
        &["c2", "c3"]
    }
    fn output_ports(&self) -> &[&'static str] {
        &["p2", "p3"]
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
        let n_lvls = self.lateral_convs.len();
        let mut feats = Vec::with_capacity(n_lvls);
        for i in 0..n_lvls {
            let port = format!("c{}", i + 2);
            feats.push(inputs.require(&port)?);
        }
        let outs = self.forward_pyramid_with_overlay(ctx, &feats, prefix, overlay)?;
        let mut pkt = TensorPacket::new();
        for (i, t) in outs.into_iter().enumerate() {
            pkt.insert(format!("p{}", i + 2), t);
        }
        Ok(pkt)
    }
}

// ============================================================================
// 7. VisionTransforms (`torchvision.transforms.v2` & `timm.data.mixup`)
// ============================================================================

/// Stateless `torchvision` / `timm` image preprocessing & Mixup/CutMix augmentation utilities.
pub struct VisionTransforms;

impl VisionTransforms {
    /// Channel-wise ImageNet normalization on `[N, C, H, W]`.
    pub fn normalize_image_nchw(
        ctx: &ComputeContext,
        x: &DenseTensor,
        mean: &[f32],
        std: &[f32],
    ) -> ComputeResult<DenseTensor> {
        let d = x.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        if mean.len() != c || std.len() != c {
            return Err(ComputeError::InvalidArgument("normalize_image_nchw: mean/std len != C"));
        }
        let hw = h * w;
        let xh = x.to_vec::<f32>(ctx)?;
        let mut out = vec![0.0f32; xh.len()];
        for b in 0..n {
            for ch in 0..c {
                let m = mean[ch];
                let inv_s = 1.0 / std[ch].max(1e-8);
                let base = (b * c + ch) * hw;
                for p in 0..hw {
                    out[base + p] = (xh[base + p] - m) * inv_s;
                }
            }
        }
        DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, h as i64, w as i64], &out)
    }

    /// Deterministic Philox-seeded Mixup / CutMix (`timm.data.Mixup`) on `[N, C, H, W]` + soft labels `[N, num_classes]`.
    /// Returns `(mixed_images, mixed_soft_labels, effective_lambda)`.
    pub fn mixup_cutmix_batch(
        ctx: &ComputeContext,
        images: &DenseTensor,
        labels: &[usize],
        num_classes: usize,
        use_cutmix: bool,
        seed: u64,
    ) -> ComputeResult<(DenseTensor, DenseTensor, f32)> {
        let d = images.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        if labels.len() != n {
            return Err(ComputeError::InvalidArgument("mixup_cutmix_batch: labels len != batch"));
        }
        let mut rng = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(seed, RngDomain::DROPOUT));
        let lam_raw = (0.2 + 0.6 * rng.next_unit_f64()) as f32;
        let ih = images.to_vec::<f32>(ctx)?;
        let mut out_img = ih.clone();
        let hw = h * w;

        let eff_lam = if use_cutmix {
            let cut_rat = (1.0 - lam_raw).sqrt();
            let cw = ((w as f32) * cut_rat).round().max(1.0) as usize;
            let ch_sz = ((h as f32) * cut_rat).round().max(1.0) as usize;
            let cx = rng.next_bounded_u64(w as u64) as usize;
            let cy = rng.next_bounded_u64(h as u64) as usize;
            let x1 = cx.saturating_sub(cw / 2);
            let y1 = cy.saturating_sub(ch_sz / 2);
            let x2 = (x1 + cw).min(w);
            let y2 = (y1 + ch_sz).min(h);
            for b in 0..n {
                let partner = (b + 1) % n;
                for ch in 0..c {
                    for y in y1..y2 {
                        for xp in x1..x2 {
                            out_img[(b * c + ch) * hw + y * w + xp] =
                                ih[(partner * c + ch) * hw + y * w + xp];
                        }
                    }
                }
            }
            1.0 - (((x2 - x1) * (y2 - y1)) as f32) / ((h * w) as f32)
        } else {
            for b in 0..n {
                let partner = (b + 1) % n;
                for ch in 0..c {
                    let b1 = (b * c + ch) * hw;
                    let b2 = (partner * c + ch) * hw;
                    for p in 0..hw {
                        out_img[b1 + p] = lam_raw * ih[b1 + p] + (1.0 - lam_raw) * ih[b2 + p];
                    }
                }
            }
            lam_raw
        };

        let mut soft = vec![0.0f32; n * num_classes];
        for b in 0..n {
            let partner = (b + 1) % n;
            soft[b * num_classes + labels[b].min(num_classes - 1)] += eff_lam;
            soft[b * num_classes + labels[partner].min(num_classes - 1)] += 1.0 - eff_lam;
        }
        Ok((
            DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, h as i64, w as i64], &out_img)?,
            DenseTensor::from_f32_slice(ctx, &[n as i64, num_classes as i64], &soft)?,
            eff_lam,
        ))
    }
}
