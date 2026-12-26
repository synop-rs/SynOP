use synop_compute::{
    activation, add, binary_broadcast, cat_dim, interpolate_2d, mean_dim, permute_nd, slice_dim,
    ActivationOp, BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult, DenseTensor,
    InterpolateMode,
};
use synop_nn::layers::{Linear, SplitMix64};
use synop_nn::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};
use synop_nn::vision_norm::{Conv2d, LayerNorm};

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
        let g4d = self.gamma.reshape(&[1, self.channels as i64, 1, 1])?;
        binary_broadcast(ctx, x, &g4d, BinaryBroadcastOp::Mul)
    }

    pub fn forward_last_dim(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        binary_broadcast(ctx, x, &self.gamma, BinaryBroadcastOp::Mul)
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
        let x_flat = x.reshape(&[n as i64, c as i64, (h * w) as i64])?;
        let gap_t = mean_dim(ctx, &x_flat, 2, false)?;
        let h1 = self.fc_reduce.forward_infer(ctx, &gap_t)?;
        let h1_act = activation(ctx, &h1, ActivationOp::Silu)?;
        let h2 = self.fc_expand.forward_infer(ctx, &h1_act)?;
        let gates = activation(ctx, &h2, ActivationOp::Sigmoid)?
            .reshape(&[n as i64, c as i64, 1, 1])?;
        binary_broadcast(ctx, x, &gates, BinaryBroadcastOp::Mul)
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
    #[allow(clippy::too_many_arguments)]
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
    #[allow(clippy::too_many_arguments)]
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
        let pad_rows = b * hw - rows;
        let last_row = slice_dim(ctx, x, 0, rows - 1, rows)?;
        let mut parts: Vec<&DenseTensor> = Vec::with_capacity(1 + pad_rows);
        parts.push(x);
        for _ in 0..pad_rows {
            parts.push(&last_row);
        }
        let x_padded = cat_dim(ctx, &parts, 0)?;
        let nhwc = x_padded.reshape(&[b as i64, self.grid_h as i64, self.grid_w as i64, c as i64])?;
        let nchw = permute_nd(ctx, &nhwc, &[0, 3, 1, 2])?;
        let y4 = self.forward_nchw_with_overlay(ctx, &nchw, prefix, overlay)?;
        let y_nhwc = permute_nd(ctx, &y4, &[0, 2, 3, 1])?
            .reshape(&[(b * hw) as i64, c as i64])?;
        let y2 = slice_dim(ctx, &y_nhwc, 0, 0, rows)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y2))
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

