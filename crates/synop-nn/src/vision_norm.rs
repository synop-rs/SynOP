//! Part 6 (`109`, `111`, `113`): Universal Normalization (`LayerNorm`, `GroupNorm`, `BatchNorm2d`
//! with `RunningNormStats`) and Vision/Signal Convolutions & Pooling (`Conv2d`, `Conv1d`,
//! `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`) implementing `Module` + `UnaryModule`.

use synop_autograd::{Tape, TrackedTensor};
use synop_compute::{
    ComputeContext, ComputeResult, DenseTensor, adaptive_avg_pool2d, avg_pool2d, batchnorm2d,
    conv1d, conv2d, groupnorm, layernorm, max_pool2d,
};

use crate::layers::SplitMix64;
use crate::module::{ExecMode, ForwardCtx, Module, ParamOverlay, UnaryModule, join_param_path};

/// Standard affine LayerNorm (`[*, normalized_shape]`).
pub struct LayerNorm {
    pub weight: DenseTensor,
    pub bias: DenseTensor,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(ctx: &ComputeContext, d: usize, eps: f32) -> ComputeResult<Self> {
        let ones = vec![1.0f32; d];
        Ok(Self {
            weight: DenseTensor::from_f32_slice(ctx, &[d as i64], &ones)?,
            bias: DenseTensor::zeros_f32(ctx, &[d as i64])?,
            eps,
        })
    }
}

impl Module for LayerNorm {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.weight, &self.bias]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.weight, &mut self.bias]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        vec![
            (format!("{p}weight"), &self.weight),
            (format!("{p}bias"), &self.bias),
        ]
    }
}

impl UnaryModule for LayerNorm {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let g = tape.leaf(self.weight.clone(), true);
        let b = tape.leaf(self.bias.clone(), true);
        param_leaves.push(g.clone());
        param_leaves.push(b.clone());
        tape.layernorm(x, &g, &b, self.eps)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let (y, _, _) = layernorm(ctx, x, &self.weight, &self.bias, self.eps)?;
        Ok(y)
    }
    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let w = overlay.resolve(ctx, &join_param_path(prefix, "weight"), &self.weight)?;
        let b = overlay.resolve(ctx, &join_param_path(prefix, "bias"), &self.bias)?;
        let (y, _, _) = layernorm(ctx, x, &w, &b, self.eps)?;
        Ok(y)
    }
}

/// GroupNorm (`[N, C, ...]`, `C % num_groups == 0`) — standard for Diffusion UNet & CNNs.
pub struct GroupNorm {
    pub num_groups: usize,
    pub weight: DenseTensor,
    pub bias: DenseTensor,
    pub eps: f32,
}

impl GroupNorm {
    pub fn new(ctx: &ComputeContext, num_groups: usize, num_channels: usize, eps: f32) -> ComputeResult<Self> {
        let ones = vec![1.0f32; num_channels];
        Ok(Self {
            num_groups,
            weight: DenseTensor::from_f32_slice(ctx, &[num_channels as i64], &ones)?,
            bias: DenseTensor::zeros_f32(ctx, &[num_channels as i64])?,
            eps,
        })
    }
}

impl Module for GroupNorm {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.weight, &self.bias]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.weight, &mut self.bias]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        vec![
            (format!("{p}weight"), &self.weight),
            (format!("{p}bias"), &self.bias),
        ]
    }
}

impl UnaryModule for GroupNorm {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let g = tape.leaf(self.weight.clone(), true);
        let b = tape.leaf(self.bias.clone(), true);
        param_leaves.push(g.clone());
        param_leaves.push(b.clone());
        tape.groupnorm(x, &g, &b, self.num_groups, self.eps)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let (y, _, _) = groupnorm(ctx, x, &self.weight, &self.bias, self.num_groups, self.eps)?;
        Ok(y)
    }
    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let w = overlay.resolve(ctx, &join_param_path(prefix, "weight"), &self.weight)?;
        let b = overlay.resolve(ctx, &join_param_path(prefix, "bias"), &self.bias)?;
        let (y, _, _) = groupnorm(ctx, x, &w, &b, self.num_groups, self.eps)?;
        Ok(y)
    }
}

/// Non-trainable running statistics slot for BatchNorm (Part 6 `109::RunningNormStats`).
#[derive(Clone)]
pub struct RunningNormStats {
    pub running_mean: DenseTensor,
    pub running_var: DenseTensor,
}

impl RunningNormStats {
    pub fn new(ctx: &ComputeContext, num_features: usize) -> ComputeResult<Self> {
        let ones = vec![1.0f32; num_features];
        Ok(Self {
            running_mean: DenseTensor::zeros_f32(ctx, &[num_features as i64])?,
            running_var: DenseTensor::from_f32_slice(ctx, &[num_features as i64], &ones)?,
        })
    }
}

/// BatchNorm2d (`[N, C, H, W]`) backed by pure-functional `batchnorm2d` kernel & explicit `RunningNormStats`.
pub struct BatchNorm2d {
    pub weight: DenseTensor,
    pub bias: DenseTensor,
    pub stats: RunningNormStats,
    pub momentum: f32,
    pub eps: f32,
}

impl BatchNorm2d {
    pub fn new(ctx: &ComputeContext, num_features: usize, momentum: f32, eps: f32) -> ComputeResult<Self> {
        let ones = vec![1.0f32; num_features];
        Ok(Self {
            weight: DenseTensor::from_f32_slice(ctx, &[num_features as i64], &ones)?,
            bias: DenseTensor::zeros_f32(ctx, &[num_features as i64])?,
            stats: RunningNormStats::new(ctx, num_features)?,
            momentum,
            eps,
        })
    }
}

impl Module for BatchNorm2d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.weight, &self.bias]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.weight, &mut self.bias]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        vec![
            (format!("{p}weight"), &self.weight),
            (format!("{p}bias"), &self.bias),
        ]
    }
}

impl UnaryModule for BatchNorm2d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let g = tape.leaf(self.weight.clone(), true);
        let b = tape.leaf(self.bias.clone(), true);
        param_leaves.push(g.clone());
        param_leaves.push(b.clone());
        let is_train = fctx.mode == ExecMode::Train;
        let (y, nrm, nrv) = tape.batchnorm2d(
            x,
            &g,
            &b,
            &self.stats.running_mean,
            &self.stats.running_var,
            is_train,
            self.momentum,
            self.eps,
        )?;
        if is_train {
            self.stats.running_mean = nrm;
            self.stats.running_var = nrv;
        }
        Ok(y)
    }

    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let (y, _, _, _, _) = batchnorm2d(
            ctx,
            x,
            &self.weight,
            &self.bias,
            &self.stats.running_mean,
            &self.stats.running_var,
            false,
            self.momentum,
            self.eps,
        )?;
        Ok(y)
    }

    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let w = overlay.resolve(ctx, &join_param_path(prefix, "weight"), &self.weight)?;
        let b = overlay.resolve(ctx, &join_param_path(prefix, "bias"), &self.bias)?;
        let (y, _, _, _, _) = batchnorm2d(
            ctx,
            x,
            &w,
            &b,
            &self.stats.running_mean,
            &self.stats.running_var,
            false,
            self.momentum,
            self.eps,
        )?;
        Ok(y)
    }
}

/// 2D Convolution (`[N, C_in, H, W] -> [N, C_out, H_out, W_out]`, Kaiming init).
pub struct Conv2d {
    pub weight: DenseTensor,
    pub bias: Option<DenseTensor>,
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Conv2d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let c_in_g = in_channels / groups;
        let fan_in = c_in_g * kernel_size[0] * kernel_size[1];
        let std = (2.0 / fan_in as f32).sqrt();
        let data = rng.normal_vec(out_channels * fan_in, std);
        let weight = DenseTensor::from_f32_slice(
            ctx,
            &[
                out_channels as i64,
                c_in_g as i64,
                kernel_size[0] as i64,
                kernel_size[1] as i64,
            ],
            &data,
        )?;
        let bias = if with_bias {
            Some(DenseTensor::zeros_f32(ctx, &[out_channels as i64])?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        })
    }
}

impl Module for Conv2d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = vec![&self.weight];
        if let Some(b) = &self.bias {
            v.push(b);
        }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = vec![&mut self.weight];
        if let Some(b) = &mut self.bias {
            v.push(b);
        }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let mut v = vec![(format!("{p}weight"), &self.weight)];
        if let Some(b) = &self.bias {
            v.push((format!("{p}bias"), b));
        }
        v
    }
}

impl UnaryModule for Conv2d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let w = tape.leaf(self.weight.clone(), true);
        param_leaves.push(w.clone());
        let b_leaf = self.bias.as_ref().map(|b| {
            let bl = tape.leaf(b.clone(), true);
            param_leaves.push(bl.clone());
            bl
        });
        tape.conv2d(
            x,
            &w,
            b_leaf.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        conv2d(
            ctx,
            x,
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
    }
    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let w = overlay.resolve(ctx, &join_param_path(prefix, "weight"), &self.weight)?;
        let b = match &self.bias {
            Some(bv) => Some(overlay.resolve(ctx, &join_param_path(prefix, "bias"), bv)?),
            None => None,
        };
        conv2d(
            ctx,
            x,
            &w,
            b.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
    }
}

/// 1D Convolution (`[N, C_in, L] -> [N, C_out, L_out]`) — Audio / Time-Series / SSM short conv.
pub struct Conv1d {
    pub weight: DenseTensor,
    pub bias: Option<DenseTensor>,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Conv1d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let c_in_g = in_channels / groups;
        let fan_in = c_in_g * kernel_size;
        let std = (2.0 / fan_in as f32).sqrt();
        let data = rng.normal_vec(out_channels * fan_in, std);
        let weight = DenseTensor::from_f32_slice(
            ctx,
            &[out_channels as i64, c_in_g as i64, kernel_size as i64],
            &data,
        )?;
        let bias = if with_bias {
            Some(DenseTensor::zeros_f32(ctx, &[out_channels as i64])?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        })
    }
}

impl Module for Conv1d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = vec![&self.weight];
        if let Some(b) = &self.bias {
            v.push(b);
        }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = vec![&mut self.weight];
        if let Some(b) = &mut self.bias {
            v.push(b);
        }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let mut v = vec![(format!("{p}weight"), &self.weight)];
        if let Some(b) = &self.bias {
            v.push((format!("{p}bias"), b));
        }
        v
    }
}

impl UnaryModule for Conv1d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let w = tape.leaf(self.weight.clone(), true);
        param_leaves.push(w.clone());
        let b_leaf = self.bias.as_ref().map(|b| {
            let bl = tape.leaf(b.clone(), true);
            param_leaves.push(bl.clone());
            bl
        });
        tape.conv1d(
            x,
            &w,
            b_leaf.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        conv1d(
            ctx,
            x,
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
    }

    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let w = overlay.resolve(ctx, &join_param_path(prefix, "weight"), &self.weight)?;
        let b = match &self.bias {
            Some(bv) => Some(overlay.resolve(ctx, &join_param_path(prefix, "bias"), bv)?),
            None => None,
        };
        conv1d(
            ctx,
            x,
            &w,
            b.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
    }
}

pub struct MaxPool2d {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
}

impl MaxPool2d {
    pub const fn new(kernel: [usize; 2], stride: [usize; 2], padding: [usize; 2]) -> Self {
        Self { kernel, stride, padding }
    }
}

impl Module for MaxPool2d {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

impl UnaryModule for MaxPool2d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        tape.max_pool2d(x, self.kernel, self.stride, self.padding)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let (y, _) = max_pool2d(ctx, x, self.kernel, self.stride, self.padding)?;
        Ok(y)
    }
}

pub struct AvgPool2d {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
}

impl AvgPool2d {
    pub const fn new(kernel: [usize; 2], stride: [usize; 2], padding: [usize; 2]) -> Self {
        Self { kernel, stride, padding }
    }
}

impl Module for AvgPool2d {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

impl UnaryModule for AvgPool2d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        tape.avg_pool2d(x, self.kernel, self.stride, self.padding)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        avg_pool2d(ctx, x, self.kernel, self.stride, self.padding)
    }
}

pub struct AdaptiveAvgPool2d {
    pub out_hw: [usize; 2],
}

impl AdaptiveAvgPool2d {
    pub const fn new(out_hw: [usize; 2]) -> Self {
        Self { out_hw }
    }
}

impl Module for AdaptiveAvgPool2d {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

impl UnaryModule for AdaptiveAvgPool2d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        tape.adaptive_avg_pool2d(x, self.out_hw)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        adaptive_avg_pool2d(ctx, x, self.out_hw)
    }
}
