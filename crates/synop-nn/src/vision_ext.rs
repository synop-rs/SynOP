//! Priority 3A Vision & Normalization Modules (`torch.nn`):
//! - `Upsample2d` (`Nearest` / `Bilinear`)
//! - `PixelShuffle` / `PixelUnshuffle` (exact 6D permute — 100% differentiable!)
//! - `InstanceNorm2d`, `BatchNorm1d`
//! - `ReflectionPad2d`, `ReplicationPad2d`, `ZeroPad2d`
//! - `Dropout2d` (Spatial channel dropout), `DropPath` (StochasticDepth)

use synop_autograd::{Tape, TrackedTensor};
use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, InterpolateMode, PadMode,
    grouped_dropout, interpolate_2d, pad_2d, permute_nd,
};

use crate::module::{ExecMode, ForwardCtx, Module, ParamOverlay, UnaryModule};
use crate::vision_norm::{BatchNorm2d, GroupNorm, RunningNormStats};

// ============================================================================
// 1. Upsample2d (`F.interpolate` Nearest / Bilinear)
// ============================================================================

pub struct Upsample2d {
    pub out_hw: [usize; 2],
    pub mode: InterpolateMode,
    pub align_corners: bool,
}

impl Upsample2d {
    pub const fn new(out_hw: [usize; 2], mode: InterpolateMode, align_corners: bool) -> Self {
        Self { out_hw, mode, align_corners }
    }
}

impl Module for Upsample2d {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

impl UnaryModule for Upsample2d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        tape.interpolate_2d(x, self.out_hw, self.mode, self.align_corners)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        interpolate_2d(ctx, x, self.out_hw, self.mode, self.align_corners)
    }
}

// ============================================================================
// 2. PixelShuffle & PixelUnshuffle (Sub-Pixel Super-Resolution)
// ============================================================================

pub struct PixelShuffle {
    pub upscale_factor: usize,
}

impl PixelShuffle {
    pub const fn new(upscale_factor: usize) -> Self {
        Self { upscale_factor }
    }
}

impl Module for PixelShuffle {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

impl UnaryModule for PixelShuffle {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let d = x.data().dims();
        let r = self.upscale_factor;
        let (n, c_in, h, w) = (d[0], d[1], d[2], d[3]);
        if c_in % (r * r) != 0 {
            return Err(ComputeError::InvalidArgument("PixelShuffle C_in not divisible by r^2"));
        }
        let c_out = c_in / (r * r);
        let t6 = tape.reshape(x, &[n as i64, c_out as i64, r as i64, r as i64, h as i64, w as i64])?;
        let tp = tape.permute(&t6, &[0, 1, 4, 2, 5, 3])?;
        tape.reshape(&tp, &[n as i64, c_out as i64, (h * r) as i64, (w * r) as i64])
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let d = x.dims();
        let r = self.upscale_factor;
        let (n, c_in, h, w) = (d[0], d[1], d[2], d[3]);
        let c_out = c_in / (r * r);
        let t6 = x.reshape(&[n as i64, c_out as i64, r as i64, r as i64, h as i64, w as i64])?;
        let tp = permute_nd(ctx, &t6, &[0, 1, 4, 2, 5, 3])?;
        tp.reshape(&[n as i64, c_out as i64, (h * r) as i64, (w * r) as i64])
    }
}

pub struct PixelUnshuffle {
    pub downscale_factor: usize,
}

impl PixelUnshuffle {
    pub const fn new(downscale_factor: usize) -> Self {
        Self { downscale_factor }
    }
}

impl Module for PixelUnshuffle {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

impl UnaryModule for PixelUnshuffle {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let d = x.data().dims();
        let r = self.downscale_factor;
        let (n, c_in, h, w) = (d[0], d[1], d[2], d[3]);
        if h % r != 0 || w % r != 0 {
            return Err(ComputeError::InvalidArgument("PixelUnshuffle H/W not divisible by r"));
        }
        let t6 = tape.reshape(x, &[n as i64, c_in as i64, (h / r) as i64, r as i64, (w / r) as i64, r as i64])?;
        let tp = tape.permute(&t6, &[0, 1, 3, 5, 2, 4])?;
        tape.reshape(&tp, &[n as i64, (c_in * r * r) as i64, (h / r) as i64, (w / r) as i64])
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let d = x.dims();
        let r = self.downscale_factor;
        let (n, c_in, h, w) = (d[0], d[1], d[2], d[3]);
        let t6 = x.reshape(&[n as i64, c_in as i64, (h / r) as i64, r as i64, (w / r) as i64, r as i64])?;
        let tp = permute_nd(ctx, &t6, &[0, 1, 3, 5, 2, 4])?;
        tp.reshape(&[n as i64, (c_in * r * r) as i64, (h / r) as i64, (w / r) as i64])
    }
}

// ============================================================================
// 3. InstanceNorm2d & BatchNorm1d
// ============================================================================

/// Exact `InstanceNorm2d` (equivalent to `GroupNorm(num_groups = num_features)` per-instance, per-channel).
pub struct InstanceNorm2d {
    inner: GroupNorm,
}

impl InstanceNorm2d {
    pub fn new(ctx: &ComputeContext, num_features: usize, eps: f32) -> ComputeResult<Self> {
        Ok(Self { inner: GroupNorm::new(ctx, num_features, num_features, eps)? })
    }
}

impl Module for InstanceNorm2d {
    fn param_refs(&self) -> Vec<&DenseTensor> { self.inner.param_refs() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { self.inner.param_muts() }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> { self.inner.named_parameters(prefix) }
}

impl UnaryModule for InstanceNorm2d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        self.inner.forward_train(tape, x, fctx, param_leaves)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.inner.forward_infer(ctx, x)
    }
    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        self.inner.forward_infer_with_overlay(ctx, x, prefix, overlay)
    }
}

/// Pure-functional `BatchNorm1d` supporting both `[N, C]` and `[N, C, L]` inputs via exact 4D view.
pub struct BatchNorm1d {
    inner: BatchNorm2d,
}

impl BatchNorm1d {
    pub fn new(ctx: &ComputeContext, num_features: usize, momentum: f32, eps: f32) -> ComputeResult<Self> {
        Ok(Self { inner: BatchNorm2d::new(ctx, num_features, momentum, eps)? })
    }
    pub fn stats(&self) -> &RunningNormStats { &self.inner.stats }
}

impl Module for BatchNorm1d {
    fn param_refs(&self) -> Vec<&DenseTensor> { self.inner.param_refs() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { self.inner.param_muts() }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> { self.inner.named_parameters(prefix) }
}

impl UnaryModule for BatchNorm1d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let orig: Vec<i64> = (0..x.data().rank()).map(|i| x.data().dims()[i] as i64).collect();
        let d4 = match orig.len() {
            2 => vec![orig[0], orig[1], 1, 1],
            3 => vec![orig[0], orig[1], orig[2], 1],
            _ => return Err(ComputeError::InvalidArgument("BatchNorm1d expects 2D [N,C] or 3D [N,C,L]")),
        };
        let x4 = tape.reshape(x, &d4)?;
        let y4 = self.inner.forward_train(tape, &x4, fctx, param_leaves)?;
        tape.reshape(&y4, &orig)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let orig: Vec<i64> = (0..x.rank()).map(|i| x.dims()[i] as i64).collect();
        let d4 = match orig.len() {
            2 => vec![orig[0], orig[1], 1, 1],
            3 => vec![orig[0], orig[1], orig[2], 1],
            _ => return Err(ComputeError::InvalidArgument("BatchNorm1d expects 2D [N,C] or 3D [N,C,L]")),
        };
        let x4 = x.reshape(&d4)?;
        let y4 = self.inner.forward_infer(ctx, &x4)?;
        y4.reshape(&orig)
    }
    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let orig: Vec<i64> = (0..x.rank()).map(|i| x.dims()[i] as i64).collect();
        let d4 = match orig.len() {
            2 => vec![orig[0], orig[1], 1, 1],
            3 => vec![orig[0], orig[1], orig[2], 1],
            _ => return Err(ComputeError::InvalidArgument("BatchNorm1d expects 2D [N,C] or 3D [N,C,L]")),
        };
        let x4 = x.reshape(&d4)?;
        let y4 = self.inner.forward_infer_with_overlay(ctx, &x4, prefix, overlay)?;
        y4.reshape(&orig)
    }
}

// ============================================================================
// 4. Pad2d (`ReflectionPad2d` / `ReplicationPad2d` / `ZeroPad2d`)
// ============================================================================

pub struct Pad2d {
    pub pad: [usize; 4], // [left, right, top, bottom]
    pub mode: PadMode,
}

impl Pad2d {
    pub const fn reflection(pad: [usize; 4]) -> Self { Self { pad, mode: PadMode::Reflection } }
    pub const fn replication(pad: [usize; 4]) -> Self { Self { pad, mode: PadMode::Replication } }
    pub const fn zero(pad: [usize; 4]) -> Self { Self { pad, mode: PadMode::Zero } }
}

impl Module for Pad2d {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

impl UnaryModule for Pad2d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        tape.pad_2d(x, self.pad, self.mode)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        pad_2d(ctx, x, self.pad, self.mode)
    }
}

// ============================================================================
// 5. Spatial `Dropout2d` & `DropPath` (StochasticDepth)
// ============================================================================

/// Spatial 2D channel-wise Dropout (`torch.nn.Dropout2d`): drops entire `(n, c)` feature maps.
pub struct Dropout2d {
    pub p: f32,
}
impl Dropout2d {
    pub const fn new(p: f32) -> Self { Self { p } }
}
impl Module for Dropout2d {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}
impl UnaryModule for Dropout2d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        if fctx.mode == ExecMode::Train && self.p > 0.0 {
            let d = x.data().dims();
            let hw = d[2] * d[3];
            tape.grouped_dropout(x, hw, self.p, fctx.rng_seed)
        } else {
            Ok(x.clone())
        }
    }
    fn forward_infer(&self, _ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        Ok(x.clone())
    }
}

/// Per-sample Stochastic Depth (`DropPath` — ViT / ConvNeXt residual branch regularization).
pub struct DropPath {
    pub drop_prob: f32,
}
impl DropPath {
    pub const fn new(drop_prob: f32) -> Self { Self { drop_prob } }
}
impl Module for DropPath {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}
impl UnaryModule for DropPath {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        fctx: ForwardCtx,
        _param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        if fctx.mode == ExecMode::Train && self.drop_prob > 0.0 {
            let sample_size = x.data().numel() / x.data().dims()[0];
            tape.grouped_dropout(x, sample_size, self.drop_prob, fctx.rng_seed)
        } else {
            Ok(x.clone())
        }
    }
    fn forward_infer(&self, _ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let _ = grouped_dropout;
        Ok(x.clone())
    }
}
