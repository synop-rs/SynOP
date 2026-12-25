//! Scientific ML & Test-Time Training Modules (`synop-nn::scientific`: FNO2D & TTT-Linear).

#![allow(unused_imports)]
use synop_compute::{
    activation, add, log_mel_spectrogram, permute_nd, scale_inplace_f32, sdpa,
    spectral_conv2d_bwd, spectral_conv2d_fwd, transpose_12, ttt_linear_inner_step, ActivationOp,
    ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_tensor::{ball_query, farthest_point_sampling, Tensor};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};


// ============================================================================
// 1. 2D Fourier Neural Operator (`SpectralConv2d` + `Fno2dBlock`)
// ============================================================================

/// 2D Fourier Spectral Convolution Layer (`[B, C_in, H, W] -> [B, C_out, H, W]`).
pub struct SpectralConv2d {
    pub c_in: usize,
    pub c_out: usize,
    pub modes_h: usize,
    pub modes_w: usize,
    pub weight_re: DenseTensor,
    pub weight_im: DenseTensor,
}

impl SpectralConv2d {
    pub fn new(
        ctx: &ComputeContext,
        c_in: usize,
        c_out: usize,
        modes_h: usize,
        modes_w: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let scale = 1.0 / ((c_in * c_out) as f32).sqrt();
        let n = c_in * c_out * modes_h * modes_w;
        let wr: Vec<f32> = (0..n).map(|_| rng.next_normal(scale)).collect();
        let wi: Vec<f32> = (0..n).map(|_| rng.next_normal(scale)).collect();
        let sh = [c_in as i64, c_out as i64, modes_h as i64, modes_w as i64];
        Ok(Self {
            c_in,
            c_out,
            modes_h,
            modes_w,
            weight_re: DenseTensor::from_f32_slice(ctx, &sh, &wr)?,
            weight_im: DenseTensor::from_f32_slice(ctx, &sh, &wi)?,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        spectral_conv2d_fwd(ctx, x, &self.weight_re, &self.weight_im, self.modes_h, self.modes_w)
    }

    pub fn backward(
        &self,
        ctx: &ComputeContext,
        dy: &DenseTensor,
        x: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
        spectral_conv2d_bwd(
            ctx,
            dy,
            x,
            &self.weight_re,
            &self.weight_im,
            self.modes_h,
            self.modes_w,
        )
    }
}

impl Module for SpectralConv2d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.weight_re, &self.weight_im]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.weight_re, &mut self.weight_im]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![
            (join_param_path(prefix, "weight_re"), &self.weight_re),
            (join_param_path(prefix, "weight_im"), &self.weight_im),
        ]
    }
}

/// Complete 2D FNO Block: `y = GELU(SpectralConv2d(x) + Pointwise1x1(x))`.
pub struct Fno2dBlock {
    pub channels: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub spectral: SpectralConv2d,
    pub skip_proj: Linear,
}

impl Fno2dBlock {
    pub fn new(
        ctx: &ComputeContext,
        channels: usize,
        grid_h: usize,
        grid_w: usize,
        modes_h: usize,
        modes_w: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            channels,
            grid_h,
            grid_w,
            spectral: SpectralConv2d::new(ctx, channels, channels, modes_h, modes_w, rng)?,
            skip_proj: Linear::new_with_bias(ctx, channels, channels, rng)?,
        })
    }

    pub fn forward_grid(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.forward_grid_with_overlay(ctx, x, "", &NoopParamOverlay)
    }

    /// 100% device-resident 2D FNO forward pass with live [`ParamOverlay`] support.
    pub fn forward_grid_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let d = x.dims();
        let (b, c, h, w) = (d[0], d[1], d[2], d[3]);
        let hw = h * w;
        let sp_prefix = join_param_path(prefix, "spectral");
        let wre = overlay.resolve(ctx, &join_param_path(&sp_prefix, "weight_re"), &self.spectral.weight_re)?;
        let wim = overlay.resolve(ctx, &join_param_path(&sp_prefix, "weight_im"), &self.spectral.weight_im)?;
        let spec_y = spectral_conv2d_fwd(
            ctx,
            x,
            &wre,
            &wim,
            self.spectral.modes_h,
            self.spectral.modes_w,
        )?;
        let x_nhwc = permute_nd(ctx, x, &[0, 2, 3, 1])?;
        let x_flat = x_nhwc.reshape(&[(b * hw) as i64, c as i64])?;
        let skip_flat = self.skip_proj.forward_infer_with_overlay(
            ctx,
            &x_flat,
            &join_param_path(prefix, "skip_proj"),
            overlay,
        )?;
        let skip_nhwc = skip_flat.reshape(&[b as i64, h as i64, w as i64, c as i64])?;
        let skip_nchw = permute_nd(ctx, &skip_nhwc, &[0, 3, 1, 2])?;
        let sum = add(ctx, &spec_y, &skip_nchw)?;
        activation(ctx, &sum, ActivationOp::Gelu)
    }
}

impl Module for Fno2dBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.spectral.param_refs();
        p.extend(self.skip_proj.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.spectral.param_muts();
        p.extend(self.skip_proj.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.spectral.named_parameters(&join_param_path(prefix, "spectral"));
        p.extend(self.skip_proj.named_parameters(&join_param_path(prefix, "skip_proj")));
        p
    }
}

impl PortModule for Fno2dBlock {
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
        let y = if x.rank() == 4 {
            self.forward_grid_with_overlay(ctx, x, prefix, overlay)?
        } else {
            let hw = self.grid_h * self.grid_w;
            if x.numel() != hw * self.channels {
                return Err(ComputeError::InvalidArgument(
                    "Fno2dBlock::forward_ports: expected [B,C,H,W] or [H*W, C]",
                ));
            }
            let nhwc = x.reshape(&[1, self.grid_h as i64, self.grid_w as i64, self.channels as i64])?;
            let nchw = permute_nd(ctx, &nhwc, &[0, 3, 1, 2])?;
            let out_grid = self.forward_grid_with_overlay(ctx, &nchw, prefix, overlay)?;
            let out_nhwc = permute_nd(ctx, &out_grid, &[0, 2, 3, 1])?;
            out_nhwc.reshape(&[hw as i64, self.channels as i64])?
        };
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}


// ============================================================================
// 4. Test-Time Training (`TttLinearBlock`, Sun et al. 2024 / Titans Fast-Weight)
// ============================================================================

/// Test-Time Training sequence layer (`TTT-Linear` / Titans):
/// compresses sequence context directly into fast-weight matrices `(W_fast, b_fast)` via
/// mini-batch self-supervised inner-loop gradient descent (`ttt_linear_inner_step`).
pub struct TttLinearBlock {
    pub hidden_size: usize,
    pub mini_batch_size: usize,
    pub base_lr: f32,
    pub wk: Linear,
    pub wv: Linear,
    pub wq: Linear,
    pub w_lr: Linear,
    pub wo: Linear,
    pub w_fast_init: DenseTensor,
    pub b_fast_init: DenseTensor,
    pub norm: RmsNorm,
}

impl TttLinearBlock {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        mini_batch_size: usize,
        base_lr: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let std = (1.0 / (hidden_size as f32)).sqrt() * 0.1;
        let wf: Vec<f32> = (0..hidden_size * hidden_size)
            .map(|_| rng.next_normal(std))
            .collect();
        Ok(Self {
            hidden_size,
            mini_batch_size: mini_batch_size.max(1),
            base_lr,
            wk: Linear::new(ctx, hidden_size, hidden_size, rng)?,
            wv: Linear::new(ctx, hidden_size, hidden_size, rng)?,
            wq: Linear::new(ctx, hidden_size, hidden_size, rng)?,
            w_lr: Linear::new_with_bias(ctx, hidden_size, 1, rng)?,
            wo: Linear::new(ctx, hidden_size, hidden_size, rng)?,
            w_fast_init: DenseTensor::from_f32_slice(
                ctx,
                &[hidden_size as i64, hidden_size as i64],
                &wf,
            )?,
            b_fast_init: DenseTensor::zeros_f32(ctx, &[hidden_size as i64])?,
            norm: RmsNorm::new(ctx, hidden_size, 1e-6)?,
        })
    }

    /// Runs chunked TTT fast-weight adaptation over `[seq_len, hidden_size]` and returns
    /// `(output [seq_len, hidden_size], final_w_fast, final_b_fast)`.
    pub fn forward_adapt(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
        self.forward_adapt_with_overlay(ctx, x, "", &NoopParamOverlay)
    }

    pub fn forward_adapt_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
        let dims = x.dims();
        let seq = dims[0];
        let d = self.hidden_size;
        let xn = self.norm.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "norm"),
            overlay,
        )?;
        let xk_all = self
            .wk
            .forward_infer_with_overlay(ctx, &xn, &join_param_path(prefix, "wk"), overlay)?
            .to_vec::<f32>(ctx)?;
        let xv_all = self
            .wv
            .forward_infer_with_overlay(ctx, &xn, &join_param_path(prefix, "wv"), overlay)?
            .to_vec::<f32>(ctx)?;
        let xq_all = self
            .wq
            .forward_infer_with_overlay(ctx, &xn, &join_param_path(prefix, "wq"), overlay)?
            .to_vec::<f32>(ctx)?;
        let lr_logits = self
            .w_lr
            .forward_infer_with_overlay(ctx, &xn, &join_param_path(prefix, "w_lr"), overlay)?
            .to_vec::<f32>(ctx)?;

        let mut w_fast = overlay.resolve(ctx, &join_param_path(prefix, "w_fast_init"), &self.w_fast_init)?;
        let mut b_fast = overlay.resolve(ctx, &join_param_path(prefix, "b_fast_init"), &self.b_fast_init)?;
        let mut ttt_out = vec![0.0f32; seq * d];

        let mut start = 0usize;
        while start < seq {
            let end = (start + self.mini_batch_size).min(seq);
            let m = end - start;
            let xk_c = DenseTensor::from_f32_slice(
                ctx,
                &[m as i64, d as i64],
                &xk_all[start * d..end * d],
            )?;
            let xv_c = DenseTensor::from_f32_slice(
                ctx,
                &[m as i64, d as i64],
                &xv_all[start * d..end * d],
            )?;
            let xq_c = DenseTensor::from_f32_slice(
                ctx,
                &[m as i64, d as i64],
                &xq_all[start * d..end * d],
            )?;
            let eta: Vec<f32> = (start..end)
                .map(|t| self.base_lr * synop_math::sigmoid_f32(lr_logits[t]))
                .collect();
            let (out_c, w_next, b_next) =
                ttt_linear_inner_step(ctx, &xk_c, &xv_c, &xq_c, &w_fast, &b_fast, &eta, 1e-6)?;
            let out_v = out_c.to_vec::<f32>(ctx)?;
            ttt_out[start * d..end * d].copy_from_slice(&out_v);
            w_fast = w_next;
            b_fast = b_next;
            start = end;
        }

        let ttt_t = DenseTensor::from_f32_slice(ctx, &[seq as i64, d as i64], &ttt_out)?;
        let proj = self.wo.forward_infer_with_overlay(
            ctx,
            &ttt_t,
            &join_param_path(prefix, "wo"),
            overlay,
        )?;
        let res = add(ctx, x, &proj)?;
        Ok((res, w_fast, b_fast))
    }
}

impl Module for TttLinearBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.wk.param_refs();
        p.extend(self.wv.param_refs());
        p.extend(self.wq.param_refs());
        p.extend(self.w_lr.param_refs());
        p.extend(self.wo.param_refs());
        p.push(&self.w_fast_init);
        p.push(&self.b_fast_init);
        p.extend(self.norm.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.wk.param_muts();
        p.extend(self.wv.param_muts());
        p.extend(self.wq.param_muts());
        p.extend(self.w_lr.param_muts());
        p.extend(self.wo.param_muts());
        p.push(&mut self.w_fast_init);
        p.push(&mut self.b_fast_init);
        p.extend(self.norm.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.wk.named_parameters(&join_param_path(prefix, "wk"));
        p.extend(self.wv.named_parameters(&join_param_path(prefix, "wv")));
        p.extend(self.wq.named_parameters(&join_param_path(prefix, "wq")));
        p.extend(self.w_lr.named_parameters(&join_param_path(prefix, "w_lr")));
        p.extend(self.wo.named_parameters(&join_param_path(prefix, "wo")));
        p.push((join_param_path(prefix, "w_fast_init"), &self.w_fast_init));
        p.push((join_param_path(prefix, "b_fast_init"), &self.b_fast_init));
        p.extend(self.norm.named_parameters(&join_param_path(prefix, "norm")));
        p
    }
}

impl PortModule for TttLinearBlock {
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
        let (y, _, _) = self.forward_adapt(ctx, x)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        let (y, _, _) = self.forward_adapt_with_overlay(ctx, x, prefix, overlay)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}
