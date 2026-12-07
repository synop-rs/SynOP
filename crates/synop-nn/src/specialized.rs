//! Specialized Part 6 (`113`, `116`, `119`) Neural Network Modules:
//! - `Conv3d` (3D Video / Volumetric Vision)
//! - `ConvTranspose2d` (UNet / VAE / GAN Upsampling)
//! - `DeformConv2d` (DCNv2 end-to-end learnable offset + modulation mask + deformable conv)
//! - `SpectralConv1d` (Fourier Neural Operator — FNO with Wirtinger complex adjoint)
//! - `LstmCell` (4-gate `(i, f, g, o)` LSTM with dual `(h, c)` BPTT recurrence)
//! - `SsmBlock` (`Mamba2`-style selective state-space block)

use synop_autograd::{Tape, TrackedTensor};
use synop_compute::{
    ActivationOp, ComputeContext, ComputeResult, DenseTensor, VoxelRulebook, activation, add,
    conv3d, conv_transpose2d, deform_conv2d, e3_cg_tp, sparse_conv3d_rulebook, spectral_conv1d,
    spherical_harmonics_l012, ssm_scan,
};

use crate::layers::{Linear, SplitMix64};
use crate::module::{ForwardCtx, Module, ParamOverlay, UnaryModule, join_param_path};
use crate::vision_norm::Conv2d;

// ============================================================================
// 1. Conv3d (`[N, C_in, D, H, W] -> [N, C_out, D_out, H_out, W_out]`)
// ============================================================================

pub struct Conv3d {
    pub weight: DenseTensor,
    pub bias: Option<DenseTensor>,
    pub stride: [usize; 3],
    pub padding: [usize; 3],
}

impl Conv3d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let fan_in = in_channels * kernel_size[0] * kernel_size[1] * kernel_size[2];
        let std = (2.0 / fan_in as f32).sqrt();
        let data = rng.normal_vec(out_channels * fan_in, std);
        let weight = DenseTensor::from_f32_slice(
            ctx,
            &[
                out_channels as i64,
                in_channels as i64,
                kernel_size[0] as i64,
                kernel_size[1] as i64,
                kernel_size[2] as i64,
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
        })
    }
}

impl Module for Conv3d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = vec![&self.weight];
        if let Some(b) = &self.bias { v.push(b); }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = vec![&mut self.weight];
        if let Some(b) = &mut self.bias { v.push(b); }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let mut v = vec![(format!("{p}weight"), &self.weight)];
        if let Some(b) = &self.bias { v.push((format!("{p}bias"), b)); }
        v
    }
}

impl UnaryModule for Conv3d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let w = tape.leaf(self.weight.clone(), true);
        param_leaves.push(w.clone());
        let b = self.bias.as_ref().map(|bt| {
            let bl = tape.leaf(bt.clone(), true);
            param_leaves.push(bl.clone());
            bl
        });
        tape.conv3d(x, &w, b.as_ref(), self.stride, self.padding)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        conv3d(ctx, x, &self.weight, self.bias.as_ref(), self.stride, self.padding)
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
        conv3d(ctx, x, &w, b.as_ref(), self.stride, self.padding)
    }
}

// ============================================================================
// 2. ConvTranspose2d (`[N, C_in, H, W] -> [N, C_out, H_out, W_out]`)
// ============================================================================

pub struct ConvTranspose2d {
    pub weight: DenseTensor, // [C_in, C_out, kH, kW]
    pub bias: Option<DenseTensor>,
    pub stride: [usize; 2],
    pub padding: [usize; 2],
}

impl ConvTranspose2d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let fan_in = in_channels * kernel_size[0] * kernel_size[1];
        let std = (2.0 / fan_in as f32).sqrt();
        let data = rng.normal_vec(in_channels * out_channels * kernel_size[0] * kernel_size[1], std);
        let weight = DenseTensor::from_f32_slice(
            ctx,
            &[
                in_channels as i64,
                out_channels as i64,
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
        })
    }
}

impl Module for ConvTranspose2d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = vec![&self.weight];
        if let Some(b) = &self.bias { v.push(b); }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = vec![&mut self.weight];
        if let Some(b) = &mut self.bias { v.push(b); }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let mut v = vec![(format!("{p}weight"), &self.weight)];
        if let Some(b) = &self.bias { v.push((format!("{p}bias"), b)); }
        v
    }
}

impl UnaryModule for ConvTranspose2d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let w = tape.leaf(self.weight.clone(), true);
        param_leaves.push(w.clone());
        let b = self.bias.as_ref().map(|bt| {
            let bl = tape.leaf(bt.clone(), true);
            param_leaves.push(bl.clone());
            bl
        });
        tape.conv_transpose2d(x, &w, b.as_ref(), self.stride, self.padding)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        conv_transpose2d(ctx, x, &self.weight, self.bias.as_ref(), self.stride, self.padding)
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
        conv_transpose2d(ctx, x, &w, b.as_ref(), self.stride, self.padding)
    }
}

// ============================================================================
// 3. DeformConv2d (End-to-End Learnable DCNv2: Offset + Mask + Deformable Conv)
// ============================================================================

pub struct DeformConv2d {
    pub offset_conv: Conv2d,
    pub mask_conv: Conv2d,
    pub weight: DenseTensor, // [C_out, C_in, kH, kW]
    pub stride: [usize; 2],
    pub padding: [usize; 2],
}

impl DeformConv2d {
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let k_taps = kernel_size[0] * kernel_size[1];
        let mut offset_conv = Conv2d::new(
            ctx,
            in_channels,
            2 * k_taps,
            kernel_size,
            stride,
            padding,
            [1, 1],
            1,
            true,
            rng,
        )?;
        // Small initial offsets so training starts near regular Conv2d grid.
        offset_conv.weight = DenseTensor::zeros_f32(
            ctx,
            &[
                (2 * k_taps) as i64,
                in_channels as i64,
                kernel_size[0] as i64,
                kernel_size[1] as i64,
            ],
        )?;
        let mask_conv = Conv2d::new(
            ctx,
            in_channels,
            k_taps,
            kernel_size,
            stride,
            padding,
            [1, 1],
            1,
            true,
            rng,
        )?;
        let fan_in = in_channels * k_taps;
        let data = rng.normal_vec(out_channels * fan_in, (2.0 / fan_in as f32).sqrt());
        let weight = DenseTensor::from_f32_slice(
            ctx,
            &[
                out_channels as i64,
                in_channels as i64,
                kernel_size[0] as i64,
                kernel_size[1] as i64,
            ],
            &data,
        )?;
        Ok(Self {
            offset_conv,
            mask_conv,
            weight,
            stride,
            padding,
        })
    }
}

impl Module for DeformConv2d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.offset_conv.param_refs();
        v.extend(self.mask_conv.param_refs());
        v.push(&self.weight);
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.offset_conv.param_muts();
        v.extend(self.mask_conv.param_muts());
        v.push(&mut self.weight);
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let mut v = self.offset_conv.named_parameters(&format!("{p}offset_conv"));
        v.extend(self.mask_conv.named_parameters(&format!("{p}mask_conv")));
        v.push((format!("{p}weight"), &self.weight));
        v
    }
}

impl UnaryModule for DeformConv2d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let offset = self.offset_conv.forward_train(tape, x, fctx, param_leaves)?;
        let mask_logits = self.mask_conv.forward_train(tape, x, fctx, param_leaves)?;
        let mask = tape.sigmoid(&mask_logits)?;
        let w = tape.leaf(self.weight.clone(), true);
        param_leaves.push(w.clone());
        tape.deform_conv2d(x, &w, &offset, &mask, self.stride, self.padding)
    }

    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let offset = self.offset_conv.forward_infer(ctx, x)?;
        let mask_logits = self.mask_conv.forward_infer(ctx, x)?;
        let mask = activation(ctx, &mask_logits, ActivationOp::Sigmoid)?;
        deform_conv2d(ctx, x, &self.weight, &offset, &mask, self.stride, self.padding)
    }
    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let offset = self.offset_conv.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "offset_conv"),
            overlay,
        )?;
        let mask_logits = self.mask_conv.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "mask_conv"),
            overlay,
        )?;
        let mask = activation(ctx, &mask_logits, ActivationOp::Sigmoid)?;
        let w = overlay.resolve(ctx, &join_param_path(prefix, "weight"), &self.weight)?;
        deform_conv2d(ctx, x, &w, &offset, &mask, self.stride, self.padding)
    }
}

// ============================================================================
// 4. SpectralConv1d (Fourier Neural Operator — FNO)
// ============================================================================

pub struct SpectralConv1d {
    pub w_real: DenseTensor, // [C_out, C_in, modes]
    pub w_imag: DenseTensor, // [C_out, C_in, modes]
    pub modes: usize,
}

impl SpectralConv1d {
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        modes: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let scale = 1.0 / ((in_channels * out_channels) as f32).sqrt();
        let n = out_channels * in_channels * modes;
        let dims = [out_channels as i64, in_channels as i64, modes as i64];
        Ok(Self {
            w_real: DenseTensor::from_f32_slice(ctx, &dims, &rng.normal_vec(n, scale))?,
            w_imag: DenseTensor::from_f32_slice(ctx, &dims, &rng.normal_vec(n, scale))?,
            modes,
        })
    }
}

impl Module for SpectralConv1d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.w_real, &self.w_imag]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.w_real, &mut self.w_imag]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        vec![
            (format!("{p}w_real"), &self.w_real),
            (format!("{p}w_imag"), &self.w_imag),
        ]
    }
}

impl UnaryModule for SpectralConv1d {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let wr = tape.leaf(self.w_real.clone(), true);
        let wi = tape.leaf(self.w_imag.clone(), true);
        param_leaves.push(wr.clone());
        param_leaves.push(wi.clone());
        tape.spectral_conv1d(x, &wr, &wi)
    }
    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        spectral_conv1d(ctx, x, &self.w_real, &self.w_imag)
    }
    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let wr = overlay.resolve(ctx, &join_param_path(prefix, "w_real"), &self.w_real)?;
        let wi = overlay.resolve(ctx, &join_param_path(prefix, "w_imag"), &self.w_imag)?;
        spectral_conv1d(ctx, x, &wr, &wi)
    }
}

// ============================================================================
// 5. LstmCell (4-Gate `(i, f, g, o)` LSTM with Dual `(h, c)` BPTT State)
// ============================================================================

pub struct LstmCell {
    pub w_ii: Linear, pub w_hi: Linear,
    pub w_if: Linear, pub w_hf: Linear,
    pub w_ig: Linear, pub w_hg: Linear,
    pub w_io: Linear, pub w_ho: Linear,
    pub hidden_size: usize,
}

impl LstmCell {
    pub fn new(
        ctx: &ComputeContext,
        input_size: usize,
        hidden_size: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            w_ii: Linear::new_with_bias(ctx, input_size, hidden_size, rng)?,
            w_hi: Linear::new_with_bias(ctx, hidden_size, hidden_size, rng)?,
            w_if: Linear::new_with_bias(ctx, input_size, hidden_size, rng)?,
            w_hf: Linear::new_with_bias(ctx, hidden_size, hidden_size, rng)?,
            w_ig: Linear::new_with_bias(ctx, input_size, hidden_size, rng)?,
            w_hg: Linear::new_with_bias(ctx, hidden_size, hidden_size, rng)?,
            w_io: Linear::new_with_bias(ctx, input_size, hidden_size, rng)?,
            w_ho: Linear::new_with_bias(ctx, hidden_size, hidden_size, rng)?,
            hidden_size,
        })
    }

    /// Unrolls 4-gate LSTM over `xs: &[TrackedTensor]` sharing all 16 parameter leaves across T steps.
    /// Returns final `(h_T, c_T)`.
    pub fn unroll_train(
        &self,
        tape: &mut Tape,
        xs: &[TrackedTensor],
        h0: &TrackedTensor,
        c0: &TrackedTensor,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<(TrackedTensor, TrackedTensor)> {
        let reg = |lin: &Linear, tape: &mut Tape, leaves: &mut Vec<TrackedTensor>| {
            let w = tape.leaf(lin.weight.clone(), true);
            leaves.push(w.clone());
            let b = lin.bias.as_ref().map(|bt| {
                let bl = tape.leaf(bt.clone(), true);
                leaves.push(bl.clone());
                bl
            });
            (w, b)
        };
        let (wii, bii) = reg(&self.w_ii, tape, param_leaves);
        let (whi, bhi) = reg(&self.w_hi, tape, param_leaves);
        let (wif, bif) = reg(&self.w_if, tape, param_leaves);
        let (whf, bhf) = reg(&self.w_hf, tape, param_leaves);
        let (wig, big) = reg(&self.w_ig, tape, param_leaves);
        let (whg, bhg) = reg(&self.w_hg, tape, param_leaves);
        let (wio, bio) = reg(&self.w_io, tape, param_leaves);
        let (who, bho) = reg(&self.w_ho, tape, param_leaves);

        let lin_app = |tape: &mut Tape,
                       inp: &TrackedTensor,
                       w: &TrackedTensor,
                       b: &Option<TrackedTensor>|
         -> ComputeResult<TrackedTensor> {
            let y = tape.matmul(inp, w, true)?;
            if let Some(bl) = b { tape.add_bias(&y, bl, 1) } else { Ok(y) }
        };

        let mut h = h0.clone();
        let mut c = c0.clone();
        for x_t in xs {
            let i_pre = {
                let a = lin_app(tape, x_t, &wii, &bii)?;
                let b = lin_app(tape, &h, &whi, &bhi)?;
                tape.add(&a, &b)?
            };
            let f_pre = {
                let a = lin_app(tape, x_t, &wif, &bif)?;
                let b = lin_app(tape, &h, &whf, &bhf)?;
                tape.add(&a, &b)?
            };
            let g_pre = {
                let a = lin_app(tape, x_t, &wig, &big)?;
                let b = lin_app(tape, &h, &whg, &bhg)?;
                tape.add(&a, &b)?
            };
            let o_pre = {
                let a = lin_app(tape, x_t, &wio, &bio)?;
                let b = lin_app(tape, &h, &who, &bho)?;
                tape.add(&a, &b)?
            };

            let i_g = tape.sigmoid(&i_pre)?;
            let f_g = tape.sigmoid(&f_pre)?;
            let g_g = tape.tanh(&g_pre)?;
            let o_g = tape.sigmoid(&o_pre)?;

            let fc = tape.mul(&f_g, &c)?;
            let ig = tape.mul(&i_g, &g_g)?;
            c = tape.add(&fc, &ig)?;
            let tc = tape.tanh(&c)?;
            h = tape.mul(&o_g, &tc)?;
        }
        Ok((h, c))
    }
}

impl Module for LstmCell {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        for l in [
            &self.w_ii, &self.w_hi, &self.w_if, &self.w_hf,
            &self.w_ig, &self.w_hg, &self.w_io, &self.w_ho,
        ] {
            v.extend(l.param_refs());
        }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        for l in [
            &mut self.w_ii, &mut self.w_hi, &mut self.w_if, &mut self.w_hf,
            &mut self.w_ig, &mut self.w_hg, &mut self.w_io, &mut self.w_ho,
        ] {
            v.extend(l.param_muts());
        }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let mut v = Vec::new();
        for (name, l) in [
            ("w_ii", &self.w_ii), ("w_hi", &self.w_hi),
            ("w_if", &self.w_if), ("w_hf", &self.w_hf),
            ("w_ig", &self.w_ig), ("w_hg", &self.w_hg),
            ("w_io", &self.w_io), ("w_ho", &self.w_ho),
        ] {
            v.extend(l.named_parameters(&format!("{p}{name}")));
        }
        v
    }
}

// ============================================================================
// 6. SsmBlock (`Mamba2`-Style Selective State-Space Block on `[B, T, D]`)
// ============================================================================

pub struct SsmBlock {
    pub w_a: Linear,
    pub w_b: Linear,
    pub w_c: Linear,
    pub w_out: Linear,
}

impl SsmBlock {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        d_state: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            w_a: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            w_b: Linear::new_with_bias(ctx, d_model, d_state, rng)?,
            w_c: Linear::new_with_bias(ctx, d_model, d_state, rng)?,
            w_out: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
        })
    }
}

impl Module for SsmBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.w_a.param_refs();
        v.extend(self.w_b.param_refs());
        v.extend(self.w_c.param_refs());
        v.extend(self.w_out.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.w_a.param_muts();
        v.extend(self.w_b.param_muts());
        v.extend(self.w_c.param_muts());
        v.extend(self.w_out.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let mut v = self.w_a.named_parameters(&format!("{p}w_a"));
        v.extend(self.w_b.named_parameters(&format!("{p}w_b")));
        v.extend(self.w_c.named_parameters(&format!("{p}w_c")));
        v.extend(self.w_out.named_parameters(&format!("{p}w_out")));
        v
    }
}

impl UnaryModule for SsmBlock {
    fn forward_train(
        &mut self,
        tape: &mut Tape,
        x: &TrackedTensor,
        _fctx: ForwardCtx,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let a_pre = self.w_a.forward_train(tape, x, param_leaves)?;
        let a_gate = tape.sigmoid(&a_pre)?;
        let b_in = self.w_b.forward_train(tape, x, param_leaves)?;
        let c_out = self.w_c.forward_train(tape, x, param_leaves)?;
        let y_scan = tape.ssm_scan(x, &a_gate, &b_in, &c_out)?;
        let proj = self.w_out.forward_train(tape, &y_scan, param_leaves)?;
        tape.add(x, &proj)
    }

    fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let a_pre = self.w_a.forward_infer(ctx, x)?;
        let a_gate = activation(ctx, &a_pre, ActivationOp::Sigmoid)?;
        let b_in = self.w_b.forward_infer(ctx, x)?;
        let c_out = self.w_c.forward_infer(ctx, x)?;
        let (y_scan, _) = ssm_scan(ctx, x, &a_gate, &b_in, &c_out)?;
        let proj = self.w_out.forward_infer(ctx, &y_scan)?;
        add(ctx, x, &proj)
    }
    fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let a_pre = self.w_a.forward_infer_with_overlay(ctx, x, &join_param_path(prefix, "w_a"), overlay)?;
        let a_gate = activation(ctx, &a_pre, ActivationOp::Sigmoid)?;
        let b_in = self.w_b.forward_infer_with_overlay(ctx, x, &join_param_path(prefix, "w_b"), overlay)?;
        let c_out = self.w_c.forward_infer_with_overlay(ctx, x, &join_param_path(prefix, "w_c"), overlay)?;
        let (y_scan, _) = ssm_scan(ctx, x, &a_gate, &b_in, &c_out)?;
        let proj = self.w_out.forward_infer_with_overlay(ctx, &y_scan, &join_param_path(prefix, "w_out"), overlay)?;
        add(ctx, x, &proj)
    }
}

// ============================================================================
// 7. EquivariantTpLayer (`E(3)/SE(3)` Spherical Harmonics + Clebsch-Gordan TP)
// ============================================================================

/// SO(3)-Equivariant Clebsch-Gordan Tensor Product Layer over irreps `0⊕1⊕2` (`9` components).
/// Takes node/edge irrep features `x[N, C_in, 9]` and 3D relative vectors `coords[N, 3]` (FP32),
/// evaluates orthonormal spherical harmonics `Y_{lm}(r_hat)` (`l=0,1,2`), and contracts with
/// learnable path weights `w[C_out, C_in, 9]` to emit equivariant features `[N, C_out, 9]`.
pub struct EquivariantTpLayer {
    pub weight: DenseTensor, // [C_out, C_in, 9]
    pub in_channels: usize,
    pub out_channels: usize,
}

impl EquivariantTpLayer {
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let scale = 1.0 / (in_channels as f32).sqrt();
        let data = rng.normal_vec(out_channels * in_channels * 9, scale);
        let weight = DenseTensor::from_f32_slice(
            ctx,
            &[out_channels as i64, in_channels as i64, 9],
            &data,
        )?;
        Ok(Self {
            weight,
            in_channels,
            out_channels,
        })
    }

    pub fn forward_train(
        &self,
        tape: &mut Tape,
        x: &TrackedTensor,
        coords: &DenseTensor,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let y_sh_raw = spherical_harmonics_l012(tape.ctx(), coords)?;
        let y_sh = tape.leaf(y_sh_raw, false);
        let w = tape.leaf(self.weight.clone(), true);
        param_leaves.push(w.clone());
        tape.e3_cg_tp(x, &y_sh, &w)
    }

    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        coords: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let y_sh = spherical_harmonics_l012(ctx, coords)?;
        e3_cg_tp(ctx, x, &y_sh, &self.weight)
    }
}

impl Module for EquivariantTpLayer {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.weight]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.weight]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        vec![(format!("{p}weight"), &self.weight)]
    }
}

// ============================================================================
// 8. SubmanifoldSparseConv3d (3D Sparse Voxel Rulebook Convolution — Part 6 #118)
// ============================================================================

/// 3D Submanifold Sparse Voxel Convolution backed by precomputed zero-atomic CSR/CSC/Tap
/// [`VoxelRulebook`]. Input/output features live strictly on active voxels (`[N_active, C]`).
pub struct SubmanifoldSparseConv3d {
    pub weight: DenseTensor, // [kD*kH*kW, C_in, C_out]
    pub bias: Option<DenseTensor>,
    pub kernel_size: [usize; 3],
}

impl SubmanifoldSparseConv3d {
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let k_vol = kernel_size[0] * kernel_size[1] * kernel_size[2];
        let std = (2.0 / (k_vol * in_channels) as f32).sqrt();
        let data = rng.normal_vec(k_vol * in_channels * out_channels, std);
        let weight = DenseTensor::from_f32_slice(
            ctx,
            &[k_vol as i64, in_channels as i64, out_channels as i64],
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
            kernel_size,
        })
    }

    pub fn forward_train(
        &self,
        tape: &mut Tape,
        feats: &TrackedTensor,
        rulebook: &VoxelRulebook,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let w = tape.leaf(self.weight.clone(), true);
        param_leaves.push(w.clone());
        let b = self.bias.as_ref().map(|bt| {
            let bl = tape.leaf(bt.clone(), true);
            param_leaves.push(bl.clone());
            bl
        });
        tape.sparse_conv3d(feats, &w, b.as_ref(), rulebook)
    }

    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        feats: &DenseTensor,
        rulebook: &VoxelRulebook,
    ) -> ComputeResult<DenseTensor> {
        sparse_conv3d_rulebook(ctx, feats, &self.weight, self.bias.as_ref(), rulebook)
    }
}

impl Module for SubmanifoldSparseConv3d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = vec![&self.weight];
        if let Some(b) = &self.bias { v.push(b); }
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = vec![&mut self.weight];
        if let Some(b) = &mut self.bias { v.push(b); }
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let p = if prefix.is_empty() { String::new() } else { format!("{prefix}.") };
        let mut v = vec![(format!("{p}weight"), &self.weight)];
        if let Some(b) = &self.bias { v.push((format!("{p}bias"), b)); }
        v
    }
}
