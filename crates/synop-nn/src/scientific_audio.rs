//! Scientific Computing, Audio/Speech, 3D Point-Cloud, Quantized Latent & TTT Modules
//! (`synop-nn::scientific_audio`).
//!
//! Built directly on L1 `synop-compute::special_domain_ops` and L2 `synop-tensor::sparse_spatial`:
//! - [`SpectralConv2d`] & [`Fno2dBlock`]: 2D Fourier Neural Operator for PDEs & fluid/weather grids.
//! - [`LogMelFrontend`] & [`ConformerBlock`]: Speech/audio Macaron Conformer (FFN/2 + MHSA + Conv + FFN/2).
//! - [`ResidualVectorQuantizer`] (RVQ, EnCodec/SoundStream) & [`FsqQuantizer`] (Finite Scalar Quantization).
//! - [`PointNet2SetAbstraction`]: 3D point cloud hierarchical FPS + BallQuery + PointNet MLP.
//! - [`TttLinearBlock`]: Test-Time Training (`TTT-Linear` / Titans) fast-weight sequence layer (`PortModule`).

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

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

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
// 2. Audio / Speech: LogMelFrontend, ConformerBlock, RVQ & FSQ Quantizers
// ============================================================================

/// Whisper / Conformer audio frontend turning raw mono PCM into Log-Mel frames `[T, n_mels]`.
#[derive(Debug, Clone, Copy)]
pub struct LogMelFrontend {
    pub sample_rate: f64,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub eps: f32,
}

impl LogMelFrontend {
    pub const fn whisper_default() -> Self {
        Self {
            sample_rate: 16_000.0,
            n_fft: 400,
            hop_length: 160,
            n_mels: 80,
            eps: 1e-6,
        }
    }

    pub fn extract(&self, ctx: &ComputeContext, pcm: &[f32]) -> ComputeResult<DenseTensor> {
        log_mel_spectrogram(
            ctx,
            pcm,
            self.sample_rate,
            self.n_fft,
            self.hop_length,
            self.n_mels,
            self.eps,
        )
    }
}

/// Conformer Block (Gulati et al., Interspeech 2020):
/// `x -> + 0.5*FFN1 -> + MHSA -> + ConvModule(PW-GLU -> DWConv1d -> SiLU -> PW) -> + 0.5*FFN2 -> Norm`.
pub struct ConformerBlock {
    pub d_model: usize,
    pub num_heads: usize,
    pub conv_kernel: usize,
    pub ffn1_up: Linear,
    pub ffn1_down: Linear,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub conv_pw1: Linear,
    /// Depthwise 1D convolution kernel `[d_model, conv_kernel]`.
    pub conv_dw: DenseTensor,
    pub conv_pw2: Linear,
    pub ffn2_up: Linear,
    pub ffn2_down: Linear,
    pub norm_ffn1: RmsNorm,
    pub norm_attn: RmsNorm,
    pub norm_conv: RmsNorm,
    pub norm_ffn2: RmsNorm,
    pub norm_final: RmsNorm,
}

impl ConformerBlock {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        num_heads: usize,
        ffn_hidden: usize,
        conv_kernel: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0 || num_heads == 0 || d_model % num_heads != 0 || conv_kernel % 2 == 0 {
            return Err(ComputeError::InvalidArgument(
                "ConformerBlock: require d_model % num_heads == 0 and odd conv_kernel",
            ));
        }
        let dw_std = (1.0 / (conv_kernel as f32)).sqrt();
        let dw_v: Vec<f32> = (0..d_model * conv_kernel)
            .map(|_| rng.next_normal(dw_std))
            .collect();
        Ok(Self {
            d_model,
            num_heads,
            conv_kernel,
            ffn1_up: Linear::new_with_bias(ctx, d_model, ffn_hidden, rng)?,
            ffn1_down: Linear::new_with_bias(ctx, ffn_hidden, d_model, rng)?,
            q_proj: Linear::new(ctx, d_model, d_model, rng)?,
            k_proj: Linear::new(ctx, d_model, d_model, rng)?,
            v_proj: Linear::new(ctx, d_model, d_model, rng)?,
            o_proj: Linear::new(ctx, d_model, d_model, rng)?,
            conv_pw1: Linear::new_with_bias(ctx, d_model, 2 * d_model, rng)?,
            conv_dw: DenseTensor::from_f32_slice(
                ctx,
                &[d_model as i64, conv_kernel as i64],
                &dw_v,
            )?,
            conv_pw2: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            ffn2_up: Linear::new_with_bias(ctx, d_model, ffn_hidden, rng)?,
            ffn2_down: Linear::new_with_bias(ctx, ffn_hidden, d_model, rng)?,
            norm_ffn1: RmsNorm::new(ctx, d_model, 1e-6)?,
            norm_attn: RmsNorm::new(ctx, d_model, 1e-6)?,
            norm_conv: RmsNorm::new(ctx, d_model, 1e-6)?,
            norm_ffn2: RmsNorm::new(ctx, d_model, 1e-6)?,
            norm_final: RmsNorm::new(ctx, d_model, 1e-6)?,
        })
    }

    fn run_ffn_overlay(
        ctx: &ComputeContext,
        x: &DenseTensor,
        up: &Linear,
        up_prefix: &str,
        down: &Linear,
        down_prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let u = up.forward_infer_with_overlay(ctx, x, up_prefix, overlay)?;
        let act = activation(ctx, &u, ActivationOp::Silu)?;
        down.forward_infer_with_overlay(ctx, &act, down_prefix, overlay)
    }

    pub fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.forward_infer_with_overlay(ctx, x, "", &NoopParamOverlay)
    }

    /// Device-resident Conformer forward pass (L1 `sdpa` + `activation(Silu)` + `add`) with live [`ParamOverlay`].
    pub fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let dims = x.dims();
        let t_len = dims[0];
        let d = self.d_model;
        let hd = d / self.num_heads;

        // 1. Half-step Macaron FFN 1 (device-resident)
        let f1_in = self.norm_ffn1.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "norm_ffn1"),
            overlay,
        )?;
        let mut f1 = Self::run_ffn_overlay(
            ctx,
            &f1_in,
            &self.ffn1_up,
            &join_param_path(prefix, "ffn1_up"),
            &self.ffn1_down,
            &join_param_path(prefix, "ffn1_down"),
            overlay,
        )?;
        scale_inplace_f32(ctx, &mut f1, 0.5)?;
        let h_after_f1 = add(ctx, x, &f1)?;

        // 2. Multi-Head Self-Attention via L1 `sdpa` (device-resident)
        let a_in = self.norm_attn.forward_infer_with_overlay(
            ctx,
            &h_after_f1,
            &join_param_path(prefix, "norm_attn"),
            overlay,
        )?;
        let q = self.q_proj.forward_infer_with_overlay(
            ctx,
            &a_in,
            &join_param_path(prefix, "q_proj"),
            overlay,
        )?;
        let k = self.k_proj.forward_infer_with_overlay(
            ctx,
            &a_in,
            &join_param_path(prefix, "k_proj"),
            overlay,
        )?;
        let v = self.v_proj.forward_infer_with_overlay(
            ctx,
            &a_in,
            &join_param_path(prefix, "v_proj"),
            overlay,
        )?;
        let qh = transpose_12(ctx, &q.reshape(&[1, t_len as i64, self.num_heads as i64, hd as i64])?)?;
        let kh = transpose_12(ctx, &k.reshape(&[1, t_len as i64, self.num_heads as i64, hd as i64])?)?;
        let vh = transpose_12(ctx, &v.reshape(&[1, t_len as i64, self.num_heads as i64, hd as i64])?)?;
        let (attn_h, _) = sdpa(ctx, &qh, &kh, &vh, false)?;
        let attn_t = transpose_12(ctx, &attn_h)?.reshape(&[t_len as i64, d as i64])?;
        let ao = self.o_proj.forward_infer_with_overlay(
            ctx,
            &attn_t,
            &join_param_path(prefix, "o_proj"),
            overlay,
        )?;
        let h_after_attn = add(ctx, &h_after_f1, &ao)?;

        // 3. Conformer Convolution Module (Pointwise GLU -> Depthwise 1D Conv -> SiLU -> Pointwise)
        let c_in = self.norm_conv.forward_infer_with_overlay(
            ctx,
            &h_after_attn,
            &join_param_path(prefix, "norm_conv"),
            overlay,
        )?;
        let pw1 = self
            .conv_pw1
            .forward_infer_with_overlay(ctx, &c_in, &join_param_path(prefix, "conv_pw1"), overlay)?
            .to_vec::<f32>(ctx)?;
        let mut glu = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            for c in 0..d {
                let a = pw1[t * (2 * d) + c];
                let b = pw1[t * (2 * d) + d + c];
                glu[t * d + c] = a / (1.0 + (-b).exp());
            }
        }
        let dw_t_ov = overlay.resolve(ctx, &join_param_path(prefix, "conv_dw"), &self.conv_dw)?;
        let dw_k = dw_t_ov.to_vec::<f32>(ctx)?;
        let pad = self.conv_kernel / 2;
        let mut dw_out = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            for c in 0..d {
                let mut acc = 0.0f32;
                for ki in 0..self.conv_kernel {
                    let src_t = (t as isize) + (ki as isize) - (pad as isize);
                    if src_t >= 0 && (src_t as usize) < t_len {
                        acc += glu[(src_t as usize) * d + c] * dw_k[c * self.conv_kernel + ki];
                    }
                }
                dw_out[t * d + c] = silu_f32(acc);
            }
        }
        let dw_t = DenseTensor::from_f32_slice(ctx, &[t_len as i64, d as i64], &dw_out)?;
        let co = self.conv_pw2.forward_infer_with_overlay(
            ctx,
            &dw_t,
            &join_param_path(prefix, "conv_pw2"),
            overlay,
        )?;
        let h_after_conv = add(ctx, &h_after_attn, &co)?;

        // 4. Half-step Macaron FFN 2 + Final Norm (device-resident)
        let f2_in = self.norm_ffn2.forward_infer_with_overlay(
            ctx,
            &h_after_conv,
            &join_param_path(prefix, "norm_ffn2"),
            overlay,
        )?;
        let mut f2 = Self::run_ffn_overlay(
            ctx,
            &f2_in,
            &self.ffn2_up,
            &join_param_path(prefix, "ffn2_up"),
            &self.ffn2_down,
            &join_param_path(prefix, "ffn2_down"),
            overlay,
        )?;
        scale_inplace_f32(ctx, &mut f2, 0.5)?;
        let h_final = add(ctx, &h_after_conv, &f2)?;
        self.norm_final.forward_infer_with_overlay(
            ctx,
            &h_final,
            &join_param_path(prefix, "norm_final"),
            overlay,
        )
    }
}

impl Module for ConformerBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.ffn1_up.param_refs();
        p.extend(self.ffn1_down.param_refs());
        p.extend(self.q_proj.param_refs());
        p.extend(self.k_proj.param_refs());
        p.extend(self.v_proj.param_refs());
        p.extend(self.o_proj.param_refs());
        p.extend(self.conv_pw1.param_refs());
        p.push(&self.conv_dw);
        p.extend(self.conv_pw2.param_refs());
        p.extend(self.ffn2_up.param_refs());
        p.extend(self.ffn2_down.param_refs());
        p.extend(self.norm_ffn1.param_refs());
        p.extend(self.norm_attn.param_refs());
        p.extend(self.norm_conv.param_refs());
        p.extend(self.norm_ffn2.param_refs());
        p.extend(self.norm_final.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.ffn1_up.param_muts();
        p.extend(self.ffn1_down.param_muts());
        p.extend(self.q_proj.param_muts());
        p.extend(self.k_proj.param_muts());
        p.extend(self.v_proj.param_muts());
        p.extend(self.o_proj.param_muts());
        p.extend(self.conv_pw1.param_muts());
        p.push(&mut self.conv_dw);
        p.extend(self.conv_pw2.param_muts());
        p.extend(self.ffn2_up.param_muts());
        p.extend(self.ffn2_down.param_muts());
        p.extend(self.norm_ffn1.param_muts());
        p.extend(self.norm_attn.param_muts());
        p.extend(self.norm_conv.param_muts());
        p.extend(self.norm_ffn2.param_muts());
        p.extend(self.norm_final.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.ffn1_up.named_parameters(&join_param_path(prefix, "ffn1_up"));
        p.extend(self.ffn1_down.named_parameters(&join_param_path(prefix, "ffn1_down")));
        p.extend(self.q_proj.named_parameters(&join_param_path(prefix, "q_proj")));
        p.extend(self.k_proj.named_parameters(&join_param_path(prefix, "k_proj")));
        p.extend(self.v_proj.named_parameters(&join_param_path(prefix, "v_proj")));
        p.extend(self.o_proj.named_parameters(&join_param_path(prefix, "o_proj")));
        p.extend(self.conv_pw1.named_parameters(&join_param_path(prefix, "conv_pw1")));
        p.push((join_param_path(prefix, "conv_dw"), &self.conv_dw));
        p.extend(self.conv_pw2.named_parameters(&join_param_path(prefix, "conv_pw2")));
        p.extend(self.ffn2_up.named_parameters(&join_param_path(prefix, "ffn2_up")));
        p.extend(self.ffn2_down.named_parameters(&join_param_path(prefix, "ffn2_down")));
        p.extend(self.norm_ffn1.named_parameters(&join_param_path(prefix, "norm_ffn1")));
        p.extend(self.norm_attn.named_parameters(&join_param_path(prefix, "norm_attn")));
        p.extend(self.norm_conv.named_parameters(&join_param_path(prefix, "norm_conv")));
        p.extend(self.norm_ffn2.named_parameters(&join_param_path(prefix, "norm_ffn2")));
        p.extend(self.norm_final.named_parameters(&join_param_path(prefix, "norm_final")));
        p
    }
}

impl PortModule for ConformerBlock {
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
        let y = self.forward_infer(ctx, x)?;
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
        let y = self.forward_infer_with_overlay(ctx, x, prefix, overlay)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}

/// Residual Vector Quantizer (EnCodec / SoundStream / AudioLM RVQ) with multi-stage codebooks,
/// commitment loss, and EMA codebook updates.
pub struct ResidualVectorQuantizer {
    pub num_quantizers: usize,
    pub codebook_size: usize,
    pub dim: usize,
    pub ema_decay: f32,
    /// Per-stage codebook `[num_quantizers][codebook_size * dim]`.
    pub codebooks: Vec<Vec<f32>>,
    pub ema_counts: Vec<Vec<f32>>,
}

impl ResidualVectorQuantizer {
    pub fn new(
        num_quantizers: usize,
        codebook_size: usize,
        dim: usize,
        ema_decay: f32,
        rng: &mut SplitMix64,
    ) -> Self {
        let mut codebooks = Vec::with_capacity(num_quantizers);
        let mut ema_counts = Vec::with_capacity(num_quantizers);
        let std = (1.0 / (dim as f32)).sqrt();
        for _ in 0..num_quantizers {
            codebooks.push((0..codebook_size * dim).map(|_| rng.next_normal(std)).collect());
            ema_counts.push(vec![1.0f32; codebook_size]);
        }
        Self {
            num_quantizers,
            codebook_size,
            dim,
            ema_decay,
            codebooks,
            ema_counts,
        }
    }

    /// Quantizes `x [N, dim]` across all RVQ stages.
    /// Returns `(quantized [N, dim], codes [num_quantizers][N], commitment_loss)`.
    pub fn quantize(
        &mut self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        update_ema: bool,
    ) -> ComputeResult<(DenseTensor, Vec<Vec<usize>>, f32)> {
        let d_arr = x.dims();
        let n = d_arr[0];
        if x.rank() != 2 || d_arr[1] != self.dim {
            return Err(ComputeError::InvalidArgument(
                "ResidualVectorQuantizer: expected [N, dim]",
            ));
        }
        let mut residual = x.to_vec::<f32>(ctx)?;
        let mut quantized = vec![0.0f32; n * self.dim];
        let mut all_codes = Vec::with_capacity(self.num_quantizers);
        let mut commit_loss = 0.0f64;

        for q in 0..self.num_quantizers {
            let mut stage_codes = Vec::with_capacity(n);
            let mut sum_vecs = vec![0.0f32; self.codebook_size * self.dim];
            let mut counts = vec![0.0f32; self.codebook_size];

            for i in 0..n {
                let r_row = &residual[i * self.dim..(i + 1) * self.dim];
                let mut best_k = 0usize;
                let mut best_d2 = f32::INFINITY;
                for k in 0..self.codebook_size {
                    let c_row = &self.codebooks[q][k * self.dim..(k + 1) * self.dim];
                    let mut d2 = 0.0f32;
                    for j in 0..self.dim {
                        let diff = r_row[j] - c_row[j];
                        d2 += diff * diff;
                    }
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_k = k;
                    }
                }
                stage_codes.push(best_k);
                counts[best_k] += 1.0;
                commit_loss += best_d2 as f64;
                let c_row = &self.codebooks[q][best_k * self.dim..(best_k + 1) * self.dim];
                let r_row_mut = &mut residual[i * self.dim..(i + 1) * self.dim];
                for j in 0..self.dim {
                    sum_vecs[best_k * self.dim + j] += r_row_mut[j];
                    quantized[i * self.dim + j] += c_row[j];
                    r_row_mut[j] -= c_row[j];
                }
            }

            if update_ema {
                let dec = self.ema_decay;
                for k in 0..self.codebook_size {
                    self.ema_counts[q][k] = dec * self.ema_counts[q][k] + (1.0 - dec) * counts[k];
                    if counts[k] > 0.0 {
                        let c_new = self.ema_counts[q][k].max(1e-5);
                        for j in 0..self.dim {
                            let old_w = self.codebooks[q][k * self.dim + j] * (dec * c_new);
                            let upd = (1.0 - dec) * sum_vecs[k * self.dim + j];
                            self.codebooks[q][k * self.dim + j] = (old_w + upd) / c_new;
                        }
                    }
                }
            }
            all_codes.push(stage_codes);
        }

        let mean_commit = (commit_loss / ((n * self.dim * self.num_quantizers).max(1) as f64)) as f32;
        Ok((
            DenseTensor::from_f32_slice(ctx, &[n as i64, self.dim as i64], &quantized)?,
            all_codes,
            mean_commit,
        ))
    }

    pub fn decode_codes(&self, ctx: &ComputeContext, codes: &[Vec<usize>]) -> ComputeResult<DenseTensor> {
        if codes.len() != self.num_quantizers || codes.is_empty() {
            return Err(ComputeError::InvalidArgument("RVQ::decode_codes: stage count mismatch"));
        }
        let n = codes[0].len();
        let mut out = vec![0.0f32; n * self.dim];
        for (q, stage) in codes.iter().enumerate() {
            for (i, &k) in stage.iter().enumerate() {
                let c_row = &self.codebooks[q][k * self.dim..(k + 1) * self.dim];
                for j in 0..self.dim {
                    out[i * self.dim + j] += c_row[j];
                }
            }
        }
        DenseTensor::from_f32_slice(ctx, &[n as i64, self.dim as i64], &out)
    }
}

/// Finite Scalar Quantization (`FSQ`, Mentzer et al., ICLR 2024):
/// codebook-collapse-free implicit hypercube quantizer mapping each dimension `i` to `levels[i]`
/// uniformly spaced points in `[-1, 1]` with bijective integer code index.
#[derive(Debug, Clone)]
pub struct FsqQuantizer {
    pub levels: Vec<usize>,
    pub basis: Vec<usize>,
    pub codebook_size: usize,
}

impl FsqQuantizer {
    pub fn new(levels: Vec<usize>) -> ComputeResult<Self> {
        if levels.is_empty() || levels.iter().any(|&l| l < 2) {
            return Err(ComputeError::InvalidArgument(
                "FsqQuantizer: all levels must be >= 2",
            ));
        }
        let mut basis = Vec::with_capacity(levels.len());
        let mut prod = 1usize;
        for &l in &levels {
            basis.push(prod);
            prod = prod.saturating_mul(l);
        }
        Ok(Self {
            levels,
            basis,
            codebook_size: prod,
        })
    }

    /// Quantizes `z [N, D]` (`D == levels.len()`), returning `(quantized [N, D], flat_codes [N])`.
    pub fn quantize(&self, ctx: &ComputeContext, z: &DenseTensor) -> ComputeResult<(DenseTensor, Vec<usize>)> {
        let dims = z.dims();
        let (n, d) = (dims[0], dims[1]);
        if z.rank() != 2 || d != self.levels.len() {
            return Err(ComputeError::InvalidArgument("FsqQuantizer::quantize: dim mismatch"));
        }
        let zh = z.to_vec::<f32>(ctx)?;
        let mut out = vec![0.0f32; n * d];
        let mut codes = vec![0usize; n];
        for i in 0..n {
            let mut code = 0usize;
            for j in 0..d {
                let l = self.levels[j] as f32;
                let half_l = (l - 1.0) * 0.5;
                let bounded = zh[i * d + j].tanh() * half_l;
                let rounded = bounded.round().clamp(-half_l, half_l);
                let idx = (rounded + half_l).round() as usize;
                code += idx * self.basis[j];
                out[i * d + j] = rounded / half_l;
            }
            codes[i] = code;
        }
        Ok((DenseTensor::from_f32_slice(ctx, &[n as i64, d as i64], &out)?, codes))
    }

    /// Decodes flat integer FSQ indices back to normalized hypercube vectors `[N, D]`.
    pub fn decode_codes(&self, ctx: &ComputeContext, codes: &[usize]) -> ComputeResult<DenseTensor> {
        let n = codes.len();
        let d = self.levels.len();
        let mut out = vec![0.0f32; n * d];
        for (i, &c) in codes.iter().enumerate() {
            for j in 0..d {
                let idx = (c / self.basis[j]) % self.levels[j];
                let half_l = (self.levels[j] as f32 - 1.0) * 0.5;
                out[i * d + j] = ((idx as f32) - half_l) / half_l;
            }
        }
        DenseTensor::from_f32_slice(ctx, &[n as i64, d as i64], &out)
    }
}

impl Module for FsqQuantizer {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

// ============================================================================
// 3. 3D Point Cloud: PointNet++ Set Abstraction (FPS + BallQuery + MLP + MaxPool)
// ============================================================================

/// PointNet++ Set Abstraction Layer (Qi et al., NeurIPS 2017):
/// 1. Selects `num_centroids` via deterministic L2 `farthest_point_sampling`
/// 2. Groups `max_samples` neighbors within `radius` via L2 `ball_query`
/// 3. Applies shared PointNet MLP to `[p_j - p_c || f_j]` and max-pools per centroid.
pub struct PointNet2SetAbstraction {
    pub num_centroids: usize,
    pub radius: f32,
    pub max_samples: usize,
    pub coord_dim: usize,
    pub in_feat_dim: usize,
    pub out_dim: usize,
    pub mlp_1: Linear,
    pub mlp_2: Linear,
}

impl PointNet2SetAbstraction {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        num_centroids: usize,
        radius: f32,
        max_samples: usize,
        coord_dim: usize,
        in_feat_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            num_centroids,
            radius,
            max_samples,
            coord_dim,
            in_feat_dim,
            out_dim,
            mlp_1: Linear::new_with_bias(ctx, coord_dim + in_feat_dim, hidden_dim, rng)?,
            mlp_2: Linear::new_with_bias(ctx, hidden_dim, out_dim, rng)?,
        })
    }

    /// Forward pass taking `coords [N, coord_dim]` and optional `features [N, in_feat_dim]`.
    /// Returns `(centroid_coords [S, coord_dim], pooled_features [S, out_dim], centroid_indices)`.
    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        coords: &DenseTensor,
        features: Option<&DenseTensor>,
    ) -> ComputeResult<(DenseTensor, DenseTensor, Vec<usize>)> {
        let coords_t = Tensor::from_dense(coords.clone());
        let centroids = farthest_point_sampling(ctx, &coords_t, self.num_centroids, 0)
            .map_err(|_| ComputeError::InvalidArgument("PointNet2 FPS failed"))?;
        let ch = coords.to_vec::<f32>(ctx)?;
        let fh = match features {
            Some(f) => f.to_vec::<f32>(ctx)?,
            None => Vec::new(),
        };

        let s = centroids.len();
        let mut cent_coords = vec![0.0f32; s * self.coord_dim];
        for (ci, &pt_idx) in centroids.iter().enumerate() {
            cent_coords[ci * self.coord_dim..(ci + 1) * self.coord_dim]
                .copy_from_slice(&ch[pt_idx * self.coord_dim..(pt_idx + 1) * self.coord_dim]);
        }
        let queries_t = Tensor::from_f32(ctx, &[s as i64, self.coord_dim as i64], &cent_coords)
            .map_err(|_| ComputeError::InvalidArgument("PointNet2 query tensor failed"))?;
        let groups = ball_query(ctx, &coords_t, &queries_t, self.radius, self.max_samples)
            .map_err(|_| ComputeError::InvalidArgument("PointNet2 ball_query failed"))?;

        let in_cat = self.coord_dim + self.in_feat_dim;
        let mut grouped = vec![0.0f32; s * self.max_samples * in_cat];
        for ci in 0..s {
            let c_row = &cent_coords[ci * self.coord_dim..(ci + 1) * self.coord_dim];
            for (ki, &nb) in groups[ci].iter().enumerate() {
                let pt = if nb == usize::MAX { centroids[ci] } else { nb };
                let dst = &mut grouped[(ci * self.max_samples + ki) * in_cat..(ci * self.max_samples + ki + 1) * in_cat];
                for j in 0..self.coord_dim {
                    dst[j] = ch[pt * self.coord_dim + j] - c_row[j];
                }
                if self.in_feat_dim > 0 {
                    dst[self.coord_dim..].copy_from_slice(
                        &fh[pt * self.in_feat_dim..(pt + 1) * self.in_feat_dim],
                    );
                }
            }
        }

        let g_t = DenseTensor::from_f32_slice(
            ctx,
            &[(s * self.max_samples) as i64, in_cat as i64],
            &grouped,
        )?;
        let h1 = self.mlp_1.forward_infer(ctx, &g_t)?.to_vec::<f32>(ctx)?;
        let h1_relu: Vec<f32> = h1.into_iter().map(|v| v.max(0.0)).collect();
        let h1_dim = h1_relu.len() / (s * self.max_samples);
        let h1_t = DenseTensor::from_f32_slice(
            ctx,
            &[(s * self.max_samples) as i64, h1_dim as i64],
            &h1_relu,
        )?;
        let h2 = self.mlp_2.forward_infer(ctx, &h1_t)?.to_vec::<f32>(ctx)?;

        // Symmetric max-pooling over each local ball group
        let mut pooled = vec![f32::NEG_INFINITY; s * self.out_dim];
        for ci in 0..s {
            for ki in 0..self.max_samples {
                let row = &h2[(ci * self.max_samples + ki) * self.out_dim..(ci * self.max_samples + ki + 1) * self.out_dim];
                let dst = &mut pooled[ci * self.out_dim..(ci + 1) * self.out_dim];
                for j in 0..self.out_dim {
                    if row[j] > dst[j] {
                        dst[j] = row[j];
                    }
                }
            }
        }

        Ok((
            DenseTensor::from_f32_slice(ctx, &[s as i64, self.coord_dim as i64], &cent_coords)?,
            DenseTensor::from_f32_slice(ctx, &[s as i64, self.out_dim as i64], &pooled)?,
            centroids,
        ))
    }
}

impl Module for PointNet2SetAbstraction {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.mlp_1.param_refs();
        p.extend(self.mlp_2.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.mlp_1.param_muts();
        p.extend(self.mlp_2.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.mlp_1.named_parameters(&join_param_path(prefix, "mlp_1"));
        p.extend(self.mlp_2.named_parameters(&join_param_path(prefix, "mlp_2")));
        p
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
                .map(|t| self.base_lr / (1.0 + (-lr_logits[t]).exp()))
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
