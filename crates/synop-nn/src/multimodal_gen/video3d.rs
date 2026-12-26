use synop_compute::{
    cat_dim, conv3d, permute_nd, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};

use crate::layers::{Linear, SplitMix64};
use crate::module::{Module, join_param_path};
use crate::specialized::Conv3d;

// ============================================================================
// 3. CausalConv3d (Wan-VAE / CogVideoX / Sora 3D Causal Video VAE) & ConvTranspose3d
// ============================================================================

/// Temporal-Causal 3D Convolution (`[N, C_in, T, H, W] -> [N, C_out, T_out, H_out, W_out]`).
/// Pads `(kT - 1)` frames strictly on the **past** (left) side of the temporal axis so output
/// at frame `t` depends exclusively on input frames `<= t` (zero future leakage).
pub struct CausalConv3d {
    pub conv: Conv3d,
    pub kernel_t: usize,
    pub spatial_padding: [usize; 2],
}

impl CausalConv3d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        spatial_padding: [usize; 2],
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if kernel_size[0] == 0 || kernel_size[1] == 0 || kernel_size[2] == 0 {
            return Err(ComputeError::InvalidArgument(
                "CausalConv3d kernel_size components must be > 0",
            ));
        }
        let conv = Conv3d::new(
            ctx,
            in_channels,
            out_channels,
            kernel_size,
            stride,
            [0, spatial_padding[0], spatial_padding[1]],
            with_bias,
            rng,
        )?;
        Ok(Self {
            conv,
            kernel_t: kernel_size[0],
            spatial_padding,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if x.rank() != 5 {
            return Err(ComputeError::InvalidArgument(
                "CausalConv3d::forward expects 5D [N, C, T, H, W]",
            ));
        }
        let d = x.dims();
        let (n, c, _t, h, w) = (d[0], d[1], d[2], d[3], d[4]);
        let pad_t = self.kernel_t - 1;
        if pad_t == 0 {
            return conv3d(
                ctx,
                x,
                &self.conv.weight,
                self.conv.bias.as_ref(),
                self.conv.stride,
                self.conv.padding,
            );
        }
        // Pure device-resident temporal left-padding via zeros + cat_dim (zero D2H)
        let pad_zeros = DenseTensor::zeros_f32(
            ctx,
            &[n as i64, c as i64, pad_t as i64, h as i64, w as i64],
        )?;
        let x_pad = cat_dim(ctx, &[&pad_zeros, x], 2)?;
        conv3d(
            ctx,
            &x_pad,
            &self.conv.weight,
            self.conv.bias.as_ref(),
            self.conv.stride,
            self.conv.padding,
        )
    }
}

impl Module for CausalConv3d {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        self.conv.param_refs()
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        self.conv.param_muts()
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        self.conv.named_parameters(&join_param_path(prefix, "conv"))
    }
}

/// 3D Transposed Convolution (`[N, C_in, D, H, W] -> [N, C_out, D_out, H_out, W_out]`)
/// for 3D Video VAE decoders and volumetric 3D U-Net upsampling.
pub struct ConvTranspose3d {
    pub weight: DenseTensor, // [C_in, C_out, kD, kH, kW]
    pub bias: Option<DenseTensor>,
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub output_padding: [usize; 3],
}

impl ConvTranspose3d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        output_padding: [usize; 3],
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let fan_in = in_channels * kernel_size[0] * kernel_size[1] * kernel_size[2];
        let std = (2.0 / fan_in.max(1) as f32).sqrt();
        let data = rng.normal_vec(out_channels * fan_in, std);
        let weight = DenseTensor::from_slice(
            ctx,
            &[
                in_channels as i64,
                out_channels as i64,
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
            output_padding,
        })
    }

    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if x.rank() != 5 {
            return Err(ComputeError::InvalidArgument(
                "ConvTranspose3d::forward expects 5D [N, C_in, D, H, W]",
            ));
        }
        let xd = x.dims();
        let wd = self.weight.dims();
        let (n, c_in, d_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
        let (c_out, kd, kh, kw) = (wd[1], wd[2], wd[3], wd[4]);
        if c_in != wd[0] {
            return Err(ComputeError::InvalidArgument("ConvTranspose3d channel mismatch"));
        }
        let [sd, sh, sw] = self.stride;
        let [pd, ph, pw] = self.padding;
        let [opd, oph, opw] = self.output_padding;
        let d_out = (d_in - 1) * sd + kd + opd - 2 * pd;
        let h_out = (h_in - 1) * sh + kh + oph - 2 * ph;
        let w_out = (w_in - 1) * sw + kw + opw - 2 * pw;

        let xv = x.to_f32_vec(ctx)?;
        let wv = self.weight.to_f32_vec(ctx)?;
        let bv = match &self.bias {
            Some(b) => Some(b.to_f32_vec(ctx)?),
            None => None,
        };
        let out_vol = d_out * h_out * w_out;
        let mut out = vec![0.0f32; n * c_out * out_vol];
        let run_nco = |nco: usize, dst: &mut [f32]| {
            let ni = nco / c_out;
            let co = nco % c_out;
            if let Some(ref b_vec) = bv {
                dst.fill(b_vec[co]);
            }
            for ci in 0..c_in {
                for di in 0..d_in {
                    for hi in 0..h_in {
                        for wi in 0..w_in {
                            let x_val = xv[(((ni * c_in + ci) * d_in + di) * h_in + hi) * w_in + wi];
                            for kdi in 0..kd {
                                let od = (di * sd + kdi) as isize - pd as isize;
                                if od < 0 || od >= d_out as isize {
                                    continue;
                                }
                                for khi in 0..kh {
                                    let oh = (hi * sh + khi) as isize - ph as isize;
                                    if oh < 0 || oh >= h_out as isize {
                                        continue;
                                    }
                                    for kwi in 0..kw {
                                        let ow = (wi * sw + kwi) as isize - pw as isize;
                                        if ow < 0 || ow >= w_out as isize {
                                            continue;
                                        }
                                        let w_idx =
                                            ((((ci * c_out + co) * kd + kdi) * kh + khi) * kw)
                                                + kwi;
                                        let o_idx =
                                            ((od as usize) * h_out + oh as usize) * w_out
                                                + ow as usize;
                                        dst[o_idx] += x_val * wv[w_idx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        if let Some(cpu) = ctx.cpu_device() {
            cpu.pool()
                .parallel_for_chunks_mut(&mut out, out_vol, 2, run_nco);
        } else {
            for (nco, dst) in out.chunks_exact_mut(out_vol).enumerate() {
                run_nco(nco, dst);
            }
        }
        DenseTensor::from_slice(
            ctx,
            &[n as i64, c_out as i64, d_out as i64, h_out as i64, w_out as i64],
            &out,
        )
    }
}

impl Module for ConvTranspose3d {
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
        let mut v = vec![(join_param_path(prefix, "weight"), &self.weight)];
        if let Some(b) = &self.bias { v.push((join_param_path(prefix, "bias"), b)); }
        v
    }
}

// ============================================================================
// 4. PatchEmbed3d & Unpatchify3d (Video Spatio-Temporal Tubelet Patchify + 3D M-RoPE IDs)
// ============================================================================

/// 3D Spatio-Temporal Video Tubelet Patch Embedding:
/// `[B, C, T, H, W] -> (tokens [B, (T/pt)*(H/ph)*(W/pw), D], grid_thw [(t, h, w); N_tok])`.
pub struct PatchEmbed3d {
    pub in_channels: usize,
    pub d_model: usize,
    pub patch_size: [usize; 3], // [pt, ph, pw]
    pub proj: Linear,
}

impl PatchEmbed3d {
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        d_model: usize,
        patch_size: [usize; 3],
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let patch_dim = in_channels * patch_size[0] * patch_size[1] * patch_size[2];
        if patch_dim == 0 || d_model == 0 {
            return Err(ComputeError::InvalidArgument(
                "PatchEmbed3d dimensions must be > 0",
            ));
        }
        Ok(Self {
            in_channels,
            d_model,
            patch_size,
            proj: Linear::new_with_bias(ctx, patch_dim, d_model, rng)?,
        })
    }

    pub fn forward(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, Vec<[usize; 3]>)> {
        if x.rank() != 5 {
            return Err(ComputeError::InvalidArgument(
                "PatchEmbed3d::forward expects 5D [B, C, T, H, W]",
            ));
        }
        let d = x.dims();
        let (b, c, t, h, w) = (d[0], d[1], d[2], d[3], d[4]);
        let [pt, ph, pw] = self.patch_size;
        if c != self.in_channels || t % pt != 0 || h % ph != 0 || w % pw != 0 {
            return Err(ComputeError::InvalidArgument(
                "PatchEmbed3d: T, H, W must be divisible by patch_size and C must match",
            ));
        }
        let (gt, gh, gw) = (t / pt, h / ph, w / pw);
        let n_tok = gt * gh * gw;
        let patch_dim = c * pt * ph * pw;

        let mut coords = Vec::with_capacity(n_tok);
        for ti in 0..gt {
            for hi in 0..gh {
                for wi in 0..gw {
                    coords.push([ti, hi, wi]);
                }
            }
        }

        // Pure device-resident rank-8 reshape + permute_nd (zero D2H):
        // [B, C, gt, pt, gh, ph, gw, pw] -> [B, gt, gh, gw, C, pt, ph, pw] -> [B, n_tok, patch_dim]
        let x_8d = x.reshape(&[
            b as i64,
            c as i64,
            gt as i64,
            pt as i64,
            gh as i64,
            ph as i64,
            gw as i64,
            pw as i64,
        ])?;
        let p_t = permute_nd(ctx, &x_8d, &[0, 2, 4, 6, 1, 3, 5, 7])?
            .reshape(&[b as i64, n_tok as i64, patch_dim as i64])?;
        let tokens = self.proj.forward_infer(ctx, &p_t)?;
        Ok((tokens, coords))
    }
}

impl Module for PatchEmbed3d {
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

/// Inverse of [`PatchEmbed3d`]: projects DiT video tokens `[B, gt*gh*gw, D]` back into
/// 5D video latents `[B, out_channels, gt*pt, gh*ph, gw*pw]`.
pub struct Unpatchify3d {
    pub out_channels: usize,
    pub d_model: usize,
    pub patch_size: [usize; 3],
    pub proj: Linear,
}

impl Unpatchify3d {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        out_channels: usize,
        patch_size: [usize; 3],
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let patch_dim = out_channels * patch_size[0] * patch_size[1] * patch_size[2];
        if patch_dim == 0 || d_model == 0 {
            return Err(ComputeError::InvalidArgument(
                "Unpatchify3d dimensions must be > 0",
            ));
        }
        Ok(Self {
            out_channels,
            d_model,
            patch_size,
            proj: Linear::new_with_bias(ctx, d_model, patch_dim, rng)?,
        })
    }

    pub fn forward(
        &self,
        ctx: &ComputeContext,
        tokens: &DenseTensor,
        grid: [usize; 3], // [gt, gh, gw]
    ) -> ComputeResult<DenseTensor> {
        if tokens.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "Unpatchify3d::forward expects 3D [B, N_tok, D]",
            ));
        }
        let (b, n_tok, d) = (tokens.dims()[0], tokens.dims()[1], tokens.dims()[2]);
        let [gt, gh, gw] = grid;
        let [pt, ph, pw] = self.patch_size;
        if d != self.d_model || n_tok != gt * gh * gw {
            return Err(ComputeError::InvalidArgument("Unpatchify3d shape mismatch"));
        }
        let raw = self.proj.forward_infer(ctx, tokens)?;
        let (c, t, h, w) = (self.out_channels, gt * pt, gh * ph, gw * pw);
        // Pure device-resident rank-8 reshape + permute_nd (zero D2H):
        // [B, gt, gh, gw, C, pt, ph, pw] -> [B, C, gt, pt, gh, ph, gw, pw] -> [B, C, T, H, W]
        let raw_8d = raw.reshape(&[
            b as i64,
            gt as i64,
            gh as i64,
            gw as i64,
            c as i64,
            pt as i64,
            ph as i64,
            pw as i64,
        ])?;
        permute_nd(ctx, &raw_8d, &[0, 4, 1, 5, 2, 6, 3, 7])?
            .reshape(&[b as i64, c as i64, t as i64, h as i64, w as i64])
    }
}

impl Module for Unpatchify3d {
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

