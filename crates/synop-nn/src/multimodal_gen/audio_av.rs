use synop_compute::{
    add, binary_broadcast, cat_dim, conv_transpose2d, matmul, mul, permute_nd, softmax, unary_math,
    BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult, DenseTensor, UnaryMathOp,
};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::{Module, join_param_path};

// ============================================================================
// 5. Neural Audio Waveform Generation: ConvTranspose1d & SnakeActivation
// ============================================================================

/// 1D Transposed Convolution (`[N, C_in, L] -> [N, C_out, L_out]`) for neural audio
/// vocoders & codec decoders (`HiFi-GAN` / `EnCodec` / `BigVGAN` / `DAC`).
pub struct ConvTranspose1d {
    pub weight: DenseTensor, // [C_in, C_out, K]
    pub bias: Option<DenseTensor>,
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
}

impl ConvTranspose1d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let fan_in = in_channels * kernel_size;
        let std = (2.0 / fan_in.max(1) as f32).sqrt();
        let data = rng.normal_vec(out_channels * fan_in, std);
        let weight = DenseTensor::from_slice(
            ctx,
            &[in_channels as i64, out_channels as i64, kernel_size as i64],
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

    /// 100% device-resident 1D transposed convolution via Layer-1 `conv_transpose2d` (H=1, kH=1;
    /// runs on multi-core CPU threadpool or CUDA GPU with zero D2H).
    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if x.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "ConvTranspose1d::forward expects 3D [N, C_in, L]",
            ));
        }
        let xd = x.dims();
        let wd = self.weight.dims();
        let (n, c_in, l_in) = (xd[0], xd[1], xd[2]);
        let (c_out, k) = (wd[1], wd[2]);
        if c_in != wd[0] {
            return Err(ComputeError::InvalidArgument("ConvTranspose1d channel mismatch"));
        }
        let x4 = x.reshape(&[n as i64, c_in as i64, 1, l_in as i64])?;
        let w4 = self
            .weight
            .reshape(&[c_in as i64, c_out as i64, 1, k as i64])?;
        let y4 = conv_transpose2d(ctx, &x4, &w4, None, [1, self.stride], [0, self.padding])?;
        let l_base = y4.dims()[3];
        let mut y3 = y4.reshape(&[n as i64, c_out as i64, l_base as i64])?;
        if self.output_padding > 0 {
            let pad = DenseTensor::zeros_f32(
                ctx,
                &[n as i64, c_out as i64, self.output_padding as i64],
            )?;
            y3 = cat_dim(ctx, &[&y3, &pad], 2)?;
        }
        if let Some(ref b) = self.bias {
            let b3 = b.reshape(&[1, c_out as i64, 1])?;
            y3 = binary_broadcast(ctx, &y3, &b3, BinaryBroadcastOp::Add)?;
        }
        Ok(y3)
    }
}

impl Module for ConvTranspose1d {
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

/// Periodic Snake activation (`BigVGAN` / `Descript Audio Codec`):
/// `Snake(x) = x + (1 / alpha) * sin^2(alpha * x)` with per-channel learnable frequency `alpha`.
pub struct SnakeActivation {
    pub channels: usize,
    pub alpha: DenseTensor, // [C]
}

impl SnakeActivation {
    pub fn new(ctx: &ComputeContext, channels: usize) -> ComputeResult<Self> {
        if channels == 0 {
            return Err(ComputeError::InvalidArgument("SnakeActivation channels must be > 0"));
        }
        Ok(Self {
            channels,
            alpha: DenseTensor::from_slice(ctx, &[channels as i64], &vec![1.0f32; channels])?,
        })
    }

    /// Applies Snake activation on `[N, C, L]` audio feature maps (100% device-resident, zero D2H).
    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        if x.rank() != 3 || x.dims()[1] != self.channels {
            return Err(ComputeError::InvalidArgument(
                "SnakeActivation::forward expects [N, C, L]",
            ));
        }
        let a_abs = unary_math(ctx, &self.alpha, UnaryMathOp::Abs)?;
        let a_safe = unary_math(ctx, &a_abs, UnaryMathOp::Clamp(1e-6, 1e30))?
            .reshape(&[1, self.channels as i64, 1])?;
        let ax = binary_broadcast(ctx, x, &a_safe, BinaryBroadcastOp::Mul)?;
        let s = unary_math(ctx, &ax, UnaryMathOp::Sin)?;
        let s2 = mul(ctx, &s, &s)?;
        let scaled = binary_broadcast(ctx, &s2, &a_safe, BinaryBroadcastOp::Div)?;
        add(ctx, x, &scaled)
    }
}

impl Module for SnakeActivation {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.alpha]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.alpha]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![(join_param_path(prefix, "alpha"), &self.alpha)]
    }
}

// ============================================================================
// 6. AudioVisualSyncBlock — Bidirectional Cross-Modal Audio-Video Temporal Alignment
// ============================================================================

/// Bidirectional Cross-Attention Sync Block aligning Video tokens `[B, T_v, D]` and
/// Audio tokens `[B, T_a, D]` with temporal-proximity bias (for synchronized Audio-Video
/// generation such as Veo / Foley / Audio-Video DiT).
pub struct AudioVisualSyncBlock {
    pub d_model: usize,
    pub n_heads: usize,
    pub v_norm: RmsNorm,
    pub a_norm: RmsNorm,
    pub v2a_q: Linear,
    pub v2a_k: Linear,
    pub v2a_v: Linear,
    pub v2a_o: Linear,
    pub a2v_q: Linear,
    pub a2v_k: Linear,
    pub a2v_v: Linear,
    pub a2v_o: Linear,
    /// Learned temporal alignment sharpness (positive decay for mismatched normalized timestamps).
    pub temporal_sigma: f32,
}

impl AudioVisualSyncBlock {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        n_heads: usize,
        temporal_sigma: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0 || n_heads == 0 || d_model % n_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "AudioVisualSyncBlock: d_model must be divisible by n_heads",
            ));
        }
        Ok(Self {
            d_model,
            n_heads,
            v_norm: RmsNorm::new(ctx, d_model, 1e-6)?,
            a_norm: RmsNorm::new(ctx, d_model, 1e-6)?,
            v2a_q: Linear::new(ctx, d_model, d_model, rng)?,
            v2a_k: Linear::new(ctx, d_model, d_model, rng)?,
            v2a_v: Linear::new(ctx, d_model, d_model, rng)?,
            v2a_o: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            a2v_q: Linear::new(ctx, d_model, d_model, rng)?,
            a2v_k: Linear::new(ctx, d_model, d_model, rng)?,
            a2v_v: Linear::new(ctx, d_model, d_model, rng)?,
            a2v_o: Linear::new_with_bias(ctx, d_model, d_model, rng)?,
            temporal_sigma: temporal_sigma.max(1e-3),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn cross_attn(
        &self,
        ctx: &ComputeContext,
        q_in: &DenseTensor,
        kv_in: &DenseTensor,
        wq: &Linear,
        wk: &Linear,
        wv: &Linear,
        wo: &Linear,
    ) -> ComputeResult<DenseTensor> {
        let (b, sq, d) = (q_in.dims()[0], q_in.dims()[1], q_in.dims()[2]);
        let sk = kv_in.dims()[1];
        let h = self.n_heads;
        let hd = d / h;
        let bh = b * h;

        let q = permute_nd(
            ctx,
            &wq.forward_infer(ctx, q_in)?.reshape(&[b as i64, sq as i64, h as i64, hd as i64])?,
            &[0, 2, 1, 3],
        )?
        .reshape(&[bh as i64, sq as i64, hd as i64])?;
        let k = permute_nd(
            ctx,
            &wk.forward_infer(ctx, kv_in)?.reshape(&[b as i64, sk as i64, h as i64, hd as i64])?,
            &[0, 2, 1, 3],
        )?
        .reshape(&[bh as i64, sk as i64, hd as i64])?;
        let v = permute_nd(
            ctx,
            &wv.forward_infer(ctx, kv_in)?.reshape(&[b as i64, sk as i64, h as i64, hd as i64])?,
            &[0, 2, 1, 3],
        )?
        .reshape(&[bh as i64, sk as i64, hd as i64])?;

        // Batched device-resident attention: Q @ K^T * scale + temporal_bias -> softmax -> @ V
        let scores = matmul(ctx, &q, &k, true)?;
        let scale_t = DenseTensor::from_slice(ctx, &[1], &[1.0f32 / (hd as f32).sqrt()])?;
        let scores_scaled = binary_broadcast(ctx, &scores, &scale_t, BinaryBroadcastOp::Mul)?;

        let inv_2sig2 = 0.5 / (self.temporal_sigma * self.temporal_sigma);
        let mut t_bias = vec![0.0f32; sq * sk];
        for qi in 0..sq {
            let t_q = (qi as f32 + 0.5) / (sq as f32);
            for ki in 0..sk {
                let t_k = (ki as f32 + 0.5) / (sk as f32);
                let dt = t_q - t_k;
                t_bias[qi * sk + ki] = -dt * dt * inv_2sig2;
            }
        }
        let bias_t = DenseTensor::from_slice(ctx, &[1, sq as i64, sk as i64], &t_bias)?;
        let logits = binary_broadcast(ctx, &scores_scaled, &bias_t, BinaryBroadcastOp::Add)?;
        let probs = softmax(ctx, &logits)?;
        let attn_bh = matmul(ctx, &probs, &v, false)?
            .reshape(&[b as i64, h as i64, sq as i64, hd as i64])?;
        let o_t = permute_nd(ctx, &attn_bh, &[0, 2, 1, 3])?
            .reshape(&[b as i64, sq as i64, d as i64])?;
        wo.forward_infer(ctx, &o_t)
    }

    /// Synchronize video `[B, T_v, D]` and audio `[B, T_a, D]` via residual bidirectional cross-attention.
    pub fn forward(
        &self,
        ctx: &ComputeContext,
        video: &DenseTensor,
        audio: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor)> {
        if video.rank() != 3 || audio.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "AudioVisualSyncBlock::forward expects video [B,Tv,D] and audio [B,Ta,D]",
            ));
        }
        let vn = self.v_norm.forward_infer(ctx, video)?;
        let an = self.a_norm.forward_infer(ctx, audio)?;
        let dv = self.cross_attn(ctx, &vn, &an, &self.v2a_q, &self.v2a_k, &self.v2a_v, &self.v2a_o)?;
        let da = self.cross_attn(ctx, &an, &vn, &self.a2v_q, &self.a2v_k, &self.a2v_v, &self.a2v_o)?;
        Ok((add(ctx, video, &dv)?, add(ctx, audio, &da)?))
    }
}

impl Module for AudioVisualSyncBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.v_norm.param_refs());
        v.extend(self.a_norm.param_refs());
        v.extend(self.v2a_q.param_refs());
        v.extend(self.v2a_k.param_refs());
        v.extend(self.v2a_v.param_refs());
        v.extend(self.v2a_o.param_refs());
        v.extend(self.a2v_q.param_refs());
        v.extend(self.a2v_k.param_refs());
        v.extend(self.a2v_v.param_refs());
        v.extend(self.a2v_o.param_refs());
        v
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        v.extend(self.v_norm.param_muts());
        v.extend(self.a_norm.param_muts());
        v.extend(self.v2a_q.param_muts());
        v.extend(self.v2a_k.param_muts());
        v.extend(self.v2a_v.param_muts());
        v.extend(self.v2a_o.param_muts());
        v.extend(self.a2v_q.param_muts());
        v.extend(self.a2v_k.param_muts());
        v.extend(self.a2v_v.param_muts());
        v.extend(self.a2v_o.param_muts());
        v
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = Vec::new();
        v.extend(self.v_norm.named_parameters(&join_param_path(prefix, "v_norm")));
        v.extend(self.a_norm.named_parameters(&join_param_path(prefix, "a_norm")));
        v.extend(self.v2a_q.named_parameters(&join_param_path(prefix, "v2a_q")));
        v.extend(self.v2a_k.named_parameters(&join_param_path(prefix, "v2a_k")));
        v.extend(self.v2a_v.named_parameters(&join_param_path(prefix, "v2a_v")));
        v.extend(self.v2a_o.named_parameters(&join_param_path(prefix, "v2a_o")));
        v.extend(self.a2v_q.named_parameters(&join_param_path(prefix, "a2v_q")));
        v.extend(self.a2v_k.named_parameters(&join_param_path(prefix, "a2v_k")));
        v.extend(self.a2v_v.named_parameters(&join_param_path(prefix, "a2v_v")));
        v.extend(self.a2v_o.named_parameters(&join_param_path(prefix, "a2v_o")));
        v
    }
}

