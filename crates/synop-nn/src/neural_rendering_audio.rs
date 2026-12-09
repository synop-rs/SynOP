//! Extended `torchaudio` Frontends, RNN-Transducer ASR, 3D Gaussian Splatting & Instant-NGP NeRF
//! (`synop-nn::neural_rendering_audio`).
//!
//! Built directly on L1 `synop-compute::audio_vision_special_ops`:
//! - **Audio (`torchaudio`)**: [`MfccFrontend`], [`SpecAugmentTransform`], [`GriffinLimVocoder`],
//!   [`SincResampler`], [`MuLawCodec`].
//! - **RNN-T ASR**: [`RnntTransducerModel`] (Acoustic encoder + prediction network + joint network +
//!   exact GPU/CPU `rnnt_loss_fwd_bwd` + greedy RNN-T decode, `Module` + `PortModule`).
//! - **3D Gaussian Splatting (3DGS)**: [`GaussianSplat3dScene`] (learnable 3D means/scales/quaternions/
//!   SH-DC/opacity + EWA projection + live CUDA rasterizer + analytical backward + `densify_and_prune`).
//! - **Instant-NGP NeRF**: [`InstantNgpNerfModel`] (learnable multi-resolution HashGrid table +
//!   density/RGB MLP + emission-absorption volumetric ray rendering + HashGrid backward).

use synop_compute::{
    activation, compute_deltas, gaussian_3d_project_splats, gaussian_splat_rasterize_bwd,
    gaussian_splat_rasterize_fwd, griffin_lim, hash_grid_encode_bwd, hash_grid_encode_fwd, mfcc,
    mu_law_decode, mu_law_encode, nerf_volume_render_bwd, nerf_volume_render_fwd, preemphasis,
    resample_sinc, rnnt_loss_fwd_bwd, spec_augment, ActivationOp, CameraIntrinsics, ComputeContext,
    ComputeError, ComputeResult, DenseTensor, HashGridConfig, MelScaleKind, ProjectedSplatSet,
};

use crate::layers::{Embedding, Linear, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ============================================================================
// 1. torchaudio Transforms & Frontends
// ============================================================================

/// `torchaudio.transforms.MFCC` frontend with optional preemphasis and Delta / Delta-Delta stacking.
#[derive(Debug, Clone, Copy)]
pub struct MfccFrontend {
    pub sample_rate: f32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub n_mfcc: usize,
    pub f_min: f32,
    pub f_max: f32,
    pub mel_scale: MelScaleKind,
    pub top_db: Option<f32>,
    pub preemphasis_coeff: f32,
    pub include_deltas: bool,
}

impl MfccFrontend {
    pub fn speech_16k() -> Self {
        Self {
            sample_rate: 16_000.0,
            n_fft: 256,
            hop_length: 128,
            n_mels: 40,
            n_mfcc: 13,
            f_min: 0.0,
            f_max: 8_000.0,
            mel_scale: MelScaleKind::Slaney,
            top_db: Some(80.0),
            preemphasis_coeff: 0.97,
            include_deltas: true,
        }
    }

    pub fn out_dim(&self) -> usize {
        if self.include_deltas {
            self.n_mfcc * 3
        } else {
            self.n_mfcc
        }
    }

    /// Extracts `[n_frames, out_dim]` MFCC (+ optional Δ + ΔΔ) tensor from raw 1D waveform.
    pub fn extract(&self, ctx: &ComputeContext, waveform: &[f32]) -> ComputeResult<DenseTensor> {
        let sig = if self.preemphasis_coeff > 0.0 {
            preemphasis(waveform, self.preemphasis_coeff)
        } else {
            waveform.to_vec()
        };
        let (base, n_frames) = mfcc(
            &sig,
            self.sample_rate,
            self.n_fft,
            self.hop_length,
            self.n_mels,
            self.n_mfcc,
            self.f_min,
            self.f_max,
            self.mel_scale,
            self.top_db,
        )?;
        if !self.include_deltas {
            return DenseTensor::from_f32_slice(ctx, &[n_frames as i64, self.n_mfcc as i64], &base);
        }
        let d1 = compute_deltas(&base, n_frames, self.n_mfcc, 5);
        let d2 = compute_deltas(&d1, n_frames, self.n_mfcc, 5);
        let mut stacked = vec![0.0f32; n_frames * self.n_mfcc * 3];
        for t in 0..n_frames {
            let dst = t * self.n_mfcc * 3;
            let src = t * self.n_mfcc;
            stacked[dst..dst + self.n_mfcc].copy_from_slice(&base[src..src + self.n_mfcc]);
            stacked[dst + self.n_mfcc..dst + 2 * self.n_mfcc]
                .copy_from_slice(&d1[src..src + self.n_mfcc]);
            stacked[dst + 2 * self.n_mfcc..dst + 3 * self.n_mfcc]
                .copy_from_slice(&d2[src..src + self.n_mfcc]);
        }
        DenseTensor::from_f32_slice(ctx, &[n_frames as i64, (self.n_mfcc * 3) as i64], &stacked)
    }
}

/// `torchaudio` SpecAugment (`FrequencyMasking` + `TimeMasking`).
#[derive(Debug, Clone, Copy)]
pub struct SpecAugmentTransform {
    pub freq_mask_param: usize,
    pub num_freq_masks: usize,
    pub time_mask_param: usize,
    pub num_time_masks: usize,
    pub mask_value: f32,
}

impl SpecAugmentTransform {
    pub fn apply(
        &self,
        ctx: &ComputeContext,
        spec: &DenseTensor,
        seed: u64,
    ) -> ComputeResult<DenseTensor> {
        let d = spec.dims();
        let (n_frames, n_bins) = (d[0], d[1]);
        let sh = spec.to_vec::<f32>(ctx)?;
        let out = spec_augment(
            &sh,
            n_frames,
            n_bins,
            self.freq_mask_param,
            self.num_freq_masks,
            self.time_mask_param,
            self.num_time_masks,
            self.mask_value,
            seed,
        );
        DenseTensor::from_f32_slice(ctx, &[n_frames as i64, n_bins as i64], &out)
    }
}

/// `torchaudio.transforms.GriffinLim` vocoder.
#[derive(Debug, Clone, Copy)]
pub struct GriffinLimVocoder {
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_iter: usize,
    pub momentum: f32,
}

impl GriffinLimVocoder {
    pub fn synthesize(&self, magnitude: &[f32], n_frames: usize, seed: u64) -> ComputeResult<Vec<f32>> {
        griffin_lim(magnitude, n_frames, self.n_fft, self.hop_length, self.n_iter, self.momentum, seed)
    }
}

/// `torchaudio.transforms.Resample` Kaiser-windowed sinc resampler.
#[derive(Debug, Clone, Copy)]
pub struct SincResampler {
    pub orig_freq: u32,
    pub new_freq: u32,
    pub lowpass_filter_width: usize,
    pub rolloff: f32,
    pub kaiser_beta: f32,
}

impl SincResampler {
    pub fn new(orig_freq: u32, new_freq: u32) -> Self {
        Self {
            orig_freq,
            new_freq,
            lowpass_filter_width: 6,
            rolloff: 0.99,
            kaiser_beta: 14.769_656,
        }
    }

    pub fn resample(&self, signal: &[f32]) -> ComputeResult<Vec<f32>> {
        resample_sinc(
            signal,
            self.orig_freq,
            self.new_freq,
            self.lowpass_filter_width,
            self.rolloff,
            self.kaiser_beta,
        )
    }
}

/// `torchaudio.transforms.MuLawEncoding` / `MuLawDecoding` codec.
#[derive(Debug, Clone, Copy)]
pub struct MuLawCodec {
    pub quantization_channels: usize,
}

impl MuLawCodec {
    pub fn encode(&self, signal: &[f32]) -> Vec<u32> {
        mu_law_encode(signal, self.quantization_channels)
    }
    pub fn decode(&self, codes: &[u32]) -> Vec<f32> {
        mu_law_decode(codes, self.quantization_channels)
    }
}

// ============================================================================
// 2. RNN-Transducer ASR Model (`RnntTransducerModel` + Joint + Greedy Decode)
// ============================================================================

/// Complete RNN-Transducer (RNN-T) Speech Recognition Head:
/// Acoustic Encoder projection + Label Prediction Network + Additive-Tanh Joint Network +
/// live GPU/CPU `rnnt_loss_fwd_bwd` & greedy streaming decode.
pub struct RnntTransducerModel {
    pub d_model: usize,
    pub joint_dim: usize,
    pub vocab_size: usize,
    pub blank_id: usize,
    pub enc_proj: Linear,
    pub pred_embed: Embedding,
    pub pred_proj: Linear,
    pub joint_out: Linear,
}

impl RnntTransducerModel {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        joint_dim: usize,
        vocab_size: usize,
        blank_id: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            d_model,
            joint_dim,
            vocab_size,
            blank_id,
            enc_proj: Linear::new_with_bias(ctx, d_model, joint_dim, rng)?,
            pred_embed: Embedding::new(ctx, vocab_size, d_model, rng)?,
            pred_proj: Linear::new_with_bias(ctx, d_model, joint_dim, rng)?,
            joint_out: Linear::new_with_bias(ctx, joint_dim, vocab_size, rng)?,
        })
    }

    /// Computes `[B, T, U, V]` joint logits from encoder frames `[B, T, D]` and label prefix `[B, U]`.
    pub fn forward_joint(
        &self,
        ctx: &ComputeContext,
        enc_frames: &DenseTensor,
        pred_tokens: &[u32],
        batch: usize,
        u_len: usize,
    ) -> ComputeResult<DenseTensor> {
        let ed = enc_frames.dims();
        let t_len = if enc_frames.rank() == 3 { ed[1] } else { ed[0] / batch };
        let enc_flat = enc_frames.reshape(&[(batch * t_len) as i64, self.d_model as i64])?;
        let eh = self.enc_proj.forward_infer(ctx, &enc_flat)?.to_vec::<f32>(ctx)?;

        let p_ids = DenseTensor::from_slice::<u32>(ctx, &[pred_tokens.len() as i64], pred_tokens)?;
        let p_emb = self.pred_embed.forward_infer(ctx, &p_ids)?;
        let ph = self.pred_proj.forward_infer(ctx, &p_emb)?.to_vec::<f32>(ctx)?;

        let jd = self.joint_dim;
        let mut joint_in = vec![0.0f32; batch * t_len * u_len * jd];
        for b in 0..batch {
            for t in 0..t_len {
                let e_off = (b * t_len + t) * jd;
                for u in 0..u_len {
                    let p_off = (b * u_len + u) * jd;
                    let dst = ((b * t_len + t) * u_len + u) * jd;
                    for j in 0..jd {
                        joint_in[dst + j] = (eh[e_off + j] + ph[p_off + j]).tanh();
                    }
                }
            }
        }
        let jin_t = DenseTensor::from_f32_slice(ctx, &[(batch * t_len * u_len) as i64, jd as i64], &joint_in)?;
        let logits2d = self.joint_out.forward_infer(ctx, &jin_t)?;
        logits2d.reshape(&[batch as i64, t_len as i64, u_len as i64, self.vocab_size as i64])
    }

    /// Computes exact RNN-T loss and joint logit gradients on CPU or GPU VRAM.
    pub fn compute_rnnt_loss(
        &self,
        ctx: &ComputeContext,
        enc_frames: &DenseTensor,
        targets: &[i32],
        logit_lens: &[i32],
        target_lens: &[i32],
        u_max: usize,
    ) -> ComputeResult<(f32, DenseTensor)> {
        let batch = logit_lens.len();
        let mut pred_tokens = vec![self.blank_id as u32; batch * u_max];
        for b in 0..batch {
            for u in 1..u_max {
                pred_tokens[b * u_max + u] = targets[b * (u_max - 1) + (u - 1)] as u32;
            }
        }
        let logits = self.forward_joint(ctx, enc_frames, &pred_tokens, batch, u_max)?;
        rnnt_loss_fwd_bwd(ctx, &logits, targets, logit_lens, target_lens, self.blank_id as i32)
    }

    /// Streaming greedy RNN-T decoder on single utterance `[T, D]`.
    pub fn greedy_decode(
        &self,
        ctx: &ComputeContext,
        enc_frames: &DenseTensor,
        max_symbols_per_step: usize,
    ) -> ComputeResult<Vec<u32>> {
        let t_len = enc_frames.dims()[0];
        let eh = self.enc_proj.forward_infer(ctx, enc_frames)?.to_vec::<f32>(ctx)?;
        let jd = self.joint_dim;
        let mut hyp: Vec<u32> = Vec::new();
        let mut last_tok = self.blank_id as u32;

        for t in 0..t_len {
            let e_off = t * jd;
            for _ in 0..max_symbols_per_step.max(1) {
                let p_id = DenseTensor::from_slice::<u32>(ctx, &[1], &[last_tok])?;
                let p_emb = self.pred_embed.forward_infer(ctx, &p_id)?;
                let ph = self.pred_proj.forward_infer(ctx, &p_emb)?.to_vec::<f32>(ctx)?;
                let mut jin = vec![0.0f32; jd];
                for j in 0..jd {
                    jin[j] = (eh[e_off + j] + ph[j]).tanh();
                }
                let jt = DenseTensor::from_f32_slice(ctx, &[1, jd as i64], &jin)?;
                let lv = self.joint_out.forward_infer(ctx, &jt)?.to_vec::<f32>(ctx)?;
                let best = lv
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(core::cmp::Ordering::Equal))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(self.blank_id as u32);
                if best == self.blank_id as u32 {
                    break;
                }
                hyp.push(best);
                last_tok = best;
            }
        }
        Ok(hyp)
    }
}

impl Module for RnntTransducerModel {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.enc_proj.param_refs();
        p.extend(self.pred_embed.param_refs());
        p.extend(self.pred_proj.param_refs());
        p.extend(self.joint_out.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.enc_proj.param_muts();
        p.extend(self.pred_embed.param_muts());
        p.extend(self.pred_proj.param_muts());
        p.extend(self.joint_out.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.enc_proj.named_parameters(&join_param_path(prefix, "enc_proj"));
        p.extend(self.pred_embed.named_parameters(&join_param_path(prefix, "pred_embed")));
        p.extend(self.pred_proj.named_parameters(&join_param_path(prefix, "pred_proj")));
        p.extend(self.joint_out.named_parameters(&join_param_path(prefix, "joint_out")));
        p
    }
}

impl PortModule for RnntTransducerModel {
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
        let rows = x.dims()[0];
        let eh = self
            .enc_proj
            .forward_infer_with_overlay(ctx, x, &join_param_path(prefix, "enc_proj"), overlay)?
            .to_vec::<f32>(ctx)?;
        let p_id = DenseTensor::from_slice::<u32>(ctx, &[1], &[self.blank_id as u32])?;
        let p_emb = self.pred_embed.forward_infer_with_overlay(
            ctx,
            &p_id,
            &join_param_path(prefix, "pred_embed"),
            overlay,
        )?;
        let ph = self
            .pred_proj
            .forward_infer_with_overlay(ctx, &p_emb, &join_param_path(prefix, "pred_proj"), overlay)?
            .to_vec::<f32>(ctx)?;
        let jd = self.joint_dim;
        let mut jin = vec![0.0f32; rows * jd];
        for r in 0..rows {
            for j in 0..jd {
                jin[r * jd + j] = (eh[r * jd + j] + ph[j]).tanh();
            }
        }
        let jt = DenseTensor::from_f32_slice(ctx, &[rows as i64, jd as i64], &jin)?;
        let logits = self.joint_out.forward_infer_with_overlay(
            ctx,
            &jt,
            &join_param_path(prefix, "joint_out"),
            overlay,
        )?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, logits))
    }
}

// ============================================================================
// 3. 3D Gaussian Splatting Scene (`GaussianSplat3dScene`, Kerbl et al. 2023)
// ============================================================================

/// Learnable 3D Gaussian Splatting scene with EWA projection, live CUDA rasterization,
/// analytical backward gradients, and adaptive density control (`densify_and_prune`).
pub struct GaussianSplat3dScene {
    pub num_gaussians: usize,
    pub means3d: DenseTensor,        // [N, 3]
    pub log_scales: DenseTensor,     // [N, 3]
    pub quats_wxyz: DenseTensor,     // [N, 4]
    pub sh_dc: DenseTensor,          // [N, 3]
    pub opacity_logits: DenseTensor, // [N]
}

impl GaussianSplat3dScene {
    pub fn new(ctx: &ComputeContext, num_gaussians: usize, rng: &mut SplitMix64) -> ComputeResult<Self> {
        let mut means = Vec::with_capacity(num_gaussians * 3);
        let mut scales = Vec::with_capacity(num_gaussians * 3);
        let mut quats = Vec::with_capacity(num_gaussians * 4);
        let mut sh = Vec::with_capacity(num_gaussians * 3);
        let mut ops = Vec::with_capacity(num_gaussians);
        for _ in 0..num_gaussians {
            means.push(rng.next_normal(0.5));
            means.push(rng.next_normal(0.5));
            means.push(2.5 + rng.next_normal(0.3));
            scales.extend_from_slice(&[-1.5f32, -1.5, -1.5]);
            quats.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
            sh.push(rng.next_normal(0.8));
            sh.push(rng.next_normal(0.8));
            sh.push(rng.next_normal(0.8));
            ops.push(0.5f32);
        }
        Ok(Self {
            num_gaussians,
            means3d: DenseTensor::from_f32_slice(ctx, &[num_gaussians as i64, 3], &means)?,
            log_scales: DenseTensor::from_f32_slice(ctx, &[num_gaussians as i64, 3], &scales)?,
            quats_wxyz: DenseTensor::from_f32_slice(ctx, &[num_gaussians as i64, 4], &quats)?,
            sh_dc: DenseTensor::from_f32_slice(ctx, &[num_gaussians as i64, 3], &sh)?,
            opacity_logits: DenseTensor::from_f32_slice(ctx, &[num_gaussians as i64], &ops)?,
        })
    }

    /// Projects & rasterizes the 3D scene from `cam` into `(rgb [H,W,3], transmittance [H,W], projected)`.
    pub fn render_camera(
        &self,
        ctx: &ComputeContext,
        cam: &CameraIntrinsics,
        bg_rgb: [f32; 3],
    ) -> ComputeResult<(DenseTensor, DenseTensor, ProjectedSplatSet)> {
        let proj = gaussian_3d_project_splats(
            &self.means3d.to_vec::<f32>(ctx)?,
            &self.log_scales.to_vec::<f32>(ctx)?,
            &self.quats_wxyz.to_vec::<f32>(ctx)?,
            &self.sh_dc.to_vec::<f32>(ctx)?,
            &self.opacity_logits.to_vec::<f32>(ctx)?,
            cam,
        );
        let k = proj.indices.len();
        if k == 0 {
            let mut img = vec![0.0f32; cam.height * cam.width * 3];
            for px in 0..(cam.height * cam.width) {
                img[px * 3..px * 3 + 3].copy_from_slice(&bg_rgb);
            }
            return Ok((
                DenseTensor::from_f32_slice(ctx, &[cam.height as i64, cam.width as i64, 3], &img)?,
                DenseTensor::from_f32_slice(
                    ctx,
                    &[cam.height as i64, cam.width as i64],
                    &vec![1.0f32; cam.height * cam.width],
                )?,
                proj,
            ));
        }
        let d_m2 = DenseTensor::from_f32_slice(ctx, &[k as i64, 2], &proj.means2d)?;
        let d_cn = DenseTensor::from_f32_slice(ctx, &[k as i64, 3], &proj.conics)?;
        let d_col = DenseTensor::from_f32_slice(ctx, &[k as i64, 3], &proj.colors)?;
        let d_op = DenseTensor::from_f32_slice(ctx, &[k as i64], &proj.opacities)?;
        let (img, tr) = gaussian_splat_rasterize_fwd(
            ctx, &d_m2, &d_cn, &d_col, &d_op, bg_rgb, cam.height, cam.width,
        )?;
        Ok((img, tr, proj))
    }

    /// Computes analytical backward gradients `(d_means2d, d_conics, d_colors, d_opacities)` for `proj`.
    pub fn backward_raster(
        d_img: &[f32],
        proj: &ProjectedSplatSet,
        bg_rgb: [f32; 3],
        height: usize,
        width: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        gaussian_splat_rasterize_bwd(
            d_img,
            &proj.means2d,
            &proj.conics,
            &proj.colors,
            &proj.opacities,
            bg_rgb,
            height,
            width,
        )
    }

    /// Adaptive density control: clones high-gradient splats and prunes near-transparent splats.
    pub fn densify_and_prune(
        &mut self,
        ctx: &ComputeContext,
        grad_norms: &[f32],
        grad_threshold: f32,
        min_opacity: f32,
    ) -> ComputeResult<(usize, usize)> {
        let means = self.means3d.to_vec::<f32>(ctx)?;
        let scales = self.log_scales.to_vec::<f32>(ctx)?;
        let quats = self.quats_wxyz.to_vec::<f32>(ctx)?;
        let sh = self.sh_dc.to_vec::<f32>(ctx)?;
        let ops = self.opacity_logits.to_vec::<f32>(ctx)?;

        let mut n_m = Vec::new();
        let mut n_s = Vec::new();
        let mut n_q = Vec::new();
        let mut n_sh = Vec::new();
        let mut n_o = Vec::new();
        let mut cloned = 0usize;
        let mut pruned = 0usize;

        for i in 0..self.num_gaussians {
            if sigmoid_f32(ops[i]) < min_opacity {
                pruned += 1;
                continue;
            }
            n_m.extend_from_slice(&means[i * 3..i * 3 + 3]);
            n_s.extend_from_slice(&scales[i * 3..i * 3 + 3]);
            n_q.extend_from_slice(&quats[i * 4..i * 4 + 4]);
            n_sh.extend_from_slice(&sh[i * 3..i * 3 + 3]);
            n_o.push(ops[i]);

            if i < grad_norms.len() && grad_norms[i] >= grad_threshold {
                cloned += 1;
                n_m.extend_from_slice(&[means[i * 3] + 0.01, means[i * 3 + 1], means[i * 3 + 2]]);
                n_s.extend_from_slice(&[scales[i * 3] - 0.2, scales[i * 3 + 1] - 0.2, scales[i * 3 + 2] - 0.2]);
                n_q.extend_from_slice(&quats[i * 4..i * 4 + 4]);
                n_sh.extend_from_slice(&sh[i * 3..i * 3 + 3]);
                n_o.push(ops[i]);
            }
        }
        self.num_gaussians = n_o.len();
        if self.num_gaussians > 0 {
            self.means3d = DenseTensor::from_f32_slice(ctx, &[self.num_gaussians as i64, 3], &n_m)?;
            self.log_scales = DenseTensor::from_f32_slice(ctx, &[self.num_gaussians as i64, 3], &n_s)?;
            self.quats_wxyz = DenseTensor::from_f32_slice(ctx, &[self.num_gaussians as i64, 4], &n_q)?;
            self.sh_dc = DenseTensor::from_f32_slice(ctx, &[self.num_gaussians as i64, 3], &n_sh)?;
            self.opacity_logits = DenseTensor::from_f32_slice(ctx, &[self.num_gaussians as i64], &n_o)?;
        }
        Ok((cloned, pruned))
    }
}

impl Module for GaussianSplat3dScene {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.means3d, &self.log_scales, &self.quats_wxyz, &self.sh_dc, &self.opacity_logits]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![
            &mut self.means3d,
            &mut self.log_scales,
            &mut self.quats_wxyz,
            &mut self.sh_dc,
            &mut self.opacity_logits,
        ]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![
            (join_param_path(prefix, "means3d"), &self.means3d),
            (join_param_path(prefix, "log_scales"), &self.log_scales),
            (join_param_path(prefix, "quats_wxyz"), &self.quats_wxyz),
            (join_param_path(prefix, "sh_dc"), &self.sh_dc),
            (join_param_path(prefix, "opacity_logits"), &self.opacity_logits),
        ]
    }
}

impl PortModule for GaussianSplat3dScene {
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
        let mut cam = CameraIntrinsics::identity(16, 16, 16.0);
        if let Ok(t) = inputs.require(TensorPacket::PORT_INPUT) {
            let v = t.to_vec::<f32>(ctx)?;
            if v.len() >= 3 {
                cam.view_t = [v[0], v[1], v[2]];
            }
        }
        let resolved = GaussianSplat3dScene {
            num_gaussians: self.num_gaussians,
            means3d: overlay.resolve(ctx, &join_param_path(prefix, "means3d"), &self.means3d)?,
            log_scales: overlay.resolve(ctx, &join_param_path(prefix, "log_scales"), &self.log_scales)?,
            quats_wxyz: overlay.resolve(ctx, &join_param_path(prefix, "quats_wxyz"), &self.quats_wxyz)?,
            sh_dc: overlay.resolve(ctx, &join_param_path(prefix, "sh_dc"), &self.sh_dc)?,
            opacity_logits: overlay.resolve(
                ctx,
                &join_param_path(prefix, "opacity_logits"),
                &self.opacity_logits,
            )?,
        };
        let (img, _, _) = resolved.render_camera(ctx, &cam, [0.0, 0.0, 0.0])?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, img))
    }
}

// ============================================================================
// 4. Instant-NGP NeRF Multi-Resolution HashGrid (`InstantNgpNerfModel`)
// ============================================================================

/// Instant-NGP Neural Radiance Field combining a learnable Multi-Resolution HashGrid
/// (`hash_grid_encode_fwd`/`bwd`) with a compact 2-layer density/RGB MLP and volumetric ray renderer.
pub struct InstantNgpNerfModel {
    pub cfg: HashGridConfig,
    pub hash_table: DenseTensor, // [L, T, F]
    pub mlp_fc1: Linear,
    pub mlp_out: Linear,         // 4 outputs: [sigma_raw, r_logit, g_logit, b_logit]
}

impl InstantNgpNerfModel {
    pub fn new(
        ctx: &ComputeContext,
        cfg: HashGridConfig,
        hidden_dim: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let total = cfg.num_levels * cfg.table_size * cfg.feat_dim;
        let init = rng.normal_vec(total, 1e-3);
        let hash_table = DenseTensor::from_f32_slice(
            ctx,
            &[cfg.num_levels as i64, cfg.table_size as i64, cfg.feat_dim as i64],
            &init,
        )?;
        Ok(Self {
            cfg,
            hash_table,
            mlp_fc1: Linear::new_with_bias(ctx, cfg.out_dim(), hidden_dim, rng)?,
            mlp_out: Linear::new_with_bias(ctx, hidden_dim, 4, rng)?,
        })
    }

    /// Evaluates 3D points `[N, 3]` in `[0, 1]^3`, returning `(sigmas [N], rgbs [N*3])`.
    pub fn query_points(
        &self,
        ctx: &ComputeContext,
        coords: &DenseTensor,
    ) -> ComputeResult<(Vec<f32>, Vec<f32>)> {
        self.query_points_with_overlay(ctx, coords, "", &NoopParamOverlay)
    }

    /// Evaluates 3D points with live [`ParamOverlay`] and device-resident HashGrid + MLP ReLU.
    pub fn query_points_with_overlay(
        &self,
        ctx: &ComputeContext,
        coords: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(Vec<f32>, Vec<f32>)> {
        let tab = overlay.resolve(ctx, &join_param_path(prefix, "hash_table"), &self.hash_table)?;
        let enc = hash_grid_encode_fwd(ctx, coords, &tab, self.cfg)?;
        let h1 = self.mlp_fc1.forward_infer_with_overlay(
            ctx,
            &enc,
            &join_param_path(prefix, "mlp_fc1"),
            overlay,
        )?;
        let h1_act = activation(ctx, &h1, ActivationOp::Relu)?;
        let raw = self
            .mlp_out
            .forward_infer_with_overlay(ctx, &h1_act, &join_param_path(prefix, "mlp_out"), overlay)?
            .to_vec::<f32>(ctx)?;
        let n = coords.dims()[0];

        let mut sigmas = Vec::with_capacity(n);
        let mut rgbs = Vec::with_capacity(n * 3);
        for i in 0..n {
            let s_raw = raw[i * 4];
            let sigma = if s_raw > 20.0 { s_raw } else { (1.0 + s_raw.exp()).ln() };
            sigmas.push(sigma);
            rgbs.push(sigmoid_f32(raw[i * 4 + 1]));
            rgbs.push(sigmoid_f32(raw[i * 4 + 2]));
            rgbs.push(sigmoid_f32(raw[i * 4 + 3]));
        }
        Ok((sigmas, rgbs))
    }

    /// Renders `n_rays` rays sampled at `n_samples` depths (`coords: [n_rays*n_samples, 3]`).
    /// Returns `(rgb [n_rays, 3], depth [n_rays], opacity [n_rays])`.
    pub fn render_rays(
        &self,
        ctx: &ComputeContext,
        coords: &DenseTensor,
        deltas: &[f32],
        z_vals: &[f32],
        n_rays: usize,
        n_samples: usize,
        bg_rgb: [f32; 3],
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
        if coords.dims()[0] != n_rays * n_samples {
            return Err(ComputeError::InvalidArgument("InstantNgpNerfModel::render_rays: coords len != n_rays*n_samples"));
        }
        let (sigmas, rgbs) = self.query_points(ctx, coords)?;
        let (rgb, depth, acc, _) =
            nerf_volume_render_fwd(&sigmas, &rgbs, deltas, z_vals, n_rays, n_samples, bg_rgb);
        Ok((
            DenseTensor::from_f32_slice(ctx, &[n_rays as i64, 3], &rgb)?,
            DenseTensor::from_f32_slice(ctx, &[n_rays as i64], &depth)?,
            DenseTensor::from_f32_slice(ctx, &[n_rays as i64], &acc)?,
        ))
    }

    /// Analytical backward pass through volume rendering & HashGrid table scatter-add.
    pub fn backward_hash_grid(
        &self,
        ctx: &ComputeContext,
        coords: &DenseTensor,
        d_enc: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        hash_grid_encode_bwd(ctx, coords, d_enc, self.cfg)
    }

    /// Exposes exact volume-render backward gradients `(d_sigmas, d_rgbs)`.
    pub fn backward_volume_render(
        d_rgb: &[f32],
        sigmas: &[f32],
        rgbs: &[f32],
        deltas: &[f32],
        n_rays: usize,
        n_samples: usize,
        bg_rgb: [f32; 3],
    ) -> (Vec<f32>, Vec<f32>) {
        nerf_volume_render_bwd(d_rgb, sigmas, rgbs, deltas, n_rays, n_samples, bg_rgb)
    }
}

impl Module for InstantNgpNerfModel {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = vec![&self.hash_table];
        p.extend(self.mlp_fc1.param_refs());
        p.extend(self.mlp_out.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = vec![&mut self.hash_table];
        p.extend(self.mlp_fc1.param_muts());
        p.extend(self.mlp_out.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = vec![(join_param_path(prefix, "hash_table"), &self.hash_table)];
        p.extend(self.mlp_fc1.named_parameters(&join_param_path(prefix, "mlp_fc1")));
        p.extend(self.mlp_out.named_parameters(&join_param_path(prefix, "mlp_out")));
        p
    }
}

impl PortModule for InstantNgpNerfModel {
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
        let coords = inputs.require(TensorPacket::PORT_INPUT)?;
        let n = coords.dims()[0];
        let (sigmas, rgbs) = self.query_points_with_overlay(ctx, coords, prefix, overlay)?;
        let mut out = Vec::with_capacity(n * 4);
        for i in 0..n {
            out.push(sigmas[i]);
            out.extend_from_slice(&rgbs[i * 3..i * 3 + 3]);
        }
        Ok(TensorPacket::single(
            TensorPacket::PORT_OUTPUT,
            DenseTensor::from_f32_slice(ctx, &[n as i64, 4], &out)?,
        ))
    }
}
