//! Multimodal Image / Video / Audio Generative Primitives.
//!
//! Pure-Rust `#![forbid(unsafe_code)]` implementations of:
//! - [`SinusoidalTimestepEmbed`], [`cfg_combine`], [`multi_cfg_combine`]: Diffusion/Flow timestep
//!   conditioning & Classifier-Free Guidance (single- and multi-condition).
//! - [`MMDiTBlock`] (`SD3` / `Flux` / `Sora` / `Veo` / Audio-Video DiT): Dual-stream joint
//!   multimodal attention with independent AdaLN-Zero modulations, per-stream QKV + QK-RMSNorm,
//!   concatenated joint attention, and separate SwiGLU FFNs.
//! - [`CausalConv3d`] & [`ConvTranspose3d`]: Temporal-causal 3D convolution (for Wan-VAE /
//!   CogVideoX / Sora 3D Causal Video VAEs) and 3D transposed convolution for volumetric decoding.
//! - [`PatchEmbed3d`] & [`Unpatchify3d`]: 3D spatio-temporal tubelet patchify/unpatchify with
//!   `(t, h, w)` grid coordinate emission for `MultiAxisRope` (`3D M-RoPE`).
//! - [`ConvTranspose1d`] & [`SnakeActivation`]: Neural audio codec / vocoder decoder primitives
//!   (`HiFi-GAN` / `EnCodec` / `BigVGAN` / `DAC`).
//! - [`AudioVisualSyncBlock`]: Bidirectional cross-modal temporal alignment between video frames
//!   and audio latent sequences.

mod mmdit;
mod video3d;
mod audio_av;

pub use mmdit::{MMDiTBlock, MMDiTConfig, SinusoidalTimestepEmbed, cfg_combine, multi_cfg_combine};
pub use video3d::{CausalConv3d, ConvTranspose3d, PatchEmbed3d, Unpatchify3d};
pub use audio_av::{AudioVisualSyncBlock, ConvTranspose1d, SnakeActivation};

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use synop_compute::{ComputeContext, DenseTensor};
    use crate::layers::SplitMix64;

    #[test]
    fn mmdit_identity_at_init_and_joint_cross_modal_flow() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let mut rng = SplitMix64::new(2026);
        let mut blk = MMDiTBlock::new(
            &ctx,
            MMDiTConfig {
                d_model: 8,
                d_cond: 8,
                n_heads: 2,
                d_ff: 16,
                qk_norm: true,
                norm_eps: 1e-6,
            },
            &mut rng,
        )
        .unwrap();

        let a_data: Vec<f32> = (0..1 * 4 * 8).map(|i| ((i as f32) * 0.19).sin()).collect();
        let b_data: Vec<f32> = (0..1 * 3 * 8).map(|i| ((i as f32) * 0.23).cos()).collect();
        let a = DenseTensor::from_slice(&ctx, &[1, 4, 8], &a_data).unwrap();
        let b = DenseTensor::from_slice(&ctx, &[1, 3, 8], &b_data).unwrap();
        let t_emb = SinusoidalTimestepEmbed::new(&ctx, 8, 8, &mut rng).unwrap();
        let cond = t_emb.forward(&ctx, &[0.5]).unwrap();

        // AdaLN-Zero: at init, block must be exact identity
        let (oa0, ob0) = blk.forward(&ctx, &a, &b, &cond).unwrap();
        let diff_a = oa0
            .to_f32_vec(&ctx)
            .unwrap()
            .iter()
            .zip(a_data.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_a < 1e-6, "MMDiT AdaLN-Zero init not identity: {diff_a}");
        assert_eq!(&ob0.dims()[..3], &[1, 3, 8]);

        // Activate AdaLN gates and verify Stream B affects Stream A (joint attention)
        blk.ada_a.bias = Some(DenseTensor::from_slice(&ctx, &[48], &vec![0.5f32; 48]).unwrap());
        let (oa1, _) = blk.forward(&ctx, &a, &b, &cond).unwrap();
        let b_alt = DenseTensor::from_slice(&ctx, &[1, 3, 8], &vec![2.0f32; 24]).unwrap();
        let (oa2, _) = blk.forward(&ctx, &a, &b_alt, &cond).unwrap();
        let cross_diff = oa1
            .to_f32_vec(&ctx)
            .unwrap()
            .iter()
            .zip(oa2.to_f32_vec(&ctx).unwrap().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(cross_diff > 1e-4, "MMDiT Stream B did not influence Stream A");

        // CFG combine sanity
        let cfg_out = cfg_combine(&ctx, &oa1, &oa2, 7.5).unwrap();
        assert_eq!(&cfg_out.dims()[..3], &[1, 4, 8]);
    }

    #[test]
    fn causal_conv3d_has_zero_future_leakage_and_3d_patch_roundtrip() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let mut rng = SplitMix64::new(303);
        let cconv = CausalConv3d::new(&ctx, 2, 3, [3, 3, 3], [1, 1, 1], [1, 1], true, &mut rng)
            .unwrap();

        let v1: Vec<f32> = (0..1 * 2 * 4 * 4 * 4).map(|i| ((i as f32) * 0.07).sin()).collect();
        let mut v2 = v1.clone();
        // Perturb ONLY the last temporal frame (t = 3)
        for ci in 0..2 {
            for hi in 0..4 {
                for wi in 0..4 {
                    let idx = ((((0 * 2 + ci) * 4 + 3) * 4 + hi) * 4) + wi;
                    v2[idx] += 50.0;
                }
            }
        }
        let x1 = DenseTensor::from_slice(&ctx, &[1, 2, 4, 4, 4], &v1).unwrap();
        let x2 = DenseTensor::from_slice(&ctx, &[1, 2, 4, 4, 4], &v2).unwrap();
        let y1 = cconv.forward(&ctx, &x1).unwrap().to_f32_vec(&ctx).unwrap();
        let y2 = cconv.forward(&ctx, &x2).unwrap().to_f32_vec(&ctx).unwrap();

        // Output frames t = 0, 1, 2 MUST be bit-for-bit identical (zero future leakage!)
        for co in 0..3 {
            for ti in 0..3 {
                for hi in 0..4 {
                    for wi in 0..4 {
                        let idx = ((((0 * 3 + co) * 4 + ti) * 4 + hi) * 4) + wi;
                        assert!(
                            (y1[idx] - y2[idx]).abs() < 1e-6,
                            "CausalConv3d leaked future frame t=3 into t={ti}"
                        );
                    }
                }
            }
        }

        // ConvTranspose3d + PatchEmbed3d + Unpatchify3d shapes
        let ct3 = ConvTranspose3d::new(&ctx, 2, 3, [2, 2, 2], [2, 2, 2], [0, 0, 0], [0, 0, 0], true, &mut rng).unwrap();
        let up = ct3.forward(&ctx, &x1).unwrap();
        assert_eq!(&up.dims()[..5], &[1, 3, 8, 8, 8]);

        let pe3 = PatchEmbed3d::new(&ctx, 2, 16, [2, 2, 2], &mut rng).unwrap();
        let (toks, coords) = pe3.forward(&ctx, &x1).unwrap();
        assert_eq!(&toks.dims()[..3], &[1, 8, 16]);
        assert_eq!(coords.len(), 8);
        let unp = Unpatchify3d::new(&ctx, 16, 2, [2, 2, 2], &mut rng).unwrap();
        let rec = unp.forward(&ctx, &toks, [2, 2, 2]).unwrap();
        assert_eq!(&rec.dims()[..5], &[1, 2, 4, 4, 4]);
    }

    #[test]
    fn audio_decoder_and_audiovisual_sync_shapes_and_finite() {
        let ctx = ComputeContext::cpu(1).unwrap();
        let mut rng = SplitMix64::new(404);

        let ct1 = ConvTranspose1d::new(&ctx, 4, 2, 4, 2, 1, 0, true, &mut rng).unwrap();
        let snake = SnakeActivation::new(&ctx, 2).unwrap();
        let a_in = DenseTensor::from_slice(&ctx, &[1, 4, 8], &vec![0.25f32; 32]).unwrap();
        let up = ct1.forward(&ctx, &a_in).unwrap();
        assert_eq!(&up.dims()[..3], &[1, 2, 16]);
        let act = snake.forward(&ctx, &up).unwrap();
        assert_eq!(&act.dims()[..3], &[1, 2, 16]);
        assert!(act.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));

        let sync = AudioVisualSyncBlock::new(&ctx, 8, 2, 0.25, &mut rng).unwrap();
        let vid = DenseTensor::from_slice(&ctx, &[1, 4, 8], &vec![0.2f32; 32]).unwrap();
        let aud = DenseTensor::from_slice(&ctx, &[1, 10, 8], &vec![-0.1f32; 80]).unwrap();
        let (v_out, a_out) = sync.forward(&ctx, &vid, &aud).unwrap();
        assert_eq!(&v_out.dims()[..3], &[1, 4, 8]);
        assert_eq!(&a_out.dims()[..3], &[1, 10, 8]);
        assert!(v_out.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));
        assert!(a_out.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));
    }
}
