//! Comprehensive CPU + Live CUDA (SM120 RTX 5080) Verification Suite for:
//! 1. SNN AELIF (AdEx) forward/BPTT/CUDA kernel
//! 2. `torchaudio` transforms (Slaney/HTK Mel, dB, DCT-II, MFCC+Δ+ΔΔ, GriffinLim, SincResample, MuLaw, SpecAugment) + RNN-T Loss (exact gradcheck + CUDA kernel)
//! 3. `torchvision` & `timm` ops (RoIAlign2D CUDA, GridSample2D CUDA, NMS, GIoU, Swin Windows) & blocks (SE, MBConv, ConvNeXt, Swin, PatchEmbed+ViT, FPN, Mixup/CutMix)
//! 4. 3D Gaussian Splatting (EWA projection, CUDA rasterizer, analytical backward gradcheck, densify/prune) & Instant-NGP NeRF (CUDA HashGrid, HashGrid backward, Volume Render gradcheck)
//! 5. L4 Built-in Architecture Recipes 27..31 (total 31 recipes).

use std::sync::Arc;

use synop_3d::{GaussianSplat3dScene, InstantNgpNerfModel};
use synop_audio::{
    GriffinLimVocoder, MfccFrontend, MuLawCodec, RnntTransducerModel, SincResampler,
    SpecAugmentTransform,
};
use synop_compute::{
    aelif_step, aelif_step_bwd, amplitude_to_db, box_iou_matrix, cyclic_shift_2d, dct_ii_matrix,
    gaussian_splat_rasterize_bwd, gaussian_splat_rasterize_fwd, giou_loss_boxes, grid_sample_2d,
    hash_grid_encode_fwd, mel_filterbank_ex, nerf_volume_render_bwd,
    nerf_volume_render_fwd, nms_2d, rnnt_loss_fwd_bwd, roi_align_2d, stft, window_partition_2d,
    window_reverse_2d, AelifParams, CameraIntrinsics, ComputeContext, DbScaleKind, DenseTensor,
    GridPaddingMode, HashGridConfig, MelScaleKind, SurrogateGradKind, WindowKind,
};
use synop_model::{ArchitectureRegistry, HfConfig, NetRole};
use synop_nn::{AelifNeuron, AelifSpikingBlock, SplitMix64, TensorPacket};
use synop_vision::{
    ConvNeXtBlock, FeaturePyramidNetwork, MbConvBlock, PatchEmbed2d, SqueezeExcite2d,
    SwinTransformerBlock, VisionTransforms, VitVisionBlock,
};

fn try_gpu_ctx() -> Option<Arc<ComputeContext>> {
    let dev = synop_hal::CudaDevice::open_device(0).ok()?;
    Some(ComputeContext::cuda(dev, 4 * 1024 * 1024).expect("ComputeContext::cuda"))
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

// ============================================================================
// 1. SNN AELIF (AdEx) — Biological Adaptation, Coupled BPTT & Live CUDA Parity
// ============================================================================

#[test]
fn test_aelif_adex_snn_cpu_bptt_and_live_gpu() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let params = AelifParams::adapting();
    let neuron = AelifNeuron::adapting(&cpu, 8).unwrap();

    // Unroll 20 steps under constant supra-threshold drive -> spikes & adaptation current w > 0
    let mut seq = Vec::new();
    for _ in 0..20 {
        seq.push(DenseTensor::from_f32_slice(&cpu, &[2, 8], &vec![1.6f32; 16]).unwrap());
    }
    let (spikes, _vf, wf, v_prevs, v_pres) = neuron.forward_sequence(&cpu, &seq).unwrap();
    let total_spikes: f32 = spikes
        .iter()
        .map(|s| s.to_vec::<f32>(&cpu).unwrap().iter().sum::<f32>())
        .sum();
    assert!(total_spikes > 16.0, "AELIF must spike under strong constant drive");
    let w_end = wf.to_vec::<f32>(&cpu).unwrap();
    assert!(w_end.iter().all(|&w| w > 0.1), "AELIF adaptation w must accumulate after spikes");

    // BPTT coupled 2D (V, w) backward produces finite non-zero gradients
    let d_spikes: Vec<DenseTensor> = (0..20)
        .map(|_| DenseTensor::from_f32_slice(&cpu, &[2, 8], &vec![0.1f32; 16]).unwrap())
        .collect();
    let d_in = neuron.backward_sequence(&cpu, &d_spikes, &v_prevs, &v_pres).unwrap();
    assert_eq!(d_in.len(), 20);
    let g_sum: f32 = d_in.iter().map(|g| g.to_vec::<f32>(&cpu).unwrap().iter().map(|x| x.abs()).sum::<f32>()).sum();
    assert!(g_sum.is_finite() && g_sum > 0.0);

    // Subthreshold analytical Jacobian check via finite difference on v_next & w_next
    // (Using compact-support Triangular(alpha=4.0) isolates exact ODE Jacobian cleanly away from v_peak=1.2)
    let curr = DenseTensor::from_f32_slice(&cpu, &[4], &[0.3, 0.4, 0.5, 0.2]).unwrap();
    let vp = DenseTensor::from_f32_slice(&cpu, &[4], &[0.1, 0.3, 0.5, 0.2]).unwrap();
    let wp = DenseTensor::from_f32_slice(&cpu, &[4], &[0.05, 0.1, 0.02, 0.08]).unwrap();
    let (_, _, _, vpre) = aelif_step(&cpu, &curr, &vp, &wp, params).unwrap();
    let ds = DenseTensor::zeros_f32(&cpu, &[4]).unwrap();
    let dvn = DenseTensor::from_f32_slice(&cpu, &[4], &[1.0; 4]).unwrap();
    let dwn = DenseTensor::from_f32_slice(&cpu, &[4], &[0.5; 4]).unwrap();
    let (dc, dv, dw) = aelif_step_bwd(&cpu, &ds, &dvn, &dwn, &vp, &vpre, params, SurrogateGradKind::Triangular, 4.0).unwrap();

    let eps = 1e-4f32;
    let vp_p = DenseTensor::from_f32_slice(&cpu, &[4], &[0.1 + eps, 0.3 + eps, 0.5 + eps, 0.2 + eps]).unwrap();
    let vp_m = DenseTensor::from_f32_slice(&cpu, &[4], &[0.1 - eps, 0.3 - eps, 0.5 - eps, 0.2 - eps]).unwrap();
    let (_, vn_p, wn_p, _) = aelif_step(&cpu, &curr, &vp_p, &wp, params).unwrap();
    let (_, vn_m, wn_m, _) = aelif_step(&cpu, &curr, &vp_m, &wp, params).unwrap();
    let fd_dv: Vec<f32> = vn_p.to_vec::<f32>(&cpu).unwrap().iter()
        .zip(vn_m.to_vec::<f32>(&cpu).unwrap().iter())
        .zip(wn_p.to_vec::<f32>(&cpu).unwrap().iter().zip(wn_m.to_vec::<f32>(&cpu).unwrap().iter()))
        .map(|((a, b), (c, d))| ((a - b) + 0.5 * (c - d)) / (2.0 * eps))
        .collect();
    assert!(max_diff(&dv.to_vec::<f32>(&cpu).unwrap(), &fd_dv) < 1e-3, "AELIF subthreshold Jacobian mismatch");
    assert!(dc.to_vec::<f32>(&cpu).unwrap().iter().all(|&x| (x - params.dt / params.c_mem).abs() < 1e-5));
    assert!(dw.to_vec::<f32>(&cpu).unwrap().iter().all(|x| x.is_finite()));

    // AelifSpikingBlock forward + bursting/tonic presets
    let mut rng = SplitMix64::new(42);
    let blk = AelifSpikingBlock::new(&cpu, 8, 6, AelifParams::bursting(), &mut rng).unwrap();
    let x_blk = DenseTensor::from_f32_slice(&cpu, &[3, 8], &vec![0.7f32; 24]).unwrap();
    let y_blk = blk.forward_infer(&cpu, &x_blk).unwrap();
    assert_eq!(y_blk.dims()[..2], [3, 8]);
    let _tonic = AelifNeuron::tonic(&cpu, 4).unwrap();

    // Live CUDA NVRTC parity check
    if let Some(gpu) = try_gpu_ctx() {
        let cur_v: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.23).sin() * 1.5 + 0.8).collect();
        let vp_v: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).cos() * 0.6 + 0.4).collect();
        let wp_v: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.07).abs() * 0.1).collect();
        let (sc, vnc, wnc, vpc) = aelif_step(
            &cpu,
            &DenseTensor::from_f32_slice(&cpu, &[128], &cur_v).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[128], &vp_v).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[128], &wp_v).unwrap(),
            params,
        ).unwrap();
        let (sg, vng, wng, vpg) = aelif_step(
            &gpu,
            &DenseTensor::from_f32_slice(&gpu, &[128], &cur_v).unwrap(),
            &DenseTensor::from_f32_slice(&gpu, &[128], &vp_v).unwrap(),
            &DenseTensor::from_f32_slice(&gpu, &[128], &wp_v).unwrap(),
            params,
        ).unwrap();
        let e_s = max_diff(&sc.to_vec::<f32>(&cpu).unwrap(), &sg.to_vec::<f32>(&gpu).unwrap());
        let e_v = max_diff(&vnc.to_vec::<f32>(&cpu).unwrap(), &vng.to_vec::<f32>(&gpu).unwrap());
        let e_w = max_diff(&wnc.to_vec::<f32>(&cpu).unwrap(), &wng.to_vec::<f32>(&gpu).unwrap());
        let e_vp = max_diff(&vpc.to_vec::<f32>(&cpu).unwrap(), &vpg.to_vec::<f32>(&gpu).unwrap());
        assert!(e_s == 0.0 && e_v < 1e-5 && e_w < 1e-5 && e_vp < 1e-5);
        println!("[AELIF AdEx Live GPU] s_err={e_s:e} | v_err={e_v:e} | w_err={e_w:e} | vpre_err={e_vp:e} OK");
    }
}

// ============================================================================
// 2. torchaudio Ops + RNN-T Loss (Finite-Diff Gradcheck + Live CUDA Kernel)
// ============================================================================

#[test]
fn test_torchaudio_ops_and_rnnt_loss_gradcheck_and_live_gpu() {
    let cpu = ComputeContext::cpu(2).unwrap();

    // 1. Slaney vs HTK Mel filterbank + DCT-II orthonormality
    let fb_slaney = mel_filterbank_ex(16_000.0, 256, 40, 0.0, 8_000.0, MelScaleKind::Slaney, true);
    let fb_htk = mel_filterbank_ex(16_000.0, 256, 40, 0.0, 8_000.0, MelScaleKind::Htk, false);
    assert_eq!(fb_slaney.len(), 40 * 129);
    assert_eq!(fb_htk.len(), 40 * 129);
    let dct = dct_ii_matrix(16, 16);
    for i in 0..16 {
        for j in 0..16 {
            let dot: f32 = (0..16).map(|k| dct[i * 16 + k] * dct[j * 16 + k]).sum();
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((dot - target).abs() < 1e-5, "DCT-II must be orthonormal");
        }
    }

    // 2. AmplitudeToDB + MFCC + Delta + Delta-Delta + SpecAugment
    let wav: Vec<f32> = (0..1024)
        .map(|i| (2.0 * core::f32::consts::PI * 440.0 * (i as f32) / 16_000.0).sin() * 0.6)
        .collect();
    let db = amplitude_to_db(&[1e-6, 1.0, 100.0], DbScaleKind::Power, 1e-10, Some(40.0));
    assert!((db[2] - 20.0).abs() < 1e-4 && (db[0] - (db[2] - 40.0)).abs() < 1e-4);

    let mfcc_fe = MfccFrontend::speech_16k();
    let mfcc_t = mfcc_fe.extract(&cpu, &wav).unwrap();
    assert_eq!(mfcc_t.dims()[1], 39);
    let spec_aug = SpecAugmentTransform {
        freq_mask_param: 6,
        num_freq_masks: 2,
        time_mask_param: 2,
        num_time_masks: 1,
        mask_value: 0.0,
    };
    let aug_t = spec_aug.apply(&cpu, &mfcc_t, 1234).unwrap();
    assert_eq!(aug_t.dims()[..2], mfcc_t.dims()[..2]);

    // 3. Griffin-Lim vocoder reconstruction + SincResampler + MuLawCodec roundtrip
    let (nf, nb, cspec) = stft(&wav, 128, 32, WindowKind::Hann).unwrap();
    let mags: Vec<f32> = cspec.iter().map(|c| (c.re * c.re + c.im * c.im).sqrt() as f32).collect();
    let gl = GriffinLimVocoder { n_fft: 128, hop_length: 32, n_iter: 12, momentum: 0.99 };
    let rebuilt = gl.synthesize(&mags, nf, 99).unwrap();
    let (_, _, rspec) = stft(&rebuilt, 128, 32, WindowKind::Hann).unwrap();
    let rmags: Vec<f32> = rspec.iter().take(nf * nb).map(|c| (c.re * c.re + c.im * c.im).sqrt() as f32).collect();
    let mag_err: f32 = mags.iter().zip(rmags.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / (mags.len() as f32);
    assert!(mag_err < 1.5, "Griffin-Lim spectral consistency failed: {mag_err}");

    let down = SincResampler::new(16_000, 8_000).resample(&wav).unwrap();
    assert_eq!(down.len(), 512);
    let mulaw = MuLawCodec { quantization_channels: 256 };
    let codes = mulaw.encode(&wav);
    let dec = mulaw.decode(&codes);
    assert!(max_diff(&wav, &dec) < 0.03, "MuLaw 256-level roundtrip error too high");

    // 4. RNN-T Loss Exact Analytical Finite-Difference Gradient Check
    let (b, t_max, u_max, vocab) = (2usize, 4usize, 3usize, 5usize);
    let logits_v: Vec<f32> = (0..(b * t_max * u_max * vocab))
        .map(|i| (((i * 19 + 7) % 53) as f32 / 53.0 - 0.5) * 1.4)
        .collect();
    let targets = vec![1i32, 2, 3, 4]; // [B=2, U-1=2]
    let tlens = vec![4i32, 3];
    let ulens = vec![2i32, 2];
    let logits_t = DenseTensor::from_f32_slice(&cpu, &[b as i64, t_max as i64, u_max as i64, vocab as i64], &logits_v).unwrap();
    let (loss_cpu, grad_cpu_t) = rnnt_loss_fwd_bwd(&cpu, &logits_t, &targets, &tlens, &ulens, 0).unwrap();
    assert!(loss_cpu.is_finite() && loss_cpu > 0.0);
    let grad_cpu = grad_cpu_t.to_vec::<f32>(&cpu).unwrap();

    // Central finite difference check on every element!
    let eps = 1e-3f32;
    let mut max_fd_err = 0.0f32;
    for idx in 0..logits_v.len() {
        let mut lp = logits_v.clone();
        let mut lm = logits_v.clone();
        lp[idx] += eps;
        lm[idx] -= eps;
        let (l_p, _) = rnnt_loss_fwd_bwd(
            &cpu,
            &DenseTensor::from_f32_slice(&cpu, &[b as i64, t_max as i64, u_max as i64, vocab as i64], &lp).unwrap(),
            &targets, &tlens, &ulens, 0,
        ).unwrap();
        let (l_m, _) = rnnt_loss_fwd_bwd(
            &cpu,
            &DenseTensor::from_f32_slice(&cpu, &[b as i64, t_max as i64, u_max as i64, vocab as i64], &lm).unwrap(),
            &targets, &tlens, &ulens, 0,
        ).unwrap();
        let fd = (l_p - l_m) / (2.0 * eps);
        max_fd_err = max_fd_err.max((grad_cpu[idx] - fd).abs());
    }
    assert!(max_fd_err < 2e-3, "RNN-T analytical grad vs finite-diff mismatch: {max_fd_err}");

    // RnntTransducerModel end-to-end loss + greedy decode
    let mut rng = SplitMix64::new(77);
    let rnnt = RnntTransducerModel::new(&cpu, 16, 12, 8, 0, &mut rng).unwrap();
    let enc = DenseTensor::from_f32_slice(&cpu, &[1, 5, 16], &vec![0.25f32; 80]).unwrap();
    let (m_loss, _) = rnnt.compute_rnnt_loss(&cpu, &enc, &[1, 2], &[5], &[2], 3).unwrap();
    assert!(m_loss.is_finite() && m_loss > 0.0);
    let hyp = rnnt.greedy_decode(&cpu, &enc.reshape(&[5, 16]).unwrap(), 3).unwrap();
    assert!(hyp.len() <= 15);

    // Live CUDA NVRTC RNN-T parity check
    if let Some(gpu) = try_gpu_ctx() {
        let logits_g = DenseTensor::from_f32_slice(&gpu, &[b as i64, t_max as i64, u_max as i64, vocab as i64], &logits_v).unwrap();
        let (loss_gpu, grad_gpu_t) = rnnt_loss_fwd_bwd(&gpu, &logits_g, &targets, &tlens, &ulens, 0).unwrap();
        let loss_err = (loss_cpu - loss_gpu).abs();
        let grad_err = max_diff(&grad_cpu, &grad_gpu_t.to_vec::<f32>(&gpu).unwrap());
        assert!(loss_err < 1e-5 && grad_err < 1e-5, "RNN-T GPU mismatch: loss={loss_err}, grad={grad_err}");
        println!("[torchaudio + RNN-T Live GPU] fd_grad_err={max_fd_err:e} | GPU loss_err={loss_err:e} | grad_err={grad_err:e} OK");
    }
}

// ============================================================================
// 3. torchvision & timm Ops + Blocks + Live CUDA RoIAlign2D & GridSample2D
// ============================================================================

#[test]
fn test_torchvision_timm_ops_and_blocks_and_live_gpu() {
    let cpu = ComputeContext::cpu(2).unwrap();

    // RoIAlign2D + GridSample2D CPU & Live GPU parity
    let feat_v: Vec<f32> = (0..(2 * 4 * 8 * 8)).map(|i| ((i as f32) * 0.17).sin()).collect();
    let rois_v = vec![0.0f32, 1.0, 1.5, 6.5, 7.0, 1.0, 0.5, 2.0, 5.5, 6.0];
    let feat_c = DenseTensor::from_f32_slice(&cpu, &[2, 4, 8, 8], &feat_v).unwrap();
    let rois_c = DenseTensor::from_f32_slice(&cpu, &[2, 5], &rois_v).unwrap();
    let roi_c = roi_align_2d(&cpu, &feat_c, &rois_c, 3, 3, 1.0, 2, true).unwrap();
    assert_eq!(roi_c.dims()[..4], [2, 4, 3, 3]);

    let grid_v: Vec<f32> = (0..(2 * 5 * 5 * 2))
        .map(|i| (((i * 13 + 5) % 41) as f32 / 41.0) * 2.2 - 1.1)
        .collect();
    let grid_c = DenseTensor::from_f32_slice(&cpu, &[2, 5, 5, 2], &grid_v).unwrap();
    let gs_c = grid_sample_2d(&cpu, &feat_c, &grid_c, false, GridPaddingMode::Reflection, false).unwrap();
    assert_eq!(gs_c.dims()[..4], [2, 4, 5, 5]);

    if let Some(gpu) = try_gpu_ctx() {
        let feat_g = DenseTensor::from_f32_slice(&gpu, &[2, 4, 8, 8], &feat_v).unwrap();
        let rois_g = DenseTensor::from_f32_slice(&gpu, &[2, 5], &rois_v).unwrap();
        let roi_g = roi_align_2d(&gpu, &feat_g, &rois_g, 3, 3, 1.0, 2, true).unwrap();
        let roi_err = max_diff(&roi_c.to_vec::<f32>(&cpu).unwrap(), &roi_g.to_vec::<f32>(&gpu).unwrap());

        let grid_g = DenseTensor::from_f32_slice(&gpu, &[2, 5, 5, 2], &grid_v).unwrap();
        let gs_g = grid_sample_2d(&gpu, &feat_g, &grid_g, false, GridPaddingMode::Reflection, false).unwrap();
        let gs_err = max_diff(&gs_c.to_vec::<f32>(&cpu).unwrap(), &gs_g.to_vec::<f32>(&gpu).unwrap());
        assert!(roi_err < 1e-6 && gs_err < 1e-6);
        println!("[torchvision RoIAlign2D + GridSample2D Live GPU] roi_err={roi_err:e} | grid_sample_err={gs_err:e} OK");
    }

    // Detection ops: box_iou, nms, giou_loss
    let boxes = [[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 10.5, 10.5], [20.0, 20.0, 30.0, 30.0]];
    let ious = box_iou_matrix(&boxes, &boxes);
    assert!((ious[0][0] - 1.0).abs() < 1e-6 && ious[0][2] == 0.0);
    let kept = nms_2d(&boxes, &[0.9, 0.8, 0.7], 0.5);
    assert_eq!(kept, vec![0, 2]);
    assert!(giou_loss_boxes(&boxes, &boxes).abs() < 1e-6);
    assert!(giou_loss_boxes(&[boxes[0]], &[boxes[2]]) > 1.0);

    // Swin window partition / reverse roundtrip + cyclic shift
    let sw_in: Vec<f32> = (0..(1 * 8 * 8 * 4)).map(|i| i as f32).collect();
    let part = window_partition_2d(&sw_in, 1, 8, 8, 4, 4).unwrap();
    let rev = window_reverse_2d(&part, 1, 8, 8, 4, 4).unwrap();
    assert_eq!(max_diff(&sw_in, &rev), 0.0);
    let sh = cyclic_shift_2d(&sw_in, 1, 8, 8, 4, -2, -2);
    let unsh = cyclic_shift_2d(&sh, 1, 8, 8, 4, 2, 2);
    assert_eq!(max_diff(&sw_in, &unsh), 0.0);

    // timm & torchvision L3 Blocks: SE, MBConv, ConvNeXt, Swin (W-MSA & SW-MSA), PatchEmbed+ViT, FPN, Mixup/CutMix
    let mut rng = SplitMix64::new(303);
    let img = DenseTensor::from_f32_slice(&cpu, &[2, 8, 8, 8], &vec![0.3f32; 2 * 8 * 8 * 8]).unwrap();
    let se = SqueezeExcite2d::new(&cpu, 8, 0.5, &mut rng).unwrap();
    assert_eq!(se.forward_infer(&cpu, &img).unwrap().dims()[..4], [2, 8, 8, 8]);

    let mb = MbConvBlock::new(&cpu, 8, 8, 2, 3, 1, 0.25, &mut rng).unwrap();
    assert_eq!(mb.forward_infer(&cpu, &img).unwrap().dims()[..4], [2, 8, 8, 8]);

    let cnx = ConvNeXtBlock::new(&cpu, 8, 8, 8, 7, 4, 1e-6, &mut rng).unwrap();
    assert_eq!(cnx.forward_nchw(&cpu, &img).unwrap().dims()[..4], [2, 8, 8, 8]);

    let swin_w = SwinTransformerBlock::new(&cpu, 8, 2, 4, 0, 2, &mut rng).unwrap();
    let swin_sw = SwinTransformerBlock::new(&cpu, 8, 2, 4, 2, 2, &mut rng).unwrap();
    let nhwc = DenseTensor::from_f32_slice(&cpu, &[1, 8, 8, 8], &vec![0.2f32; 512]).unwrap();
    let y_w = swin_w.forward_nhwc(&cpu, &nhwc, 1, 8, 8).unwrap();
    let y_sw = swin_sw.forward_nhwc(&cpu, &y_w, 1, 8, 8).unwrap();
    assert_eq!(y_sw.dims()[..4], [1, 8, 8, 8]);

    let pe = PatchEmbed2d::new(&cpu, 8, 16, 4, &mut rng).unwrap();
    let patches = pe.forward_infer(&cpu, &img).unwrap();
    assert_eq!(patches.dims()[..3], [2, 4, 16]);
    let vit = VitVisionBlock::new(&cpu, 16, 4, 2, 1e-5, &mut rng).unwrap();
    assert_eq!(vit.forward_tokens(&cpu, &patches).unwrap().dims()[..3], [2, 4, 16]);

    let fpn = FeaturePyramidNetwork::new(&cpu, &[8, 16], 12, &mut rng).unwrap();
    let c3 = DenseTensor::from_f32_slice(&cpu, &[2, 16, 4, 4], &vec![0.1f32; 2 * 16 * 16]).unwrap();
    let pyr = fpn.forward_pyramid(&cpu, &[&img, &c3]).unwrap();
    assert_eq!(pyr[0].dims()[..4], [2, 12, 8, 8]);
    assert_eq!(pyr[1].dims()[..4], [2, 12, 4, 4]);

    let norm_img = VisionTransforms::normalize_image_nchw(&cpu, &img, &[0.1; 8], &[0.5; 8]).unwrap();
    let (_, soft_m, _) = VisionTransforms::mixup_cutmix_batch(&cpu, &norm_img, &[0, 3], 5, false, 7).unwrap();
    let (_, soft_c, _) = VisionTransforms::mixup_cutmix_batch(&cpu, &norm_img, &[0, 3], 5, true, 7).unwrap();
    let sm = soft_m.to_vec::<f32>(&cpu).unwrap();
    let sc = soft_c.to_vec::<f32>(&cpu).unwrap();
    assert!((sm[..5].iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert!((sc[..5].iter().sum::<f32>() - 1.0).abs() < 1e-5);
}

// ============================================================================
// 4. 3DGS + Instant-NGP NeRF HashGrid (Gradchecks + Live CUDA Kernels)
// ============================================================================

#[test]
fn test_3dgs_and_instant_ngp_nerf_gradcheck_and_live_gpu() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let mut rng = SplitMix64::new(3000);

    // 3DGS scene render + analytical backward finite-difference check + densify/prune
    let mut scene = GaussianSplat3dScene::new(&cpu, 12, &mut rng).unwrap();
    let cam = CameraIntrinsics::identity(16, 16, 16.0);
    let (img_c, tr_c, proj) = scene.render_camera(&cpu, &cam, [0.1, 0.2, 0.3]).unwrap();
    assert_eq!(img_c.dims()[..3], [16, 16, 3]);
    assert_eq!(tr_c.dims()[..2], [16, 16]);
    assert!(!proj.indices.is_empty());

    // Analytical backward finite-difference check on 3DGS rasterizer
    let m2 = vec![4.2f32, 4.3, 4.8, 4.1];
    let cn = vec![0.4f32, 0.05, 0.35, 0.5, -0.04, 0.45];
    let col = vec![0.8f32, 0.2, 0.3, 0.2, 0.9, 0.4];
    let op = vec![0.6f32, 0.7];
    let bg = [0.05f32, 0.1, 0.15];
    let d_img: Vec<f32> = (0..(8 * 8 * 3)).map(|i| ((i as f32) * 0.11).sin() * 0.1).collect();
    let (dm2, dcn, dcol, dop) = gaussian_splat_rasterize_bwd(&d_img, &m2, &cn, &col, &op, bg, 8, 8);

    let eval_loss = |m2_: &[f32], cn_: &[f32], col_: &[f32], op_: &[f32]| -> f32 {
        let (im, _) = gaussian_splat_rasterize_fwd(
            &cpu,
            &DenseTensor::from_f32_slice(&cpu, &[2, 2], m2_).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[2, 3], cn_).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[2, 3], col_).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[2], op_).unwrap(),
            bg, 8, 8,
        ).unwrap();
        im.to_vec::<f32>(&cpu).unwrap().iter().zip(d_img.iter()).map(|(a, b)| a * b).sum()
    };
    let eps = 1e-3f32;
    let mut g3d_err = 0.0f32;
    for i in 0..col.len() {
        let (mut p, mut m) = (col.clone(), col.clone());
        p[i] += eps; m[i] -= eps;
        g3d_err = g3d_err.max((dcol[i] - (eval_loss(&m2, &cn, &p, &op) - eval_loss(&m2, &cn, &m, &op)) / (2.0 * eps)).abs());
    }
    for i in 0..op.len() {
        let (mut p, mut m) = (op.clone(), op.clone());
        p[i] += eps; m[i] -= eps;
        g3d_err = g3d_err.max((dop[i] - (eval_loss(&m2, &cn, &col, &p) - eval_loss(&m2, &cn, &col, &m)) / (2.0 * eps)).abs());
    }
    for i in 0..m2.len() {
        let (mut p, mut m) = (m2.clone(), m2.clone());
        p[i] += eps; m[i] -= eps;
        g3d_err = g3d_err.max((dm2[i] - (eval_loss(&p, &cn, &col, &op) - eval_loss(&m, &cn, &col, &op)) / (2.0 * eps)).abs());
    }
    for i in 0..cn.len() {
        let (mut p, mut m) = (cn.clone(), cn.clone());
        p[i] += eps; m[i] -= eps;
        g3d_err = g3d_err.max((dcn[i] - (eval_loss(&m2, &p, &col, &op) - eval_loss(&m2, &m, &col, &op)) / (2.0 * eps)).abs());
    }
    assert!(g3d_err < 2e-3, "3DGS analytical backward gradcheck failed: {g3d_err}");

    let (cloned, _pruned) = scene.densify_and_prune(&cpu, &vec![0.5f32; 12], 0.2, 0.05).unwrap();
    assert_eq!(cloned, 12);
    assert_eq!(scene.num_gaussians, 24);

    // Instant-NGP HashGrid + NeRF Volume Render + Backward Gradchecks
    let hg_cfg = HashGridConfig {
        num_levels: 4,
        table_size: 256,
        feat_dim: 2,
        base_resolution: 4,
        per_level_scale: 1.5,
    };
    let ngp = InstantNgpNerfModel::new(&cpu, hg_cfg, 16, &mut rng).unwrap();
    let coords_v: Vec<f32> = (0..(16 * 3)).map(|i| ((i * 37 + 11) % 97) as f32 / 97.0).collect();
    let coords_c = DenseTensor::from_f32_slice(&cpu, &[16, 3], &coords_v).unwrap();
    let enc_c = hash_grid_encode_fwd(&cpu, &coords_c, &ngp.hash_table, hg_cfg).unwrap();
    assert_eq!(enc_c.dims()[..2], [16, 8]);

    // HashGrid adjoint identity: <enc(table), d_out> == <table, bwd(d_out)>
    let d_out_v: Vec<f32> = (0..(16 * 8)).map(|i| ((i as f32) * 0.19).cos()).collect();
    let d_out_c = DenseTensor::from_f32_slice(&cpu, &[16, 8], &d_out_v).unwrap();
    let d_tab = ngp.backward_hash_grid(&cpu, &coords_c, &d_out_c).unwrap();
    let lhs: f32 = enc_c.to_vec::<f32>(&cpu).unwrap().iter().zip(d_out_v.iter()).map(|(a, b)| a * b).sum();
    let rhs: f32 = ngp.hash_table.to_vec::<f32>(&cpu).unwrap().iter().zip(d_tab.to_vec::<f32>(&cpu).unwrap().iter()).map(|(a, b)| a * b).sum();
    assert!((lhs - rhs).abs() < 1e-5, "HashGrid linear adjoint mismatch: lhs={lhs}, rhs={rhs}");

    // NeRF Volume Render forward + backward finite-difference check
    let sigmas = vec![0.4f32, 0.8, 0.3, 0.6, 0.5, 0.2, 0.9, 0.1];
    let rgbs: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.13).sin().abs()).collect();
    let deltas = vec![0.25f32; 8];
    let z_vals = vec![0.5, 0.75, 1.0, 1.25, 0.5, 0.75, 1.0, 1.25];
    let d_rgb = vec![0.3f32, -0.2, 0.5, -0.1, 0.4, 0.2];
    let (rgb_out, depth_out, acc_out, _) = nerf_volume_render_fwd(&sigmas, &rgbs, &deltas, &z_vals, 2, 4, bg);
    assert_eq!(rgb_out.len(), 6);
    assert!(depth_out.iter().all(|&d| d > 0.0) && acc_out.iter().all(|&a| a > 0.0 && a <= 1.0));
    let (d_sig, d_col) = nerf_volume_render_bwd(&d_rgb, &sigmas, &rgbs, &deltas, 2, 4, bg);
    let mut nerf_err = 0.0f32;
    for i in 0..sigmas.len() {
        let (mut sp, mut sm) = (sigmas.clone(), sigmas.clone());
        sp[i] += eps; sm[i] -= eps;
        let lp: f32 = nerf_volume_render_fwd(&sp, &rgbs, &deltas, &z_vals, 2, 4, bg).0.iter().zip(d_rgb.iter()).map(|(a, b)| a * b).sum();
        let lm: f32 = nerf_volume_render_fwd(&sm, &rgbs, &deltas, &z_vals, 2, 4, bg).0.iter().zip(d_rgb.iter()).map(|(a, b)| a * b).sum();
        nerf_err = nerf_err.max((d_sig[i] - (lp - lm) / (2.0 * eps)).abs());
    }
    for i in 0..rgbs.len() {
        let (mut cp, mut cm) = (rgbs.clone(), rgbs.clone());
        cp[i] += eps; cm[i] -= eps;
        let lp: f32 = nerf_volume_render_fwd(&sigmas, &cp, &deltas, &z_vals, 2, 4, bg).0.iter().zip(d_rgb.iter()).map(|(a, b)| a * b).sum();
        let lm: f32 = nerf_volume_render_fwd(&sigmas, &cm, &deltas, &z_vals, 2, 4, bg).0.iter().zip(d_rgb.iter()).map(|(a, b)| a * b).sum();
        nerf_err = nerf_err.max((d_col[i] - (lp - lm) / (2.0 * eps)).abs());
    }
    assert!(nerf_err < 1e-3, "NeRF volume render backward gradcheck failed: {nerf_err}");
    let (r_rgb, _, _) = ngp.render_rays(&cpu, &coords_c, &vec![0.2f32; 16], &vec![1.0f32; 16], 4, 4, bg).unwrap();
    assert_eq!(r_rgb.dims()[..2], [4, 3]);

    // Live CUDA parity for 3DGS Rasterizer & Instant-NGP HashGrid
    if let Some(gpu) = try_gpu_ctx() {
        let (img_g, tr_g) = gaussian_splat_rasterize_fwd(
            &gpu,
            &DenseTensor::from_f32_slice(&gpu, &[proj.indices.len() as i64, 2], &proj.means2d).unwrap(),
            &DenseTensor::from_f32_slice(&gpu, &[proj.indices.len() as i64, 3], &proj.conics).unwrap(),
            &DenseTensor::from_f32_slice(&gpu, &[proj.indices.len() as i64, 3], &proj.colors).unwrap(),
            &DenseTensor::from_f32_slice(&gpu, &[proj.indices.len() as i64], &proj.opacities).unwrap(),
            [0.1, 0.2, 0.3], 16, 16,
        ).unwrap();
        let gs_img_err = max_diff(&img_c.to_vec::<f32>(&cpu).unwrap(), &img_g.to_vec::<f32>(&gpu).unwrap());
        let gs_tr_err = max_diff(&tr_c.to_vec::<f32>(&cpu).unwrap(), &tr_g.to_vec::<f32>(&gpu).unwrap());

        let coords_g = DenseTensor::from_f32_slice(&gpu, &[16, 3], &coords_v).unwrap();
        let tab_g = DenseTensor::from_f32_slice(
            &gpu,
            &[hg_cfg.num_levels as i64, hg_cfg.table_size as i64, hg_cfg.feat_dim as i64],
            &ngp.hash_table.to_vec::<f32>(&cpu).unwrap(),
        ).unwrap();
        let enc_g = hash_grid_encode_fwd(&gpu, &coords_g, &tab_g, hg_cfg).unwrap();
        let hg_err = max_diff(&enc_c.to_vec::<f32>(&cpu).unwrap(), &enc_g.to_vec::<f32>(&gpu).unwrap());

        assert!(gs_img_err < 1e-5 && gs_tr_err < 1e-5 && hg_err < 1e-6);
        println!("[3DGS + Instant-NGP Live GPU] 3dgs_img_err={gs_img_err:e} | 3dgs_bwd_fd={g3d_err:e} | hashgrid_err={hg_err:e} | nerf_bwd_fd={nerf_err:e} OK");
    }
}

// ============================================================================
// 5. L4 Built-in Architecture Recipes 27..31 (31 Total) on CPU & Live GPU
// ============================================================================

#[test]
fn test_l4_recipes_27_to_31_cpu_and_live_gpu() {
    let reg = ArchitectureRegistry::with_builtin_recipes();
    assert_eq!(reg.recipe_count(), 31);

    let run_on = |ctx: &ComputeContext, label: &str| {
        let cases: Vec<(&str, &str, DenseTensor)> = vec![
            (
                "convnext_vision_timm",
                r#"{"model_type":"convnext","hidden_size":8,"grid_height":4,"grid_width":4,"kernel_size":5}"#,
                DenseTensor::from_f32_slice(ctx, &[16, 8], &vec![0.2f32; 128]).unwrap(),
            ),
            (
                "rnnt_conformer_asr",
                r#"{"model_type":"rnnt_conformer","hidden_size":12,"joint_dim":8,"vocab_size":10,"blank_id":0}"#,
                DenseTensor::from_f32_slice(ctx, &[5, 12], &vec![0.15f32; 60]).unwrap(),
            ),
            (
                "gaussian_splatting_3d",
                r#"{"model_type":"3dgs","num_gaussians":16}"#,
                DenseTensor::from_f32_slice(ctx, &[3], &[0.0f32, 0.0, 0.0]).unwrap(),
            ),
            (
                "instant_ngp_nerf",
                r#"{"model_type":"instant_ngp","hidden_size":16,"num_levels":4,"table_size":128,"feat_dim":2}"#,
                DenseTensor::from_f32_slice(ctx, &[8, 3], &vec![0.5f32; 24]).unwrap(),
            ),
            (
                "aelif_neuromorphic_snn",
                r#"{"model_type":"aelif_snn","hidden_size":8,"time_steps":5}"#,
                DenseTensor::from_f32_slice(ctx, &[4, 8], &vec![0.6f32; 32]).unwrap(),
            ),
        ];

        for (expected_family, json, inp) in cases {
            let cfg = HfConfig::from_json_str(json).unwrap();
            let built = reg.build_from_config(ctx, &cfg, 2026).unwrap();
            assert_eq!(built.family_name, expected_family);
            let out_pkt = built
                .instance
                .forward_role_ports_with_overlay(
                    ctx,
                    NetRole::BACKBONE,
                    &TensorPacket::single(TensorPacket::PORT_INPUT, inp),
                    None,
                )
                .unwrap();
            let y = out_pkt.require(TensorPacket::PORT_OUTPUT).unwrap();
            assert!(y.to_vec::<f32>(ctx).unwrap().iter().all(|v| v.is_finite()));
        }
        println!("[L4 Recipes 27..31 ({label})] ConvNeXt + RNN-T + 3DGS + Instant-NGP + AELIF ALL PASS!");
    };

    let cpu = ComputeContext::cpu(2).unwrap();
    run_on(&cpu, "CPU");
    if let Some(gpu) = try_gpu_ctx() {
        run_on(&gpu, "Live SM120 GPU");
    }
}

// ============================================================================
// 6. Abstraction Invariant Regression Test (0 `::.` paths, Full DAG, ParamOverlay, Param Parity)
// ============================================================================

struct ScaleAllParamOverlay(f32);

impl synop_nn::ParamOverlay for ScaleAllParamOverlay {
    fn resolve(
        &self,
        ctx: &ComputeContext,
        _rel_path: &str,
        base: &DenseTensor,
    ) -> synop_compute::ComputeResult<DenseTensor> {
        let mut out = base.clone();
        synop_compute::scale_inplace_f32(ctx, &mut out, self.0)?;
        Ok(out)
    }
}

#[test]
fn test_abstraction_invariants_zero_dot_paths_full_dag_and_param_overlay() {
    use std::collections::BTreeMap;
    use synop_audio::ConformerBlock;
    use synop_model::{ModelArchFamily, ModelRoleCapabilities};
    use synop_nn::{Fno2dBlock, Module, PortModule};

    let cpu = ComputeContext::cpu(2).unwrap();
    let reg = ArchitectureRegistry::with_builtin_recipes();

    // 1. Verify param_refs().len() == param_muts().len() == named_parameters("").len() & zero leading dots
    let mut rng = SplitMix64::new(999);
    let mut conf = ConformerBlock::new(&cpu, 8, 2, 16, 3, &mut rng).unwrap();
    assert_eq!(conf.param_refs().len(), conf.named_parameters("").len());
    assert_eq!(conf.param_refs().len(), conf.param_muts().len());
    for (name, _) in conf.named_parameters("") {
        assert!(!name.starts_with('.'), "leading dot in param name: {name}");
    }

    // 2. Verify ALL 10 Recipes (22..31): zero `::.` paths in PathRegistry + exact Family/Capability + FULL DAG execution!
    let full_dag_cases: Vec<(&str, ModelArchFamily, ModelRoleCapabilities, NetRole, DenseTensor)> = vec![
        (
            r#"{"model_type":"spikformer","hidden_size":8,"num_attention_heads":2,"intermediate_size":16,"vocab_size":12,"snn_timesteps":3}"#,
            ModelArchFamily::SpikingNeuralNet,
            ModelRoleCapabilities::SPIKING_STATE,
            NetRole::LM_HEAD,
            DenseTensor::from_f32_slice(&cpu, &[4, 8], &vec![0.3f32; 32]).unwrap(),
        ),
        (
            r#"{"model_type":"graph_gps","hidden_size":8,"num_attention_heads":2,"intermediate_size":16,"vocab_size":12}"#,
            ModelArchFamily::CustomDag,
            ModelRoleCapabilities::ENCODER_ONLY,
            NetRole::LM_HEAD,
            DenseTensor::from_f32_slice(&cpu, &[4, 8], &vec![0.3f32; 32]).unwrap(),
        ),
        (
            r#"{"model_type":"fno2d","hidden_size":8,"grid_height":4,"grid_width":4,"modes_h":2,"modes_w":2,"vocab_size":12}"#,
            ModelArchFamily::NeuralOperatorPde,
            ModelRoleCapabilities::ENCODER_ONLY,
            NetRole::LM_HEAD,
            DenseTensor::from_f32_slice(&cpu, &[16, 8], &vec![0.2f32; 128]).unwrap(),
        ),
        (
            r#"{"model_type":"conformer","hidden_size":8,"num_attention_heads":2,"intermediate_size":16,"conv_kernel_size":3,"vocab_size":12}"#,
            ModelArchFamily::AudioSpeech,
            ModelRoleCapabilities::AUDIO_INPUT.union(ModelRoleCapabilities::ENCODER_ONLY),
            NetRole::LM_HEAD,
            DenseTensor::from_f32_slice(&cpu, &[4, 8], &vec![0.2f32; 32]).unwrap(),
        ),
        (
            r#"{"model_type":"titans","hidden_size":8,"ttt_mini_batch_size":2,"ttt_base_lr":0.1,"vocab_size":12}"#,
            ModelArchFamily::HybridSsmAttention,
            ModelRoleCapabilities::CAUSAL_LM.union(ModelRoleCapabilities::SSM_STATEFUL),
            NetRole::LM_HEAD,
            DenseTensor::from_f32_slice(&cpu, &[4, 8], &vec![0.2f32; 32]).unwrap(),
        ),
        (
            r#"{"model_type":"convnext","hidden_size":8,"grid_height":4,"grid_width":4,"kernel_size":5,"vocab_size":10}"#,
            ModelArchFamily::VisionTransformer,
            ModelRoleCapabilities::VISION_INPUT.union(ModelRoleCapabilities::ENCODER_ONLY),
            NetRole::LM_HEAD,
            DenseTensor::from_f32_slice(&cpu, &[16, 8], &vec![0.2f32; 128]).unwrap(),
        ),
        (
            r#"{"model_type":"rnnt_conformer","hidden_size":12,"joint_dim":8,"vocab_size":10,"blank_id":0}"#,
            ModelArchFamily::AudioSpeech,
            ModelRoleCapabilities::AUDIO_INPUT,
            NetRole::BACKBONE,
            DenseTensor::from_f32_slice(&cpu, &[5, 12], &vec![0.15f32; 60]).unwrap(),
        ),
        (
            r#"{"model_type":"3dgs","num_gaussians":12}"#,
            ModelArchFamily::GeometricEquivariant3d,
            ModelRoleCapabilities::GEOMETRIC_3D,
            NetRole::BACKBONE,
            DenseTensor::from_f32_slice(&cpu, &[3], &[0.0f32, 0.0, 0.0]).unwrap(),
        ),
        (
            r#"{"model_type":"instant_ngp","hidden_size":16,"num_levels":4,"table_size":128,"feat_dim":2}"#,
            ModelArchFamily::GeometricEquivariant3d,
            ModelRoleCapabilities::GEOMETRIC_3D,
            NetRole::BACKBONE,
            DenseTensor::from_f32_slice(&cpu, &[8, 3], &vec![0.5f32; 24]).unwrap(),
        ),
        (
            r#"{"model_type":"aelif_snn","hidden_size":8,"time_steps":5,"vocab_size":10}"#,
            ModelArchFamily::SpikingNeuralNet,
            ModelRoleCapabilities::SPIKING_STATE,
            NetRole::LM_HEAD,
            DenseTensor::from_f32_slice(&cpu, &[4, 8], &vec![0.6f32; 32]).unwrap(),
        ),
    ];

    for (json, exp_fam, exp_caps, out_role, inp) in full_dag_cases {
        let cfg = HfConfig::from_json_str(json).unwrap();
        let built = reg.build_from_config(&cpu, &cfg, 2026).unwrap();
        assert_eq!(built.instance.config().arch_family, exp_fam, "family mismatch for {}", built.family_name);
        assert_eq!(built.instance.config().capabilities, exp_caps, "caps mismatch for {}", built.family_name);

        // Zero `::.` malformed parameter paths in unified PathRegistry!
        for desc in built.instance.unified_paths().params() {
            assert!(
                !desc.canonical_path.contains("::.") && !desc.canonical_path.starts_with('.'),
                "Malformed parameter path in {}: {}",
                built.family_name,
                desc.canonical_path
            );
        }

        // Full DAG execution (`forward_dag_ports_with_overlay`) must succeed cleanly!
        let mut dag_in = BTreeMap::new();
        dag_in.insert(NetRole::BACKBONE, TensorPacket::single(TensorPacket::PORT_INPUT, inp));
        let dag_out = built
            .instance
            .forward_dag_ports_with_overlay(&cpu, &dag_in, None)
            .unwrap_or_else(|e| panic!("full DAG failed for {}: {e:?}", built.family_name));
        let y = dag_out
            .get(&out_role)
            .expect("expected terminal role output")
            .require(TensorPacket::PORT_OUTPUT)
            .unwrap();
        assert!(y.to_vec::<f32>(&cpu).unwrap().iter().all(|v| v.is_finite()));
    }

    // 3. Verify live ParamOverlay actually modulates outputs without mutating frozen base weights
    let ov = ScaleAllParamOverlay(2.0);
    let x_fno = DenseTensor::from_f32_slice(&cpu, &[16, 8], &vec![0.4f32; 128]).unwrap();
    let fno = Fno2dBlock::new(&cpu, 8, 4, 4, 2, 2, &mut rng).unwrap();
    let y0 = fno.forward_ports(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_fno.clone())).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    let y1 = fno.forward_ports_with_overlay(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_fno), "", &ov).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    assert!(max_diff(&y0, &y1) > 1e-4, "Fno2dBlock must respect ParamOverlay");

    let x_cnx = DenseTensor::from_f32_slice(&cpu, &[16, 8], &vec![0.4f32; 128]).unwrap();
    let cnx = ConvNeXtBlock::new(&cpu, 8, 4, 4, 5, 4, 0.5, &mut rng).unwrap();
    let c0 = cnx.forward_ports(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_cnx.clone())).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    let c1 = cnx.forward_ports_with_overlay(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_cnx), "", &ov).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    assert!(max_diff(&c0, &c1) > 1e-4, "ConvNeXtBlock must respect ParamOverlay");

    let x_ae = DenseTensor::from_f32_slice(&cpu, &[4, 8], &vec![0.8f32; 32]).unwrap();
    let ae = AelifSpikingBlock::new(&cpu, 8, 6, AelifParams::adapting(), &mut rng).unwrap();
    let a0 = ae.forward_ports(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_ae.clone())).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    let a1 = ae.forward_ports_with_overlay(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_ae), "", &ov).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    assert!(max_diff(&a0, &a1) > 1e-4, "AelifSpikingBlock must respect ParamOverlay");

    let x_gps = DenseTensor::from_f32_slice(&cpu, &[4, 8], &vec![0.5f32; 32]).unwrap();
    let gps = synop_nn::GraphTransformerGpsBlock::new(&cpu, 8, 2, 16, &mut rng).unwrap();
    let g0 = gps.forward_ports(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_gps.clone())).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    let g1 = gps.forward_ports_with_overlay(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_gps), "", &ov).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    assert!(max_diff(&g0, &g1) > 1e-4, "GraphTransformerGpsBlock must respect ParamOverlay");

    let vit_v: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.37).sin()).collect();
    let x_vit = DenseTensor::from_f32_slice(&cpu, &[1, 4, 8], &vit_v).unwrap();
    let vit = VitVisionBlock::new(&cpu, 8, 2, 2, 0.5, &mut rng).unwrap();
    let v0 = vit.forward_ports(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_vit.clone())).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    let v1 = vit.forward_ports_with_overlay(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_vit), "", &ov).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    assert!(max_diff(&v0, &v1) > 1e-4, "VitVisionBlock must respect ParamOverlay");

    let x_cf = DenseTensor::from_f32_slice(&cpu, &[4, 8], &vec![0.4f32; 32]).unwrap();
    let cf0 = conf.forward_ports(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_cf.clone())).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    let cf1 = conf.forward_ports_with_overlay(&cpu, &TensorPacket::single(TensorPacket::PORT_INPUT, x_cf), "", &ov).unwrap()
        .require(TensorPacket::PORT_OUTPUT).unwrap().to_vec::<f32>(&cpu).unwrap();
    assert!(max_diff(&cf0, &cf1) > 1e-4, "ConformerBlock must respect ParamOverlay");

    println!("[Abstraction Invariants] 0 malformed `::.` paths | 10/10 Full-DAG Recipes 22..31 | All ParamOverlay live OK!");
}

#[test]
fn test_new_parallel_cuda_kernels_cpu_gpu_parity() {
    use synop_compute::{
        ball_query_gpu, box_iou_matrix_tensor, cyclic_shift_2d_tensor,
        gaussian_splat_rasterize_bwd_tensor, hash_grid_encode_bwd, nerf_volume_render_bwd_tensor,
        nerf_volume_render_fwd_tensor, scatter_sum_gpu, window_partition_2d_tensor,
        window_reverse_2d_tensor,
    };

    let cpu = ComputeContext::cpu(4).unwrap();
    let Some(gpu) = try_gpu_ctx() else {
        println!("[New Parallel CUDA Kernels] CPU-only mode (no CUDA GPU visible), verifying CPU parallel paths...");
        // Verify CPU parallel paths still produce exact outputs
        let x_win = DenseTensor::from_f32_slice(&cpu, &[1, 4, 4, 2], &(0..32).map(|i| i as f32).collect::<Vec<_>>()).unwrap();
        let wp = window_partition_2d_tensor(&cpu, &x_win, 1, 4, 4, 2, 2).unwrap();
        let wr = window_reverse_2d_tensor(&cpu, &wp, 1, 4, 4, 2, 2).unwrap();
        assert!(max_diff(&x_win.to_vec::<f32>(&cpu).unwrap(), &wr.to_vec::<f32>(&cpu).unwrap()) < 1e-6);
        return;
    };

    // 1. AELIF Backward CUDA vs CPU parity
    let params = AelifParams::adapting();
    let n = 512usize;
    let ds_v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
    let dvn_v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).cos()).collect();
    let dwn_v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.19).sin() * 0.5).collect();
    let vp_v: Vec<f32> = (0..n).map(|i| 0.3 + ((i as f32) * 0.11).sin() * 0.6).collect();
    let vpre_v: Vec<f32> = (0..n).map(|i| 0.6 + ((i as f32) * 0.17).cos() * 0.8).collect();
    for sk in [
        SurrogateGradKind::FastSigmoid,
        SurrogateGradKind::Atan,
        SurrogateGradKind::SuperSpike,
        SurrogateGradKind::Triangular,
    ] {
        let (dc_c, dv_c, dw_c) = aelif_step_bwd(
            &cpu,
            &DenseTensor::from_f32_slice(&cpu, &[n as i64], &ds_v).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[n as i64], &dvn_v).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[n as i64], &dwn_v).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[n as i64], &vp_v).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[n as i64], &vpre_v).unwrap(),
            params,
            sk,
            2.0,
        ).unwrap();
        let (dc_g, dv_g, dw_g) = aelif_step_bwd(
            &gpu,
            &DenseTensor::from_f32_slice(&gpu, &[n as i64], &ds_v).unwrap(),
            &DenseTensor::from_f32_slice(&gpu, &[n as i64], &dvn_v).unwrap(),
            &DenseTensor::from_f32_slice(&gpu, &[n as i64], &dwn_v).unwrap(),
            &DenseTensor::from_f32_slice(&gpu, &[n as i64], &vp_v).unwrap(),
            &DenseTensor::from_f32_slice(&gpu, &[n as i64], &vpre_v).unwrap(),
            params,
            sk,
            2.0,
        ).unwrap();
        assert!(max_diff(&dc_c.to_vec::<f32>(&cpu).unwrap(), &dc_g.to_vec::<f32>(&gpu).unwrap()) < 1e-5);
        assert!(max_diff(&dv_c.to_vec::<f32>(&cpu).unwrap(), &dv_g.to_vec::<f32>(&gpu).unwrap()) < 1e-5);
        assert!(max_diff(&dw_c.to_vec::<f32>(&cpu).unwrap(), &dw_g.to_vec::<f32>(&gpu).unwrap()) < 1e-5);
    }

    // 2. Instant-NGP HashGrid Backward CUDA (atomicAdd) vs CPU parity
    let cfg = HashGridConfig { num_levels: 4, table_size: 256, feat_dim: 2, base_resolution: 4, per_level_scale: 1.5 };
    let n_pts = 128usize;
    let coords_v: Vec<f32> = (0..n_pts * 3).map(|i| (((i * 37) % 100) as f32) / 100.0).collect();
    let dout_v: Vec<f32> = (0..n_pts * cfg.out_dim()).map(|i| ((i as f32) * 0.23).sin()).collect();
    let dt_c = hash_grid_encode_bwd(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[n_pts as i64, 3], &coords_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[n_pts as i64, cfg.out_dim() as i64], &dout_v).unwrap(),
        cfg,
    ).unwrap();
    let dt_g = hash_grid_encode_bwd(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[n_pts as i64, 3], &coords_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[n_pts as i64, cfg.out_dim() as i64], &dout_v).unwrap(),
        cfg,
    ).unwrap();
    assert!(max_diff(&dt_c.to_vec::<f32>(&cpu).unwrap(), &dt_g.to_vec::<f32>(&gpu).unwrap()) < 1e-4);

    // 3. 3DGS Rasterizer Backward CUDA (atomicAdd) vs CPU parity
    let (h, w, ns) = (16usize, 16usize, 8usize);
    let m2_v: Vec<f32> = (0..ns).flat_map(|i| [2.5 + (i as f32) * 1.5, 3.0 + (i as f32) * 1.2]).collect();
    let cn_v: Vec<f32> = (0..ns).flat_map(|_| [0.4f32, 0.05, 0.35]).collect();
    let col_v: Vec<f32> = (0..ns * 3).map(|i| 0.2 + ((i * 19) % 7) as f32 * 0.1).collect();
    let op_v: Vec<f32> = (0..ns).map(|i| 0.3 + (i as f32) * 0.05).collect();
    let dimg_v: Vec<f32> = (0..h * w * 3).map(|i| ((i as f32) * 0.11).cos()).collect();
    let bg = [0.1f32, 0.2, 0.3];
    let (dm2_c, dcn_c, dcol_c, dop_c) = gaussian_splat_rasterize_bwd_tensor(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[h as i64, w as i64, 3], &dimg_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[ns as i64, 2], &m2_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[ns as i64, 3], &cn_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[ns as i64, 3], &col_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[ns as i64], &op_v).unwrap(),
        bg,
        h,
        w,
    ).unwrap();
    let (dm2_g, dcn_g, dcol_g, dop_g) = gaussian_splat_rasterize_bwd_tensor(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[h as i64, w as i64, 3], &dimg_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[ns as i64, 2], &m2_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[ns as i64, 3], &cn_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[ns as i64, 3], &col_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[ns as i64], &op_v).unwrap(),
        bg,
        h,
        w,
    ).unwrap();
    assert!(max_diff(&dm2_c.to_vec::<f32>(&cpu).unwrap(), &dm2_g.to_vec::<f32>(&gpu).unwrap()) < 1e-3);
    assert!(max_diff(&dcn_c.to_vec::<f32>(&cpu).unwrap(), &dcn_g.to_vec::<f32>(&gpu).unwrap()) < 1e-3);
    assert!(max_diff(&dcol_c.to_vec::<f32>(&cpu).unwrap(), &dcol_g.to_vec::<f32>(&gpu).unwrap()) < 1e-3);
    assert!(max_diff(&dop_c.to_vec::<f32>(&cpu).unwrap(), &dop_g.to_vec::<f32>(&gpu).unwrap()) < 1e-3);

    // 4. NeRF Volume Render Fwd + Bwd CUDA vs CPU parity
    let (n_rays, n_samples) = (32usize, 16usize);
    let sig_v: Vec<f32> = (0..n_rays * n_samples).map(|i| 0.5 + ((i as f32) * 0.21).sin().abs()).collect();
    let rgb_v: Vec<f32> = (0..n_rays * n_samples * 3).map(|i| 0.1 + ((i * 13) % 9) as f32 * 0.1).collect();
    let del_v = vec![0.15f32; n_rays * n_samples];
    let zv_v: Vec<f32> = (0..n_rays).flat_map(|_| (0..n_samples).map(|s| 0.5 + (s as f32) * 0.15)).collect();
    let drgb_v: Vec<f32> = (0..n_rays * 3).map(|i| ((i as f32) * 0.31).sin()).collect();

    let (ro_c, do_c, ao_c, wo_c) = nerf_volume_render_fwd_tensor(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[n_rays as i64, n_samples as i64], &sig_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[n_rays as i64, n_samples as i64, 3], &rgb_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[n_rays as i64, n_samples as i64], &del_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[n_rays as i64, n_samples as i64], &zv_v).unwrap(),
        n_rays, n_samples, bg,
    ).unwrap();
    let (ro_g, do_g, ao_g, wo_g) = nerf_volume_render_fwd_tensor(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[n_rays as i64, n_samples as i64], &sig_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[n_rays as i64, n_samples as i64, 3], &rgb_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[n_rays as i64, n_samples as i64], &del_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[n_rays as i64, n_samples as i64], &zv_v).unwrap(),
        n_rays, n_samples, bg,
    ).unwrap();
    assert!(max_diff(&ro_c.to_vec::<f32>(&cpu).unwrap(), &ro_g.to_vec::<f32>(&gpu).unwrap()) < 1e-5);
    assert!(max_diff(&do_c.to_vec::<f32>(&cpu).unwrap(), &do_g.to_vec::<f32>(&gpu).unwrap()) < 1e-5);
    assert!(max_diff(&ao_c.to_vec::<f32>(&cpu).unwrap(), &ao_g.to_vec::<f32>(&gpu).unwrap()) < 1e-5);
    assert!(max_diff(&wo_c.to_vec::<f32>(&cpu).unwrap(), &wo_g.to_vec::<f32>(&gpu).unwrap()) < 1e-5);

    let (dsig_c, dcol_c) = nerf_volume_render_bwd_tensor(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[n_rays as i64, 3], &drgb_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[n_rays as i64, n_samples as i64], &sig_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[n_rays as i64, n_samples as i64, 3], &rgb_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[n_rays as i64, n_samples as i64], &del_v).unwrap(),
        n_rays, n_samples, bg,
    ).unwrap();
    let (dsig_g, dcol_g) = nerf_volume_render_bwd_tensor(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[n_rays as i64, 3], &drgb_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[n_rays as i64, n_samples as i64], &sig_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[n_rays as i64, n_samples as i64, 3], &rgb_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[n_rays as i64, n_samples as i64], &del_v).unwrap(),
        n_rays, n_samples, bg,
    ).unwrap();
    assert!(max_diff(&dsig_c.to_vec::<f32>(&cpu).unwrap(), &dsig_g.to_vec::<f32>(&gpu).unwrap()) < 1e-4);
    assert!(max_diff(&dcol_c.to_vec::<f32>(&cpu).unwrap(), &dcol_g.to_vec::<f32>(&gpu).unwrap()) < 1e-5);

    // 5. Swin Window Partition/Reverse + Cyclic Shift + Box IoU CUDA vs CPU parity
    let swin_v: Vec<f32> = (0..2 * 8 * 8 * 4).map(|i| (i as f32) * 0.01).collect();
    let sw_c = DenseTensor::from_f32_slice(&cpu, &[2, 8, 8, 4], &swin_v).unwrap();
    let sw_g = DenseTensor::from_f32_slice(&gpu, &[2, 8, 8, 4], &swin_v).unwrap();
    let wp_c = window_partition_2d_tensor(&cpu, &sw_c, 2, 8, 8, 4, 4).unwrap();
    let wp_g = window_partition_2d_tensor(&gpu, &sw_g, 2, 8, 8, 4, 4).unwrap();
    assert!(max_diff(&wp_c.to_vec::<f32>(&cpu).unwrap(), &wp_g.to_vec::<f32>(&gpu).unwrap()) < 1e-6);
    let wr_g = window_reverse_2d_tensor(&gpu, &wp_g, 2, 8, 8, 4, 4).unwrap();
    assert!(max_diff(&swin_v, &wr_g.to_vec::<f32>(&gpu).unwrap()) < 1e-6);
    let cs_c = cyclic_shift_2d_tensor(&cpu, &sw_c, 2, 8, 8, 4, -2, -2).unwrap();
    let cs_g = cyclic_shift_2d_tensor(&gpu, &sw_g, 2, 8, 8, 4, -2, -2).unwrap();
    assert!(max_diff(&cs_c.to_vec::<f32>(&cpu).unwrap(), &cs_g.to_vec::<f32>(&gpu).unwrap()) < 1e-6);

    let b1 = [0.0f32, 0.0, 2.0, 2.0, 1.0, 1.0, 3.0, 3.0];
    let b2 = [0.5f32, 0.5, 2.5, 2.5, 2.0, 2.0, 4.0, 4.0, 0.0, 0.0, 1.0, 1.0];
    let iou_c = box_iou_matrix_tensor(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[2, 4], &b1).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[3, 4], &b2).unwrap(),
    ).unwrap();
    let iou_g = box_iou_matrix_tensor(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[2, 4], &b1).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[3, 4], &b2).unwrap(),
    ).unwrap();
    assert!(max_diff(&iou_c.to_vec::<f32>(&cpu).unwrap(), &iou_g.to_vec::<f32>(&gpu).unwrap()) < 1e-6);

    // 6. BallQuery GPU & ScatterSum GPU smoke + parity
    let pts = DenseTensor::from_f32_slice(&gpu, &[1, 4, 3], &[0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 5.0, 5.0, 5.0, 0.2, 0.0, 0.0]).unwrap();
    let qrs = DenseTensor::from_f32_slice(&gpu, &[1, 2, 3], &[0.0, 0.0, 0.0, 5.0, 5.0, 5.0]).unwrap();
    let bq = ball_query_gpu(&gpu, &pts, &qrs, 1, 4, 2, 3, 0.5, 3).unwrap().unwrap();
    let bq_h = bq.to_vec::<i32>(&gpu).unwrap();
    assert_eq!(&bq_h[0..3], &[0, 1, 3]);
    assert_eq!(&bq_h[3..6], &[2, 2, 2]);

    let src_s = DenseTensor::from_f32_slice(&gpu, &[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let ssum = scatter_sum_gpu(&gpu, &src_s, &[0, 1, 0], 2).unwrap().unwrap();
    assert!(max_diff(&ssum.to_vec::<f32>(&gpu).unwrap(), &[6.0, 8.0, 3.0, 4.0]) < 1e-6);

    println!("[Live CUDA 10 New Parallel Kernels] AELIF-bwd + HashGrid-bwd + 3DGS-bwd + NeRF-fwd/bwd + Swin-Win/Shift + BoxIoU + BallQuery + ScatterSum ALL PARITY OK!");
}
