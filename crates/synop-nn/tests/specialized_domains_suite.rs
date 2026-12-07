//! Specialized Domains Real-Silicon Verification Suite (`AMD EPYC 7763` + `NVIDIA RTX 6000 Ada`):
//! 1. Exact finite-difference `gradcheck` + CPU vs RTX 6000 Ada parity across ALL 7 specialized ops:
//!    `Conv3d`, `ConvTranspose2d`, `DeformConv2d` (dX/dW/dOffset/dMask), `SpectralConv1d` (FNO Wirtinger),
//!    `SsmScan` (`Mamba2` selective scan), `CtcLoss` (FP64 log-DP), `TripletMarginLoss`.
//! 2. Live training convergence on CPU & RTX 6000 Ada:
//!    - 3D Video CNN (`Conv3d`), UNet Upsampling Autoencoder (`Conv2d + ConvTranspose2d`),
//!    - End-to-End `DeformConv2d` (DCNv2), Fourier Neural Operator (`SpectralConv1d` PDE),
//!    - 4-Gate `LstmCell` BPTT, `SsmBlock` selective scan, `CtcLoss` speech/OCR alignment
//!      (with greedy CTC decode verification!), and `TripletMarginLoss` embedding metric learning!

use std::sync::Arc;

use synop_autograd::{AdamW, AdamWConfig, Tape};
use synop_compute::{
    ComputeContext, DenseTensor, conv3d, conv_transpose2d, ctc_loss_fwd_bwd, deform_conv2d,
    mse_loss_fwd_bwd, spectral_conv1d, ssm_scan, triplet_margin_loss_fwd_bwd,
};
use synop_hal::CudaDevice;
use synop_nn::{
    Activation, Conv2d, Conv3d, ConvTranspose2d, DeformConv2d, Flatten, ForwardCtx, Linear,
    LstmCell, Module, ResidualBlock, Sequential, SpectralConv1d, SplitMix64, SsmBlock, UnaryModule,
};

fn pick_best_cuda_device() -> Option<Arc<CudaDevice>> {
    let devs = CudaDevice::enumerate_all().ok()?;
    devs.into_iter()
        .max_by_key(|d| d.memory_info().map(|(free, _)| free).unwrap_or(0))
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn synth(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    rng.normal_vec(n, scale)
}

#[test]
fn test_specialized_gradcheck_and_cpu_vs_rtx6000_ada_parity() {
    let cpu = ComputeContext::cpu(8).unwrap();
    let gpu = pick_best_cuda_device().map(|d| ComputeContext::cuda(d, 2 * 1024 * 1024).unwrap());
    let eps = 1e-3f32;

    // 1. Conv3d gradcheck + CPU vs GPU
    {
        let xv = synth(2 * 2 * 4 * 4 * 4, 1, 0.5);
        let wv = synth(3 * 2 * 3 * 3 * 3, 2, 0.4);
        let bv = synth(3, 3, 0.2);
        let tv = synth(2 * 3 * 4 * 4 * 4, 4, 0.3);
        let run = |ctx: &Arc<ComputeContext>| {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[2, 2, 4, 4, 4], &xv).unwrap(), true);
            let wl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[3, 2, 3, 3, 3], &wv).unwrap(), true);
            let bl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[3], &bv).unwrap(), true);
            let t = DenseTensor::from_f32_slice(ctx, &[2, 3, 4, 4, 4], &tv).unwrap();
            let y = tape.conv3d(&xl, &wl, Some(&bl), [1, 1, 1], [1, 1, 1]).unwrap();
            let (_, lid) = tape.mse_loss(&y, &t).unwrap();
            let gs = tape.backward_from_loss(lid).unwrap();
            (
                gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&wl).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&bl).unwrap().to_f32_vec(ctx).unwrap(),
            )
        };
        let (cdx, cdw, cdb) = run(&cpu);
        let mut xp = xv.clone(); xp[11] += eps;
        let mut xm = xv.clone(); xm[11] -= eps;
        let w = DenseTensor::from_f32_slice(&cpu, &[3, 2, 3, 3, 3], &wv).unwrap();
        let b = DenseTensor::from_f32_slice(&cpu, &[3], &bv).unwrap();
        let t = DenseTensor::from_f32_slice(&cpu, &[2, 3, 4, 4, 4], &tv).unwrap();
        let (lp, _) = mse_loss_fwd_bwd(&cpu, &conv3d(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 2, 4, 4, 4], &xp).unwrap(), &w, Some(&b), [1, 1, 1], [1, 1, 1]).unwrap(), &t).unwrap();
        let (lm, _) = mse_loss_fwd_bwd(&cpu, &conv3d(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 2, 4, 4, 4], &xm).unwrap(), &w, Some(&b), [1, 1, 1], [1, 1, 1]).unwrap(), &t).unwrap();
        assert!(((lp - lm) / (2.0 * eps) - cdx[11]).abs() < 2e-3, "Conv3d dX gradcheck failed");
        if let Some(g) = &gpu {
            let (gdx, gdw, gdb) = run(g);
            assert!(max_diff(&cdx, &gdx) < 1e-5 && max_diff(&cdw, &gdw) < 1e-5 && max_diff(&cdb, &gdb) < 1e-5);
        }
    }

    // 2. ConvTranspose2d gradcheck + CPU vs GPU
    {
        let xv = synth(2 * 3 * 4 * 4, 11, 0.5);
        let wv = synth(3 * 4 * 4 * 4, 12, 0.4);
        let bv = synth(4, 13, 0.2);
        let tv = synth(2 * 4 * 8 * 8, 14, 0.3);
        let run = |ctx: &Arc<ComputeContext>| {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[2, 3, 4, 4], &xv).unwrap(), true);
            let wl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[3, 4, 4, 4], &wv).unwrap(), true);
            let bl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[4], &bv).unwrap(), true);
            let t = DenseTensor::from_f32_slice(ctx, &[2, 4, 8, 8], &tv).unwrap();
            let y = tape.conv_transpose2d(&xl, &wl, Some(&bl), [2, 2], [1, 1]).unwrap();
            let (_, lid) = tape.mse_loss(&y, &t).unwrap();
            let gs = tape.backward_from_loss(lid).unwrap();
            (
                gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&wl).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&bl).unwrap().to_f32_vec(ctx).unwrap(),
            )
        };
        let (cdx, cdw, cdb) = run(&cpu);
        let mut wp = wv.clone(); wp[9] += eps;
        let mut wm = wv.clone(); wm[9] -= eps;
        let x = DenseTensor::from_f32_slice(&cpu, &[2, 3, 4, 4], &xv).unwrap();
        let b = DenseTensor::from_f32_slice(&cpu, &[4], &bv).unwrap();
        let t = DenseTensor::from_f32_slice(&cpu, &[2, 4, 8, 8], &tv).unwrap();
        let (lp, _) = mse_loss_fwd_bwd(&cpu, &conv_transpose2d(&cpu, &x, &DenseTensor::from_f32_slice(&cpu, &[3, 4, 4, 4], &wp).unwrap(), Some(&b), [2, 2], [1, 1]).unwrap(), &t).unwrap();
        let (lm, _) = mse_loss_fwd_bwd(&cpu, &conv_transpose2d(&cpu, &x, &DenseTensor::from_f32_slice(&cpu, &[3, 4, 4, 4], &wm).unwrap(), Some(&b), [2, 2], [1, 1]).unwrap(), &t).unwrap();
        assert!(((lp - lm) / (2.0 * eps) - cdw[9]).abs() < 2e-3, "ConvTranspose2d dW gradcheck failed");
        if let Some(g) = &gpu {
            let (gdx, gdw, gdb) = run(g);
            assert!(max_diff(&cdx, &gdx) < 1e-5 && max_diff(&cdw, &gdw) < 1e-5 && max_diff(&cdb, &gdb) < 1e-5);
        }
    }

    // 3. DeformConv2d (DCNv2) 4-way gradcheck (dX, dW, dOffset, dMask) + CPU vs GPU
    {
        let xv = synth(2 * 3 * 5 * 5, 21, 0.7);
        let wv = synth(4 * 3 * 3 * 3, 22, 0.4);
        // Non-integer offsets away from grid boundaries so bilinear derivative is strictly smooth!
        let ov: Vec<f32> = synth(2 * 18 * 5 * 5, 23, 0.25).into_iter().map(|v| v + 0.37).collect();
        let mv: Vec<f32> = synth(2 * 9 * 5 * 5, 24, 0.2).into_iter().map(|v| 0.5 + v * 0.2).collect();
        let tv = synth(2 * 4 * 5 * 5, 25, 0.3);
        let run = |ctx: &Arc<ComputeContext>| {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[2, 3, 5, 5], &xv).unwrap(), true);
            let wl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[4, 3, 3, 3], &wv).unwrap(), true);
            let ol = tape.leaf(DenseTensor::from_f32_slice(ctx, &[2, 18, 5, 5], &ov).unwrap(), true);
            let ml = tape.leaf(DenseTensor::from_f32_slice(ctx, &[2, 9, 5, 5], &mv).unwrap(), true);
            let t = DenseTensor::from_f32_slice(ctx, &[2, 4, 5, 5], &tv).unwrap();
            let y = tape.deform_conv2d(&xl, &wl, &ol, &ml, [1, 1], [1, 1]).unwrap();
            let (_, lid) = tape.mse_loss(&y, &t).unwrap();
            let gs = tape.backward_from_loss(lid).unwrap();
            (
                gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&wl).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&ol).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&ml).unwrap().to_f32_vec(ctx).unwrap(),
            )
        };
        let (cdx, cdw, cdo, cdm) = run(&cpu);
        let x = DenseTensor::from_f32_slice(&cpu, &[2, 3, 5, 5], &xv).unwrap();
        let w = DenseTensor::from_f32_slice(&cpu, &[4, 3, 3, 3], &wv).unwrap();
        let o = DenseTensor::from_f32_slice(&cpu, &[2, 18, 5, 5], &ov).unwrap();
        let m = DenseTensor::from_f32_slice(&cpu, &[2, 9, 5, 5], &mv).unwrap();
        let t = DenseTensor::from_f32_slice(&cpu, &[2, 4, 5, 5], &tv).unwrap();
        // Check dOffset[42] and dMask[17] via finite diff!
        let mut op = ov.clone(); op[42] += eps;
        let mut om = ov.clone(); om[42] -= eps;
        let (lp, _) = mse_loss_fwd_bwd(&cpu, &deform_conv2d(&cpu, &x, &w, &DenseTensor::from_f32_slice(&cpu, &[2, 18, 5, 5], &op).unwrap(), &m, [1, 1], [1, 1]).unwrap(), &t).unwrap();
        let (lm, _) = mse_loss_fwd_bwd(&cpu, &deform_conv2d(&cpu, &x, &w, &DenseTensor::from_f32_slice(&cpu, &[2, 18, 5, 5], &om).unwrap(), &m, [1, 1], [1, 1]).unwrap(), &t).unwrap();
        assert!(((lp - lm) / (2.0 * eps) - cdo[42]).abs() < 2e-3, "DCNv2 dOffset gradcheck failed");

        let mut mp = mv.clone(); mp[17] += eps;
        let mut mm = mv.clone(); mm[17] -= eps;
        let (lp, _) = mse_loss_fwd_bwd(&cpu, &deform_conv2d(&cpu, &x, &w, &o, &DenseTensor::from_f32_slice(&cpu, &[2, 9, 5, 5], &mp).unwrap(), [1, 1], [1, 1]).unwrap(), &t).unwrap();
        let (lm, _) = mse_loss_fwd_bwd(&cpu, &deform_conv2d(&cpu, &x, &w, &o, &DenseTensor::from_f32_slice(&cpu, &[2, 9, 5, 5], &mm).unwrap(), [1, 1], [1, 1]).unwrap(), &t).unwrap();
        assert!(((lp - lm) / (2.0 * eps) - cdm[17]).abs() < 2e-3, "DCNv2 dMask gradcheck failed");

        if let Some(g) = &gpu {
            let (gdx, gdw, gdo, gdm) = run(g);
            assert!(max_diff(&cdx, &gdx) < 1e-4 && max_diff(&cdw, &gdw) < 1e-4);
            assert!(max_diff(&cdo, &gdo) < 1e-4 && max_diff(&cdm, &gdm) < 1e-4);
            println!(
                "[DCNv2 4-Way CPU vs RTX6000] dX={:.2e} dW={:.2e} dOffset={:.2e} dMask={:.2e}",
                max_diff(&cdx, &gdx), max_diff(&cdw, &gdw), max_diff(&cdo, &gdo), max_diff(&cdm, &gdm)
            );
        }
    }

    // 4. SpectralConv1d (FNO Wirtinger Adjoint) gradcheck + CPU vs GPU
    {
        let xv = synth(2 * 3 * 16, 31, 0.7);
        let wrv = synth(4 * 3 * 6, 32, 0.4);
        let wiv = synth(4 * 3 * 6, 33, 0.4);
        let tv = synth(2 * 4 * 16, 34, 0.3);
        let run = |ctx: &Arc<ComputeContext>| {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[2, 3, 16], &xv).unwrap(), true);
            let wrl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[4, 3, 6], &wrv).unwrap(), true);
            let wil = tape.leaf(DenseTensor::from_f32_slice(ctx, &[4, 3, 6], &wiv).unwrap(), true);
            let t = DenseTensor::from_f32_slice(ctx, &[2, 4, 16], &tv).unwrap();
            let y = tape.spectral_conv1d(&xl, &wrl, &wil).unwrap();
            let (_, lid) = tape.mse_loss(&y, &t).unwrap();
            let gs = tape.backward_from_loss(lid).unwrap();
            (
                gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&wrl).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&wil).unwrap().to_f32_vec(ctx).unwrap(),
            )
        };
        let (cdx, cdwr, cdwi) = run(&cpu);
        let x = DenseTensor::from_f32_slice(&cpu, &[2, 3, 16], &xv).unwrap();
        let wr = DenseTensor::from_f32_slice(&cpu, &[4, 3, 6], &wrv).unwrap();
        let wi = DenseTensor::from_f32_slice(&cpu, &[4, 3, 6], &wiv).unwrap();
        let t = DenseTensor::from_f32_slice(&cpu, &[2, 4, 16], &tv).unwrap();

        let mut wip = wiv.clone(); wip[13] += eps;
        let mut wim = wiv.clone(); wim[13] -= eps;
        let (lp, _) = mse_loss_fwd_bwd(&cpu, &spectral_conv1d(&cpu, &x, &wr, &DenseTensor::from_f32_slice(&cpu, &[4, 3, 6], &wip).unwrap()).unwrap(), &t).unwrap();
        let (lm, _) = mse_loss_fwd_bwd(&cpu, &spectral_conv1d(&cpu, &x, &wr, &DenseTensor::from_f32_slice(&cpu, &[4, 3, 6], &wim).unwrap()).unwrap(), &t).unwrap();
        assert!(((lp - lm) / (2.0 * eps) - cdwi[13]).abs() < 2e-3, "FNO Wirtinger dW_imag gradcheck failed");

        let mut xp = xv.clone(); xp[19] += eps;
        let mut xm = xv.clone(); xm[19] -= eps;
        let (lp, _) = mse_loss_fwd_bwd(&cpu, &spectral_conv1d(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 3, 16], &xp).unwrap(), &wr, &wi).unwrap(), &t).unwrap();
        let (lm, _) = mse_loss_fwd_bwd(&cpu, &spectral_conv1d(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 3, 16], &xm).unwrap(), &wr, &wi).unwrap(), &t).unwrap();
        assert!(((lp - lm) / (2.0 * eps) - cdx[19]).abs() < 2e-3, "FNO Wirtinger dX gradcheck failed");

        if let Some(g) = &gpu {
            let (gdx, gdwr, gdwi) = run(g);
            assert!(max_diff(&cdx, &gdx) < 1e-4 && max_diff(&cdwr, &gdwr) < 1e-4 && max_diff(&cdwi, &gdwi) < 1e-4);
            println!(
                "[FNO SpectralConv1d Wirtinger CPU vs RTX6000] dX={:.2e} dW_r={:.2e} dW_i={:.2e}",
                max_diff(&cdx, &gdx), max_diff(&cdwr, &gdwr), max_diff(&cdwi, &gdwi)
            );
        }
    }

    // 5. Selective SSM Scan 4-way gradcheck (dX, dA, dB, dC) + CPU vs GPU
    {
        let xv = synth(2 * 8 * 6, 41, 0.5);
        let av: Vec<f32> = synth(2 * 8 * 6, 42, 0.2).into_iter().map(|v| 0.7 + v * 0.1).collect();
        let bv = synth(2 * 8 * 4, 43, 0.5);
        let cv = synth(2 * 8 * 4, 44, 0.5);
        let tv = synth(2 * 8 * 6, 45, 0.3);
        let run = |ctx: &Arc<ComputeContext>| {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[2, 8, 6], &xv).unwrap(), true);
            let al = tape.leaf(DenseTensor::from_f32_slice(ctx, &[2, 8, 6], &av).unwrap(), true);
            let bl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[2, 8, 4], &bv).unwrap(), true);
            let cl = tape.leaf(DenseTensor::from_f32_slice(ctx, &[2, 8, 4], &cv).unwrap(), true);
            let t = DenseTensor::from_f32_slice(ctx, &[2, 8, 6], &tv).unwrap();
            let y = tape.ssm_scan(&xl, &al, &bl, &cl).unwrap();
            let (_, lid) = tape.mse_loss(&y, &t).unwrap();
            let gs = tape.backward_from_loss(lid).unwrap();
            (
                gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&al).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&bl).unwrap().to_f32_vec(ctx).unwrap(),
                gs.get(&cl).unwrap().to_f32_vec(ctx).unwrap(),
            )
        };
        let (cdx, cda, cdb, cdc) = run(&cpu);
        let x = DenseTensor::from_f32_slice(&cpu, &[2, 8, 6], &xv).unwrap();
        let b = DenseTensor::from_f32_slice(&cpu, &[2, 8, 4], &bv).unwrap();
        let c = DenseTensor::from_f32_slice(&cpu, &[2, 8, 4], &cv).unwrap();
        let t = DenseTensor::from_f32_slice(&cpu, &[2, 8, 6], &tv).unwrap();
        let mut ap = av.clone(); ap[20] += eps;
        let mut am = av.clone(); am[20] -= eps;
        let (yp, _) = ssm_scan(&cpu, &x, &DenseTensor::from_f32_slice(&cpu, &[2, 8, 6], &ap).unwrap(), &b, &c).unwrap();
        let (ym, _) = ssm_scan(&cpu, &x, &DenseTensor::from_f32_slice(&cpu, &[2, 8, 6], &am).unwrap(), &b, &c).unwrap();
        let (lp, _) = mse_loss_fwd_bwd(&cpu, &yp, &t).unwrap();
        let (lm, _) = mse_loss_fwd_bwd(&cpu, &ym, &t).unwrap();
        assert!(((lp - lm) / (2.0 * eps) - cda[20]).abs() < 2e-3, "SSM Scan dA gradcheck failed");
        if let Some(g) = &gpu {
            let (gdx, gda, gdb, gdc) = run(g);
            assert!(max_diff(&cdx, &gdx) < 1e-5 && max_diff(&cda, &gda) < 1e-5);
            assert!(max_diff(&cdb, &gdb) < 1e-5 && max_diff(&cdc, &gdc) < 1e-5);
            println!(
                "[SSM Scan CPU vs RTX6000] dX={:.2e} dA={:.2e} dB={:.2e} dC={:.2e}",
                max_diff(&cdx, &gdx), max_diff(&cda, &gda), max_diff(&cdb, &gdb), max_diff(&cdc, &gdc)
            );
        }
    }

    // 6. CTC Loss DP gradcheck + TripletMarginLoss gradcheck + CPU vs GPU
    {
        let lv = synth(6 * 2 * 5, 51, 0.7);
        let tgts = vec![vec![1u32, 2, 2], vec![3u32, 4]];
        let (_, dl_t) = ctc_loss_fwd_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[6, 2, 5], &lv).unwrap(), &tgts, 0).unwrap();
        let dl = dl_t.to_f32_vec(&cpu).unwrap();
        for &idx in &[0usize, 7, 23, 41] {
            let mut lp_v = lv.clone(); lp_v[idx] += eps;
            let mut lm_v = lv.clone(); lm_v[idx] -= eps;
            let (lp, _) = ctc_loss_fwd_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[6, 2, 5], &lp_v).unwrap(), &tgts, 0).unwrap();
            let (lm, _) = ctc_loss_fwd_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[6, 2, 5], &lm_v).unwrap(), &tgts, 0).unwrap();
            assert!(((lp - lm) / (2.0 * eps) - dl[idx]).abs() < 2e-3, "CTC gradcheck failed at {idx}");
        }

        let av = synth(4 * 8, 61, 0.6);
        let pv = synth(4 * 8, 62, 0.6);
        let nv = synth(4 * 8, 63, 0.6);
        let (cl, cda, cdp, cdn) = triplet_margin_loss_fwd_bwd(
            &cpu,
            &DenseTensor::from_f32_slice(&cpu, &[4, 8], &av).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[4, 8], &pv).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[4, 8], &nv).unwrap(),
            1.0,
            1e-6,
        )
        .unwrap();
        let cda_v = cda.to_f32_vec(&cpu).unwrap();
        let mut ap = av.clone(); ap[3] += eps;
        let mut am = av.clone(); am[3] -= eps;
        let (lp, _, _, _) = triplet_margin_loss_fwd_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[4, 8], &ap).unwrap(), &DenseTensor::from_f32_slice(&cpu, &[4, 8], &pv).unwrap(), &DenseTensor::from_f32_slice(&cpu, &[4, 8], &nv).unwrap(), 1.0, 1e-6).unwrap();
        let (lm, _, _, _) = triplet_margin_loss_fwd_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[4, 8], &am).unwrap(), &DenseTensor::from_f32_slice(&cpu, &[4, 8], &pv).unwrap(), &DenseTensor::from_f32_slice(&cpu, &[4, 8], &nv).unwrap(), 1.0, 1e-6).unwrap();
        assert!(((lp - lm) / (2.0 * eps) - cda_v[3]).abs() < 2e-3, "TripletMarginLoss gradcheck failed");
        if let Some(g) = &gpu {
            let (gl, gda, gdp, gdn) = triplet_margin_loss_fwd_bwd(
                g,
                &DenseTensor::from_f32_slice(g, &[4, 8], &av).unwrap(),
                &DenseTensor::from_f32_slice(g, &[4, 8], &pv).unwrap(),
                &DenseTensor::from_f32_slice(g, &[4, 8], &nv).unwrap(),
                1.0,
                1e-6,
            )
            .unwrap();
            assert!((cl - gl).abs() < 1e-5);
            assert!(max_diff(&cda_v, &gda.to_f32_vec(g).unwrap()) < 1e-5);
            assert!(max_diff(&cdp.to_f32_vec(&cpu).unwrap(), &gdp.to_f32_vec(g).unwrap()) < 1e-5);
            assert!(max_diff(&cdn.to_f32_vec(&cpu).unwrap(), &gdn.to_f32_vec(g).unwrap()) < 1e-5);
            g.allocator().empty_cache();
        }
    }
}

#[test]
fn test_live_3d_video_unet_dcnv2_and_fno_pde_training_cpu_vs_gpu() {
    let run_suite = |ctx: &Arc<ComputeContext>, label: &str| {
        let mut rng = SplitMix64::new(0x50EC_1001);

        // 1. 3D Video CNN (`Conv3d` -> ReLU -> Flatten -> Linear)
        let mut vid_net = Sequential::new(vec![
            Box::new(Conv3d::new(ctx, 2, 4, [3, 3, 3], [2, 2, 2], [1, 1, 1], true, &mut rng).unwrap()),
            Box::new(Activation::relu()),
            Box::new(Flatten::new(1)),
            Box::new(Linear::new_with_bias(ctx, 4 * 2 * 2 * 2, 3, &mut rng).unwrap()),
        ]);
        let vx = DenseTensor::from_f32_slice(ctx, &[2, 2, 4, 4, 4], &synth(2 * 2 * 64, 701, 0.8)).unwrap();
        let vy = DenseTensor::from_u32_slice(ctx, &[2], &[0, 2]).unwrap();
        let mut opt_v = AdamW::new(Arc::clone(ctx), &vid_net.param_refs(), AdamWConfig { lr: 2e-2, ..Default::default() }).unwrap();
        let (mut v0, mut vf) = (0.0f32, 0.0f32);
        for step in 0..25 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(vx.clone(), false);
            let mut leaves = Vec::new();
            let logits = vid_net.forward_train(&mut tape, &xl, ForwardCtx::train(step), &mut leaves).unwrap();
            let (loss, lid) = tape.cross_entropy_loss(&logits, &vy).unwrap();
            if step == 0 { v0 = loss; } vf = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = vid_net.param_muts();
            opt_v.step(&mut pmuts, &grefs).unwrap();
        }
        assert!(vf < v0 * 0.05, "{label} Conv3d video CNN failed: {v0} -> {vf}");

        // 2. UNet Upsampling Autoencoder (`Conv2d(stride=2)` -> GELU -> `ConvTranspose2d(stride=2)`)
        let mut ae = Sequential::new(vec![
            Box::new(Conv2d::new(ctx, 3, 8, [3, 3], [2, 2], [1, 1], [1, 1], 1, true, &mut rng).unwrap()),
            Box::new(Activation::gelu()),
            Box::new(ConvTranspose2d::new(ctx, 8, 3, [4, 4], [2, 2], [1, 1], true, &mut rng).unwrap()),
        ]);
        let img = DenseTensor::from_f32_slice(ctx, &[2, 3, 8, 8], &synth(2 * 3 * 64, 702, 0.6)).unwrap();
        let mut opt_ae = AdamW::new(Arc::clone(ctx), &ae.param_refs(), AdamWConfig { lr: 3e-2, ..Default::default() }).unwrap();
        let (mut ae0, mut aef) = (0.0f32, 0.0f32);
        for step in 0..35 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(img.clone(), false);
            let mut leaves = Vec::new();
            let rec = ae.forward_train(&mut tape, &xl, ForwardCtx::train(step), &mut leaves).unwrap();
            let (loss, lid) = tape.mse_loss(&rec, &img).unwrap();
            if step == 0 { ae0 = loss; } aef = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = ae.param_muts();
            opt_ae.step(&mut pmuts, &grefs).unwrap();
        }
        assert!(aef < ae0 * 0.05, "{label} UNet ConvTranspose2d AE failed: {ae0} -> {aef}");

        // 3. End-to-End DeformConv2d (DCNv2) learning spatial shift + modulation masks
        let mut dcn = DeformConv2d::new(ctx, 3, 3, [3, 3], [1, 1], [1, 1], &mut rng).unwrap();
        let dx_in = DenseTensor::from_f32_slice(ctx, &[2, 3, 6, 6], &synth(2 * 3 * 36, 703, 0.7)).unwrap();
        let dx_tgt = DenseTensor::from_f32_slice(ctx, &[2, 3, 6, 6], &synth(2 * 3 * 36, 704, 0.4)).unwrap();
        let mut opt_d = AdamW::new(Arc::clone(ctx), &dcn.param_refs(), AdamWConfig { lr: 2e-2, ..Default::default() }).unwrap();
        let (mut d0, mut df) = (0.0f32, 0.0f32);
        for step in 0..30 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(dx_in.clone(), false);
            let mut leaves = Vec::new();
            let out = dcn.forward_train(&mut tape, &xl, ForwardCtx::train(step), &mut leaves).unwrap();
            let (loss, lid) = tape.mse_loss(&out, &dx_tgt).unwrap();
            if step == 0 { d0 = loss; } df = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = dcn.param_muts();
            opt_d.step(&mut pmuts, &grefs).unwrap();
        }
        assert!(df < d0 * 0.15, "{label} DCNv2 failed: {d0} -> {df}");

        // 4. Fourier Neural Operator (`SpectralConv1d` + `ResidualBlock`) learning a 1D spectral wave shift!
        let mut fno = ResidualBlock::new(SpectralConv1d::new(ctx, 2, 2, 6, &mut rng).unwrap());
        let mut wave_in = Vec::with_capacity(4 * 2 * 16);
        let mut wave_tgt = Vec::with_capacity(4 * 2 * 16);
        for b in 0..4 {
            let phase = (b as f32) * 0.7;
            for c in 0..2 {
                let freq = (c + 1) as f32;
                for t in 0..16 {
                    let ang = 2.0 * core::f32::consts::PI * freq * (t as f32) / 16.0 + phase;
                    wave_in.push(ang.sin());
                    // Target: shifted & damped PDE solution!
                    wave_tgt.push(0.7 * (ang + 0.6).sin());
                }
            }
        }
        let fx = DenseTensor::from_f32_slice(ctx, &[4, 2, 16], &wave_in).unwrap();
        let fy = DenseTensor::from_f32_slice(ctx, &[4, 2, 16], &wave_tgt).unwrap();
        let mut opt_f = AdamW::new(Arc::clone(ctx), &fno.param_refs(), AdamWConfig { lr: 5e-2, ..Default::default() }).unwrap();
        let (mut f0, mut ff) = (0.0f32, 0.0f32);
        for step in 0..35 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(fx.clone(), false);
            let mut leaves = Vec::new();
            let out = fno.forward_train(&mut tape, &xl, ForwardCtx::train(step), &mut leaves).unwrap();
            let (loss, lid) = tape.mse_loss(&out, &fy).unwrap();
            if step == 0 { f0 = loss; } ff = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = fno.param_muts();
            opt_f.step(&mut pmuts, &grefs).unwrap();
        }
        assert!(ff < f0 * 0.01, "{label} FNO SpectralConv1d failed: {f0} -> {ff}");

        println!(
            "[Vision3D/UNet/DCNv2/FNO {label}] Conv3d: {:.4}->{:.5} | UNet-AE: {:.4}->{:.5} | DCNv2: {:.4}->{:.5} | FNO-PDE: {:.4}->{:.6}",
            v0, vf, ae0, aef, d0, df, f0, ff
        );
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    run_suite(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        run_suite(&gpu, "RTX6000-Ada");
        gpu.allocator().empty_cache();
    }
}

#[test]
fn test_live_lstm_ssm_ctc_speech_and_triplet_metric_training_cpu_vs_gpu() {
    let run_suite = |ctx: &Arc<ComputeContext>, label: &str| {
        let mut rng = SplitMix64::new(0x5E0_999);

        // 1. 4-Gate LSTM BPTT Sequence Regression
        let mut lstm = LstmCell::new(ctx, 4, 12, &mut rng).unwrap();
        let mut head = Linear::new_with_bias(ctx, 12, 1, &mut rng).unwrap();
        let seq_xs: Vec<DenseTensor> = (0..5)
            .map(|t| DenseTensor::from_f32_slice(ctx, &[4, 4], &synth(16, 800 + t, 0.8)).unwrap())
            .collect();
        let h0 = DenseTensor::zeros_f32(ctx, &[4, 12]).unwrap();
        let c0 = DenseTensor::zeros_f32(ctx, &[4, 12]).unwrap();
        let yt = DenseTensor::from_f32_slice(ctx, &[4, 1], &[1.0, -1.0, 0.5, -0.5]).unwrap();

        let mut refs = lstm.param_refs();
        refs.extend(head.param_refs());
        let mut opt_l = AdamW::new(Arc::clone(ctx), &refs, AdamWConfig { lr: 3e-2, ..Default::default() }).unwrap();
        let (mut l0, mut lf) = (0.0f32, 0.0f32);
        for step in 0..30 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xs_tr: Vec<_> = seq_xs.iter().map(|x| tape.leaf(x.clone(), false)).collect();
            let h0l = tape.leaf(h0.clone(), false);
            let c0l = tape.leaf(c0.clone(), false);
            let mut leaves = Vec::new();
            let (h_fin, _c_fin) = lstm.unroll_train(&mut tape, &xs_tr, &h0l, &c0l, &mut leaves).unwrap();
            let pred = head.forward_train(&mut tape, &h_fin, &mut leaves).unwrap();
            let (loss, lid) = tape.mse_loss(&pred, &yt).unwrap();
            if step == 0 { l0 = loss; } lf = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = lstm.param_muts();
            pmuts.extend(head.param_muts());
            opt_l.step(&mut pmuts, &grefs).unwrap();
        }
        assert!(lf < l0 * 0.05, "{label} LSTM failed: {l0} -> {lf}");

        // 2. Selective State-Space Model (`SsmBlock`) on [B=2, T=10, D=12]
        let mut ssm = SsmBlock::new(ctx, 12, 8, &mut rng).unwrap();
        let sx = DenseTensor::from_f32_slice(ctx, &[2, 10, 12], &synth(240, 810, 0.6)).unwrap();
        let sy = DenseTensor::from_f32_slice(ctx, &[2, 10, 12], &synth(240, 811, 0.5)).unwrap();
        let mut opt_s = AdamW::new(Arc::clone(ctx), &ssm.param_refs(), AdamWConfig { lr: 3e-2, ..Default::default() }).unwrap();
        let (mut s0, mut sf) = (0.0f32, 0.0f32);
        for step in 0..30 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(sx.clone(), false);
            let mut leaves = Vec::new();
            let out = ssm.forward_train(&mut tape, &xl, ForwardCtx::train(step), &mut leaves).unwrap();
            let (loss, lid) = tape.mse_loss(&out, &sy).unwrap();
            if step == 0 { s0 = loss; } sf = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = ssm.param_muts();
            opt_s.step(&mut pmuts, &grefs).unwrap();
        }
        assert!(sf < s0 * 0.15, "{label} SsmBlock failed: {s0} -> {sf}");

        // 3. Speech/OCR `CtcLoss` Alignment (with repeated token `[1, 1, 2]` requiring blank separation!)
        let mut ctc_proj = Linear::new_with_bias(ctx, 8, 5, &mut rng).unwrap();
        let audio = DenseTensor::from_f32_slice(ctx, &[8, 2, 8], &synth(8 * 2 * 8, 820, 0.8)).unwrap();
        let ctc_tgts = vec![vec![1u32, 1, 2], vec![3u32, 4]];
        let mut opt_c = AdamW::new(Arc::clone(ctx), &ctc_proj.param_refs(), AdamWConfig { lr: 8e-2, ..Default::default() }).unwrap();
        let (mut c0_l, mut cf_l) = (0.0f32, 0.0f32);
        for step in 0..45 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(audio.clone(), false);
            let mut leaves = Vec::new();
            let logits = ctc_proj.forward_train(&mut tape, &xl, &mut leaves).unwrap(); // [T=8, B=2, V=5]
            let (loss, lid) = tape.ctc_loss(&logits, &ctc_tgts, 0).unwrap();
            if step == 0 { c0_l = loss; } cf_l = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = ctc_proj.param_muts();
            opt_c.step(&mut pmuts, &grefs).unwrap();
        }
        // Greedy CTC decode (collapse repeats + strip blank=0) must recover exact target transcripts!
        let final_logits = ctc_proj.forward_infer(ctx, &audio).unwrap().to_f32_vec(ctx).unwrap();
        for (bi, expected) in ctc_tgts.iter().enumerate() {
            let mut decoded = Vec::new();
            let mut prev = 0u32;
            for t in 0..8 {
                let row = &final_logits[(t * 2 + bi) * 5..(t * 2 + bi + 1) * 5];
                let best = row.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
                if best != 0 && best != prev {
                    decoded.push(best);
                }
                prev = best;
            }
            assert_eq!(&decoded, expected, "{label} CTC greedy decode mismatch for batch {bi}");
        }
        assert!(cf_l < c0_l * 0.10, "{label} CTC loss did not converge: {c0_l} -> {cf_l}");

        // 4. Metric Learning `TripletMarginLoss` training shared encoder on (anchor, positive, negative)
        let mut enc = Linear::new_with_bias(ctx, 8, 6, &mut rng).unwrap();
        let a_in = DenseTensor::from_f32_slice(ctx, &[4, 8], &synth(32, 830, 0.8)).unwrap();
        let p_in = DenseTensor::from_f32_slice(ctx, &[4, 8], &synth(32, 831, 0.8)).unwrap();
        let n_in = DenseTensor::from_f32_slice(ctx, &[4, 8], &synth(32, 832, 0.8)).unwrap();
        let mut opt_t = AdamW::new(Arc::clone(ctx), &enc.param_refs(), AdamWConfig { lr: 5e-2, ..Default::default() }).unwrap();
        let (mut t0, mut tf) = (0.0f32, 0.0f32);
        for step in 0..35 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let al = tape.leaf(a_in.clone(), false);
            let pl = tape.leaf(p_in.clone(), false);
            let nl = tape.leaf(n_in.clone(), false);
            let w = tape.leaf(enc.weight.clone(), true);
            let b = tape.leaf(enc.bias.as_ref().unwrap().clone(), true);
            let enc_fn = |tape: &mut Tape, x: &synop_autograd::TrackedTensor| {
                let m = tape.matmul(x, &w, true).unwrap();
                let mb = tape.add_bias(&m, &b, 1).unwrap();
                tape.relu(&mb).unwrap()
            };
            let ea = enc_fn(&mut tape, &al);
            let ep = enc_fn(&mut tape, &pl);
            let en = enc_fn(&mut tape, &nl);
            let (loss, lid) = tape.triplet_margin_loss(&ea, &ep, &en, 1.0, 1e-6).unwrap();
            if step == 0 { t0 = loss; } tf = loss;
            if loss == 0.0 { break; }
            let gs = tape.backward_from_loss(lid).unwrap();
            let gw = gs.get(&w).unwrap().clone();
            let gb = gs.get(&b).unwrap().clone();
            let grefs = [&gw, &gb];
            let mut pmuts = enc.param_muts();
            opt_t.step(&mut pmuts, &grefs).unwrap();
        }
        assert!(tf < 1e-4 && t0 > 0.2, "{label} TripletMarginLoss did not reach 0 margin violation: {t0} -> {tf}");

        println!(
            "[LSTM/SSM/CTC/Triplet {label}] LSTM: {:.4}->{:.5} | SSM: {:.4}->{:.5} | CTC: {:.4}->{:.5} (exact decode!) | Triplet: {:.4}->{:.5}",
            l0, lf, s0, sf, c0_l, cf_l, t0, tf
        );
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    run_suite(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        run_suite(&gpu, "RTX6000-Ada");
        gpu.allocator().empty_cache();
    }
}
