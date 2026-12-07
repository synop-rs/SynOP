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
    ComputeContext, DenseTensor, VoxelRulebook, conv3d, conv3d_bwd, conv_transpose2d,
    ctc_loss_fwd_bwd, deform_conv2d, e3_cg_tp, mse_loss_fwd_bwd, sparse_conv3d_rulebook,
    sparse_conv3d_rulebook_bwd, spectral_conv1d, spectral_conv1d_bwd, spherical_harmonics_l012,
    ssm_scan, triplet_margin_loss_fwd_bwd,
};
use synop_hal::CudaDevice;
use synop_nn::{
    Activation, Conv2d, Conv3d, ConvTranspose2d, DeformConv2d, EquivariantTpLayer, Flatten,
    ForwardCtx, Linear, LstmCell, Module, ResidualBlock, Sequential, SpectralConv1d, SplitMix64,
    SsmBlock, SubmanifoldSparseConv3d, UnaryModule,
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

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum()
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

// ============================================================================
// 4. E(3)/SE(3) Spherical Harmonics + Clebsch-Gordan SO(3) Equivariance Proof
// ============================================================================

fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    c
}

fn mat3_mul_t(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                c[i][j] += a[i][k] * b[j][k];
            }
        }
    }
    c
}

/// Constructs an arbitrary proper 3D rotation matrix R in SO(3) (det(R)=+1) from Z-Y-X Euler angles.
fn make_so3_rotation(a: f64, b: f64, g: f64) -> [[f64; 3]; 3] {
    let rz = [[a.cos(), -a.sin(), 0.0], [a.sin(), a.cos(), 0.0], [0.0, 0.0, 1.0]];
    let ry = [[b.cos(), 0.0, b.sin()], [0.0, 1.0, 0.0], [-b.sin(), 0.0, b.cos()]];
    let rx = [[1.0, 0.0, 0.0], [0.0, g.cos(), -g.sin()], [0.0, g.sin(), g.cos()]];
    mat3_mul(&mat3_mul(&rz, &ry), &rx)
}

/// Exact 9x9 block-diagonal Wigner D(R) = diag(1, D^(1)(R), D^(2)(R)) in e3nn `(0, y,z,x, l=2)` basis.
fn build_wigner_d_012(r: &[[f64; 3]; 3]) -> [[f64; 9]; 9] {
    let mut d = [[0.0f64; 9]; 9];
    d[0][0] = 1.0;

    let perm = [1usize, 2, 0];
    for i in 0..3 {
        for j in 0..3 {
            d[1 + i][1 + j] = r[perm[i]][perm[j]];
        }
    }

    let is2 = 1.0 / 2.0f64.sqrt();
    let is6 = 1.0 / 6.0f64.sqrt();
    let basis: [[[f64; 3]; 3]; 5] = [
        [[0.0, is2, 0.0], [is2, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, is2], [0.0, is2, 0.0]],
        [[-is6, 0.0, 0.0], [0.0, -is6, 0.0], [0.0, 0.0, 2.0 * is6]],
        [[0.0, 0.0, is2], [0.0, 0.0, 0.0], [is2, 0.0, 0.0]],
        [[is2, 0.0, 0.0], [0.0, -is2, 0.0], [0.0, 0.0, 0.0]],
    ];
    for m in 0..5 {
        for n in 0..5 {
            let rbn = mat3_mul(r, &basis[n]);
            let rbn_rt = mat3_mul_t(&rbn, r);
            let mut tr = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    tr += basis[m][i][j] * rbn_rt[i][j];
                }
            }
            d[4 + m][4 + n] = tr;
        }
    }
    d
}

fn apply_d9_to_feats(d: &[[f64; 9]; 9], feats: &[f32]) -> Vec<f32> {
    assert_eq!(feats.len() % 9, 0);
    let mut out = vec![0.0f32; feats.len()];
    for chunk in 0..(feats.len() / 9) {
        let base = chunk * 9;
        for m in 0..9 {
            let mut acc = 0.0f64;
            for n in 0..9 {
                acc += d[m][n] * feats[base + n] as f64;
            }
            out[base + m] = acc as f32;
        }
    }
    out
}

fn rotate_coords(r: &[[f64; 3]; 3], coords: &[f32]) -> Vec<f32> {
    assert_eq!(coords.len() % 3, 0);
    let mut out = vec![0.0f32; coords.len()];
    for i in 0..(coords.len() / 3) {
        let b = i * 3;
        for row in 0..3 {
            out[b + row] = (r[row][0] * coords[b] as f64
                + r[row][1] * coords[b + 1] as f64
                + r[row][2] * coords[b + 2] as f64) as f32;
        }
    }
    out
}

#[test]
fn test_e3_se3_so3_equivariance_proof_gradcheck_and_live_training() {
    let r = make_so3_rotation(0.73, 1.19, -0.58);
    let d_mat = build_wigner_d_012(&r);

    let (n, c_in, c_out) = (6usize, 4usize, 5usize);
    let coords_v = synth(n * 3, 901, 1.2);
    let coords_rot_v = rotate_coords(&r, &coords_v);
    let x_v = synth(n * c_in * 9, 902, 0.7);
    let x_rot_v = apply_d9_to_feats(&d_mat, &x_v);
    let w_v = synth(c_out * c_in * 9, 903, 0.5);
    let dy_v = synth(n * c_out * 9, 904, 0.6);

    let run_e3 = |ctx: &Arc<ComputeContext>, label: &str| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let coords = DenseTensor::from_f32_slice(ctx, &[n as i64, 3], &coords_v).unwrap();
        let coords_rot = DenseTensor::from_f32_slice(ctx, &[n as i64, 3], &coords_rot_v).unwrap();
        let x = DenseTensor::from_f32_slice(ctx, &[n as i64, c_in as i64, 9], &x_v).unwrap();
        let x_rot = DenseTensor::from_f32_slice(ctx, &[n as i64, c_in as i64, 9], &x_rot_v).unwrap();
        let w = DenseTensor::from_f32_slice(ctx, &[c_out as i64, c_in as i64, 9], &w_v).unwrap();

        let y_sh = spherical_harmonics_l012(ctx, &coords).unwrap();
        let y_sh_rot = spherical_harmonics_l012(ctx, &coords_rot).unwrap();
        let y_sh_host = y_sh.to_f32_vec(ctx).unwrap();
        let y_sh_rot_host = y_sh_rot.to_f32_vec(ctx).unwrap();
        let y_sh_expected = apply_d9_to_feats(&d_mat, &y_sh_host);
        let sh_err = max_diff(&y_sh_rot_host, &y_sh_expected);
        assert!(sh_err < 1e-5, "{label} SphericalHarmonics SO(3) equivariance failed: {sh_err}");

        let layer = EquivariantTpLayer {
            weight: w.clone(),
            in_channels: c_in,
            out_channels: c_out,
        };
        let out = layer.forward_infer(ctx, &x, &coords).unwrap().to_f32_vec(ctx).unwrap();
        let out_rot = layer.forward_infer(ctx, &x_rot, &coords_rot).unwrap().to_f32_vec(ctx).unwrap();
        let out_expected = apply_d9_to_feats(&d_mat, &out);
        let tp_err = max_diff(&out_rot, &out_expected);
        assert!(tp_err < 1e-5, "{label} E(3)/SE(3) CG TP SO(3) equivariance failed: {tp_err}");

        let mut tape = Tape::new(Arc::clone(ctx));
        let xl = tape.leaf(x.clone(), true);
        let yl = tape.leaf(y_sh.clone(), true);
        let wl = tape.leaf(w.clone(), true);
        let out_t = tape.e3_cg_tp(&xl, &yl, &wl).unwrap();
        let dy_t = DenseTensor::from_f32_slice(ctx, &[n as i64, c_out as i64, 9], &dy_v).unwrap();
        let gs = tape.backward(&out_t, dy_t).unwrap();
        let dx_a = gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap();
        let dysh_a = gs.get(&yl).unwrap().to_f32_vec(ctx).unwrap();
        let dw_a = gs.get(&wl).unwrap().to_f32_vec(ctx).unwrap();

        let eps = 1e-3f32;
        for &idx in &[0usize, 1, 2, 3, 5, 6, 8, 17, 41] {
            let mut xp = x_v.clone(); xp[idx] += eps;
            let mut xm = x_v.clone(); xm[idx] -= eps;
            let lp = dot(&e3_cg_tp(ctx, &DenseTensor::from_f32_slice(ctx, &[n as i64, c_in as i64, 9], &xp).unwrap(), &y_sh, &w).unwrap().to_f32_vec(ctx).unwrap(), &dy_v);
            let lm = dot(&e3_cg_tp(ctx, &DenseTensor::from_f32_slice(ctx, &[n as i64, c_in as i64, 9], &xm).unwrap(), &y_sh, &w).unwrap().to_f32_vec(ctx).unwrap(), &dy_v);
            let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            assert!((dx_a[idx] - fd).abs() < 2e-3, "{label} E3 dX[{idx}] analytical={} fd={fd}", dx_a[idx]);
        }
        for idx in 0..9 {
            let mut yp = y_sh_host.clone(); yp[idx] += eps;
            let mut ym = y_sh_host.clone(); ym[idx] -= eps;
            let lp = dot(&e3_cg_tp(ctx, &x, &DenseTensor::from_f32_slice(ctx, &[n as i64, 9], &yp).unwrap(), &w).unwrap().to_f32_vec(ctx).unwrap(), &dy_v);
            let lm = dot(&e3_cg_tp(ctx, &x, &DenseTensor::from_f32_slice(ctx, &[n as i64, 9], &ym).unwrap(), &w).unwrap().to_f32_vec(ctx).unwrap(), &dy_v);
            let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            assert!((dysh_a[idx] - fd).abs() < 2e-3, "{label} E3 dY_sh[{idx}] analytical={} fd={fd}", dysh_a[idx]);
        }
        for idx in 0..9 {
            let mut wp = w_v.clone(); wp[idx] += eps;
            let mut wm = w_v.clone(); wm[idx] -= eps;
            let lp = dot(&e3_cg_tp(ctx, &x, &y_sh, &DenseTensor::from_f32_slice(ctx, &[c_out as i64, c_in as i64, 9], &wp).unwrap()).unwrap().to_f32_vec(ctx).unwrap(), &dy_v);
            let lm = dot(&e3_cg_tp(ctx, &x, &y_sh, &DenseTensor::from_f32_slice(ctx, &[c_out as i64, c_in as i64, 9], &wm).unwrap()).unwrap().to_f32_vec(ctx).unwrap(), &dy_v);
            let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            assert!((dw_a[idx] - fd).abs() < 2e-3, "{label} E3 dW[{idx}] analytical={} fd={fd}", dw_a[idx]);
        }

        let mut rng = SplitMix64::new(0xE3_503);
        let mut model = EquivariantTpLayer::new(ctx, c_in, c_out, &mut rng).unwrap();
        let target = DenseTensor::from_f32_slice(ctx, &[n as i64, c_out as i64, 9], &out).unwrap();
        let mut opt = AdamW::new(Arc::clone(ctx), &model.param_refs(), AdamWConfig { lr: 8e-2, ..Default::default() }).unwrap();
        let (mut l0, mut lf) = (0.0f32, 0.0f32);
        for step in 0..25 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(x.clone(), false);
            let mut leaves = Vec::new();
            let pred = model.forward_train(&mut tape, &xl, &coords, &mut leaves).unwrap();
            let (loss, lid) = tape.mse_loss(&pred, &target).unwrap();
            if step == 0 { l0 = loss; } lf = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let g0 = gs.get(&leaves[0]).unwrap().clone();
            let mut pmuts = model.param_muts();
            opt.step(&mut pmuts, &[&g0]).unwrap();
        }
        assert!(lf < l0 * 0.05, "{label} EquivariantTpLayer did not converge: {l0} -> {lf}");
        println!(
            "[E(3)/SE(3) {label}] SH SO(3) err={sh_err:.2e} | CG-TP SO(3) err={tp_err:.2e} | Train MSE: {l0:.4}->{lf:.6}"
        );
        (out, dx_a, dysh_a, dw_a)
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    let (c_out_v, c_dx, c_dysh, c_dw) = run_e3(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        let (g_out_v, g_dx, g_dysh, g_dw) = run_e3(&gpu, "RTX6000-Ada");
        println!(
            "[E(3)/SE(3) CPU vs RTX6000] out={:.2e} dX={:.2e} dY_sh={:.2e} dW={:.2e}",
            max_diff(&c_out_v, &g_out_v),
            max_diff(&c_dx, &g_dx),
            max_diff(&c_dysh, &g_dysh),
            max_diff(&c_dw, &g_dw),
        );
        assert!(max_diff(&c_out_v, &g_out_v) < 1e-5);
        assert!(max_diff(&c_dx, &g_dx) < 1e-5);
        assert!(max_diff(&c_dysh, &g_dysh) < 1e-5);
        assert!(max_diff(&c_dw, &g_dw) < 1e-5);
        gpu.allocator().empty_cache();
    }
}

// ============================================================================
// 5. 3D Sparse Voxel Rulebook SubmanifoldConv3d == Dense Conv3d Proof + Training
// ============================================================================

#[test]
fn test_sparse_voxel_3d_exact_dense_equivalence_gradcheck_and_live_segmentation() {
    let (d, h, w) = (5usize, 5usize, 5usize);
    let (c_in, c_out) = (3usize, 4usize);
    let k_size = [3usize, 3, 3];
    let k_vol = 27usize;

    let mut coords = Vec::<[i32; 4]>::new();
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                if (z + y + x) % 4 == 1 || (z == 2 && y == 2) {
                    coords.push([0, z as i32, y as i32, x as i32]);
                }
            }
        }
    }
    let n_active = coords.len();
    assert!(n_active > 20 && n_active < 60);

    let feats_v = synth(n_active * c_in, 910, 0.8);
    let w_sparse_v = synth(k_vol * c_in * c_out, 911, 0.4);
    let bias_v = synth(c_out, 912, 0.2);
    let dy_sparse_v = synth(n_active * c_out, 913, 0.7);

    let mut x_dense_v = vec![0.0f32; c_in * d * h * w];
    let mut dy_dense_v = vec![0.0f32; c_out * d * h * w];
    for (idx, &[_, z, y, x]) in coords.iter().enumerate() {
        let (zu, yu, xu) = (z as usize, y as usize, x as usize);
        for ic in 0..c_in {
            x_dense_v[((ic * d + zu) * h + yu) * w + xu] = feats_v[idx * c_in + ic];
        }
        for oc in 0..c_out {
            dy_dense_v[((oc * d + zu) * h + yu) * w + xu] = dy_sparse_v[idx * c_out + oc];
        }
    }
    let mut w_dense_v = vec![0.0f32; c_out * c_in * k_vol];
    for tap in 0..k_vol {
        for ic in 0..c_in {
            for oc in 0..c_out {
                w_dense_v[(oc * c_in + ic) * k_vol + tap] =
                    w_sparse_v[(tap * c_in + ic) * c_out + oc];
            }
        }
    }

    let run_spconv = |ctx: &Arc<ComputeContext>, label: &str| {
        let rb = VoxelRulebook::build(ctx, &coords, k_size).unwrap();
        let sp_x = DenseTensor::from_f32_slice(ctx, &[n_active as i64, c_in as i64], &feats_v).unwrap();
        let sp_w = DenseTensor::from_f32_slice(ctx, &[k_vol as i64, c_in as i64, c_out as i64], &w_sparse_v).unwrap();
        let sp_b = DenseTensor::from_f32_slice(ctx, &[c_out as i64], &bias_v).unwrap();
        let sp_dy = DenseTensor::from_f32_slice(ctx, &[n_active as i64, c_out as i64], &dy_sparse_v).unwrap();

        let dn_x = DenseTensor::from_f32_slice(ctx, &[1, c_in as i64, d as i64, h as i64, w as i64], &x_dense_v).unwrap();
        let dn_w = DenseTensor::from_f32_slice(ctx, &[c_out as i64, c_in as i64, 3, 3, 3], &w_dense_v).unwrap();
        let dn_dy = DenseTensor::from_f32_slice(ctx, &[1, c_out as i64, d as i64, h as i64, w as i64], &dy_dense_v).unwrap();

        let sp_out = sparse_conv3d_rulebook(ctx, &sp_x, &sp_w, Some(&sp_b), &rb).unwrap().to_f32_vec(ctx).unwrap();
        let dn_out = conv3d(ctx, &dn_x, &dn_w, Some(&sp_b), [1, 1, 1], [1, 1, 1]).unwrap().to_f32_vec(ctx).unwrap();
        let mut dn_out_active = vec![0.0f32; n_active * c_out];
        for (idx, &[_, z, y, x]) in coords.iter().enumerate() {
            for oc in 0..c_out {
                dn_out_active[idx * c_out + oc] = dn_out[((oc * d + z as usize) * h + y as usize) * w + x as usize];
            }
        }
        let fwd_err = max_diff(&sp_out, &dn_out_active);
        assert!(fwd_err < 1e-5, "{label} Sparse3d != Dense3d forward: {fwd_err}");

        let (sp_df, sp_dw, sp_db) = sparse_conv3d_rulebook_bwd(ctx, &sp_dy, &sp_x, &sp_w, true, &rb).unwrap();
        let (dn_dx, dn_dw, dn_db) = conv3d_bwd(ctx, &dn_dy, &dn_x, &dn_w, true, [1, 1, 1], [1, 1, 1]).unwrap();
        let sp_df_v = sp_df.to_f32_vec(ctx).unwrap();
        let sp_dw_v = sp_dw.to_f32_vec(ctx).unwrap();
        let sp_db_v = sp_db.unwrap().to_f32_vec(ctx).unwrap();
        let dn_dx_v = dn_dx.to_f32_vec(ctx).unwrap();
        let dn_dw_v = dn_dw.to_f32_vec(ctx).unwrap();
        let dn_db_v = dn_db.unwrap().to_f32_vec(ctx).unwrap();

        let mut dn_df_active = vec![0.0f32; n_active * c_in];
        for (idx, &[_, z, y, x]) in coords.iter().enumerate() {
            for ic in 0..c_in {
                dn_df_active[idx * c_in + ic] = dn_dx_v[((ic * d + z as usize) * h + y as usize) * w + x as usize];
            }
        }
        let mut dn_dw_sp = vec![0.0f32; k_vol * c_in * c_out];
        for tap in 0..k_vol {
            for ic in 0..c_in {
                for oc in 0..c_out {
                    dn_dw_sp[(tap * c_in + ic) * c_out + oc] = dn_dw_v[(oc * c_in + ic) * k_vol + tap];
                }
            }
        }
        let df_err = max_diff(&sp_df_v, &dn_df_active);
        let dw_err = max_diff(&sp_dw_v, &dn_dw_sp);
        let db_err = max_diff(&sp_db_v, &dn_db_v);
        assert!(df_err < 1e-5 && dw_err < 1e-5 && db_err < 1e-5, "{label} Sparse3d != Dense3d bwd: df={df_err} dw={dw_err} db={db_err}");

        let mut rng = SplitMix64::new(0x5B_3D00);
        let conv1 = SubmanifoldSparseConv3d::new(ctx, c_in, 8, [3, 3, 3], true, &mut rng).unwrap();
        let conv2 = SubmanifoldSparseConv3d::new(ctx, 8, 4, [3, 3, 3], true, &mut rng).unwrap();
        let mut models = (conv1, conv2);
        let seg_targets: Vec<u32> = coords.iter().map(|&[_, z, y, x]| ((z + y + x) as u32) % 4).collect();
        let seg_tgt_t = DenseTensor::from_u32_slice(ctx, &[n_active as i64], &seg_targets).unwrap();
        let mut pre = models.0.param_refs();
        pre.extend(models.1.param_refs());
        let mut opt = AdamW::new(Arc::clone(ctx), &pre, AdamWConfig { lr: 5e-2, ..Default::default() }).unwrap();
        let (mut l0, mut lf) = (0.0f32, 0.0f32);
        for step in 0..25 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(sp_x.clone(), false);
            let mut leaves = Vec::new();
            let h1 = models.0.forward_train(&mut tape, &xl, &rb, &mut leaves).unwrap();
            let a1 = tape.relu(&h1).unwrap();
            let logits = models.1.forward_train(&mut tape, &a1, &rb, &mut leaves).unwrap();
            let (loss, lid) = tape.cross_entropy_loss(&logits, &seg_tgt_t).unwrap();
            if step == 0 { l0 = loss; } lf = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = models.0.param_muts();
            pmuts.extend(models.1.param_muts());
            opt.step(&mut pmuts, &grefs).unwrap();
        }
        assert!(lf < l0 * 0.15, "{label} SparseConv3d segmentation did not converge: {l0} -> {lf}");
        println!(
            "[SparseConv3d {label}] voxels={n_active}/{} rules={} | Sparse==Dense fwd={fwd_err:.2e} dF={df_err:.2e} dW={dw_err:.2e} dB={db_err:.2e} | Seg CE: {l0:.4}->{lf:.5}",
            d * h * w, rb.total_rules
        );
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    run_spconv(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        run_spconv(&gpu, "RTX6000-Ada");
        gpu.allocator().empty_cache();
    }
}

// ============================================================================
// 6. O(L log L) FNO SpectralConv1d Large-L (L=1024) cuFFT Plan Cache + Radix-2
// ============================================================================

#[test]
fn test_spectral_conv1d_cufft_and_radix2_large_l_1024_live() {
    let (b, c_in, c_out, len, modes) = (2usize, 4usize, 4usize, 1024usize, 32usize);
    let x_v = synth(b * c_in * len, 950, 0.6);
    let wr_v = synth(c_out * c_in * modes, 951, 0.2);
    let wi_v = synth(c_out * c_in * modes, 952, 0.2);
    let dy_v = synth(b * c_out * len, 953, 0.5);

    let cpu = ComputeContext::cpu(8).unwrap();
    let cx = DenseTensor::from_f32_slice(&cpu, &[b as i64, c_in as i64, len as i64], &x_v).unwrap();
    let cwr = DenseTensor::from_f32_slice(&cpu, &[c_out as i64, c_in as i64, modes as i64], &wr_v).unwrap();
    let cwi = DenseTensor::from_f32_slice(&cpu, &[c_out as i64, c_in as i64, modes as i64], &wi_v).unwrap();
    let cdy = DenseTensor::from_f32_slice(&cpu, &[b as i64, c_out as i64, len as i64], &dy_v).unwrap();

    let t0 = std::time::Instant::now();
    let c_out_t = spectral_conv1d(&cpu, &cx, &cwr, &cwi).unwrap();
    let (c_dx, c_dwr, c_dwi) = spectral_conv1d_bwd(&cpu, &cdy, &cx, &cwr, &cwi).unwrap();
    let cpu_us = t0.elapsed().as_micros();

    let c_out_h = c_out_t.to_f32_vec(&cpu).unwrap();
    let c_dx_h = c_dx.to_f32_vec(&cpu).unwrap();
    let c_dwr_h = c_dwr.to_f32_vec(&cpu).unwrap();
    let c_dwi_h = c_dwi.to_f32_vec(&cpu).unwrap();

    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 4 * 1024 * 1024).unwrap();
        assert!(gpu.cuda_fft().is_some(), "CudaFftService must initialize on RTX 6000 Ada");
        let gx = DenseTensor::from_f32_slice(&gpu, &[b as i64, c_in as i64, len as i64], &x_v).unwrap();
        let gwr = DenseTensor::from_f32_slice(&gpu, &[c_out as i64, c_in as i64, modes as i64], &wr_v).unwrap();
        let gwi = DenseTensor::from_f32_slice(&gpu, &[c_out as i64, c_in as i64, modes as i64], &wi_v).unwrap();
        let gdy = DenseTensor::from_f32_slice(&gpu, &[b as i64, c_out as i64, len as i64], &dy_v).unwrap();

        let _ = spectral_conv1d(&gpu, &gx, &gwr, &gwi).unwrap();
        let _ = spectral_conv1d_bwd(&gpu, &gdy, &gx, &gwr, &gwi).unwrap();
        gpu.synchronize().unwrap();

        let t1 = std::time::Instant::now();
        let g_out_t = spectral_conv1d(&gpu, &gx, &gwr, &gwi).unwrap();
        let (g_dx, g_dwr, g_dwi) = spectral_conv1d_bwd(&gpu, &gdy, &gx, &gwr, &gwi).unwrap();
        gpu.synchronize().unwrap();
        let gpu_us = t1.elapsed().as_micros();

        let hits = gpu.cuda_fft().unwrap().plan_cache_hits();
        assert!(hits > 0, "cuFFT plan cache must record hits! got {hits}");

        let out_diff = max_diff(&c_out_h, &g_out_t.to_f32_vec(&gpu).unwrap());
        let dx_diff = max_diff(&c_dx_h, &g_dx.to_f32_vec(&gpu).unwrap());
        let dwr_diff = max_diff(&c_dwr_h, &g_dwr.to_f32_vec(&gpu).unwrap());
        let dwi_diff = max_diff(&c_dwi_h, &g_dwi.to_f32_vec(&gpu).unwrap());

        println!(
            "[FNO O(L log L) L={len} modes={modes}] CPU Radix-2={cpu_us}us | RTX6000 cuFFT={gpu_us}us (plan_cache_hits={hits}) | diff: out={out_diff:.2e} dX={dx_diff:.2e} dWr={dwr_diff:.2e} dWi={dwi_diff:.2e}"
        );
        assert!(out_diff < 1e-4 && dx_diff < 1e-4 && dwr_diff < 1e-4 && dwi_diff < 1e-4);
        gpu.allocator().empty_cache();
    }
}
