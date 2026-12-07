//! Numerical finite-difference `gradcheck`, CPU vs RTX 6000 Ada GPU backward parity,
//! Mixed-Precision `BF16` Tensor Core MatMul, and 3D/4D Batched GPU `bmm` verification.

use std::sync::Arc;

use synop_compute::{
    ComputeContext, DenseTensor, adamw_step, cast_bf16_to_f32, cast_f32_to_bf16,
    cross_entropy_fwd_bwd, matmul_ex, rmsnorm, rmsnorm_bwd, rope, rope_bwd, sdpa, sdpa_bwd,
    softmax, softmax_bwd, swiglu, swiglu_bwd,
};
use synop_hal::CudaDevice;

fn pick_best_cuda_device() -> Option<Arc<CudaDevice>> {
    let devs = CudaDevice::enumerate_all().ok()?;
    devs.into_iter()
        .max_by_key(|d| d.memory_info().map(|(free, _)| free).unwrap_or(0))
}

fn synth(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(1597334677)) % 1000) as f32;
            (x / 500.0 - 1.0) * scale
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

#[test]
fn test_finite_diff_gradcheck_all_backward_kernels() {
    let cpu = ComputeContext::cpu(8).unwrap();
    let eps_fd = 1e-3f32;

    // 1. RMSNorm backward gradcheck (dx & dweight)
    {
        let (rows, hidden) = (4i64, 16i64);
        let x0 = synth((rows * hidden) as usize, 1, 0.8);
        let w0 = synth(hidden as usize, 2, 1.0);
        let dy0 = synth((rows * hidden) as usize, 3, 0.7);

        let xt = DenseTensor::from_f32_slice(&cpu, &[rows, hidden], &x0).unwrap();
        let wt = DenseTensor::from_f32_slice(&cpu, &[hidden], &w0).unwrap();
        let dyt = DenseTensor::from_f32_slice(&cpu, &[rows, hidden], &dy0).unwrap();
        let (_, rstd) = rmsnorm(&cpu, &xt, &wt, 1e-5).unwrap();
        let (dx, dw) = rmsnorm_bwd(&cpu, &dyt, &xt, &wt, &rstd).unwrap();
        let dx_v = dx.to_f32_vec(&cpu).unwrap();
        let dw_v = dw.to_f32_vec(&cpu).unwrap();

        for idx in [0usize, 5, 19, 63] {
            let mut xp = x0.clone();
            let mut xm = x0.clone();
            xp[idx] += eps_fd;
            xm[idx] -= eps_fd;
            let yp = rmsnorm(&cpu, &DenseTensor::from_f32_slice(&cpu, &[rows, hidden], &xp).unwrap(), &wt, 1e-5).unwrap().0.to_f32_vec(&cpu).unwrap();
            let ym = rmsnorm(&cpu, &DenseTensor::from_f32_slice(&cpu, &[rows, hidden], &xm).unwrap(), &wt, 1e-5).unwrap().0.to_f32_vec(&cpu).unwrap();
            let num = (dot_f64(&yp, &dy0) - dot_f64(&ym, &dy0)) / (2.0 * eps_fd as f64);
            assert!((dx_v[idx] as f64 - num).abs() < 5e-3, "rmsnorm dx[{idx}]: {} vs {num}", dx_v[idx]);
        }
        for idx in [0usize, 7, 15] {
            let mut wp = w0.clone();
            let mut wm = w0.clone();
            wp[idx] += eps_fd;
            wm[idx] -= eps_fd;
            let yp = rmsnorm(&cpu, &xt, &DenseTensor::from_f32_slice(&cpu, &[hidden], &wp).unwrap(), 1e-5).unwrap().0.to_f32_vec(&cpu).unwrap();
            let ym = rmsnorm(&cpu, &xt, &DenseTensor::from_f32_slice(&cpu, &[hidden], &wm).unwrap(), 1e-5).unwrap().0.to_f32_vec(&cpu).unwrap();
            let num = (dot_f64(&yp, &dy0) - dot_f64(&ym, &dy0)) / (2.0 * eps_fd as f64);
            assert!((dw_v[idx] as f64 - num).abs() < 5e-3, "rmsnorm dw[{idx}]: {} vs {num}", dw_v[idx]);
        }
    }

    // 2. RoPE backward gradcheck
    {
        let dims = [1i64, 2, 4, 8];
        let x0 = synth(64, 11, 0.8);
        let dy0 = synth(64, 12, 0.7);
        let dx = rope_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &dims, &dy0).unwrap(), 10000.0, 3).unwrap().to_f32_vec(&cpu).unwrap();
        for idx in [0usize, 13, 37, 63] {
            let mut xp = x0.clone();
            let mut xm = x0.clone();
            xp[idx] += eps_fd;
            xm[idx] -= eps_fd;
            let yp = rope(&cpu, &DenseTensor::from_f32_slice(&cpu, &dims, &xp).unwrap(), 10000.0, 3).unwrap().to_f32_vec(&cpu).unwrap();
            let ym = rope(&cpu, &DenseTensor::from_f32_slice(&cpu, &dims, &xm).unwrap(), 10000.0, 3).unwrap().to_f32_vec(&cpu).unwrap();
            let num = (dot_f64(&yp, &dy0) - dot_f64(&ym, &dy0)) / (2.0 * eps_fd as f64);
            assert!((dx[idx] as f64 - num).abs() < 5e-3, "rope dx[{idx}]");
        }
    }

    // 3. Softmax & SwiGLU backward gradcheck
    {
        let x0 = synth(32, 21, 1.0);
        let dy0 = synth(32, 22, 0.7);
        let y = softmax(&cpu, &DenseTensor::from_f32_slice(&cpu, &[4, 8], &x0).unwrap()).unwrap();
        let dx = softmax_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[4, 8], &dy0).unwrap(), &y).unwrap().to_f32_vec(&cpu).unwrap();
        for idx in [0usize, 7, 17, 31] {
            let mut xp = x0.clone();
            let mut xm = x0.clone();
            xp[idx] += eps_fd;
            xm[idx] -= eps_fd;
            let yp = softmax(&cpu, &DenseTensor::from_f32_slice(&cpu, &[4, 8], &xp).unwrap()).unwrap().to_f32_vec(&cpu).unwrap();
            let ym = softmax(&cpu, &DenseTensor::from_f32_slice(&cpu, &[4, 8], &xm).unwrap()).unwrap().to_f32_vec(&cpu).unwrap();
            let num = (dot_f64(&yp, &dy0) - dot_f64(&ym, &dy0)) / (2.0 * eps_fd as f64);
            assert!((dx[idx] as f64 - num).abs() < 5e-3, "softmax dx[{idx}]");
        }

        let g0 = synth(32, 31, 1.0);
        let u0 = synth(32, 32, 1.0);
        let (dg, du) = swiglu_bwd(
            &cpu,
            &DenseTensor::from_f32_slice(&cpu, &[32], &dy0).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[32], &g0).unwrap(),
            &DenseTensor::from_f32_slice(&cpu, &[32], &u0).unwrap(),
        )
        .unwrap();
        let dg_v = dg.to_f32_vec(&cpu).unwrap();
        let du_v = du.to_f32_vec(&cpu).unwrap();
        for idx in [0usize, 11, 31] {
            let mut gp = g0.clone();
            let mut gm = g0.clone();
            gp[idx] += eps_fd;
            gm[idx] -= eps_fd;
            let ut = DenseTensor::from_f32_slice(&cpu, &[32], &u0).unwrap();
            let yp = swiglu(&cpu, &DenseTensor::from_f32_slice(&cpu, &[32], &gp).unwrap(), &ut).unwrap().to_f32_vec(&cpu).unwrap();
            let ym = swiglu(&cpu, &DenseTensor::from_f32_slice(&cpu, &[32], &gm).unwrap(), &ut).unwrap().to_f32_vec(&cpu).unwrap();
            let num = (dot_f64(&yp, &dy0) - dot_f64(&ym, &dy0)) / (2.0 * eps_fd as f64);
            assert!((dg_v[idx] as f64 - num).abs() < 5e-3, "swiglu dg[{idx}]");

            let mut up_p = u0.clone();
            let mut up_m = u0.clone();
            up_p[idx] += eps_fd;
            up_m[idx] -= eps_fd;
            let gt = DenseTensor::from_f32_slice(&cpu, &[32], &g0).unwrap();
            let yp = swiglu(&cpu, &gt, &DenseTensor::from_f32_slice(&cpu, &[32], &up_p).unwrap()).unwrap().to_f32_vec(&cpu).unwrap();
            let ym = swiglu(&cpu, &gt, &DenseTensor::from_f32_slice(&cpu, &[32], &up_m).unwrap()).unwrap().to_f32_vec(&cpu).unwrap();
            let num = (dot_f64(&yp, &dy0) - dot_f64(&ym, &dy0)) / (2.0 * eps_fd as f64);
            assert!((du_v[idx] as f64 - num).abs() < 5e-3, "swiglu du[{idx}]");
        }
    }

    // 4. Causal GQA Flash SDPA backward gradcheck (dQ, dK, dV)!
    {
        let (b, hq, hkv, s, d) = (1i64, 4i64, 2i64, 6i64, 8i64);
        let q0 = synth((b * hq * s * d) as usize, 41, 0.6);
        let k0 = synth((b * hkv * s * d) as usize, 42, 0.6);
        let v0 = synth((b * hkv * s * d) as usize, 43, 0.6);
        let do0 = synth((b * hq * s * d) as usize, 44, 0.6);

        let qt = DenseTensor::from_f32_slice(&cpu, &[b, hq, s, d], &q0).unwrap();
        let kt = DenseTensor::from_f32_slice(&cpu, &[b, hkv, s, d], &k0).unwrap();
        let vt = DenseTensor::from_f32_slice(&cpu, &[b, hkv, s, d], &v0).unwrap();
        let dot = DenseTensor::from_f32_slice(&cpu, &[b, hq, s, d], &do0).unwrap();
        let (ot, lse) = sdpa(&cpu, &qt, &kt, &vt, true).unwrap();
        let (dq, dk, dv) = sdpa_bwd(&cpu, &dot, &qt, &kt, &vt, &ot, &lse, true).unwrap();
        let dq_v = dq.to_f32_vec(&cpu).unwrap();
        let dk_v = dk.to_f32_vec(&cpu).unwrap();
        let dv_v = dv.to_f32_vec(&cpu).unwrap();

        for idx in [0usize, 19, 95, 191] {
            let mut qp = q0.clone();
            let mut qm = q0.clone();
            qp[idx] += eps_fd;
            qm[idx] -= eps_fd;
            let op = sdpa(&cpu, &DenseTensor::from_f32_slice(&cpu, &[b, hq, s, d], &qp).unwrap(), &kt, &vt, true).unwrap().0.to_f32_vec(&cpu).unwrap();
            let om = sdpa(&cpu, &DenseTensor::from_f32_slice(&cpu, &[b, hq, s, d], &qm).unwrap(), &kt, &vt, true).unwrap().0.to_f32_vec(&cpu).unwrap();
            let num = (dot_f64(&op, &do0) - dot_f64(&om, &do0)) / (2.0 * eps_fd as f64);
            assert!((dq_v[idx] as f64 - num).abs() < 5e-3, "sdpa dQ[{idx}]: {} vs {num}", dq_v[idx]);
        }
        for idx in [0usize, 17, 55, 95] {
            let mut kp = k0.clone();
            let mut km = k0.clone();
            kp[idx] += eps_fd;
            km[idx] -= eps_fd;
            let op = sdpa(&cpu, &qt, &DenseTensor::from_f32_slice(&cpu, &[b, hkv, s, d], &kp).unwrap(), &vt, true).unwrap().0.to_f32_vec(&cpu).unwrap();
            let om = sdpa(&cpu, &qt, &DenseTensor::from_f32_slice(&cpu, &[b, hkv, s, d], &km).unwrap(), &vt, true).unwrap().0.to_f32_vec(&cpu).unwrap();
            let num = (dot_f64(&op, &do0) - dot_f64(&om, &do0)) / (2.0 * eps_fd as f64);
            assert!((dk_v[idx] as f64 - num).abs() < 5e-3, "sdpa dK[{idx}]: {} vs {num}", dk_v[idx]);

            let mut vp = v0.clone();
            let mut vm = v0.clone();
            vp[idx] += eps_fd;
            vm[idx] -= eps_fd;
            let op = sdpa(&cpu, &qt, &kt, &DenseTensor::from_f32_slice(&cpu, &[b, hkv, s, d], &vp).unwrap(), true).unwrap().0.to_f32_vec(&cpu).unwrap();
            let om = sdpa(&cpu, &qt, &kt, &DenseTensor::from_f32_slice(&cpu, &[b, hkv, s, d], &vm).unwrap(), true).unwrap().0.to_f32_vec(&cpu).unwrap();
            let num = (dot_f64(&op, &do0) - dot_f64(&om, &do0)) / (2.0 * eps_fd as f64);
            assert!((dv_v[idx] as f64 - num).abs() < 5e-3, "sdpa dV[{idx}]: {} vs {num}", dv_v[idx]);
        }
    }

    // 5. Cross-Entropy forward+backward gradcheck
    {
        let (n, v) = (4i64, 12i64);
        let z0 = synth((n * v) as usize, 51, 1.0);
        let tgts = [2u32, 7, 0, 11];
        let tt = DenseTensor::from_u32_slice(&cpu, &[n], &tgts).unwrap();
        let (_, dz) = cross_entropy_fwd_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[n, v], &z0).unwrap(), &tt).unwrap();
        let dz_v = dz.to_f32_vec(&cpu).unwrap();
        for idx in [0usize, 2, 19, 47] {
            let mut zp = z0.clone();
            let mut zm = z0.clone();
            zp[idx] += eps_fd;
            zm[idx] -= eps_fd;
            let lp = cross_entropy_fwd_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[n, v], &zp).unwrap(), &tt).unwrap().0;
            let lm = cross_entropy_fwd_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[n, v], &zm).unwrap(), &tt).unwrap().0;
            let num = ((lp - lm) as f64) / (2.0 * eps_fd as f64);
            assert!((dz_v[idx] as f64 - num).abs() < 5e-3, "ce dlogits[{idx}]: {} vs {num}", dz_v[idx]);
        }
    }
    println!("[L1 Finite-Diff Gradcheck] RMSNorm, RoPE, Softmax, SwiGLU, Causal GQA Flash SDPA (dQ/dK/dV), CrossEntropy ALL PASS");
}

#[test]
fn test_bf16_tc_matmul_3d_bmm_and_all_backward_cpu_vs_rtx6000_ada() {
    let Some(dev) = pick_best_cuda_device() else {
        return;
    };
    let cpu = ComputeContext::cpu(16).unwrap();
    let gpu = ComputeContext::cuda(dev, 2 * 1024 * 1024).unwrap();

    // 1. Mixed-Precision BF16 Cast + BF16 Tensor Core MatMul (CPU vs RTX 6000 Ada cuBLASLt)
    let a_raw = synth(128 * 256, 71, 0.5);
    let b_raw = synth(256 * 256, 72, 0.5);
    let a_bf_c = cast_f32_to_bf16(&cpu, &DenseTensor::from_f32_slice(&cpu, &[128, 256], &a_raw).unwrap()).unwrap();
    let b_bf_c = cast_f32_to_bf16(&cpu, &DenseTensor::from_f32_slice(&cpu, &[256, 256], &b_raw).unwrap()).unwrap();
    let a_bf_g = cast_f32_to_bf16(&gpu, &DenseTensor::from_f32_slice(&gpu, &[128, 256], &a_raw).unwrap()).unwrap();
    let b_bf_g = cast_f32_to_bf16(&gpu, &DenseTensor::from_f32_slice(&gpu, &[256, 256], &b_raw).unwrap()).unwrap();
    assert_eq!(a_bf_c.to_bf16_vec(&cpu).unwrap(), a_bf_g.to_bf16_vec(&gpu).unwrap());

    let y_bf_c = cast_bf16_to_f32(&cpu, &matmul_ex(&cpu, &a_bf_c, &b_bf_c, false, true).unwrap()).unwrap().to_f32_vec(&cpu).unwrap();
    let y_bf_g = cast_bf16_to_f32(&gpu, &matmul_ex(&gpu, &a_bf_g, &b_bf_g, false, true).unwrap()).unwrap().to_f32_vec(&gpu).unwrap();
    let bf16_diff = max_diff(&y_bf_c, &y_bf_g);
    assert!(bf16_diff < 5e-2, "BF16 TC matmul CPU vs GPU diff={bf16_diff}");

    // 2. 3D Batched GPU BMM + transpose_a MatMul
    let ba_raw = synth(4 * 32 * 48, 81, 0.5);
    let bb_raw = synth(4 * 32 * 64, 82, 0.5);
    let bmm_c = matmul_ex(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[4, 32, 48], &ba_raw).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[4, 32, 64], &bb_raw).unwrap(),
        true,
        false,
    )
    .unwrap()
    .to_f32_vec(&cpu)
    .unwrap();
    let bmm_g = matmul_ex(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[4, 32, 48], &ba_raw).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[4, 32, 64], &bb_raw).unwrap(),
        true,
        false,
    )
    .unwrap()
    .to_f32_vec(&gpu)
    .unwrap();
    let bmm_diff = max_diff(&bmm_c, &bmm_g);
    assert!(bmm_diff < 1e-4, "3D transpose_a BMM CPU vs GPU diff={bmm_diff}");

    // 3. Causal GQA Flash SDPA Backward CPU vs RTX 6000 Ada GPU parity
    let (b, hq, hkv, s, d) = (2i64, 8i64, 2i64, 32i64, 64i64);
    let q0 = synth((b * hq * s * d) as usize, 91, 0.5);
    let k0 = synth((b * hkv * s * d) as usize, 92, 0.5);
    let v0 = synth((b * hkv * s * d) as usize, 93, 0.5);
    let do0 = synth((b * hq * s * d) as usize, 94, 0.5);

    let (qc, kc, vc, doc) = (
        DenseTensor::from_f32_slice(&cpu, &[b, hq, s, d], &q0).unwrap(),
        DenseTensor::from_f32_slice(&cpu, &[b, hkv, s, d], &k0).unwrap(),
        DenseTensor::from_f32_slice(&cpu, &[b, hkv, s, d], &v0).unwrap(),
        DenseTensor::from_f32_slice(&cpu, &[b, hq, s, d], &do0).unwrap(),
    );
    let (oc, lsec) = sdpa(&cpu, &qc, &kc, &vc, true).unwrap();
    let (dqc, dkc, dvc) = sdpa_bwd(&cpu, &doc, &qc, &kc, &vc, &oc, &lsec, true).unwrap();

    let (qg, kg, vg, dog) = (
        DenseTensor::from_f32_slice(&gpu, &[b, hq, s, d], &q0).unwrap(),
        DenseTensor::from_f32_slice(&gpu, &[b, hkv, s, d], &k0).unwrap(),
        DenseTensor::from_f32_slice(&gpu, &[b, hkv, s, d], &v0).unwrap(),
        DenseTensor::from_f32_slice(&gpu, &[b, hq, s, d], &do0).unwrap(),
    );
    let (og, lseg) = sdpa(&gpu, &qg, &kg, &vg, true).unwrap();
    let (dqg, dkg, dvg) = sdpa_bwd(&gpu, &dog, &qg, &kg, &vg, &og, &lseg, true).unwrap();

    let dq_diff = max_diff(&dqc.to_f32_vec(&cpu).unwrap(), &dqg.to_f32_vec(&gpu).unwrap());
    let dk_diff = max_diff(&dkc.to_f32_vec(&cpu).unwrap(), &dkg.to_f32_vec(&gpu).unwrap());
    let dv_diff = max_diff(&dvc.to_f32_vec(&cpu).unwrap(), &dvg.to_f32_vec(&gpu).unwrap());
    assert!(dq_diff < 1e-4 && dk_diff < 1e-4 && dv_diff < 1e-4);

    // 4. Cross-Entropy + AdamW Step CPU vs GPU parity
    let logits0 = synth(32 * 64, 95, 1.0);
    let tgts0: Vec<u32> = (0..32).map(|i| (i * 7) % 64).collect();
    let (lc, dlc) = cross_entropy_fwd_bwd(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[32, 64], &logits0).unwrap(),
        &DenseTensor::from_u32_slice(&cpu, &[32], &tgts0).unwrap(),
    )
    .unwrap();
    let (lg, dlg) = cross_entropy_fwd_bwd(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[32, 64], &logits0).unwrap(),
        &DenseTensor::from_u32_slice(&gpu, &[32], &tgts0).unwrap(),
    )
    .unwrap();
    assert!((lc - lg).abs() < 1e-5);
    let ce_diff = max_diff(&dlc.to_f32_vec(&cpu).unwrap(), &dlg.to_f32_vec(&gpu).unwrap());
    assert!(ce_diff < 1e-5);

    let p0 = synth(256, 96, 1.0);
    let g0 = synth(256, 97, 0.1);
    let mut pc = DenseTensor::from_f32_slice(&cpu, &[256], &p0).unwrap();
    let mut mc = DenseTensor::zeros_f32(&cpu, &[256]).unwrap();
    let mut vc2 = DenseTensor::zeros_f32(&cpu, &[256]).unwrap();
    adamw_step(&cpu, &mut pc, &DenseTensor::from_f32_slice(&cpu, &[256], &g0).unwrap(), &mut mc, &mut vc2, 1e-3, 0.9, 0.999, 1e-8, 0.01, 1).unwrap();

    let mut pg = DenseTensor::from_f32_slice(&gpu, &[256], &p0).unwrap();
    let mut mg = DenseTensor::zeros_f32(&gpu, &[256]).unwrap();
    let mut vg2 = DenseTensor::zeros_f32(&gpu, &[256]).unwrap();
    adamw_step(&gpu, &mut pg, &DenseTensor::from_f32_slice(&gpu, &[256], &g0).unwrap(), &mut mg, &mut vg2, 1e-3, 0.9, 0.999, 1e-8, 0.01, 1).unwrap();
    let adam_diff = max_diff(&pc.to_f32_vec(&cpu).unwrap(), &pg.to_f32_vec(&gpu).unwrap());
    assert!(adam_diff < 1e-6);

    println!(
        "[L1 BF16/BMM/Backward CPU vs RTX 6000 Ada] BF16 TC diff={bf16_diff:.2e} | 3D BMM diff={bmm_diff:.2e} | SDPA bwd dQ={dq_diff:.2e}/dK={dk_diff:.2e}/dV={dv_diff:.2e} | CE diff={ce_diff:.2e} | AdamW diff={adam_diff:.2e} PASS"
    );
    gpu.allocator().empty_cache();
}
