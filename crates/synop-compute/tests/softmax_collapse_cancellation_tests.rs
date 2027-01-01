//! Regression suite for Barron et al. ("A Fix for Softmax and Cross-Entropy", arXiv:2610.31642):
//! 1. Softmax Collapse (Sec. 2): high-confidence logits (`[9.0, -9.0, -9.0]` and extreme margins
//!    up to `m = 60` far beyond FP32's 16.6 cliff) preserve non-zero target gradient and zero-sum
//!    invariants across `log_softmax`, `softmax_bwd`, `log_softmax_bwd`, `cross_entropy_fwd_bwd`,
//!    and `cross_entropy_ex_fwd_bwd`.
//! 2. Softmax Cancellation (Sec. 3): `soft_target_cross_entropy_fwd_bwd` matches exact f64
//!    distillation gradients when `z_S ~= z_T` (`z_T = [2, 1, 0]`, `delta = [-1e-7, 1e-7, 0]`),
//!    yields bit-exact `0.0` gradients when `z_S == z_T + const`, and passes central finite-diff.
//! 3. Pure-CPU NVRTC compilation verification of the upgraded CUDA kernels in `l1_elem_norm.cu`
//!    and `optim.cu` when `libnvrtc` is available.

use synop_compute::*;
use synop_hal::NvrtcCompiler;

#[test]
fn test_barron_sec2_softmax_collapse_fixed_on_default_kernels() {
    let ctx = ComputeContext::cpu(2).unwrap();
    // Exact paper example: z = [9.0, -9.0, -9.0], t = 0 (margin = 18 > FP32 16.6 collapse cliff)
    let z = DenseTensor::from_f32_slice(&ctx, &[1, 3], &[9.0, -9.0, -9.0]).unwrap();
    let t = DenseTensor::from_u32_slice(&ctx, &[1], &[0]).unwrap();
    let expected_small = 2.0f64 * (-18.0f64).exp(); // 3.0459959489e-8
    let expected_each = (-18.0f64).exp(); // 1.5229979745e-8

    // 1. log_softmax(z): must NOT round z[0] to 0.0!
    let lsm = log_softmax(&ctx, &z).unwrap().to_f32_vec(&ctx).unwrap();
    assert!(
        lsm[0] < 0.0 && ((lsm[0] as f64) + expected_small).abs() < 1e-12,
        "log_softmax collapsed at argmax: got {:?}",
        lsm
    );
    assert!(((lsm[1] as f64) + 18.0).abs() < 1e-5);
    assert!(((lsm[2] as f64) + 18.0).abs() < 1e-5);

    // 2. softmax_bwd(dy=[1,0,0], y=softmax(z)): must yield [+3.046e-8, -1.523e-8, -1.523e-8]
    let sm = softmax(&ctx, &z).unwrap();
    let dy_sm = DenseTensor::from_f32_slice(&ctx, &[1, 3], &[1.0, 0.0, 0.0]).unwrap();
    let dx_sm = softmax_bwd(&ctx, &dy_sm, &sm).unwrap().to_f32_vec(&ctx).unwrap();
    assert!(
        ((dx_sm[0] as f64) - expected_small).abs() < 1e-12,
        "softmax_bwd collapsed at argmax: got {:?}",
        dx_sm
    );
    assert!(((dx_sm[1] as f64) + expected_each).abs() < 1e-12);
    assert!(((dx_sm[2] as f64) + expected_each).abs() < 1e-12);
    let sm_sum: f64 = dx_sm.iter().map(|&v| v as f64).sum();
    assert!(sm_sum.abs() < 1e-14, "softmax_bwd zero-sum broken: {sm_sum:e}");

    // 3. log_softmax_bwd(dy=[-1,0,0], y=log_softmax(z)): must yield [-3.046e-8, +1.523e-8, +1.523e-8]
    let lsm_t = log_softmax(&ctx, &z).unwrap();
    let dy_lsm = DenseTensor::from_f32_slice(&ctx, &[1, 3], &[-1.0, 0.0, 0.0]).unwrap();
    let dx_lsm = log_softmax_bwd(&ctx, &dy_lsm, &lsm_t).unwrap().to_f32_vec(&ctx).unwrap();
    assert!(
        ((dx_lsm[0] as f64) + expected_small).abs() < 1e-12,
        "log_softmax_bwd collapsed at argmax: got {:?}",
        dx_lsm
    );
    assert!(((dx_lsm[1] as f64) - expected_each).abs() < 1e-12);
    let lsm_sum: f64 = dx_lsm.iter().map(|&v| v as f64).sum();
    assert!(lsm_sum.abs() < 1e-14, "log_softmax_bwd zero-sum broken: {lsm_sum:e}");

    // 4. cross_entropy_fwd_bwd(z, t=0): must yield loss=3.046e-8 and non-zero target grad
    let (ce_loss, ce_grad_t) = cross_entropy_fwd_bwd(&ctx, &z, &t).unwrap();
    let ce_grad = ce_grad_t.to_f32_vec(&ctx).unwrap();
    assert!(
        ((ce_loss as f64) - expected_small).abs() < 1e-12,
        "cross_entropy loss collapsed: {ce_loss:e}"
    );
    assert!(
        ((ce_grad[0] as f64) + expected_small).abs() < 1e-12,
        "cross_entropy target grad collapsed: {:?}",
        ce_grad
    );
    let ce_sum: f64 = ce_grad.iter().map(|&v| v as f64).sum();
    assert!(ce_sum.abs() < 1e-14, "cross_entropy zero-sum broken: {ce_sum:e}");

    // 5. cross_entropy_ex_fwd_bwd (hard eps=0.0 and label-smoothed eps=0.1)
    let (ce_ex_loss, ce_ex_g0) =
        cross_entropy_ex_fwd_bwd(&ctx, &z, &t, None, 0.0, LossReduction::Mean).unwrap();
    let ce_ex_v0 = ce_ex_g0.to_f32_vec(&ctx).unwrap();
    assert!(((ce_ex_loss as f64) - expected_small).abs() < 1e-12);
    assert!(((ce_ex_v0[0] as f64) + expected_small).abs() < 1e-12);

    let (_, ce_ex_gs) =
        cross_entropy_ex_fwd_bwd(&ctx, &z, &t, None, 0.1, LossReduction::Mean).unwrap();
    let ce_ex_vs = ce_ex_gs.to_f32_vec(&ctx).unwrap();
    let smooth_sum: f64 = ce_ex_vs.iter().map(|&v| v as f64).sum();
    assert!(smooth_sum.abs() < 1e-7, "label-smoothed zero-sum broken: {smooth_sum:e}");

    // 6. Extreme margins (m = 20, 40, 60) + high-confidence WRONG target ([-100, 100, 0], t=0)
    for margin in [20.0f32, 40.0, 60.0] {
        let zm = DenseTensor::from_f32_slice(&ctx, &[1, 3], &[margin, 0.0, 0.0]).unwrap();
        let (loss_m, gm_t) = cross_entropy_fwd_bwd(&ctx, &zm, &t).unwrap();
        let gm = gm_t.to_f32_vec(&ctx).unwrap();
        assert!(loss_m > 0.0 && loss_m.is_finite(), "margin {margin} loss collapsed: {loss_m:e}");
        assert!(gm[0] < 0.0 && gm[0].is_finite(), "margin {margin} target grad collapsed: {:?}", gm);
        let s: f64 = gm.iter().map(|&v| v as f64).sum();
        assert!(s.abs() <= 1e-12 * gm[0].abs() as f64 + 1e-35);
    }
    let z_wrong = DenseTensor::from_f32_slice(&ctx, &[1, 3], &[-100.0, 100.0, 0.0]).unwrap();
    let (loss_w, gw_t) = cross_entropy_fwd_bwd(&ctx, &z_wrong, &t).unwrap();
    let gw = gw_t.to_f32_vec(&ctx).unwrap();
    assert!((loss_w - 200.0).abs() < 1e-4, "wrong target loss={loss_w}");
    assert!((gw[0] + 1.0).abs() < 1e-6 && (gw[1] - 1.0).abs() < 1e-6 && gw[2].abs() < 1e-6);
}

#[test]
fn test_barron_sec3_softmax_cancellation_fixed_on_soft_target_ce() {
    let ctx = ComputeContext::cpu(2).unwrap();

    // Exact paper example: z_T = [2.0, 1.0, 0.0], z_S = z_T + [-1e-7, 1e-7, 0.0]
    // Exact f64 gradient: [-4.595504e-8, 4.144190e-8, 4.513142e-9]
    let z_t_vals = [2.0f32, 1.0, 0.0];
    let z_s_vals = [2.0f32 - 1e-7, 1.0f32 + 1e-7, 0.0f32];
    let z_t = DenseTensor::from_f32_slice(&ctx, &[1, 3], &z_t_vals).unwrap();
    let z_s = DenseTensor::from_f32_slice(&ctx, &[1, 3], &z_s_vals).unwrap();
    let (loss, g_t) = soft_target_cross_entropy_fwd_bwd(&ctx, &z_s, &z_t).unwrap();
    let g = g_t.to_f32_vec(&ctx).unwrap();
    assert!(loss.is_finite() && loss > 0.0);

    // Note: in f32, 2.0f32 - 1e-7f32 rounds to 1.9999999f32 (-1.1920929e-7), so compute exact f64
    // reference from the ACTUAL f32 inputs passed into the kernel!
    let p_f64: Vec<f64> = {
        let mx = z_t_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let exps: Vec<f64> = z_t_vals.iter().map(|&v| (v as f64 - mx).exp()).collect();
        let s: f64 = exps.iter().sum();
        exps.into_iter().map(|e| e / s).collect()
    };
    let q_f64: Vec<f64> = {
        let mx = z_s_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let exps: Vec<f64> = z_s_vals.iter().map(|&v| (v as f64 - mx).exp()).collect();
        let s: f64 = exps.iter().sum();
        exps.into_iter().map(|e| e / s).collect()
    };
    for i in 0..3 {
        let ref_g = q_f64[i] - p_f64[i];
        assert!(
            ((g[i] as f64) - ref_g).abs() < 1e-12,
            "idx {i}: got {:e}, ref {:e}",
            g[i],
            ref_g
        );
    }
    let g_sum: f64 = g.iter().map(|&v| v as f64).sum();
    assert!(g_sum.abs() < 1e-14, "soft_target_ce zero-sum broken: {g_sum:e}");

    // Identical student & teacher logits (and constant-shifted logits): MUST produce exact 0.0!
    for shift in [0.0f32, 42.5, -17.25] {
        let zs_eq = DenseTensor::from_f32_slice(
            &ctx,
            &[1, 3],
            &[2.0 + shift, 1.0 + shift, 0.0 + shift],
        )
        .unwrap();
        let (_, g_eq_t) = soft_target_cross_entropy_fwd_bwd(&ctx, &zs_eq, &z_t).unwrap();
        let g_eq = g_eq_t.to_f32_vec(&ctx).unwrap();
        for (i, &gv) in g_eq.iter().enumerate() {
            assert!(
                gv.abs() <= 1e-15,
                "shift={shift} idx={i}: expected 0 gradient, got {gv:e}"
            );
        }
    }

    // Large separation (triggers overflow-safe fallback path)
    let zt_far = DenseTensor::from_f32_slice(&ctx, &[1, 3], &[50.0, -50.0, 0.0]).unwrap();
    let zs_far = DenseTensor::from_f32_slice(&ctx, &[1, 3], &[-50.0, 50.0, 0.0]).unwrap();
    let (loss_far, g_far_t) = soft_target_cross_entropy_fwd_bwd(&ctx, &zs_far, &zt_far).unwrap();
    let g_far = g_far_t.to_f32_vec(&ctx).unwrap();
    assert!(loss_far.is_finite() && (loss_far - 100.0).abs() < 1e-3);
    assert!((g_far[0] + 1.0).abs() < 1e-6 && (g_far[1] - 1.0).abs() < 1e-6);

    // Central finite-difference check on batched [2, 5] logits
    let mut zs_b = vec![0.4f32, -1.2, 2.3, 0.1, -0.7, -0.5, 1.8, -0.2, 0.9, -1.4];
    let zt_b = vec![0.7f32, -0.8, 1.9, -0.3, -0.1, -0.9, 1.2, 0.4, 0.6, -1.1];
    let zt_bt = DenseTensor::from_f32_slice(&ctx, &[2, 5], &zt_b).unwrap();
    let zs_bt = DenseTensor::from_f32_slice(&ctx, &[2, 5], &zs_b).unwrap();
    let (_, g_ana_t) = soft_target_cross_entropy_fwd_bwd(&ctx, &zs_bt, &zt_bt).unwrap();
    let g_ana = g_ana_t.to_f32_vec(&ctx).unwrap();
    let eps = 1e-3f32;
    let mut max_err = 0.0f32;
    for i in 0..zs_b.len() {
        let orig = zs_b[i];
        zs_b[i] = orig + eps;
        let lp = soft_target_cross_entropy_fwd_bwd(
            &ctx,
            &DenseTensor::from_f32_slice(&ctx, &[2, 5], &zs_b).unwrap(),
            &zt_bt,
        )
        .unwrap()
        .0;
        zs_b[i] = orig - eps;
        let lm = soft_target_cross_entropy_fwd_bwd(
            &ctx,
            &DenseTensor::from_f32_slice(&ctx, &[2, 5], &zs_b).unwrap(),
            &zt_bt,
        )
        .unwrap()
        .0;
        zs_b[i] = orig;
        let fd = (lp - lm) / (2.0 * eps);
        max_err = max_err.max((g_ana[i] - fd).abs());
    }
    assert!(max_err < 1e-4, "soft_target_ce finite-diff max_err={max_err:e}");
    println!("[Barron arXiv:2610.31642] Softmax Collapse + Cancellation CPU verified (fd_max_err={max_err:e})");
}

#[test]
fn test_barron_upgraded_cuda_shaders_nvrtc_compile() {
    let Some(nvrtc) = NvrtcCompiler::probe_and_load() else {
        println!("Skipping NVRTC shader compile check: libnvrtc unavailable");
        return;
    };
    let common = include_str!("../src/kernels/shaders/common_ptx.cuh");
    let l1_src = format!(
        "{common}\n{}",
        include_str!("../src/kernels/cuda/shaders/l1_elem_norm.cu")
    );
    let ptx_l1 = nvrtc
        .compile_to_ptx(&l1_src, "l1_elem_norm.cu", 89)
        .expect("l1_elem_norm.cu NVRTC compile failed");
    let ptx_l1_str = String::from_utf8_lossy(&ptx_l1);
    for sym in [
        "synop_softmax_f32",
        "synop_softmax_bwd_f32",
        "synop_cross_entropy_fwd_bwd_f32",
    ] {
        assert!(
            ptx_l1_str.contains(&format!(".visible .entry {sym}")),
            "l1_elem_norm.cu PTX missing {sym}"
        );
    }

    let opt_src = include_str!("../src/kernels/shaders/optim.cu");
    let ptx_opt = nvrtc
        .compile_to_ptx(opt_src, "optim.cu", 89)
        .expect("optim.cu NVRTC compile failed");
    let ptx_opt_str = String::from_utf8_lossy(&ptx_opt);
    for sym in [
        "synop_opt_log_softmax_fwd",
        "synop_opt_log_softmax_bwd",
        "synop_opt_soft_target_cross_entropy_fwd_bwd",
    ] {
        assert!(
            ptx_opt_str.contains(&format!(".visible .entry {sym}")),
            "optim.cu PTX missing {sym}"
        );
    }
    println!("[Barron arXiv:2610.31642] Real NVRTC compile of l1_elem_norm.cu & optim.cu OK");
}
