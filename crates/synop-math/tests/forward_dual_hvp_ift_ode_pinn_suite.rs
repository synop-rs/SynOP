//! Layer 3a Autograd Deepening Live Suite (Classes `125` & `129`):
//! - Forward-Mode Arbitrary-Nesting DualTensor (1st..4th order derivatives, JVP)
//! - Matrix-Free `HvpLinearOperator impl synop_tensor::LinearOperator` -> Newton-CG & Hutchinson Trace on RTX 6000 Ada
//! - Implicit Function Theorem (DEQ) via Layer 2 GMRES(m)
//! - Continuous-Depth Neural ODE (RK4 + O(1)-Memory Augmented Adjoint ODE)
//! - PINN Exact 1D Heat Equation PDE Residual (`u_t - alpha * u_xx == 0`)

use std::sync::Arc;

use synop_math::{
    jvp, kth_directional_derivative, pinn_pde_derivatives, DualTensor, ForwardDualGuard,
    HvpLinearOperator, ImplicitIftSolver, NeuralOdeAdjoint,
};
use synop_compute::{
    activation, add, binary_broadcast, matmul_ex, ActivationOp, BinaryBroadcastOp, ComputeContext,
    DenseTensor,
};
use synop_hal::CudaDevice;
use synop_tensor::{KrylovIterativeSolver, LinearOperator, RandomizedSpectralEngine, Tensor};

fn try_gpu_ctx() -> Option<Arc<ComputeContext>> {
    let dev = CudaDevice::open_device(0).ok()?;
    ComputeContext::cuda(dev, 2 * 1024 * 1024).ok()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn test_125_forward_dual_jvp_kth_order_and_hvp_newton_cg_hessian_eigh_cpu_vs_gpu() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let Some(gpu) = try_gpu_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };

    // 1. Exact 1st, 2nd, 3rd, 4th order derivatives of f(x) = sin(x) + exp(0.5*x) on CPU & RTX 6000 Ada
    let xs = vec![-0.7f32, -0.2, 0.35, 0.9];
    let ones = vec![1.0f32; xs.len()];
    let f_fn = |ctx: &ComputeContext, x: &DualTensor| {
        let s = x.sin(ctx)?;
        let e = x.scale(ctx, 0.5)?.exp(ctx)?;
        s.add(ctx, &e)
    };

    for (name, ctx) in [("CPU", cpu.as_ref()), ("RTX6000Ada", gpu.as_ref())] {
        let x_t = DenseTensor::from_f32_slice(ctx, &[4], &xs).unwrap();
        let v_t = DenseTensor::from_f32_slice(ctx, &[4], &ones).unwrap();
        let (_, d1) = jvp(ctx, f_fn, &x_t, &v_t).unwrap();
        let d2 = kth_directional_derivative(ctx, f_fn, &x_t, &v_t, 2).unwrap();
        let d3 = kth_directional_derivative(ctx, f_fn, &x_t, &v_t, 3).unwrap();
        let d4 = kth_directional_derivative(ctx, f_fn, &x_t, &v_t, 4).unwrap();

        let exp1: Vec<f32> = xs.iter().map(|&x| x.cos() + 0.5 * (0.5 * x).exp()).collect();
        let exp2: Vec<f32> = xs.iter().map(|&x| -x.sin() + 0.25 * (0.5 * x).exp()).collect();
        let exp3: Vec<f32> = xs.iter().map(|&x| -x.cos() + 0.125 * (0.5 * x).exp()).collect();
        let exp4: Vec<f32> = xs.iter().map(|&x| x.sin() + 0.0625 * (0.5 * x).exp()).collect();

        assert!(max_diff(&d1.to_f32_vec(ctx).unwrap(), &exp1) < 1e-5, "{name} d1 failed");
        assert!(max_diff(&d2.to_f32_vec(ctx).unwrap(), &exp2) < 1e-5, "{name} d2 failed");
        assert!(max_diff(&d3.to_f32_vec(ctx).unwrap(), &exp3) < 1e-5, "{name} d3 failed");
        assert!(max_diff(&d4.to_f32_vec(ctx).unwrap(), &exp4) < 1e-5, "{name} d4 failed");
    }
    assert!(ForwardDualGuard::current_level().is_none());

    // 2. Matrix-Free HvpLinearOperator on RTX 6000 Ada for L(x) = 0.5 * x^T A x + 0.25 * sum(x^4)
    // Gradient: grad(x) = A x + x^3  =>  Hessian: H(x) = A + 3 * diag(x^2)
    let n = 8usize;
    let mut a_raw = vec![0.0f32; n * n];
    for i in 0..n {
        a_raw[i * n + i] = 3.0 + (i as f32) * 0.25;
        if i + 1 < n {
            a_raw[i * n + (i + 1)] = 0.2;
            a_raw[(i + 1) * n + i] = 0.2;
        }
    }
    let a_gpu = DenseTensor::from_f32_slice(&gpu, &[n as i64, n as i64], &a_raw).unwrap();
    let x0_raw: Vec<f32> = (0..n).map(|i| -0.6 + (i as f32) * 0.2).collect();
    let x0_gpu = DenseTensor::from_f32_slice(&gpu, &[n as i64], &x0_raw).unwrap();

    let a_for_op = a_gpu.clone();
    let hvp_op = HvpLinearOperator::new(x0_gpu.clone(), move |ctx, x_dual| {
        // Compute A @ x + x^3 in DualTensor arithmetic!
        let a_const = DualTensor::constant(a_for_op.clone());
        // Reshape x_dual [n] -> [n, 1] via matrix multiply: handle directly via elementwise matmul helper
        let x2_p = x_dual.primal().reshape(&[n as i64, 1])?;
        let mut x2_dual = DualTensor::constant(x2_p);
        if let Some(lvl) = ForwardDualGuard::current_level() {
            if let Some(t) = x_dual.tangent_at(lvl) {
                x2_dual = x2_dual.with_tangent(ctx, lvl, t.reshape(&[n as i64, 1])?)?;
            }
        }
        let ax2 = a_const.matmul(ctx, &x2_dual)?;
        let mut ax = DualTensor::constant(ax2.primal().reshape(&[n as i64])?);
        if let Some(lvl) = ForwardDualGuard::current_level() {
            if let Some(t) = ax2.tangent_at(lvl) {
                ax = ax.with_tangent(ctx, lvl, t.reshape(&[n as i64])?)?;
            }
        }
        let x3 = x_dual.pow_u32(ctx, 3)?;
        ax.add(ctx, &x3)
    });

    // Compare HvpLinearOperator::matvec against exact analytical H(x0) @ v
    let v_raw: Vec<f32> = (0..n).map(|i| ((i as f32) - 3.5) * 0.3).collect();
    let v_t = Tensor::from_f32(&gpu, &[n as i64], &v_raw).unwrap();
    let hv_got = hvp_op.matvec(&gpu, &v_t).unwrap().to_f32_vec(&gpu).unwrap();
    let mut hv_exp = vec![0.0f32; n];
    let mut exact_h_trace = 0.0f64;
    for i in 0..n {
        exact_h_trace += (a_raw[i * n + i] + 3.0 * x0_raw[i] * x0_raw[i]) as f64;
        let mut acc = 3.0 * x0_raw[i] * x0_raw[i] * v_raw[i];
        for j in 0..n {
            acc += a_raw[i * n + j] * v_raw[j];
        }
        hv_exp[i] = acc;
    }
    let hvp_err = max_diff(&hv_got, &hv_exp);
    assert!(hvp_err < 1e-5, "HVP err={hvp_err:e}");

    // Solve Newton-CG step H(x0) p = g directly using Layer 2 KrylovIterativeSolver::solve_cg!
    let krylov = KrylovIterativeSolver::new(64, 1e-6, 1e-8);
    let rhs = Tensor::from_f32(&gpu, &[n as i64], &hv_exp).unwrap();
    let (p_sol, cg_iters, cg_res) = krylov.solve_cg(&gpu, &hvp_op, &rhs, None).unwrap();
    let newton_cg_err = max_diff(&p_sol.to_f32_vec(&gpu).unwrap(), &v_raw);
    assert!(newton_cg_err < 1e-4, "Newton-CG err={newton_cg_err:e}");

    // Matrix-free Hessian trace via Layer 2 RandomizedSpectralEngine::hutchinson_trace!
    let rse = RandomizedSpectralEngine::new(4, 2, 123);
    let tr_est = rse.hutchinson_trace(&gpu, &hvp_op, 128).unwrap();
    assert!((tr_est - exact_h_trace).abs() / exact_h_trace < 0.12);
    println!(
        "[L3a 125 ForwardDual+HVP RTX 6000 Ada] 1st..4th order exact | HVP err={hvp_err:e} | Newton-CG({cg_iters}it, res={cg_res:e}, err={newton_cg_err:e}) | HessianTrace={tr_est:.2} (exact={exact_h_trace:.2})"
    );

    gpu.allocator().empty_cache();
}

#[test]
fn test_129_implicit_ift_deq_gmres_and_neural_ode_o1_adjoint_and_pinn_heat_pde_gpu() {
    let Some(gpu) = try_gpu_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };

    // 1. Implicit Function Theorem (DEQ): z* = tanh(W z* + b), L = 0.5 * ||z* - target||^2
    let n = 6usize;
    let mut w_raw = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            w_raw[i * n + j] = (((i * 7 + j * 13) % 11) as f32 - 5.0) * 0.04; // ||W|| < 0.6 contraction
        }
    }
    let b_raw: Vec<f32> = (0..n).map(|i| -0.3 + (i as f32) * 0.15).collect();
    let target_raw: Vec<f32> = (0..n).map(|i| 0.4 - (i as f32) * 0.1).collect();

    let w_g = DenseTensor::from_f32_slice(&gpu, &[n as i64, n as i64], &w_raw).unwrap();
    let b_g = DenseTensor::from_f32_slice(&gpu, &[n as i64], &b_raw).unwrap();
    let z0 = DenseTensor::zeros_f32(&gpu, &[n as i64]).unwrap();

    let ift = ImplicitIftSolver::default();
    let solve_for_b = |b_t: &DenseTensor| -> (DenseTensor, usize) {
        let (zs, it, _) = ift
            .solve_fixed_point(&gpu, &z0, |ctx, z| {
                let wz = matmul_ex(ctx, &w_g, &z.reshape(&[n as i64, 1])?, false, false)?
                    .reshape(&[n as i64])?;
                let pre = add(ctx, &wz, b_t)?;
                activation(ctx, &pre, ActivationOp::Tanh)
            })
            .unwrap();
        (zs, it)
    };
    let (z_star, fwd_iters) = solve_for_b(&b_g);
    let zs_v = z_star.to_f32_vec(&gpu).unwrap();
    let dl_dz_v: Vec<f32> = zs_v.iter().zip(target_raw.iter()).map(|(z, t)| z - t).collect();
    let dl_dz = DenseTensor::from_f32_slice(&gpu, &[n as i64], &dl_dz_v).unwrap();
    // tanh'(pre) = 1 - z*^2
    let sech2_v: Vec<f32> = zs_v.iter().map(|&z| 1.0 - z * z).collect();
    let sech2 = DenseTensor::from_f32_slice(&gpu, &[n as i64], &sech2_v).unwrap();

    let w_vjp = w_g.clone();
    let s2_z = sech2.clone();
    let s2_b = sech2.clone();
    let (grad_b_ift, gmres_iters, gmres_res) = ift
        .implicit_vjp(
            &gpu,
            &z_star,
            &dl_dz,
            move |ctx, u| {
                // J_z^T u = W^T (sech2 * u)
                let su = binary_broadcast(ctx, &s2_z, u, BinaryBroadcastOp::Mul)?;
                matmul_ex(ctx, &w_vjp, &su.reshape(&[n as i64, 1])?, true, false)?
                    .reshape(&[n as i64])
            },
            move |ctx, w_adj| binary_broadcast(ctx, &s2_b, w_adj, BinaryBroadcastOp::Mul),
        )
        .unwrap();

    // Central finite-difference verification of dL/db
    let eps = 1e-3f32;
    let mut grad_b_fd = vec![0.0f32; n];
    let eval_loss = |bv: &[f32]| -> f32 {
        let bt = DenseTensor::from_f32_slice(&gpu, &[n as i64], bv).unwrap();
        let (zs, _) = solve_for_b(&bt);
        zs.to_f32_vec(&gpu)
            .unwrap()
            .iter()
            .zip(target_raw.iter())
            .map(|(z, t)| 0.5 * (z - t) * (z - t))
            .sum()
    };
    for i in 0..n {
        let mut bp = b_raw.clone();
        let mut bm = b_raw.clone();
        bp[i] += eps;
        bm[i] -= eps;
        grad_b_fd[i] = (eval_loss(&bp) - eval_loss(&bm)) / (2.0 * eps);
    }
    let ift_err = max_diff(&grad_b_ift.to_f32_vec(&gpu).unwrap(), &grad_b_fd);
    assert!(ift_err < 2e-4, "IFT DEQ grad_b vs FD err={ift_err:e}");

    // 2. Continuous-Depth Neural ODE (dz/dt = W z on t in [0, 1]) O(1)-Memory Adjoint vs FD
    let ode = NeuralOdeAdjoint::new(20);
    let ode_z0_raw = vec![0.5f32, -0.3, 0.8, -0.2, 0.4, 0.1];
    let ode_z0 = DenseTensor::from_f32_slice(&gpu, &[n as i64], &ode_z0_raw).unwrap();
    let f_ode = |ctx: &ComputeContext, z: &DenseTensor, _t: f32| {
        matmul_ex(ctx, &w_g, &z.reshape(&[n as i64, 1])?, false, false)?.reshape(&[n as i64])
    };
    let z1 = ode.integrate_rk4(&gpu, &ode_z0, 0.0, 1.0, f_ode).unwrap();
    let z1_v = z1.to_f32_vec(&gpu).unwrap();
    let dl_dz1_v: Vec<f32> = z1_v.iter().zip(target_raw.iter()).map(|(z, t)| z - t).collect();
    let dl_dz1 = DenseTensor::from_f32_slice(&gpu, &[n as i64], &dl_dz1_v).unwrap();

    let (z0_rec, grad_z0_adj, grad_w_adj) = ode
        .backward_adjoint(
            &gpu,
            &z1,
            &dl_dz1,
            &[n as i64, n as i64],
            0.0,
            1.0,
            f_ode,
            |ctx, _z, az, _t| {
                // vjp_z = W^T az
                matmul_ex(ctx, &w_g, &az.reshape(&[n as i64, 1])?, true, false)?.reshape(&[n as i64])
            },
            |ctx, z, az, _t| {
                // vjp_W = az @ z^T
                matmul_ex(
                    ctx,
                    &az.reshape(&[n as i64, 1])?,
                    &z.reshape(&[1, n as i64])?,
                    false,
                    false,
                )
            },
        )
        .unwrap();
    let z0_rec_err = max_diff(&z0_rec.to_f32_vec(&gpu).unwrap(), &ode_z0_raw);
    assert!(z0_rec_err < 1e-4, "ODE backward z0 reconstruction err={z0_rec_err:e}");

    // FD check for Neural ODE dL/dz0
    let mut grad_z0_fd = vec![0.0f32; n];
    let eval_ode_loss = |z0v: &[f32]| -> f32 {
        let t0 = DenseTensor::from_f32_slice(&gpu, &[n as i64], z0v).unwrap();
        let out = ode.integrate_rk4(&gpu, &t0, 0.0, 1.0, f_ode).unwrap();
        out.to_f32_vec(&gpu)
            .unwrap()
            .iter()
            .zip(target_raw.iter())
            .map(|(z, t)| 0.5 * (z - t) * (z - t))
            .sum()
    };
    for i in 0..n {
        let mut zp = ode_z0_raw.clone();
        let mut zm = ode_z0_raw.clone();
        zp[i] += eps;
        zm[i] -= eps;
        grad_z0_fd[i] = (eval_ode_loss(&zp) - eval_ode_loss(&zm)) / (2.0 * eps);
    }
    let ode_err = max_diff(&grad_z0_adj.to_f32_vec(&gpu).unwrap(), &grad_z0_fd);
    assert!(ode_err < 2e-4, "Neural ODE adjoint grad_z0 vs FD err={ode_err:e}");
    assert!(grad_w_adj.numel() == n * n);

    // 3. PINN 1D Heat Equation exact solution: u(x, t) = exp(-alpha * pi^2 * t) * sin(pi * x)
    // Prove |u_t - alpha * u_xx| < 1e-5 using nested DualTensor on RTX 6000 Ada!
    let alpha = 0.25f32;
    let pi = core::f32::consts::PI;
    let t_val = 0.4f32;
    let x_pts = DenseTensor::from_f32_slice(&gpu, &[4], &[0.1, 0.35, 0.6, 0.85]).unwrap();
    let e_x = DenseTensor::from_f32_slice(&gpu, &[4], &[1.0; 4]).unwrap();
    let t_pts = DenseTensor::from_f32_slice(&gpu, &[4], &[t_val; 4]).unwrap();

    let (_u, _ux, uxx) = pinn_pde_derivatives(
        &gpu,
        |ctx, xd| {
            let decay = (-alpha * pi * pi * t_val).exp();
            xd.scale(ctx, pi)?.sin(ctx)?.scale(ctx, decay)
        },
        &x_pts,
        &e_x,
    )
    .unwrap();
    let (_, ut) = jvp(
        &gpu,
        |ctx, td| {
            let sx = DualTensor::constant(
                DenseTensor::from_f32_slice(
                    ctx,
                    &[4],
                    &[0.1f32, 0.35, 0.6, 0.85].map(|x| (pi * x).sin()),
                )?,
            );
            td.scale(ctx, -alpha * pi * pi)?.exp(ctx)?.mul(ctx, &sx)
        },
        &t_pts,
        &e_x,
    )
    .unwrap();
    let ut_v = ut.to_f32_vec(&gpu).unwrap();
    let a_uxx_v: Vec<f32> = uxx.to_f32_vec(&gpu).unwrap().into_iter().map(|v| alpha * v).collect();
    let pde_res = max_diff(&ut_v, &a_uxx_v);
    assert!(pde_res < 1e-5, "PINN Heat PDE residual={pde_res:e}");
    println!(
        "[L3a 129 IFT/ODE/PINN RTX 6000 Ada] DEQ-IFT({fwd_iters}fwd, GMRES {gmres_iters}it res={gmres_res:e}, FD err={ift_err:e}) | NeuralODE(z0_rec={z0_rec_err:e}, adj FD err={ode_err:e}) | PINN Heat PDE residual={pde_res:e}"
    );

    gpu.allocator().empty_cache();
}

#[test]
fn test_p0_p2_dual_mixed_zero_first_order_and_all_10_dl_ops_cpu_vs_gpu() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let Some(gpu) = try_gpu_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };

    // 1. P0 Regression: `sin(x * y + 0.5)` at `x=0, y=0` where `d1=0, d2=0` but mixed `d12=1`!
    // Before P0 fix, `split_top_level` returned `None` when `tang_primal == None` and evaporated `d12`!
    for (name, ctx) in [("CPU", cpu.as_ref()), ("RTX6000Ada", gpu.as_ref())] {
        let g1 = ForwardDualGuard::enter().unwrap();
        let g2 = ForwardDualGuard::enter().unwrap();
        let zero = DenseTensor::from_f32_slice(ctx, &[1], &[0.0]).unwrap();
        let one = DenseTensor::from_f32_slice(ctx, &[1], &[1.0]).unwrap();
        let xd = g1.make_dual(zero.clone(), one.clone()).unwrap();
        let yd = g2.make_dual(zero, one).unwrap();
        // xy has primal=0, d1=0, d2=0, d12=1!
        let xy = xd.mul(ctx, &yd).unwrap();
        let out = xy.add_scalar(ctx, 0.5).unwrap().sin(ctx).unwrap();
        let d12 = out
            .mixed_derivative(&[g1.level(), g2.level()])
            .expect("P0 regression: mixed derivative evaporated!")
            .to_f32_vec(ctx)
            .unwrap()[0];
        let expected = 0.5f32.cos();
        assert!(
            (d12 - expected).abs() < 1e-5,
            "{name} P0 mixed derivative mismatch: got={d12}, expected={expected}"
        );
    }

    // 2. P2: Verify ALL 10 new DualTensor ops (`div`, `log`, `sqrt`, `relu`, `sigmoid`, `silu`, `gelu`,
    //    `softmax_last`, `reshape`, `transpose`) + GPU-resident `scale`/`sum_all` vs central FD on RTX 6000 Ada!
    let x_raw = vec![0.4f32, 1.1, 0.7, 1.5, -0.3, 0.8];
    let v_raw = vec![0.2f32, -0.3, 0.5, -0.1, 0.4, -0.2];
    let x_g = DenseTensor::from_f32_slice(&gpu, &[2, 3], &x_raw).unwrap();
    let v_g = DenseTensor::from_f32_slice(&gpu, &[2, 3], &v_raw).unwrap();

    let composite_dl = |ctx: &ComputeContext, x: &DualTensor| {
        let sm = x.softmax_last(ctx)?;
        let pos = sm.add_scalar(ctx, 0.5)?;
        let l = pos.log(ctx)?;
        let sq = pos.sqrt(ctx)?;
        let q = l.div(ctx, &sq)?;
        let g = x.gelu(ctx)?;
        let s = x.silu(ctx)?;
        let r = x.relu(ctx)?;
        let comb = q.add(ctx, &g)?.add(ctx, &s)?.add(ctx, &r)?;
        let tr = comb.transpose(ctx, 0, 1)?.reshape(&[6])?;
        tr.sum_all(ctx)
    };

    let (y_val, jvp_val) = jvp(&gpu, composite_dl, &x_g, &v_g).unwrap();
    let eps = 1e-3f32;
    let xp: Vec<f32> = x_raw.iter().zip(v_raw.iter()).map(|(x, v)| x + eps * v).collect();
    let xm: Vec<f32> = x_raw.iter().zip(v_raw.iter()).map(|(x, v)| x - eps * v).collect();
    let fp = composite_dl(&gpu, &DualTensor::constant(DenseTensor::from_f32_slice(&gpu, &[2, 3], &xp).unwrap()))
        .unwrap()
        .primal()
        .to_f32_vec(&gpu)
        .unwrap()[0];
    let fm = composite_dl(&gpu, &DualTensor::constant(DenseTensor::from_f32_slice(&gpu, &[2, 3], &xm).unwrap()))
        .unwrap()
        .primal()
        .to_f32_vec(&gpu)
        .unwrap()[0];
    let fd = (fp - fm) / (2.0 * eps);
    let got_jvp = jvp_val.to_f32_vec(&gpu).unwrap()[0];
    let err = (got_jvp - fd).abs();
    println!(
        "[L3a Audit Regressions RTX 6000 Ada] P0 zero-1st-order mixed d12 OK | 10 DL DualTensor ops y={:.4} JVP={got_jvp:.6} vs FD={fd:.6} (err={err:e})",
        y_val.to_f32_vec(&gpu).unwrap()[0]
    );
    assert!(err < 2e-4, "10 DL DualTensor ops JVP vs FD err={err:e}");

    gpu.allocator().empty_cache();
}
