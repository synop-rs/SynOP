//! First-class Calculus Operator (Integration / ODE) × DifferentialTransform Verification Suite.
//!
//! Verifies:
//! 1. Fundamental Theorem of Calculus (FTC): `d/dx ∫_0^x (sin(t) + t^2) dt == sin(x) + x^2`
//!    with first-class `CalculusOpKind::VariableBoundIntegral` inspection on the tape.
//! 2. Full Leibniz integral rule with BOTH variable bounds `[a, b]` and parametric integrand `θ`:
//!    `I(a, b, θ) = ∫_a^b (θ_0 * t^2 + θ_1 * cos(t)) dt` verified against analytic exact formulas.
//! 3. Differentiate -> Integrate -> Differentiate chaining: `LeibnizExact` (O(1) parent tape node)
//!    vs `UnrollTape` parity.
//! 4. First-class `Tape::ode_solve_rk4` (`CalculusOpKind::OdeSolve` + `CalculusPolicy::AdjointO1`)
//!    verified against exact exponential solution on both CPU and CUDA GPU (when available).

use std::sync::Arc;

use synop_compute::{mul, ComputeContext, DenseTensor};
use synop_hal::CudaDevice;
use synop_math::{
    CalculusOpKind, CalculusPolicy, DifferentialTransform, QuadratureRule, Tape, TapeIntegrandFn,
    TrackedTensor,
};

fn scale_tracked(tape: &mut Tape, x: &TrackedTensor, s: f32) -> synop_compute::ComputeResult<TrackedTensor> {
    let dims: Vec<i64> = (0..x.data().rank())
        .map(|i| x.data().dims()[i] as i64)
        .collect();
    let sv = vec![s; x.data().numel()];
    let st = DenseTensor::from_f32_slice(tape.ctx(), &dims, &sv)?;
    let sl = tape.leaf(st, false);
    tape.mul(x, &sl)
}

#[test]
fn ftc_variable_upper_bound_exact_derivative_and_tape_inspection() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let mut tape = Tape::new(Arc::clone(&ctx));

    let a = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[0.0]).unwrap(), false);
    let x_val = 1.25f32;
    let x = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[x_val]).unwrap(), true);

    // f(t) = sin(t) + t^2
    let integrand: TapeIntegrandFn = Arc::new(|sub: &mut Tape, t: f64, _params| {
        let v = (t.sin() + t * t) as f32;
        let dt = DenseTensor::from_f32_slice(sub.ctx(), &[1], &[v])?;
        Ok(sub.leaf(dt, false))
    });

    let integral = tape
        .integrate_variable_bounds(
            &a,
            &x,
            &[],
            8,
            QuadratureRule::GaussLegendre4,
            CalculusPolicy::FtcShortCircuit,
            Arc::clone(&integrand),
        )
        .expect("integrate_variable_bounds");

    // 1. Tape natively recognizes this node as a VariableBoundIntegral under FtcShortCircuit!
    let info = tape
        .calculus_op_of(integral.id())
        .expect("tape must recognize calculus node");
    assert_eq!(info.policy, CalculusPolicy::FtcShortCircuit);
    assert!(matches!(
        info.kind,
        CalculusOpKind::VariableBoundIntegral {
            has_var_a: false,
            has_var_b: true,
            ..
        }
    ));

    // 2. Reverse-mode VJP via DifferentialTransform + audit
    let ones = DenseTensor::from_f32_slice(&ctx, &[1], &[1.0]).unwrap();
    let (grads, audit) = DifferentialTransform::vjp_with_audit(&tape, &integral, ones)
        .expect("vjp_with_audit");
    assert_eq!(audit.len(), 1);
    assert_eq!(audit[0].node_id, integral.id());

    let df_dx = grads.get(&x).expect("dx grad").to_f32_vec(&ctx).unwrap()[0];
    let exact = x_val.sin() + x_val * x_val;
    assert!(
        (df_dx - exact).abs() < 1e-6,
        "FTC d/dx mismatch: got={df_dx}, exact={exact}"
    );

    // 3. Direct FTC transform matches exactly
    let ftc_direct = DifferentialTransform::ftc_derivative_at_upper(
        &ctx,
        x.data(),
        &[],
        &integrand,
    )
    .unwrap()
    .to_f32_vec(&ctx)
    .unwrap()[0];
    assert!((ftc_direct - exact).abs() < 1e-6);
}

#[test]
fn leibniz_variable_bounds_and_parametric_integrand_matches_analytic() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let mut tape = Tape::new(Arc::clone(&ctx));

    let a_v = 0.4f32;
    let b_v = 1.6f32;
    let th0 = 2.0f32;
    let th1 = -1.5f32;

    let a = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[a_v]).unwrap(), true);
    let b = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[b_v]).unwrap(), true);
    let theta0 = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[th0]).unwrap(), true);
    let theta1 = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[th1]).unwrap(), true);

    // f(t; θ0, θ1) = θ0 * t^2 + θ1 * cos(t)
    let integrand: TapeIntegrandFn = Arc::new(|sub: &mut Tape, t: f64, params| {
        let term0 = scale_tracked(sub, &params[0], (t * t) as f32)?;
        let term1 = scale_tracked(sub, &params[1], t.cos() as f32)?;
        sub.add(&term0, &term1)
    });

    let integral = tape
        .integrate_variable_bounds(
            &a,
            &b,
            &[&theta0, &theta1],
            8,
            QuadratureRule::GaussLegendre4,
            CalculusPolicy::LeibnizExact,
            integrand,
        )
        .expect("leibniz integral");

    let ones = DenseTensor::from_f32_slice(&ctx, &[1], &[1.0]).unwrap();
    let (grads, audit) = DifferentialTransform::vjp_with_audit(&tape, &integral, ones).unwrap();
    assert_eq!(audit.len(), 1);
    assert_eq!(audit[0].policy, CalculusPolicy::LeibnizExact);

    let da = grads.get(&a).unwrap().to_f32_vec(&ctx).unwrap()[0];
    let db = grads.get(&b).unwrap().to_f32_vec(&ctx).unwrap()[0];
    let dth0 = grads.get(&theta0).unwrap().to_f32_vec(&ctx).unwrap()[0];
    let dth1 = grads.get(&theta1).unwrap().to_f32_vec(&ctx).unwrap()[0];

    let exp_da = -(th0 * a_v * a_v + th1 * a_v.cos());
    let exp_db = th0 * b_v * b_v + th1 * b_v.cos();
    let exp_dth0 = (b_v.powi(3) - a_v.powi(3)) / 3.0;
    let exp_dth1 = b_v.sin() - a_v.sin();

    assert!((da - exp_da).abs() < 1e-5, "da: got={da}, exp={exp_da}");
    assert!((db - exp_db).abs() < 1e-5, "db: got={db}, exp={exp_db}");
    assert!((dth0 - exp_dth0).abs() < 1e-5, "dth0: got={dth0}, exp={exp_dth0}");
    assert!((dth1 - exp_dth1).abs() < 1e-5, "dth1: got={dth1}, exp={exp_dth1}");
}

#[test]
fn definite_integral_leibniz_o1_tape_matches_unroll_tape_parity() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let theta_data = DenseTensor::from_f32_slice(&ctx, &[4], &[0.5, -1.0, 1.5, 2.0]).unwrap();

    // f(t; θ) = (θ * θ) * t + θ * (1 - t)
    let integrand: TapeIntegrandFn = Arc::new(|sub: &mut Tape, t: f64, params| {
        let th_sq = sub.mul(&params[0], &params[0])?;
        let p1 = scale_tracked(sub, &th_sq, t as f32)?;
        let p2 = scale_tracked(sub, &params[0], (1.0 - t) as f32)?;
        sub.add(&p1, &p2)
    });

    // Mode A: LeibnizExact (O(1) parent tape node)
    let mut tape_leib = Tape::new(Arc::clone(&ctx));
    let th_leib = tape_leib.leaf(theta_data.clone(), true);
    let out_leib = tape_leib
        .integrate_definite(
            &[&th_leib],
            0.0,
            1.0,
            6,
            QuadratureRule::GaussLegendre4,
            CalculusPolicy::LeibnizExact,
            Arc::clone(&integrand),
        )
        .unwrap();
    let loss_leib = tape_leib.sum_dim(&out_leib, 0, true).unwrap();
    let (g_leib, audit_leib) = DifferentialTransform::vjp_with_audit(
        &tape_leib,
        &loss_leib,
        DenseTensor::from_f32_slice(&ctx, &[1], &[1.0]).unwrap(),
    )
    .unwrap();

    // Mode B: UnrollTape (expands all 24 quadrature nodes onto parent tape)
    let mut tape_unroll = Tape::new(Arc::clone(&ctx));
    let th_unroll = tape_unroll.leaf(theta_data, true);
    let out_unroll = tape_unroll
        .integrate_definite(
            &[&th_unroll],
            0.0,
            1.0,
            6,
            QuadratureRule::GaussLegendre4,
            CalculusPolicy::UnrollTape,
            integrand,
        )
        .unwrap();
    let loss_unroll = tape_unroll.sum_dim(&out_unroll, 0, true).unwrap();
    let g_unroll = tape_unroll
        .backward(&loss_unroll, DenseTensor::from_f32_slice(&ctx, &[1], &[1.0]).unwrap())
        .unwrap();

    // Verify O(1) parent tape node count vs unrolled tape!
    assert_eq!(audit_leib.len(), 1);
    assert!(tape_leib.len() < 10 && tape_unroll.len() > 80);

    let v_leib = g_leib.get(&th_leib).unwrap().to_f32_vec(&ctx).unwrap();
    let v_unroll = g_unroll.get(&th_unroll).unwrap().to_f32_vec(&ctx).unwrap();
    for (a, b) in v_leib.iter().zip(v_unroll.iter()) {
        assert!((a - b).abs() < 1e-5, "Leibniz vs Unroll mismatch: {a} vs {b}");
    }
}

#[test]
fn ode_solve_first_class_adjoint_o1_on_cpu_and_cuda_gpu() {
    let run_on = |ctx: Arc<ComputeContext>, label: &str| {
        let mut tape = Tape::new(Arc::clone(&ctx));
        // dz/dt = theta * z  =>  z(1) = z0 * exp(theta)
        let z0_vals = [1.0f32, -0.5, 2.0, 0.25];
        let th_vals = [0.4f32, -0.3, 0.2, 0.6];
        let z0 = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[4], &z0_vals).unwrap(), true);
        let theta = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[4], &th_vals).unwrap(), true);

        let z1 = tape
            .ode_solve_rk4(
                &z0,
                &theta,
                0.0,
                1.0,
                20,
                CalculusPolicy::AdjointO1,
                |c, z, th, _t| mul(c, th, z),
                |c, _z, th, az, _t| mul(c, az, th),
                |c, z, _th, az, _t| mul(c, az, z),
            )
            .expect("ode_solve_rk4");

        let info = tape.calculus_op_of(z1.id()).expect("ode node metadata");
        assert_eq!(info.policy, CalculusPolicy::AdjointO1);
        assert!(matches!(info.kind, CalculusOpKind::OdeSolve { steps: 20, .. }));

        let g_out = DenseTensor::from_f32_slice(&ctx, &[4], &[1.0; 4]).unwrap();
        let (grads, audit) = DifferentialTransform::vjp_with_audit(&tape, &z1, g_out).unwrap();
        assert_eq!(audit.len(), 1);

        let z1_out = z1.data().to_f32_vec(&ctx).unwrap();
        let dz0 = grads.get(&z0).unwrap().to_f32_vec(&ctx).unwrap();
        let dth = grads.get(&theta).unwrap().to_f32_vec(&ctx).unwrap();

        for i in 0..4 {
            let e_th = th_vals[i].exp();
            let exp_z1 = z0_vals[i] * e_th;
            let exp_dz0 = e_th;
            let exp_dth = z0_vals[i] * e_th;
            assert!((z1_out[i] - exp_z1).abs() < 1e-4, "{label} z1[{i}] mismatch");
            assert!((dz0[i] - exp_dz0).abs() < 1e-4, "{label} dz0[{i}] mismatch");
            assert!((dth[i] - exp_dth).abs() < 1e-4, "{label} dth[{i}] mismatch");
        }
    };

    run_on(ComputeContext::cpu(2).unwrap(), "CPU");
    if let Ok(dev) = CudaDevice::open_device(0) {
        if let Ok(gpu) = ComputeContext::cuda(dev, 4 * 1024 * 1024) {
            run_on(gpu, "CUDA");
        }
    }
}

#[test]
fn integrate_definite_and_variable_bounds_run_on_cuda_gpu_when_available() {
    let Ok(dev) = CudaDevice::open_device(0) else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let gpu = ComputeContext::cuda(dev, 4 * 1024 * 1024).expect("cuda ctx");

    // 1. Variable-bound + parametric Leibniz on CUDA GPU: ∫_a^b (θ * t^2) dt
    let mut tape = Tape::new(Arc::clone(&gpu));
    let (a_v, b_v, th_v) = (0.5f32, 1.5f32, 2.5f32);
    let a = tape.leaf(DenseTensor::from_f32_slice(&gpu, &[1], &[a_v]).unwrap(), true);
    let b = tape.leaf(DenseTensor::from_f32_slice(&gpu, &[1], &[b_v]).unwrap(), true);
    let theta = tape.leaf(DenseTensor::from_f32_slice(&gpu, &[1], &[th_v]).unwrap(), true);

    let integrand: TapeIntegrandFn = Arc::new(|sub: &mut Tape, t: f64, params| {
        scale_tracked(sub, &params[0], (t * t) as f32)
    });

    let integral = tape
        .integrate_variable_bounds(
            &a,
            &b,
            &[&theta],
            6,
            QuadratureRule::GaussLegendre4,
            CalculusPolicy::LeibnizExact,
            Arc::clone(&integrand),
        )
        .expect("GPU variable-bound integral");

    let ones = DenseTensor::from_f32_slice(&gpu, &[1], &[1.0]).unwrap();
    let (grads, audit) = DifferentialTransform::vjp_with_audit(&tape, &integral, ones).unwrap();
    assert_eq!(audit.len(), 1);

    let da = grads.get(&a).unwrap().to_f32_vec(&gpu).unwrap()[0];
    let db = grads.get(&b).unwrap().to_f32_vec(&gpu).unwrap()[0];
    let dth = grads.get(&theta).unwrap().to_f32_vec(&gpu).unwrap()[0];
    assert!((da - (-(th_v * a_v * a_v))).abs() < 1e-4, "GPU da={da}");
    assert!((db - (th_v * b_v * b_v)).abs() < 1e-4, "GPU db={db}");
    assert!((dth - ((b_v.powi(3) - a_v.powi(3)) / 3.0)).abs() < 1e-4, "GPU dth={dth}");

    // 2. Fixed-bound definite integral on CUDA GPU
    let mut tape2 = Tape::new(Arc::clone(&gpu));
    let th2 = tape2.leaf(DenseTensor::from_f32_slice(&gpu, &[4], &[1.0, 2.0, -1.0, 0.5]).unwrap(), true);
    let out2 = tape2
        .integrate_definite(
            &[&th2],
            0.0,
            1.0,
            4,
            QuadratureRule::GaussLegendre4,
            CalculusPolicy::LeibnizExact,
            integrand,
        )
        .expect("GPU definite integral");
    let g_out2 = DenseTensor::from_f32_slice(&gpu, &[4], &[1.0; 4]).unwrap();
    let (grads2, audit2) = DifferentialTransform::vjp_with_audit(&tape2, &out2, g_out2).unwrap();
    assert_eq!(audit2.len(), 1);
    let dth2 = grads2.get(&th2).unwrap().to_f32_vec(&gpu).unwrap();
    for v in dth2 {
        assert!((v - (1.0 / 3.0)).abs() < 1e-4, "GPU dth2={v}");
    }
}

#[test]
fn calculus_operator_error_guards_reject_invalid_inputs() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let mut tape = Tape::new(Arc::clone(&ctx));
    let a = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[0.0]).unwrap(), false);
    let b = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[1], &[1.0]).unwrap(), true);
    let bad_bound = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[2], &[0.0, 1.0]).unwrap(), true);
    let z0 = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, 2.0]).unwrap(), true);
    let th = tape.leaf(DenseTensor::from_f32_slice(&ctx, &[2], &[0.5, 0.5]).unwrap(), true);

    let ok_integrand: TapeIntegrandFn = Arc::new(|sub: &mut Tape, t: f64, _p| {
        Ok(sub.leaf(DenseTensor::from_f32_slice(sub.ctx(), &[1], &[t as f32])?, false))
    });
    let nan_integrand: TapeIntegrandFn = Arc::new(|sub: &mut Tape, _t: f64, _p| {
        Ok(sub.leaf(DenseTensor::from_f32_slice(sub.ctx(), &[1], &[f32::NAN])?, false))
    });

    // 1. n_panels == 0 must fail
    assert!(tape
        .integrate_definite(&[], 0.0, 1.0, 0, QuadratureRule::Trapezoid, CalculusPolicy::LeibnizExact, Arc::clone(&ok_integrand))
        .is_err());
    // 2. non-scalar bound [2] must fail
    assert!(tape
        .integrate_variable_bounds(&bad_bound, &b, &[], 4, QuadratureRule::Trapezoid, CalculusPolicy::LeibnizExact, Arc::clone(&ok_integrand))
        .is_err());
    // 3. NaN integrand output must be rejected by NumericFirewall
    assert!(tape
        .integrate_variable_bounds(&a, &b, &[], 4, QuadratureRule::Trapezoid, CalculusPolicy::LeibnizExact, nan_integrand)
        .is_err());
    // 4. ODE steps == 0 must fail
    assert!(tape
        .ode_solve_rk4(
            &z0,
            &th,
            0.0,
            1.0,
            0,
            CalculusPolicy::AdjointO1,
            |c, z, p, _| mul(c, p, z),
            |c, _, p, az, _| mul(c, az, p),
            |c, z, _, az, _| mul(c, az, z),
        )
        .is_err());
}
