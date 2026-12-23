//! Integration tests for the Tensor-level Mathematical Domain Control Layer (`math_domain`):
//! 1. `MathTensor<S>` axiom enforcement, multi-dtype (`F64`/`F32`/`BF16`) fidelity, and out-of-axiom op rejection
//! 2. Cross-branch lifts (`So3ExpBridge`, `FourierBridge`, `KernelLiftBridge`) via `MathTensor::lift_via`
//! 3. `AnalyticScope` activating `Differential` (VJP/JVP/k-th) while blocking `MathBranch::Algebra`
//! 4. `MathDomainController` managing heterogeneous spaces (`Sphere`, `PoincareBall`, `Stiefel`, `Dirichlet`, `PrimeField`)

use std::sync::Arc;

use synop_math::{
    AnalysisEngine, AnalyticScope, Differential, Dirichlet, FourierBridge, KernelLiftBridge,
    Manifold, MathBranch, MathDomainController, MathTensor, ParamId, PoincareBall, PrimeField,
    So3ExpBridge, SpaceSpec, StiefelManifold,
};
use synop_compute::{ComputeContext, DenseTensor, add, scale_inplace_f32};
use synop_dtype::{BF16, ScalarCodec, ScalarDType};

#[test]
fn math_tensor_blocks_out_of_axiom_ops_and_preserves_multi_dtype() {
    let ctx = ComputeContext::cpu(2).unwrap();

    // Valid Simplex tensor (F32)
    let p_raw = DenseTensor::from_slice::<f32>(&ctx, &[3], &[0.2, 0.3, 0.5]).unwrap();
    let q_raw = DenseTensor::from_slice::<f32>(&ctx, &[3], &[0.5, 0.4, 0.1]).unwrap();
    let p = MathTensor::try_new(&ctx, p_raw, Manifold::Simplex, 1e-5).unwrap();
    let q = MathTensor::try_new(&ctx, q_raw, Manifold::Simplex, 1e-5).unwrap();

    // Invalid Simplex tensor (sum != 1) is rejected on construction
    let bad_raw = DenseTensor::from_slice::<f32>(&ctx, &[3], &[0.5, 0.5, 0.5]).unwrap();
    assert!(MathTensor::try_new(&ctx, bad_raw, Manifold::Simplex, 1e-5).is_err());

    // Raw addition of two probability distributions leaves the simplex (sum = 2.0) -> blocked!
    let add_err = p.try_binary(&q, &ctx, |a, b| add(&ctx, a, b));
    assert!(add_err.is_err());

    // Convex combination 0.5 * (p + q) stays on the simplex -> allowed!
    let mid = p
        .try_binary(&q, &ctx, |a, b| {
            let mut s = add(&ctx, a, b)?;
            scale_inplace_f32(&ctx, &mut s, 0.5)?;
            Ok(s)
        })
        .unwrap();
    assert!(mid.verify_axioms(&ctx).is_ok());

    // Multi-dtype support: F64 & BF16 projected onto PoincareBall & Sphere keep original ScalarDType
    let raw_f64 = DenseTensor::from_slice::<f64>(&ctx, &[3], &[3.0, 4.0, 0.0]).unwrap();
    let sphere_f64 = MathTensor::project_into(&ctx, raw_f64, Manifold::Sphere, 1e-12).unwrap();
    assert_eq!(sphere_f64.inner().dtype(), ScalarDType::F64);
    let v_f64 = sphere_f64.inner().to_vec::<f64>(&ctx).unwrap();
    assert!((v_f64[0] - 0.6).abs() < 1e-12 && (v_f64[1] - 0.8).abs() < 1e-12);

    let raw_bf16 = DenseTensor::from_slice::<BF16>(
        &ctx,
        &[2],
        &[BF16::from_f32(3.0), BF16::from_f32(4.0)],
    )
    .unwrap();
    let sphere_bf16 = MathTensor::project_into(&ctx, raw_bf16, Manifold::Sphere, 2e-2).unwrap();
    assert_eq!(sphere_bf16.inner().dtype(), ScalarDType::BF16);
}

#[test]
fn math_tensor_cross_branch_lifts_via_bridges() {
    let ctx = ComputeContext::cpu(2).unwrap();

    // 1. Euclidean R^3 (SpaceSpec::Free) -> SO(3) via So3ExpBridge
    let omega_raw = DenseTensor::from_slice::<f64>(&ctx, &[3], &[0.3, -0.4, 0.5]).unwrap();
    let omega = MathTensor::try_new(&ctx, omega_raw, SpaceSpec::Free, 1e-10).unwrap();
    let so3_tensor = omega
        .lift_via(&ctx, &So3ExpBridge::new(), &[3, 3], 1e-9)
        .unwrap();
    assert_eq!(so3_tensor.branch(), MathBranch::Algebra);
    assert_eq!(so3_tensor.inner().dtype(), ScalarDType::F64);
    assert!(so3_tensor.verify_axioms(&ctx).is_ok());

    // 2. Real signal R^4 -> Unitary Fourier spectrum R^8 via FourierBridge (Parseval energy check)
    let sig_raw = DenseTensor::from_slice::<f64>(&ctx, &[4], &[1.0, -2.0, 3.0, -0.5]).unwrap();
    let sig = MathTensor::try_new(&ctx, sig_raw, SpaceSpec::Free, 1e-10).unwrap();
    let fft = FourierBridge::new(4).unwrap();
    let spec = sig.lift_via(&ctx, &fft, &[4, 2], 1e-10).unwrap();
    let spec_vals = spec.inner().to_vec::<f64>(&ctx).unwrap();
    let e_in: f64 = [1.0, -2.0, 3.0, -0.5].iter().map(|v| v * v).sum();
    let e_out: f64 = spec_vals.iter().map(|v| v * v).sum();
    assert!((e_in - e_out).abs() < 1e-11);

    // 3. Theta-Lift-style KernelLiftBridge: Simplex(2) -> Simplex(2)
    let dist_raw = DenseTensor::from_slice::<f64>(&ctx, &[2], &[0.2, 0.8]).unwrap();
    let dist = MathTensor::try_new(&ctx, dist_raw, Manifold::Simplex, 1e-9).unwrap();
    let k_bridge = KernelLiftBridge::new(
        "markov_kernel",
        Manifold::Simplex,
        Manifold::Simplex,
        vec![0.75, 0.25, 0.25, 0.75],
        2,
        2,
    )
    .unwrap();
    let lifted = dist.lift_via(&ctx, &k_bridge, &[2], 1e-9).unwrap();
    let l_vals = lifted.inner().to_vec::<f64>(&ctx).unwrap();
    assert!((l_vals[0] - 0.35).abs() < 1e-12 && (l_vals[1] - 0.65).abs() < 1e-12);
}

#[test]
fn analytic_scope_gates_differential_and_blocks_algebraic_domains() {
    let ctx = ComputeContext::cpu(2).unwrap();
    let engine = AnalysisEngine::new(Arc::clone(&ctx));

    // Discrete PrimeField tensor cannot be tracked for Differential inside AnalyticScope
    let fp = PrimeField::new(17).unwrap();
    let fp_raw = DenseTensor::from_slice::<i64>(&ctx, &[3], &[1, 5, 16]).unwrap();
    let fp_mt = MathTensor::try_new(&ctx, fp_raw, fp, 1e-9).unwrap();

    let blocked = AnalyticScope::enter(&engine, |mut scope| scope.track_in_space(&fp_mt));
    assert!(blocked.is_err());

    // Continuous PoincareBall tensor CAN be differentiated inside AnalyticScope,
    // then updated intrinsically via riemannian_step_from_diff!
    let hyp = PoincareBall::new(1.0).unwrap();
    let x_raw = DenseTensor::from_slice::<f32>(&ctx, &[3], &[0.2, -0.15, 0.1]).unwrap();
    let x_mt = MathTensor::try_new(&ctx, x_raw, hyp, 1e-5).unwrap();

    let diff = AnalyticScope::enter(&engine, |mut scope| {
        let xt = scope.track_in_space(&x_mt)?;
        // Loss = sum(x * x) => dL/dx = 2 * x
        let sq = scope.tape_mut().mul(&xt, &xt)?;
        let loss = scope.tape_mut().sum_dim(&sq, 0, true)?;
        let mut diffs = scope.into_differentials(&loss, &[xt])?;
        Ok(diffs.remove(0))
    })
    .unwrap();

    assert_eq!(diff.order(), 1);
    assert_eq!(diff.tag(), "vjp");
    let vjp_vals = diff.vjp().unwrap().to_vec::<f32>(&ctx).unwrap();
    assert!((vjp_vals[0] - 0.4).abs() < 1e-5);
    assert!((vjp_vals[1] + 0.3).abs() < 1e-5);

    let x_next = x_mt.riemannian_step_from_diff(&ctx, &diff, 0.25).unwrap();
    assert!(x_next.verify_axioms(&ctx).is_ok());
    // Moving toward origin reduces geodesic distance to origin
    let origin = MathTensor::try_new(
        &ctx,
        DenseTensor::from_slice::<f32>(&ctx, &[3], &[0.0, 0.0, 0.0]).unwrap(),
        hyp,
        1e-5,
    )
    .unwrap();
    let d_before = x_mt.distance_to(&origin, &ctx).unwrap();
    let d_after = x_next.distance_to(&origin, &ctx).unwrap();
    assert!(d_after < d_before, "expected d_after ({d_after}) < d_before ({d_before})");

    // Forward-mode JVP inside AnalyticScope
    let primal = DenseTensor::from_slice::<f32>(&ctx, &[2], &[2.0, 3.0]).unwrap();
    let tangent = DenseTensor::from_slice::<f32>(&ctx, &[2], &[1.0, 1.0]).unwrap();
    let (_, jvp_diff) = AnalyticScope::enter(&engine, |scope| {
        scope.forward_jvp(|c, z| z.mul(c, z), &primal, &tangent)
    })
    .unwrap();
    let dy = jvp_diff.jvp().unwrap().to_vec::<f32>(&ctx).unwrap();
    assert!((dy[0] - 4.0).abs() < 1e-5 && (dy[1] - 6.0).abs() < 1e-5);
}

#[test]
fn math_domain_controller_audits_repairs_and_steps_heterogeneous_spaces() {
    let ctx = ComputeContext::cpu(2).unwrap();
    let engine = AnalysisEngine::new(Arc::clone(&ctx));

    let id_sphere = ParamId::next();
    let id_hyp = ParamId::next();
    let id_stiefel = ParamId::next();
    let id_dir = ParamId::next();
    let id_prime = ParamId::next();

    let mut ctrl = MathDomainController::new(1e-4).unwrap();
    ctrl.register_riemannian(id_sphere, "head.sphere", Manifold::Sphere);
    ctrl.register_riemannian(id_hyp, "embed.poincare", PoincareBall::new(1.0).unwrap());
    ctrl.register_riemannian(id_stiefel, "attn.stiefel", StiefelManifold::new(4, 2).unwrap());
    ctrl.register_space(
        id_dir,
        "prior.dirichlet",
        Dirichlet::new(vec![2.0, 2.0, 2.0]).unwrap(),
    );
    ctrl.register_space(id_prime, "hash.prime", PrimeField::new(17).unwrap());

    // Intentionally drift sphere & stiefel off their manifolds
    let mut w_sphere = DenseTensor::from_slice::<f32>(&ctx, &[3], &[3.0, 4.0, 0.0]).unwrap();
    let mut w_hyp = DenseTensor::from_slice::<f32>(&ctx, &[3], &[0.1, -0.2, 0.15]).unwrap();
    let mut w_stiefel = DenseTensor::from_slice::<f32>(
        &ctx,
        &[4, 2],
        &[1.0, 2.0, 0.5, -1.0, -0.5, 1.5, 2.0, 0.3],
    )
    .unwrap();
    let w_dir = DenseTensor::from_slice::<f32>(&ctx, &[3], &[0.2, 0.3, 0.5]).unwrap();
    let mut w_prime = DenseTensor::from_slice::<i64>(&ctx, &[3], &[0, 7, 16]).unwrap();

    // 1. Audit catches exactly the 2 drifted parameters
    let report = ctrl
        .audit_all(
            &ctx,
            &[
                (id_sphere, &w_sphere),
                (id_hyp, &w_hyp),
                (id_stiefel, &w_stiefel),
                (id_dir, &w_dir),
                (id_prime, &w_prime),
            ],
        )
        .unwrap();
    assert!(!report.all_valid);
    assert_eq!(report.violations().len(), 2);

    // 2. Repair projects sphere and stiefel cleanly onto their manifolds; algebra cannot be projected
    assert!(ctrl.repair_one(&ctx, id_sphere, &mut w_sphere).unwrap());
    assert!(ctrl.repair_one(&ctx, id_stiefel, &mut w_stiefel).unwrap());
    assert!(ctrl.repair_one(&ctx, id_prime, &mut w_prime).is_err());

    let clean_report = ctrl
        .audit_all(
            &ctx,
            &[
                (id_sphere, &w_sphere),
                (id_hyp, &w_hyp),
                (id_stiefel, &w_stiefel),
                (id_dir, &w_dir),
                (id_prime, &w_prime),
            ],
        )
        .unwrap();
    assert!(clean_report.all_valid);

    // 3. Compute analytic Differentials inside AnalyticScope and apply space-aware step_all
    let (d_sphere, d_hyp, d_stiefel) = AnalyticScope::enter(&engine, |mut scope| {
        let ts = scope.track_free(w_sphere.clone());
        let th = scope.track_free(w_hyp.clone());
        let tst = scope.track_free(w_stiefel.clone());
        let l1 = scope.tape_mut().mul(&ts, &ts)?;
        let l1 = scope.tape_mut().sum_dim(&l1, 0, true)?;
        let l2 = scope.tape_mut().mul(&th, &th)?;
        let l2 = scope.tape_mut().sum_dim(&l2, 0, true)?;
        let l3 = scope.tape_mut().mul(&tst, &tst)?;
        let l3 = scope.tape_mut().sum_dim(&l3, 0, false)?;
        let l3 = scope.tape_mut().sum_dim(&l3, 0, true)?;
        let l12 = scope.tape_mut().add(&l1, &l2)?;
        let loss = scope.tape_mut().add(&l12, &l3)?;
        let mut diffs = scope.into_differentials(&loss, &[ts, th, tst])?;
        let d3 = diffs.pop().unwrap();
        let d2 = diffs.pop().unwrap();
        let d1 = diffs.pop().unwrap();
        Ok((d1, d2, d3))
    })
    .unwrap();

    // Trying to apply a Differential step to PrimeField (Algebra) is strictly blocked!
    let fake_prime_diff =
        Differential::from_vjp(DenseTensor::from_slice::<f32>(&ctx, &[3], &[0.1, 0.1, 0.1]).unwrap());
    assert!(ctrl
        .step_one(&ctx, id_prime, &mut w_prime, &fake_prime_diff, 0.1)
        .is_err());

    // Batch Riemannian step keeps ALL manifolds strictly valid
    let updated = ctrl
        .step_all(
            &ctx,
            &mut [
                (id_sphere, &mut w_sphere),
                (id_hyp, &mut w_hyp),
                (id_stiefel, &mut w_stiefel),
            ],
            &[
                (id_sphere, d_sphere),
                (id_hyp, d_hyp),
                (id_stiefel, d_stiefel),
            ],
            0.1,
        )
        .unwrap();
    assert_eq!(updated, 3);

    let post_report = ctrl
        .audit_all(
            &ctx,
            &[
                (id_sphere, &w_sphere),
                (id_hyp, &w_hyp),
                (id_stiefel, &w_stiefel),
                (id_dir, &w_dir),
                (id_prime, &w_prime),
            ],
        )
        .unwrap();
    assert!(post_report.all_valid);
}

#[test]
fn math_domain_and_einsum_run_on_cuda_gpu_when_available() {
    let Ok(dev) = synop_hal::CudaDevice::open_device(0) else {
        return; // Skip gracefully on CPU-only hosts
    };
    let ctx = ComputeContext::cuda(dev, 8 * 1024 * 1024).unwrap();
    let engine = AnalysisEngine::new(Arc::clone(&ctx));

    // 1. PoincareBall MathTensor + AnalyticScope VJP + Riemannian step on CUDA GPU
    let hyp = PoincareBall::new(1.0).unwrap();
    let x_gpu = DenseTensor::from_slice::<f32>(&ctx, &[3], &[0.2, -0.15, 0.1]).unwrap();
    let x_mt = MathTensor::try_new(&ctx, x_gpu, hyp, 1e-4).unwrap();
    let diff = AnalyticScope::enter(&engine, |mut scope| {
        let xt = scope.track_in_space(&x_mt)?;
        let sq = scope.tape_mut().mul(&xt, &xt)?;
        let loss = scope.tape_mut().sum_dim(&sq, 0, true)?;
        Ok(scope.into_differentials(&loss, &[xt])?.remove(0))
    })
    .unwrap();
    let x_next = x_mt.riemannian_step_from_diff(&ctx, &diff, 0.25).unwrap();
    assert!(x_next.verify_axioms(&ctx).is_ok());

    // 2. Device-resident CUDA RK4 ODE: dy/dt = -y, y(0) = [1, 2] => y(1) ≈ [e^-1, 2e^-1]
    let y0 = DenseTensor::from_slice::<f32>(&ctx, &[2], &[1.0, 2.0]).unwrap();
    let y1 = engine
        .ode_solve_rk4(|_t, s| synop_compute::scale_f32(&ctx, s, -1.0), &y0, 0.0, 1.0, 20)
        .unwrap()
        .to_vec::<f32>(&ctx)
        .unwrap();
    let e_inv = (-1.0_f32).exp();
    assert!((y1[0] - e_inv).abs() < 1e-4, "CUDA RK4 y1[0]={} vs {}", y1[0], e_inv);
    assert!((y1[1] - 2.0 * e_inv).abs() < 1e-4, "CUDA RK4 y1[1]={} vs {}", y1[1], 2.0 * e_inv);

    // 3. Differentiable Tape::einsum on CUDA GPU
    let q = DenseTensor::from_slice::<f32>(&ctx, &[1, 2, 4, 4], &(0..32).map(|i| (i as f32) * 0.05).collect::<Vec<_>>()).unwrap();
    let k = DenseTensor::from_slice::<f32>(&ctx, &[1, 2, 4, 4], &(0..32).map(|i| (i as f32) * -0.03 + 0.2).collect::<Vec<_>>()).unwrap();
    let go = DenseTensor::from_slice::<f32>(&ctx, &[1, 2, 4, 4], &vec![1.0_f32; 32]).unwrap();
    let mut tape = synop_math::Tape::new(Arc::clone(&ctx));
    let tq = tape.leaf(q, true);
    let tk = tape.leaf(k, true);
    let out = tape.einsum("bhid,bhjd->bhij", &[&tq, &tk]).unwrap();
    let grads = tape.into_backward(&out, go).unwrap();
    assert_eq!(grads.get(&tq).unwrap().numel(), 32);
    assert_eq!(grads.get(&tk).unwrap().numel(), 32);
}
