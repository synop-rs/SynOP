//! End-to-end tests for the universal differentiable operator boundary (`Tape::register_boundary` /
//! `OpRecord::CustomVjp`):
//!   1. Child definite integration -> parent differentiation (Leibniz integral rule)
//!   2. Activation checkpointing via isolated local sub-tape recomputation
//!   3. Multi-stage (multi-GPU pipeline style) boundary connecting `Tape_0` and `Tape_1`
//!   4. Bidirectional `NaN`/`Inf`, gradient-count, and shape invariant guards.

use std::sync::Arc;

use synop_autograd::{QuadratureRule, Tape, quadrature_nodes_weights};
use synop_compute::{ActivationOp, ComputeContext, DenseTensor, activation, matmul};

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn boundary_leibniz_child_integral_parent_differentiation() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    // Child computes y(x) = ∫_0^1 (x * 3*t^2) dt = x (exact by Gauss-Legendre 4)
    // Parent computes L = mean((y - target)^2) and differentiates w.r.t. x.
    let x_vals = [1.5_f32, -2.0, 0.75, 3.0];
    let target_vals = [0.5_f32, 0.0, 1.25, 1.0];
    let x_t = DenseTensor::from_f32_slice(&ctx, &[2, 2], &x_vals).expect("x");
    let target_t = DenseTensor::from_f32_slice(&ctx, &[2, 2], &target_vals).expect("target");

    let pts = quadrature_nodes_weights(0.0, 1.0, 4, QuadratureRule::GaussLegendre4).expect("quad");

    let mut parent_tape = Tape::new(Arc::clone(&ctx));
    let tx = parent_tape.leaf(x_t.clone(), true);

    // Forward quadrature (isolated from parent tape)
    let mut y_acc = vec![0.0_f32; 4];
    for &(t, w) in &pts {
        let coeff = (3.0 * t * t * w) as f32;
        for (dst, &xv) in y_acc.iter_mut().zip(x_vals.iter()) {
            *dst += xv * coeff;
        }
    }
    let y_out = DenseTensor::from_f32_slice(&ctx, &[2, 2], &y_acc).expect("y_out");

    // Register a single Leibniz boundary node on parent tape:
    // ∂L/∂x = ∫_0^1 (∂L/∂y * 3*t^2) dt = grad_out * Σ (w_i * 3*t_i^2)
    let pts_bwd = pts.clone();
    let ty = parent_tape
        .register_boundary(
            &[&tx],
            y_out,
            "quadrature_leibniz",
            Box::new(move |bctx, grad_out| {
                let g_vals = grad_out.to_f32_vec(bctx)?;
                let mut dx = vec![0.0_f32; g_vals.len()];
                for &(t, w) in &pts_bwd {
                    let coeff = (3.0 * t * t * w) as f32;
                    for (dst, &gv) in dx.iter_mut().zip(g_vals.iter()) {
                        *dst += gv * coeff;
                    }
                }
                Ok(vec![DenseTensor::from_f32_slice(bctx, &[2, 2], &dx)?])
            }),
        )
        .expect("register_boundary");

    let (_loss, loss_id) = parent_tape.mse_loss(&ty, &target_t).expect("mse");
    let grads = parent_tape.backward_from_loss(loss_id).expect("backward");
    let diff = grads.differential(&tx).expect("Differential from GradStore");
    assert_eq!(diff.order(), 1);
    assert_eq!(diff.tag(), "vjp");
    let dx = diff.vjp().expect("dx").to_f32_vec(&ctx).expect("vec");

    // Analytic: L = (1/4) Σ (x_i - target_i)^2  =>  ∂L/∂x_i = 0.5 * (x_i - target_i)
    let expected: Vec<f32> = x_vals
        .iter()
        .zip(target_vals.iter())
        .map(|(x, t)| 0.5 * (x - t))
        .collect();
    let err = max_abs_diff(&dx, &expected);
    assert!(err < 1e-6, "Leibniz boundary grad mismatch: err={err:e}, got={dx:?}, exp={expected:?}");
}

#[test]
fn boundary_activation_checkpointing_matches_full_tape() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let x = DenseTensor::from_f32_slice(&ctx, &[2, 3], &[0.5, -0.3, 0.8, -0.2, 0.7, 0.1]).expect("x");
    let w1 = DenseTensor::from_f32_slice(&ctx, &[3, 4], &[
        0.2, -0.1, 0.4, 0.3,
        -0.5, 0.6, -0.2, 0.1,
        0.3, 0.2, 0.5, -0.4,
    ])
    .expect("w1");
    let w2 = DenseTensor::from_f32_slice(&ctx, &[4, 2], &[
        0.4, -0.3,
        0.1, 0.5,
        -0.2, 0.6,
        0.3, -0.1,
    ])
    .expect("w2");
    let target = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[1.0, -0.5, 0.2, 0.8]).expect("target");

    // Reference: full uncheckpointed tape
    let mut ref_tape = Tape::new(Arc::clone(&ctx));
    let rx = ref_tape.leaf(x.clone(), true);
    let rw1 = ref_tape.leaf(w1.clone(), true);
    let rw2 = ref_tape.leaf(w2.clone(), true);
    let rh = ref_tape.matmul(&rx, &rw1, false).expect("mm1");
    let ra = ref_tape.relu(&rh).expect("relu");
    let ry = ref_tape.matmul(&ra, &rw2, false).expect("mm2");
    let (_ref_loss, ref_loss_id) = ref_tape.mse_loss(&ry, &target).expect("mse");
    let ref_grads = ref_tape.backward_from_loss(ref_loss_id).expect("ref bwd");

    // Checkpointed: forward runs raw compute ops (zero intermediates kept on parent tape);
    // backward recomputes a short local sub-tape inside CustomVjp.
    let h_raw = matmul(&ctx, &x, &w1, false).expect("raw mm1");
    let a_raw = activation(&ctx, &h_raw, ActivationOp::Relu).expect("raw relu");
    let y_raw = matmul(&ctx, &a_raw, &w2, false).expect("raw mm2");

    let mut ckpt_tape = Tape::new(Arc::clone(&ctx));
    let cx = ckpt_tape.leaf(x.clone(), true);
    let cw1 = ckpt_tape.leaf(w1.clone(), true);
    let cw2 = ckpt_tape.leaf(w2.clone(), true);

    let ctx_bwd = Arc::clone(&ctx);
    let x_saved = x.clone();
    let w1_saved = w1.clone();
    let w2_saved = w2.clone();
    let cy = ckpt_tape
        .register_boundary(
            &[&cx, &cw1, &cw2],
            y_raw,
            "checkpoint_mlp_block",
            Box::new(move |_bctx, grad_out| {
                let mut sub = Tape::new(Arc::clone(&ctx_bwd));
                let sx = sub.leaf(x_saved.clone(), true);
                let sw1 = sub.leaf(w1_saved.clone(), true);
                let sw2 = sub.leaf(w2_saved.clone(), true);
                let sh = sub.matmul(&sx, &sw1, false)?;
                let sa = sub.relu(&sh)?;
                let sy = sub.matmul(&sa, &sw2, false)?;
                let sg = sub.backward(&sy, grad_out.clone())?;
                Ok(vec![
                    sg.get(&sx).expect("sx").clone(),
                    sg.get(&sw1).expect("sw1").clone(),
                    sg.get(&sw2).expect("sw2").clone(),
                ])
            }),
        )
        .expect("register ckpt");

    let (_ckpt_loss, ckpt_loss_id) = ckpt_tape.mse_loss(&cy, &target).expect("mse");
    let ckpt_grads = ckpt_tape.backward_from_loss(ckpt_loss_id).expect("ckpt bwd");

    for (name, r_t, c_t) in [
        ("dx", ref_grads.get(&rx).unwrap(), ckpt_grads.get(&cx).unwrap()),
        ("dw1", ref_grads.get(&rw1).unwrap(), ckpt_grads.get(&cw1).unwrap()),
        ("dw2", ref_grads.get(&rw2).unwrap(), ckpt_grads.get(&cw2).unwrap()),
    ] {
        let rv = r_t.to_f32_vec(&ctx).unwrap();
        let cv = c_t.to_f32_vec(&ctx).unwrap();
        let err = max_abs_diff(&rv, &cv);
        assert!(err < 1e-6, "checkpoint {name} mismatch: err={err:e}");
    }
}

#[test]
fn boundary_two_stage_pipeline_matches_single_tape() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let x = DenseTensor::from_f32_slice(&ctx, &[2, 3], &[0.4, -0.6, 0.2, 0.9, -0.1, 0.5]).expect("x");
    let w0 = DenseTensor::from_f32_slice(&ctx, &[3, 3], &[
        0.3, -0.2, 0.5,
        0.1, 0.4, -0.3,
        -0.4, 0.2, 0.6,
    ])
    .expect("w0");
    let w1 = DenseTensor::from_f32_slice(&ctx, &[3, 2], &[
        0.5, -0.1,
        -0.3, 0.7,
        0.2, 0.4,
    ])
    .expect("w1");
    let target = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[0.2, 0.8, -0.4, 0.6]).expect("target");

    // Reference: single unified tape
    let mut ref_tape = Tape::new(Arc::clone(&ctx));
    let rx = ref_tape.leaf(x.clone(), false);
    let rw0 = ref_tape.leaf(w0.clone(), true);
    let rw1 = ref_tape.leaf(w1.clone(), true);
    let rh0 = ref_tape.matmul(&rx, &rw0, false).unwrap();
    let ra0 = ref_tape.relu(&rh0).unwrap();
    let ry = ref_tape.matmul(&ra0, &rw1, false).unwrap();
    let (_, ref_lid) = ref_tape.mse_loss(&ry, &target).unwrap();
    let ref_g = ref_tape.backward_from_loss(ref_lid).unwrap();

    // Stage 0 local tape (simulating GPU 0)
    let mut tape0 = Tape::new(Arc::clone(&ctx));
    let s0_x = tape0.leaf(x.clone(), false);
    let s0_w0 = tape0.leaf(w0.clone(), true);
    let s0_h0 = tape0.matmul(&s0_x, &s0_w0, false).unwrap();
    let s0_a0 = tape0.relu(&s0_h0).unwrap();
    let a0_transfer = s0_a0.data().clone();

    // Stage 1 local tape (simulating GPU 1): receives `a0_transfer` across a boundary node
    // that rewinds `tape0` when upstream `grad_a0` arrives.
    let mut tape1 = Tape::new(Arc::clone(&ctx));
    let s1_w0_proxy = tape1.leaf(w0.clone(), true);
    let s1_w1 = tape1.leaf(w1.clone(), true);
    let s1_a0 = tape1
        .register_boundary(
            &[&s1_w0_proxy],
            a0_transfer,
            "pipeline_stage0_to_stage1",
            Box::new(move |_bctx, grad_a0| {
                let g0 = tape0.backward(&s0_a0, grad_a0.clone())?;
                Ok(vec![g0.get(&s0_w0).expect("s0_w0 grad").clone()])
            }),
        )
        .expect("stage boundary");
    let s1_y = tape1.matmul(&s1_a0, &s1_w1, false).unwrap();
    let (_, s1_lid) = tape1.mse_loss(&s1_y, &target).unwrap();
    let s1_g = tape1.backward_from_loss(s1_lid).unwrap();

    let dw0_err = max_abs_diff(
        &ref_g.get(&rw0).unwrap().to_f32_vec(&ctx).unwrap(),
        &s1_g.get(&s1_w0_proxy).unwrap().to_f32_vec(&ctx).unwrap(),
    );
    let dw1_err = max_abs_diff(
        &ref_g.get(&rw1).unwrap().to_f32_vec(&ctx).unwrap(),
        &s1_g.get(&s1_w1).unwrap().to_f32_vec(&ctx).unwrap(),
    );
    assert!(dw0_err < 1e-6, "stage 0 dw0 mismatch: {dw0_err:e}");
    assert!(dw1_err < 1e-6, "stage 1 dw1 mismatch: {dw1_err:e}");
}

#[test]
fn boundary_guards_block_nan_count_and_shape_violations() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let x = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 3.0, 4.0]).expect("x");
    let target = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[0.0, 0.0, 0.0, 0.0]).expect("t");

    // 1. Non-finite output rejected at register_boundary
    let mut t1 = Tape::new(Arc::clone(&ctx));
    let lx1 = t1.leaf(x.clone(), true);
    let nan_out = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[1.0, f32::NAN, 0.0, 0.0]).unwrap();
    assert!(
        t1.register_boundary(&[&lx1], nan_out, "nan_out", Box::new(|_, g| Ok(vec![g.clone()])))
            .is_err()
    );

    // 2. Non-finite gradient returned by VJP rejected at backward
    let mut t2 = Tape::new(Arc::clone(&ctx));
    let lx2 = t2.leaf(x.clone(), true);
    let ly2 = t2
        .register_boundary(
            &[&lx2],
            x.clone(),
            "nan_grad",
            Box::new(|bctx, _| {
                Ok(vec![DenseTensor::from_f32_slice(
                    bctx,
                    &[2, 2],
                    &[0.0, f32::INFINITY, 0.0, 0.0],
                )?])
            }),
        )
        .unwrap();
    let (_, lid2) = t2.mse_loss(&ly2, &target).unwrap();
    assert!(t2.backward_from_loss(lid2).is_err());

    // 3. Mismatched gradient count rejected
    let mut t3 = Tape::new(Arc::clone(&ctx));
    let lx3 = t3.leaf(x.clone(), true);
    let ly3 = t3
        .register_boundary(&[&lx3], x.clone(), "bad_count", Box::new(|_, _| Ok(vec![])))
        .unwrap();
    let (_, lid3) = t3.mse_loss(&ly3, &target).unwrap();
    assert!(t3.backward_from_loss(lid3).is_err());

    // 4. Mismatched gradient shape rejected
    let mut t4 = Tape::new(Arc::clone(&ctx));
    let lx4 = t4.leaf(x.clone(), true);
    let ly4 = t4
        .register_boundary(
            &[&lx4],
            x.clone(),
            "bad_shape",
            Box::new(|bctx, _| Ok(vec![DenseTensor::from_f32_slice(bctx, &[4], &[1.0; 4])?])),
        )
        .unwrap();
    let (_, lid4) = t4.mse_loss(&ly4, &target).unwrap();
    assert!(t4.backward_from_loss(lid4).is_err());
}

#[test]
fn consuming_backward_releases_saved_state_and_intermediate_grads_mid_sweep() {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let x = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[1.0, -2.0, 0.5, 3.0]).expect("x");
    let target = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[0.0, 0.0, 0.0, 0.0]).expect("t");

    let stage2_dropped = Arc::new(AtomicBool::new(false));
    let stage1_saw_stage2_already_dropped = Arc::new(AtomicBool::new(false));

    let mut tape = Tape::new(Arc::clone(&ctx));
    let tx = tape.leaf(x.clone(), true);

    // Stage 1 (earlier in forward => runs LATER in reverse sweep)
    let saw_flag = Arc::clone(&stage1_saw_stage2_already_dropped);
    let check_dropped = Arc::clone(&stage2_dropped);
    let h1 = tape
        .register_boundary(
            &[&tx],
            x.clone(),
            "stage1_checks_stage2_release",
            Box::new(move |_bctx, grad_out| {
                // By the time reverse sweep reaches Stage 1, Stage 2's saved state MUST already be dropped!
                saw_flag.store(check_dropped.load(Ordering::SeqCst), Ordering::SeqCst);
                Ok(vec![grad_out.clone()])
            }),
        )
        .expect("stage1");

    // Stage 2 (later in forward => runs FIRST in reverse sweep, then dropped immediately)
    let drop_guard = DropFlag(Arc::clone(&stage2_dropped));
    let h2 = tape
        .register_boundary(
            &[&h1],
            x.clone(),
            "stage2_holds_saved_state",
            Box::new(move |_bctx, grad_out| {
                let _keep_alive = &drop_guard;
                Ok(vec![grad_out.clone()])
            }),
        )
        .expect("stage2");

    let (_, lid) = tape.mse_loss(&h2, &target).expect("mse");
    assert!(!stage2_dropped.load(Ordering::SeqCst), "stage2 should still be alive before backward");

    let grads = tape.into_backward_from_loss(lid).expect("into_backward");

    assert!(
        stage2_dropped.load(Ordering::SeqCst),
        "stage2 saved state must be dropped"
    );
    assert!(
        stage1_saw_stage2_already_dropped.load(Ordering::SeqCst),
        "stage2 saved state must be released MID-SWEEP before stage1 executes"
    );
    // Leaf gradient is preserved while intermediate node gradients (h1, h2) were freed mid-sweep.
    assert!(grads.get(&tx).is_some(), "leaf grad must be preserved");
    assert!(grads.get(&h1).is_none(), "intermediate h1 grad must be freed mid-sweep");
    assert!(grads.get(&h2).is_none(), "intermediate h2 grad must be freed mid-sweep");
}

#[test]
fn tape_grad_multi_output_partial_input_and_dead_branch_pruning() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let a = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let b = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[0.5, -1.0, 2.0, 0.25]).unwrap();
    let unused_t = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[7.0, 8.0, 9.0, 10.0]).unwrap();

    let dead_branch_executed = Arc::new(AtomicBool::new(false));
    let dead_flag = Arc::clone(&dead_branch_executed);

    let mut tape = Tape::new(Arc::clone(&ctx));
    let la = tape.leaf(a.clone(), true);
    let lb = tape.leaf(b.clone(), true);
    let lu = tape.leaf(unused_t, true);

    // Dead branch depending ONLY on `la` (NOT `lb`): registers a CustomVjp sentinel that flags if run!
    let dead_out = tape
        .register_boundary(
            &[&la],
            a.clone(),
            "dead_branch_sentinel",
            Box::new(move |_bctx, g| {
                dead_flag.store(true, Ordering::SeqCst);
                Ok(vec![g.clone()])
            }),
        )
        .unwrap();

    // Two outputs: y1 = dead_out + lb, y2 = 2.0 * lb
    let y1 = tape.add(&dead_out, &lb).unwrap();
    let y2 = tape.scale(&lb, 2.0).unwrap();

    let dy1 = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[1.0, 1.0, 1.0, 1.0]).unwrap();
    let dy2 = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[3.0, 3.0, 3.0, 3.0]).unwrap();

    // 1. Differentiate `[y1, y2]` ONLY w.r.t. `[lb]`:
    //    ∂(1*y1 + 3*y2)/∂lb = 1 + 3*2 = 7.0, and dead_out (only depending on `la`) MUST be pruned!
    let g_lb = tape
        .grad(&[&y1, &y2], &[dy1.clone(), dy2.clone()], &[&lb], false)
        .expect("grad w.r.t. lb");
    assert!(
        !dead_branch_executed.load(Ordering::SeqCst),
        "dead branch unreachable from `lb` must NOT execute"
    );
    let lb_vals = g_lb[0].as_ref().unwrap().to_f32_vec(&ctx).unwrap();
    assert!(max_abs_diff(&lb_vals, &[7.0, 7.0, 7.0, 7.0]) < 1e-6);

    // 2. Requesting unused input `lu` with allow_unused=false returns Err, with allow_unused=true returns None
    assert!(tape.grad(&[&y1], &[dy1.clone()], &[&lu], false).is_err());
    let g_unused = tape
        .into_grad(&[&y1, &y2], &[dy1, dy2], &[&lb, &lu], true)
        .expect("into_grad allow_unused=true");
    assert!(g_unused[0].is_some());
    assert!(g_unused[1].is_none());
    assert!(
        !dead_branch_executed.load(Ordering::SeqCst),
        "into_grad must also prune dead branches"
    );
}

#[test]
fn cow_inplace_guard_preserves_tape_saved_tensors_and_stays_zero_alloc_when_unique() {
    use synop_compute::scale_inplace_f32;

    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let mut x = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[2.0, -3.0, 4.0, 1.0]).unwrap();
    let dy = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[1.0, 1.0, 1.0, 1.0]).unwrap();

    // 1. Unique owner: storage_ref_count == 1 -> zero-alloc in-place mutation
    assert_eq!(x.storage_ref_count(), 1);
    let mut solo = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(solo.storage_ref_count(), 1);
    scale_inplace_f32(&ctx, &mut solo, 2.0).unwrap();
    assert_eq!(solo.storage_ref_count(), 1);
    assert!(max_abs_diff(&solo.to_f32_vec(&ctx).unwrap(), &[2.0, 4.0, 6.0, 8.0]) < 1e-6);

    // 2. Shared with Tape: y = x * x => dy/dx = 2 * x = [4.0, -6.0, 8.0, 2.0]
    let mut tape = Tape::new(Arc::clone(&ctx));
    let tx = tape.leaf(x.clone(), true);
    let ty = tape.mul(&tx, &tx).unwrap();
    assert!(x.storage_ref_count() > 1, "x buffer is shared with Tape");

    // Mutate `x` in-place to zero BEFORE backward: CoW detaches `x`, leaving Tape's saved buffer untouched!
    scale_inplace_f32(&ctx, &mut x, 0.0).unwrap();
    assert_eq!(x.storage_ref_count(), 1, "x detached into its own buffer");
    assert!(max_abs_diff(&x.to_f32_vec(&ctx).unwrap(), &[0.0, 0.0, 0.0, 0.0]) < 1e-6);

    let grads = tape.into_backward(&ty, dy).expect("backward");
    let dx = grads.get(&tx).unwrap().to_f32_vec(&ctx).unwrap();
    assert!(
        max_abs_diff(&dx, &[4.0, -6.0, 8.0, 2.0]) < 1e-6,
        "Tape backward must see original uncorrupted x: got={dx:?}"
    );
}

#[test]
fn immutable_tensor_blocks_all_mutable_ops_and_multi_dtype_inplace_works() {
    use synop_autograd::GradAccumulator;
    use synop_compute::{
        MutKey, MutabilityError, TensorMutAssign, adamw_step, kv_cache_update, l2_norm_sq,
    };
    use synop_dtype::ScalarDType;

    let ctx = ComputeContext::cpu(2).expect("cpu ctx");

    // 1. Immutable constant tensor blocks every mutable op (`adamw_step`, `kv_cache_update`, and `in_mut_scope`)
    let mut frozen = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 3.0, 4.0])
        .unwrap()
        .into_immutable();
    assert!(frozen.is_immutable());
    let delta = DenseTensor::from_f32_slice(&ctx, &[2, 2], &[0.5, 0.5, 0.5, 0.5]).unwrap();
    let mut m = DenseTensor::zeros_f32(&ctx, &[2, 2]).unwrap();
    let mut v = DenseTensor::zeros_f32(&ctx, &[2, 2]).unwrap();

    assert!(adamw_step(&ctx, &mut frozen, &delta, &mut m, &mut v, 0.01, 0.9, 0.999, 1e-8, 0.0, 1).is_err());

    let mut frozen_cache = DenseTensor::zeros_f32(&ctx, &[1, 1, 4, 2]).unwrap().into_immutable();
    let new_kv = DenseTensor::from_f32_slice(&ctx, &[1, 1, 1, 2], &[1.0, 2.0]).unwrap();
    assert!(kv_cache_update(&ctx, &mut frozen_cache, &new_kv, 0).is_err());
    // Original values remain untouched
    assert!(max_abs_diff(&frozen.to_f32_vec(&ctx).unwrap(), &[1.0, 2.0, 3.0, 4.0]) < 1e-6);

    // 2. Multi-dtype (`F64`, `BF16`, `F16`) support exclusively via `MutKey` + `TensorMutAssign`
    let a64 = DenseTensor::from_slice(&ctx, &[2], &[1.25_f64, -2.5_f64])
        .unwrap()
        .into_access();
    let b64 = DenseTensor::from_slice(&ctx, &[2], &[0.75_f64, 0.5_f64]).unwrap();
    let (a64, nsq_mid) = MutKey::enter_region(|key| {
        a64.in_mut_scope(key, |m| {
            m.add_assign(&ctx, &b64)?;         // [2.0, -2.0]
            m.mul_scalar_assign(&ctx, 0.5)?;   // [1.0, -1.0]
            let nsq = l2_norm_sq(&ctx, m.as_ref())?;
            m.zero_assign(&ctx)?;              // [0.0, 0.0]
            Ok::<f64, synop_compute::ComputeError>(nsq)
        })
    })
    .expect("F64 MutKey scope");
    assert!((nsq_mid - 2.0).abs() < 1e-12);
    assert!((l2_norm_sq(&ctx, a64.as_ref()).unwrap()).abs() < 1e-12);

    // 2b. BF16 & F16 via GradAccumulator (no FP32 hardcoding, no public *_inplace!)
    for dt in [ScalarDType::BF16, ScalarDType::F16] {
        let g1 = DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, 3.0])
            .unwrap()
            .cast(&ctx, dt)
            .unwrap();
        let g2 = DenseTensor::from_f32_slice(&ctx, &[2], &[3.0, 5.0])
            .unwrap()
            .cast(&ctx, dt)
            .unwrap();
        let mut acc = GradAccumulator::new();
        acc.add_micro_grads(&ctx, vec![g1]).unwrap();
        acc.add_micro_grads(&ctx, vec![g2]).unwrap();
        let mean = acc.finish_mean(&ctx).unwrap();
        assert_eq!(mean[0].dtype(), dt);
        let mean_f32 = mean[0].cast(&ctx, ScalarDType::F32).unwrap().to_f32_vec(&ctx).unwrap();
        assert!(max_abs_diff(&mean_f32, &[2.0, 4.0]) < 2e-2, "dtype={dt:?} mean={mean_f32:?}");
        let nsq = l2_norm_sq(&ctx, &mean[0]).unwrap();
        assert!((nsq - 20.0).abs() < 0.2, "dtype={dt:?} l2_norm_sq={nsq}");
    }

    // 3. Lowest-level `synop_dtype::Access<DenseTensor, Immutable>` <-> `Mutable` scoped transition
    let acc_t = DenseTensor::from_f32_slice(&ctx, &[2], &[2.0, 4.0])
        .unwrap()
        .into_access();
    assert!(!acc_t.is_mutable_state());
    let (acc_t, nsq_after) = MutKey::enter_region(|key| {
        acc_t.in_mut_scope(key, |m| {
            assert!(m.is_mutable_state());
            m.mul_scalar_assign(&ctx, 0.5)?;
            l2_norm_sq(&ctx, m.as_ref())
        })
    })
    .expect("mutability region transition");
    assert!(!acc_t.is_mutable_state());
    assert!((nsq_after - 5.0).abs() < 1e-6);

    // Locked constant via `into_immutable().into_access()` cannot enter `in_mut_scope`
    let const_access = DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, 1.0])
        .unwrap()
        .into_immutable()
        .into_access();
    assert!(const_access.is_locked_constant());
    let blocked = MutKey::enter_region(|key| {
        const_access.in_mut_scope(key, |m| m.zero_assign(&ctx))
    });
    assert!(matches!(blocked, Err(MutabilityError::LockedConstant)));

    // 4. 1:1 TensorMutAssign (`add_assign`, `sub_assign`, `mul_assign`, `div_assign`) inside MutKey scope
    let base = DenseTensor::from_f32_slice(&ctx, &[2], &[4.0, 8.0])
        .unwrap()
        .into_access();
    let add_rhs = DenseTensor::from_f32_slice(&ctx, &[2], &[2.0, 2.0]).unwrap(); // [6, 10]
    let sub_rhs = DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, 2.0]).unwrap(); // [5, 8]
    let mul_rhs = DenseTensor::from_f32_slice(&ctx, &[2], &[2.0, 0.5]).unwrap(); // [10, 4]
    let div_rhs = DenseTensor::from_f32_slice(&ctx, &[2], &[2.0, 4.0]).unwrap(); // [5, 1]
    let zero_rhs = DenseTensor::from_f32_slice(&ctx, &[2], &[0.0, 1.0]).unwrap();

    let (base, ()) = MutKey::enter_region(|key| {
        base.in_mut_scope(key, |m| {
            m.add_assign(&ctx, &add_rhs)?;
            m.sub_assign(&ctx, &sub_rhs)?;
            m.mul_assign(&ctx, &mul_rhs)?;
            m.div_assign(&ctx, &div_rhs)?;
            assert!(m.div_assign(&ctx, &zero_rhs).is_err());
            assert!(m.div_scalar_assign(&ctx, 0.0).is_err());
            Ok::<(), synop_compute::ComputeError>(())
        })
    })
    .expect("TensorMutAssign chain");
    assert!(max_abs_diff(&base.as_ref().to_f32_vec(&ctx).unwrap(), &[5.0, 1.0]) < 1e-6);
}
