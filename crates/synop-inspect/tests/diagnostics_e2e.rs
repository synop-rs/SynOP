use std::sync::Arc;

use synop_autograd::{DualTensor, ForwardDualGuard, Tape};
use synop_compute::{ComputeContext, DenseTensor};
use synop_inspect::{
    DiagnosticsSuite, FiniteDiffMethod, GradCheckConfig, GradCheckSummary, GradientChecker,
    InspectError, InspectResult, JacobianLayerSummary, JacobianLens, JacobianLensConfig,
    LayerJacobianSpec, LayerNormInput, NormCheckerConfig,
};

fn make_ctx() -> Arc<ComputeContext> {
    ComputeContext::cpu(1).expect("cpu context")
}

/// End-to-end verification connecting REAL `synop-autograd` Reverse `Tape` (VJP) +
/// Forward `DualTensor` (JVP) on nonlinear `y = silu(x @ W)` into `GradientChecker`,
/// `JacobianLens`, `NormChecker`, and `DiagnosticsSuite` (JSON + Markdown + HTML dashboard).
#[test]
fn e2e_real_autograd_tape_and_dual_tensor_diagnostics_pipeline() {
    let ctx = make_ctx();

    // W shape [3, 2] so x ([1, 3]) @ W ([3, 2]) -> [1, 2]
    let w_data: [f32; 6] = [1.2, -0.3, -0.4, 0.9, 0.7, 0.5];
    let x0: [f64; 3] = [0.6, -0.35, 0.8];

    // 1. Real Forward DualTensor JVP for nonlinear y = silu(x @ W)
    let jvp_fn = |v: &[f64]| -> InspectResult<Vec<f64>> {
        let guard = ForwardDualGuard::enter()
            .map_err(|e| InspectError::Compute(e.to_string()))?;
        let x_p = DenseTensor::from_slice::<f32>(
            &ctx,
            &[1, 3],
            &[x0[0] as f32, x0[1] as f32, x0[2] as f32],
        )
        .map_err(|e| InspectError::Compute(e.to_string()))?;
        let x_t = DenseTensor::from_slice::<f32>(
            &ctx,
            &[1, 3],
            &[v[0] as f32, v[1] as f32, v[2] as f32],
        )
        .map_err(|e| InspectError::Compute(e.to_string()))?;
        let w_p = DenseTensor::from_slice::<f32>(&ctx, &[3, 2], &w_data)
            .map_err(|e| InspectError::Compute(e.to_string()))?;

        let dx = guard
            .make_dual(x_p, x_t)
            .map_err(|e| InspectError::Compute(e.to_string()))?;
        let dw = DualTensor::constant(w_p);
        let dy = dx
            .matmul(&ctx, &dw)
            .map_err(|e| InspectError::Compute(e.to_string()))?
            .silu(&ctx)
            .map_err(|e| InspectError::Compute(e.to_string()))?;
        let tan = guard
            .unpack_tangent(&dy)
            .ok_or(InspectError::InvalidArgument("missing DualTensor tangent"))?
            .to_vec::<f32>(&ctx)
            .map_err(|e| InspectError::Compute(e.to_string()))?;
        Ok(tan.into_iter().map(f64::from).collect())
    };

    // 2. Real Reverse Tape VJP for the exact same nonlinear y = silu(x @ W)
    let vjp_fn = |u: &[f64]| -> InspectResult<Vec<f64>> {
        let mut tape = Tape::new(Arc::clone(&ctx));
        let x_t = DenseTensor::from_slice::<f32>(
            &ctx,
            &[1, 3],
            &[x0[0] as f32, x0[1] as f32, x0[2] as f32],
        )
        .map_err(|e| InspectError::Compute(e.to_string()))?;
        let w_t = DenseTensor::from_slice::<f32>(&ctx, &[3, 2], &w_data)
            .map_err(|e| InspectError::Compute(e.to_string()))?;
        let u_t = DenseTensor::from_slice::<f32>(&ctx, &[1, 2], &[u[0] as f32, u[1] as f32])
            .map_err(|e| InspectError::Compute(e.to_string()))?;

        let x_leaf = tape.leaf(x_t, true);
        let w_leaf = tape.leaf(w_t, false);
        let h = tape
            .matmul(&x_leaf, &w_leaf, false)
            .map_err(|e| InspectError::Compute(e.to_string()))?;
        let y = tape
            .silu(&h)
            .map_err(|e| InspectError::Compute(e.to_string()))?;
        let grads = tape
            .backward(&y, u_t)
            .map_err(|e| InspectError::Compute(e.to_string()))?;
        let gx = grads
            .get(&x_leaf)
            .ok_or(InspectError::InvalidArgument("missing grad for x"))?
            .to_vec::<f32>(&ctx)
            .map_err(|e| InspectError::Compute(e.to_string()))?;
        Ok(gx.into_iter().map(f64::from).collect())
    };

    // Adjoint identity test: <J v, u> == <v, J^T u> between live Tape and DualTensor!
    let gc_cfg = GradCheckConfig {
        method: FiniteDiffMethod::Richardson4th,
        eps: 1e-3,
        rtol: 1e-4,
        atol: 1e-4,
        adjoint_probes: 12,
        determinism_trials: 3,
        seed: 42,
    };
    let gc = GradientChecker::new(gc_cfg.clone());
    let adj = gc
        .check_adjoint_vjp_jvp(3, 2, &jvp_fn, &vjp_fn)
        .expect("adjoint check");
    assert!(
        adj.passed,
        "Real Tape VJP vs DualTensor JVP adjoint check must pass: max_abs={} max_rel={}",
        adj.max_abs_err, adj.max_rel_err
    );

    // Richardson 4th finite-diff check against Tape VJP scalar loss L(x) = sum(silu(x @ W)^2)
    let silu_f64 = |z: f64| z / (1.0 + (-z).exp());
    let scalar_f = |x: &[f64]| -> InspectResult<f64> {
        let z0 = (w_data[0] as f64) * x[0] + (w_data[2] as f64) * x[1] + (w_data[4] as f64) * x[2];
        let z1 = (w_data[1] as f64) * x[0] + (w_data[3] as f64) * x[1] + (w_data[5] as f64) * x[2];
        let y0 = silu_f64(z0);
        let y1 = silu_f64(z1);
        Ok(y0 * y0 + y1 * y1)
    };
    let z0 = (w_data[0] as f64) * x0[0] + (w_data[2] as f64) * x0[1] + (w_data[4] as f64) * x0[2];
    let z1 = (w_data[1] as f64) * x0[0] + (w_data[3] as f64) * x0[1] + (w_data[5] as f64) * x0[2];
    let grad_l = vjp_fn(&[2.0 * silu_f64(z0), 2.0 * silu_f64(z1)]).expect("grad_l");
    let rich_rep = gc
        .check_scalar_grad(&x0, &grad_l, scalar_f)
        .expect("richardson4th check");
    assert!(
        rich_rep.passed,
        "Richardson 4th check failed: max_abs={} max_rel={}",
        rich_rep.max_abs_err, rich_rep.max_rel_err
    );

    // 3. JacobianLens exact SVD + dynamical isometry profile on nonlinear silu(x @ W)
    let jl_cfg = JacobianLensConfig::default();
    let jl = JacobianLens::new(jl_cfg.clone()).expect("jacobian lens");
    let spec = JacobianLens::analyze_exact_from_jvp(3, 2, &jvp_fn).expect("exact jacobian svd");
    assert!(spec.sigma_max > 0.3 && spec.sigma_min > 0.05);
    assert!(spec.stable_rank >= 1.0 && spec.effective_rank >= 1.0);

    let layer_specs: Vec<LayerJacobianSpec<'_>> =
        vec![("silu_linear_proj", 3, 2, &jvp_fn, &vjp_fn)];
    let iso = jl
        .analyze_dynamical_isometry(&layer_specs)
        .expect("dynamical isometry");
    assert_eq!(iso.layers.len(), 1);
    assert!(iso.worst_vanishing_layer.is_none());
    assert!(iso.worst_exploding_layer.is_none());

    // 4. Unified DiagnosticsSuite (NormChecker + Jacobian + GradCheck -> JSON / MD / HTML)
    let mut suite =
        DiagnosticsSuite::new("synop_e2e_block", NormCheckerConfig::default()).expect("suite");
    let grads_f32: Vec<f32> = grad_l.iter().map(|&v| v as f32).collect();
    let updates_f32: Vec<f32> = grads_f32.iter().map(|&g| g * 1e-3).collect();
    let norm_inputs = [LayerNormInput::new(1, "silu_linear_proj", &w_data)
        .with_weight_shape(3, 2)
        .with_grads(&grads_f32)
        .with_updates(&updates_f32)];
    let jac_summaries = vec![JacobianLayerSummary::from_spectrum(
        1,
        "silu_linear_proj",
        &spec,
        &jl_cfg,
    )];
    let gc_summaries = vec![
        GradCheckSummary::from_adjoint_report(1, "silu_linear_proj.adjoint", &adj, &gc_cfg),
        GradCheckSummary::from_grad_report(
            1,
            "silu_linear_proj.richardson4th",
            &rich_rep,
            &gc_cfg,
        ),
    ];

    let snap = suite
        .run_step(
            1,
            &norm_inputs,
            Some(1.0),
            jac_summaries,
            gc_summaries,
            Vec::new(),
        )
        .expect("suite run_step");
    assert!(!snap.has_critical());

    let json = snap.to_json();
    let md = snap.to_markdown();
    let html = snap.to_html();
    assert!(json.contains("\"model_name\":\"synop_e2e_block\""));
    assert!(json.contains("\"silu_linear_proj.adjoint\""));
    assert!(md.contains("silu_linear_proj"));
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.contains("<svg"));
    assert!(!html.contains("http://") && !html.contains("https://"));
}
