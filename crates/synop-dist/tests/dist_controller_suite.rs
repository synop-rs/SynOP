//! Verification suite for `DistributedTensorController` across 4 sharded ranks:
//!   1. O(1) scalar-collective global L2 audit & in-place unit-sphere (`Manifold::Sphere`) repair
//!   2. 4x4 Birkhoff doubly-stochastic (mHC) matrix sharded by row across 4 ranks: drift detection
//!      + global Sinkhorn projection repair + row/column sum verification
//!   3. Single-rank `NaN` injection detected globally as `healthy = false` and blocked from repair.

use std::sync::Arc;

use synop_math::{Manifold, ParamId, SpaceSpec};
use synop_compute::{ComputeContext, DenseTensor};
use synop_dist::{
    CollectiveBackend, DistributedTensorController, InProcessCollectiveBackend, ShardedParamSpec,
};

#[test]
fn distributed_controller_audits_and_repairs_sharded_sphere_and_birkhoff_mhc() {
    let world = 4;
    let ctxs: Vec<Arc<ComputeContext>> = (0..world)
        .map(|_| ComputeContext::cpu(2).expect("cpu ctx"))
        .collect();
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(world);

    let specs = vec![
        ShardedParamSpec::new(
            "fc_sphere.weight",
            ParamId::next(),
            SpaceSpec::Intrinsic(Manifold::Sphere),
        ),
        ShardedParamSpec::new(
            "mhc_mix.weight",
            ParamId::next(),
            SpaceSpec::Intrinsic(Manifold::Birkhoff {
                n: 4,
                sinkhorn_iters: 60,
            }),
        ),
    ];
    let controller =
        DistributedTensorController::new(ctxs.clone(), backend, specs).expect("controller");

    // Parameter 0: 8-element vector sharded as 2 elements per rank (all 2.0 => global L2 = sqrt(32) != 1)
    let sphere_shards: Vec<DenseTensor> = (0..world)
        .map(|r| DenseTensor::from_f32_slice(&ctxs[r], &[2], &[2.0, 2.0]).unwrap())
        .collect();

    // Parameter 1: 4x4 matrix sharded 1 row (4 elements) per rank (off-manifold positive entries)
    let birkhoff_rows: [[f32; 4]; 4] = [
        [2.0, 0.5, 1.0, 0.5],
        [0.4, 3.0, 0.6, 1.0],
        [1.2, 0.8, 2.5, 0.5],
        [0.5, 1.0, 0.5, 2.0],
    ];
    let birkhoff_shards: Vec<DenseTensor> = (0..world)
        .map(|r| DenseTensor::from_f32_slice(&ctxs[r], &[1, 4], &birkhoff_rows[r]).unwrap())
        .collect();

    let mut shards_per_param = vec![sphere_shards, birkhoff_shards];

    // 1. Pre-repair audit detects both parameters drifting off-manifold
    let report_before = controller.audit_sharded(&shards_per_param, 1e-4).expect("audit");
    assert!(!report_before.healthy);
    assert_eq!(report_before.drift_params, vec!["fc_sphere.weight", "mhc_mix.weight"]);
    assert!(report_before.per_param[0].used_scalar_fast_path);
    assert!((report_before.per_param[0].global_l2_norm - 32.0_f64.sqrt()).abs() < 1e-4);

    // 2. Enforce global spaces across all 4 ranks
    let repaired = controller
        .enforce_sharded_spaces(&mut shards_per_param, 1e-4)
        .expect("enforce");
    assert_eq!(repaired, vec!["fc_sphere.weight", "mhc_mix.weight"]);

    // 3. Post-repair audit confirms global health = true and exact norms
    let report_after = controller.audit_sharded(&shards_per_param, 1e-4).expect("audit2");
    assert!(report_after.healthy, "expected healthy after repair: {report_after:?}");
    assert!((report_after.per_param[0].global_l2_norm - 1.0).abs() < 1e-5);

    // Verify all 4 rows and 4 columns of sharded Birkhoff mHC matrix sum to 1.0
    let mut full_mhc = [[0.0_f32; 4]; 4];
    for r in 0..world {
        let row = shards_per_param[1][r].to_f32_vec(&ctxs[r]).unwrap();
        let row_sum: f32 = row.iter().sum();
        assert!((row_sum - 1.0).abs() < 1e-4, "row {r} sum={row_sum}");
        for c in 0..4 {
            assert!(row[c] >= -1e-6);
            full_mhc[r][c] = row[c];
        }
    }
    for c in 0..4 {
        let col_sum: f32 = (0..4).map(|r| full_mhc[r][c]).sum();
        assert!((col_sum - 1.0).abs() < 1e-4, "col {c} sum={col_sum}");
    }
}

#[test]
fn distributed_controller_detects_single_rank_nan_globally() {
    let world = 4;
    let ctxs: Vec<Arc<ComputeContext>> = (0..world)
        .map(|_| ComputeContext::cpu(2).expect("cpu ctx"))
        .collect();
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(world);

    let specs = vec![ShardedParamSpec::new(
        "layer.weight",
        ParamId::next(),
        SpaceSpec::Intrinsic(Manifold::Sphere),
    )];
    let controller =
        DistributedTensorController::new(ctxs.clone(), backend, specs).expect("controller");

    // Only rank 2 contains a NaN; ranks 0, 1, 3 are clean.
    let mut shards: Vec<DenseTensor> = (0..world)
        .map(|r| {
            let vals = if r == 2 { [0.5, f32::NAN] } else { [0.5, 0.5] };
            DenseTensor::from_f32_slice(&ctxs[r], &[2], &vals).unwrap()
        })
        .collect();

    let mut all = vec![shards.drain(..).collect()];
    let report = controller.audit_sharded(&all, 1e-4).expect("audit");
    assert!(!report.healthy);
    assert_eq!(report.non_finite_params, vec!["layer.weight"]);
    assert!(!report.per_param[0].finite);

    // Attempting to project a NaN-contaminated shard is rejected cleanly.
    assert!(controller.enforce_sharded_spaces(&mut all, 1e-4).is_err());
}

#[test]
fn distributed_controller_audits_and_repairs_sharded_stiefel_and_poincare() {
    use synop_math::{PoincareBall, StiefelManifold};

    let world = 4;
    let ctxs: Vec<Arc<ComputeContext>> = (0..world)
        .map(|_| ComputeContext::cpu(2).expect("cpu ctx"))
        .collect();
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(world);

    let specs = vec![
        ShardedParamSpec::with_riemannian(
            "attn.stiefel",
            ParamId::next(),
            StiefelManifold::new(4, 2).unwrap(),
        ),
        ShardedParamSpec::with_riemannian(
            "embed.poincare",
            ParamId::next(),
            PoincareBall::new(1.0).unwrap(),
        ),
    ];
    let controller =
        DistributedTensorController::new(ctxs.clone(), backend, specs).expect("controller");

    // Stiefel(4, 2) = 8 elements split 2 per rank (drifted non-orthonormal matrix)
    let stiefel_rows = [[1.0f32, 2.0], [0.5, -1.0], [-0.5, 1.5], [2.0, 0.3]];
    let stiefel_shards: Vec<DenseTensor> = (0..world)
        .map(|r| DenseTensor::from_f32_slice(&ctxs[r], &[1, 2], &stiefel_rows[r]).unwrap())
        .collect();

    // PoincareBall(1.0) = 4 elements split 1 per rank (drifted outside open ball: ||x||^2 = 4 > 1)
    let poincare_shards: Vec<DenseTensor> = (0..world)
        .map(|r| DenseTensor::from_f32_slice(&ctxs[r], &[1], &[1.0f32]).unwrap())
        .collect();

    let mut shards_per_param = vec![stiefel_shards, poincare_shards];
    let report = controller.audit_sharded(&shards_per_param, 1e-4).unwrap();
    assert!(!report.healthy);
    assert_eq!(report.drift_params, vec!["attn.stiefel", "embed.poincare"]);

    let repaired = controller
        .enforce_sharded_spaces(&mut shards_per_param, 1e-4)
        .unwrap();
    assert_eq!(repaired, vec!["attn.stiefel", "embed.poincare"]);

    let post = controller.audit_sharded(&shards_per_param, 1e-4).unwrap();
    assert!(post.healthy);
}
