use std::sync::Arc;

use synop_compute::{cat_dim, permute_nd, sdpa, slice_dim, ComputeContext, DenseTensor};
use synop_dist::{
    distribute_tensor, init_device_mesh, CfgParallelExecutor, CollectiveBackend,
    DistriFusionPatchCache, DynamicAxialParallelPair, InProcessCollectiveBackend,
    ModalityMeshPlanner, Placement, RolloutLearnerResharder, SpatialHaloExchange,
};

fn cpu_ctxs(n: usize) -> Vec<Arc<ComputeContext>> {
    (0..n).map(|_| ComputeContext::cpu(2).expect("cpu ctx")).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn cfg_parallel_exact_formula_parity() {
    let ctxs = cpu_ctxs(2);
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(2);
    let mesh = init_device_mesh(&ctxs, &[2], &["cfg"], backend).unwrap();
    let cfg = CfgParallelExecutor::new(mesh, "cfg").unwrap();

    let cond: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 + 1.0).collect();
    let uncond: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 0.5).collect();
    let t_cond = DenseTensor::from_f32_slice(&ctxs[0], &[1, 4, 4], &cond).unwrap();
    let t_uncond = DenseTensor::from_f32_slice(&ctxs[1], &[1, 4, 4], &uncond).unwrap();

    let scale = 7.5f32;
    let guided = cfg.combine(&ctxs, &[t_cond, t_uncond], scale).unwrap();
    let expected: Vec<f32> = cond
        .iter()
        .zip(uncond.iter())
        .map(|(c, u)| u + scale * (c - u))
        .collect();
    assert!(max_abs_diff(&guided[0].to_f32_vec(&ctxs[0]).unwrap(), &expected) < 1e-5);
    assert!(max_abs_diff(&guided[1].to_f32_vec(&ctxs[1]).unwrap(), &expected) < 1e-5);
}

#[test]
fn distrifusion_patch_cache_step0_exact_and_step1_async_overlap() {
    let ctxs = cpu_ctxs(2);
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(2);
    let mesh = init_device_mesh(&ctxs, &[2], &["patch"], backend).unwrap();
    let mut df = DistriFusionPatchCache::new(mesh, "patch").unwrap();

    let (b, p_full, h, d) = (1usize, 8usize, 2usize, 4usize);
    let q_data: Vec<f32> = (0..b * p_full * h * d).map(|i| ((i as f32) * 0.13).sin()).collect();
    let k_data: Vec<f32> = (0..b * p_full * h * d).map(|i| ((i as f32) * 0.17).cos()).collect();
    let v_data: Vec<f32> = (0..b * p_full * h * d).map(|i| ((i as f32) * 0.11).sin()).collect();

    let q_full = DenseTensor::from_f32_slice(&ctxs[0], &[1, 8, 2, 4], &q_data).unwrap();
    let k_full = DenseTensor::from_f32_slice(&ctxs[0], &[1, 8, 2, 4], &k_data).unwrap();
    let v_full = DenseTensor::from_f32_slice(&ctxs[0], &[1, 8, 2, 4], &v_data).unwrap();

    // Reference full non-causal attention
    let q_ref = permute_nd(&ctxs[0], &q_full, &[0, 2, 1, 3]).unwrap();
    let k_ref = permute_nd(&ctxs[0], &k_full, &[0, 2, 1, 3]).unwrap();
    let v_ref = permute_nd(&ctxs[0], &v_full, &[0, 2, 1, 3]).unwrap();
    let (ref_bhsd, _) = sdpa(&ctxs[0], &q_ref, &k_ref, &v_ref, false).unwrap();
    let ref_bshd = permute_nd(&ctxs[0], &ref_bhsd, &[0, 2, 1, 3]).unwrap();

    let qs = vec![
        slice_dim(&ctxs[0], &q_full, 1, 0, 4).unwrap(),
        slice_dim(&ctxs[1], &q_full, 1, 4, 8).unwrap(),
    ];
    let ks = vec![
        slice_dim(&ctxs[0], &k_full, 1, 0, 4).unwrap(),
        slice_dim(&ctxs[1], &k_full, 1, 4, 8).unwrap(),
    ];
    let vs = vec![
        slice_dim(&ctxs[0], &v_full, 1, 0, 4).unwrap(),
        slice_dim(&ctxs[1], &v_full, 1, 4, 8).unwrap(),
    ];

    // Step 0 (exact warmup)
    let out0 = df.forward_step(&ctxs, &qs, &ks, &vs).unwrap();
    let cat0 = cat_dim(&ctxs[0], &[&out0[0], &out0[1]], 1).unwrap();
    assert!(
        max_abs_diff(&ref_bshd.to_f32_vec(&ctxs[0]).unwrap(), &cat0.to_f32_vec(&ctxs[0]).unwrap())
            < 1e-4
    );

    // Step 1 (async displaced cache reuse — identical input -> exact match)
    let out1 = df.forward_step(&ctxs, &qs, &ks, &vs).unwrap();
    let cat1 = cat_dim(&ctxs[0], &[&out1[0], &out1[1]], 1).unwrap();
    assert!(
        max_abs_diff(&ref_bshd.to_f32_vec(&ctxs[0]).unwrap(), &cat1.to_f32_vec(&ctxs[0]).unwrap())
            < 1e-4
    );
    assert_eq!(df.step_count(), 2);
}

#[test]
fn spatial_halo_exchange_exact_boundary_slices_4_ranks() {
    let ctxs = cpu_ctxs(4);
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(4);
    let mesh = init_device_mesh(&ctxs, &[4], &["spatial"], backend).unwrap();
    let halo = SpatialHaloExchange::new(mesh, "spatial", 2, 1).unwrap();

    // Global tensor [1, 1, 12, 2] split into 4 tiles of length 3 along dim=2
    let data: Vec<f32> = (0..24).map(|i| (i + 1) as f32).collect();
    let full = DenseTensor::from_f32_slice(&ctxs[0], &[1, 1, 12, 2], &data).unwrap();
    let tiles: Vec<DenseTensor> = (0..4)
        .map(|r| slice_dim(&ctxs[r], &full, 2, r * 3, (r + 1) * 3).unwrap())
        .collect();

    let exchanged = halo.exchange(&ctxs, &tiles).unwrap();
    // Rank 0: [zeros(2), 1..=6, 7,8]
    let r0 = exchanged[0].to_f32_vec(&ctxs[0]).unwrap();
    assert_eq!(r0, vec![0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    // Rank 1: [5,6, 7..=12, 13,14]
    let r1 = exchanged[1].to_f32_vec(&ctxs[1]).unwrap();
    assert_eq!(r1, vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]);
    // Rank 3: [17,18, 19..=24, 0,0]
    let r3 = exchanged[3].to_f32_vec(&ctxs[3]).unwrap();
    assert_eq!(r3, vec![17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 0.0, 0.0]);
}

#[test]
fn dynamic_axial_parallel_pair_roundtrip_4_ranks() {
    let ctxs = cpu_ctxs(4);
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(4);
    let mesh = init_device_mesh(&ctxs, &[4], &["dap"], backend).unwrap();
    let dap = DynamicAxialParallelPair::new(mesh, "dap").unwrap();

    // Global Pair [B=1, L=8, L=8, C=4]
    let data: Vec<f32> = (0..8 * 8 * 4).map(|i| (i as f32) * 0.1).collect();
    let full = DenseTensor::from_f32_slice(&ctxs[0], &[1, 8, 8, 4], &data).unwrap();
    let row_sharded: Vec<DenseTensor> = (0..4)
        .map(|r| slice_dim(&ctxs[r], &full, 1, r * 2, (r + 1) * 2).unwrap())
        .collect();

    let col_sharded = dap.row_to_col(&ctxs, &row_sharded).unwrap();
    // Verify col_sharded concatenated along dim=2 equals full tensor!
    let col_refs: Vec<&DenseTensor> = col_sharded.iter().collect();
    let reassembled_col = cat_dim(&ctxs[0], &col_refs, 2).unwrap();
    assert!(
        max_abs_diff(&data, &reassembled_col.to_f32_vec(&ctxs[0]).unwrap()) < 1e-5,
        "DAP row_to_col mismatch"
    );

    let back_row = dap.col_to_row(&ctxs, &col_sharded).unwrap();
    let row_refs: Vec<&DenseTensor> = back_row.iter().collect();
    let reassembled_row = cat_dim(&ctxs[0], &row_refs, 1).unwrap();
    assert!(
        max_abs_diff(&data, &reassembled_row.to_f32_vec(&ctxs[0]).unwrap()) < 1e-5,
        "DAP col_to_row roundtrip mismatch"
    );
}

#[test]
fn modality_mesh_planner_and_rlvr_weight_resharding() {
    let mut planner = ModalityMeshPlanner::new(8);
    let vis = planner.allocate_modality("vision_encoder", &[2], &["dp"]).unwrap().clone();
    let aud = planner.allocate_modality("audio_encoder", &[2], &["dp"]).unwrap().clone();
    let llm = planner.allocate_modality("llm_backbone", &[2, 2], &["dp", "tp"]).unwrap().clone();
    assert_eq!(vis.ranks, vec![0, 1]);
    assert_eq!(aud.ranks, vec![2, 3]);
    assert_eq!(llm.ranks, vec![4, 5, 6, 7]);
    assert_eq!(planner.unallocated_ranks(), 0);

    // RLVR Learner [Shard(0), Shard(1)] -> Rollout [Replicate, Shard(1)] direct DTensor reshard
    let ctxs = cpu_ctxs(4);
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(4);
    let mesh = init_device_mesh(&ctxs, &[2, 2], &["dp", "tp"], backend).unwrap();
    let w_data: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25).collect();
    let w_full = DenseTensor::from_f32_slice(&ctxs[0], &[8, 8], &w_data).unwrap();
    let learner_dt = distribute_tensor(
        Arc::clone(&mesh),
        &ctxs,
        &w_full,
        &[Placement::Shard(0), Placement::Shard(1)],
    )
    .unwrap();
    let rollout_dt = RolloutLearnerResharder::reshard_learner_to_rollout(
        &ctxs,
        &learner_dt,
        &[Placement::Replicate, Placement::Shard(1)],
    )
    .unwrap();
    let back = rollout_dt.full_tensor(&ctxs).unwrap();
    assert!(max_abs_diff(&w_data, &back.to_f32_vec(&ctxs[0]).unwrap()) < 1e-5);
}
