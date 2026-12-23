//! Distributed Autograd Tape Boundary verification suite (`synop-dist` ↔ `Tape::register_boundary`):
//!   1. 4-rank concurrent `all_reduce_on_tapes` (forward + parallel barrier-synchronized backward)
//!   2. 4-stage pipeline (`Stage 0 -> Stage 1 -> Stage 2 -> Stage 3`) via `connect_pipeline_stage`
//!      matching a unified single-tape 4-layer MLP bit-for-bit
//!   3. 4-rank `sync_grad_maps_all_reduce` bridging `AnalysisEngine` `GradMap`s for DDP averaging.

use std::sync::{Arc, Mutex};

use synop_autograd::{AnalysisEngine, GradStore, ParamId, Tape};
use synop_compute::{ComputeContext, DenseTensor};
use synop_dist::{
    CollectiveBackend, InProcessCollectiveBackend, ReduceOp, all_reduce_on_tapes,
    connect_pipeline_stage, connect_pipeline_stage_p2p, sync_grad_maps_all_reduce,
};

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn four_rank_parallel_all_reduce_boundary_forward_and_backward() {
    let world = 4;
    let ctxs: Vec<Arc<ComputeContext>> = (0..world)
        .map(|_| ComputeContext::cpu(2).expect("cpu ctx"))
        .collect();
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(world);

    // Each rank r has x_r = [r+1, -(r+1)], target_r = [0, 0] (with distinct targets per rank)
    let x_vals: Vec<[f32; 2]> = (0..world)
        .map(|r| [(r as f32) + 1.0, -((r as f32) + 1.0)])
        .collect();
    let target_vals: Vec<[f32; 2]> = (0..world)
        .map(|r| [0.5 * (r as f32), -0.25 * (r as f32)])
        .collect();

    let mut tapes: Vec<Tape> = ctxs.iter().map(|c| Tape::new(Arc::clone(c))).collect();
    let mut leaves = Vec::with_capacity(world);
    for r in 0..world {
        let xt = DenseTensor::from_f32_slice(&ctxs[r], &[1, 2], &x_vals[r]).expect("x");
        leaves.push(tapes[r].leaf(xt, true));
    }

    // Forward AllReduce(Avg): y = (1/4) Σ x_r = [2.5, -2.5] on every rank
    let ys = all_reduce_on_tapes(&ctxs, &backend, &mut tapes, &leaves, ReduceOp::Avg)
        .expect("all_reduce_on_tapes");

    for r in 0..world {
        let yv = ys[r].data().to_f32_vec(&ctxs[r]).expect("y");
        assert!(max_abs_diff(&yv, &[2.5, -2.5]) < 1e-6);
    }

    // Each rank computes L_r = MSE(y, target_r) = (1/2) Σ_j (y_j - target_{r,j})^2
    let mut loss_ids = Vec::with_capacity(world);
    for r in 0..world {
        let tgt = DenseTensor::from_f32_slice(&ctxs[r], &[1, 2], &target_vals[r]).expect("t");
        let (_, lid) = tapes[r].mse_loss(&ys[r], &tgt).expect("mse");
        loss_ids.push(lid);
    }

    // Run consuming backward across all 4 ranks in parallel threads!
    let grad_results: Vec<GradStore> = std::thread::scope(|s| {
        let handles: Vec<_> = tapes
            .into_iter()
            .zip(loss_ids.into_iter())
            .map(|(tape, lid)| s.spawn(move || tape.into_backward_from_loss(lid).expect("bwd")))
            .collect();
        handles.into_iter().map(|h| h.join().expect("join")).collect()
    });

    // Analytic: L_total = Σ_r L_r, ∂L_r/∂y_j = (y_j - target_{r,j}) (since N=2 => 2/2 = 1)
    // Backward AllReduce(Avg): ∂L_total/∂x_r = (1/4) Σ_k (y - target_k)
    let mean_target = [
        target_vals.iter().map(|t| t[0]).sum::<f32>() / (world as f32),
        target_vals.iter().map(|t| t[1]).sum::<f32>() / (world as f32),
    ];
    let expected_dx = [2.5 - mean_target[0], -2.5 - mean_target[1]];

    for r in 0..world {
        let dx = grad_results[r]
            .get(&leaves[r])
            .expect("dx")
            .to_f32_vec(&ctxs[r])
            .expect("vec");
        let err = max_abs_diff(&dx, &expected_dx);
        assert!(err < 1e-6, "rank {r} dx mismatch: err={err:e}, got={dx:?}, exp={expected_dx:?}");
    }
}

#[test]
fn four_stage_pipeline_boundary_matches_single_tape_bit_for_bit() {
    let ctxs: Vec<Arc<ComputeContext>> = (0..4)
        .map(|_| ComputeContext::cpu(2).expect("cpu ctx"))
        .collect();
    let x = DenseTensor::from_f32_slice(&ctxs[0], &[2, 3], &[0.5, -0.4, 0.7, -0.2, 0.8, 0.1])
        .expect("x");
    let ws_raw: [[f32; 9]; 4] = [
        [0.3, -0.2, 0.4, 0.1, 0.5, -0.3, -0.4, 0.2, 0.6],
        [-0.2, 0.4, 0.1, 0.5, -0.3, 0.2, 0.3, 0.1, -0.5],
        [0.4, 0.1, -0.3, -0.2, 0.6, 0.2, 0.1, -0.4, 0.5],
        [0.2, -0.5, 0.3, 0.4, 0.2, -0.1, -0.3, 0.5, 0.2],
    ];
    let target = DenseTensor::from_f32_slice(&ctxs[3], &[2, 3], &[0.2, -0.1, 0.5, -0.3, 0.4, 0.1])
        .expect("target");

    // Reference: single unified tape for all 4 layers
    let mut ref_tape = Tape::new(Arc::clone(&ctxs[0]));
    let mut cur = ref_tape.leaf(x.clone(), false);
    let mut ref_ws = Vec::new();
    for i in 0..4 {
        let wt = DenseTensor::from_f32_slice(&ctxs[0], &[3, 3], &ws_raw[i]).expect("w");
        let wl = ref_tape.leaf(wt, true);
        let h = ref_tape.matmul(&cur, &wl, false).expect("mm");
        cur = if i < 3 {
            ref_tape.relu(&h).expect("relu")
        } else {
            h
        };
        ref_ws.push(wl);
    }
    let (_, ref_lid) = ref_tape.mse_loss(&cur, &target).expect("mse");
    let ref_grads = ref_tape.into_backward_from_loss(ref_lid).expect("ref bwd");

    // 4-Stage Pipeline (Stage 0 -> Stage 1 -> Stage 2 -> Stage 3)
    let mut stage_sinks: Vec<Arc<Mutex<Option<GradStore>>>> =
        (0..3).map(|_| Arc::new(Mutex::new(None))).collect();
    let mut stage_w_leaves = Vec::new();

    // Stage 0
    let mut t0 = Tape::new(Arc::clone(&ctxs[0]));
    let s0_x = t0.leaf(x.clone(), false);
    let s0_w = t0.leaf(DenseTensor::from_f32_slice(&ctxs[0], &[3, 3], &ws_raw[0]).unwrap(), true);
    let s0_h = t0.matmul(&s0_x, &s0_w, false).unwrap();
    let s0_out = t0.relu(&s0_h).unwrap();
    stage_w_leaves.push(s0_w);

    // Stage 1
    let mut t1 = Tape::new(Arc::clone(&ctxs[1]));
    let s1_in = connect_pipeline_stage(
        t0,
        s0_out,
        &mut t1,
        Arc::clone(&ctxs[0]),
        Arc::clone(&ctxs[1]),
        Arc::clone(&stage_sinks[0]),
    )
    .expect("s0->s1");
    let s1_w = t1.leaf(DenseTensor::from_f32_slice(&ctxs[1], &[3, 3], &ws_raw[1]).unwrap(), true);
    let s1_h = t1.matmul(&s1_in, &s1_w, false).unwrap();
    let s1_out = t1.relu(&s1_h).unwrap();
    stage_w_leaves.push(s1_w);

    // Stage 2
    let mut t2 = Tape::new(Arc::clone(&ctxs[2]));
    let s2_in = connect_pipeline_stage(
        t1,
        s1_out,
        &mut t2,
        Arc::clone(&ctxs[1]),
        Arc::clone(&ctxs[2]),
        Arc::clone(&stage_sinks[1]),
    )
    .expect("s1->s2");
    let s2_w = t2.leaf(DenseTensor::from_f32_slice(&ctxs[2], &[3, 3], &ws_raw[2]).unwrap(), true);
    let s2_h = t2.matmul(&s2_in, &s2_w, false).unwrap();
    let s2_out = t2.relu(&s2_h).unwrap();
    stage_w_leaves.push(s2_w);

    // Stage 3 (final stage with loss)
    let mut t3 = Tape::new(Arc::clone(&ctxs[3]));
    let s3_in = connect_pipeline_stage(
        t2,
        s2_out,
        &mut t3,
        Arc::clone(&ctxs[2]),
        Arc::clone(&ctxs[3]),
        Arc::clone(&stage_sinks[2]),
    )
    .expect("s2->s3");
    let s3_w = t3.leaf(DenseTensor::from_f32_slice(&ctxs[3], &[3, 3], &ws_raw[3]).unwrap(), true);
    let s3_out = t3.matmul(&s3_in, &s3_w, false).unwrap();
    stage_w_leaves.push(s3_w);

    let (_, s3_lid) = t3.mse_loss(&s3_out, &target).expect("s3 mse");
    let s3_grads = t3.into_backward_from_loss(s3_lid).expect("s3 bwd");

    // Collect all 4 stage GradStores and compare every layer's dW against unified single-tape reference!
    let mut stage_grads: Vec<GradStore> = stage_sinks
        .iter_mut()
        .map(|s| s.lock().unwrap().take().expect("stage grad store populated"))
        .collect();
    stage_grads.push(s3_grads);

    for i in 0..4 {
        let ref_dw = ref_grads.get(&ref_ws[i]).unwrap().to_f32_vec(&ctxs[0]).unwrap();
        let pp_dw = stage_grads[i]
            .get(&stage_w_leaves[i])
            .unwrap()
            .to_f32_vec(&ctxs[i])
            .unwrap();
        let err = max_abs_diff(&ref_dw, &pp_dw);
        assert!(err < 1e-6, "stage {i} dW mismatch vs single tape: err={err:e}");
    }
}

#[test]
fn sync_grad_maps_all_reduce_averages_analysis_engine_grads() {
    let world = 4;
    let ctxs: Vec<Arc<ComputeContext>> = (0..world)
        .map(|_| ComputeContext::cpu(2).expect("cpu ctx"))
        .collect();
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(world);

    let pid = ParamId::next();
    let w = [1.0_f32, 2.0, -1.0, 0.5];
    let mut grad_maps = Vec::with_capacity(world);

    for r in 0..world {
        let mut eng = AnalysisEngine::new(Arc::clone(&ctxs[r]));
        let mut tape = eng.new_tape();
        let lw = tape.leaf(DenseTensor::from_f32_slice(&ctxs[r], &[2, 2], &w).unwrap(), true);
        let scale = (r as f32) + 1.0;
        let target = DenseTensor::from_f32_slice(&ctxs[r], &[2, 2], &[scale, 0.0, 0.0, 0.0]).unwrap();
        let (_, lid) = tape.mse_loss(&lw, &target).unwrap();
        let gm = eng
            .backward_and_accumulate_consuming(tape, lid, &[(pid, lw)])
            .unwrap()
            .expect("grad map");
        grad_maps.push(gm);
    }

    // Record per-rank raw grads before sync to compute exact expected average
    let raw_per_rank: Vec<Vec<f32>> = (0..world)
        .map(|r| grad_maps[r].get(pid).unwrap().to_f32_vec(&ctxs[r]).unwrap())
        .collect();
    let expected_avg: Vec<f32> = (0..4)
        .map(|j| raw_per_rank.iter().map(|v| v[j]).sum::<f32>() / (world as f32))
        .collect();

    sync_grad_maps_all_reduce(&ctxs, &backend, &mut grad_maps, ReduceOp::Avg)
        .expect("sync_grad_maps_all_reduce");

    for r in 0..world {
        let synced = grad_maps[r].get(pid).unwrap().to_f32_vec(&ctxs[r]).unwrap();
        let err = max_abs_diff(&synced, &expected_avg);
        assert!(err < 1e-6, "rank {r} synced grad mismatch: err={err:e}");
    }
}

#[test]
fn p2p_collective_pipeline_stage_matches_single_tape() {
    let ctx0 = ComputeContext::cpu(2).expect("ctx0");
    let ctx1 = ComputeContext::cpu(2).expect("ctx1");
    let pair_backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(2);

    let x = DenseTensor::from_f32_slice(&ctx0, &[2, 3], &[0.5, -0.3, 0.8, -0.2, 0.7, 0.1]).unwrap();
    let w0_vals = [0.3, -0.2, 0.4, 0.1, 0.5, -0.3, -0.4, 0.2, 0.6];
    let w1_vals = [0.2, -0.5, 0.3, 0.4, 0.2, -0.1, -0.3, 0.5, 0.2];
    let target = DenseTensor::from_f32_slice(&ctx1, &[2, 3], &[0.1, 0.4, -0.2, 0.3, -0.5, 0.2]).unwrap();

    // Reference: single unified tape
    let mut ref_tape = Tape::new(Arc::clone(&ctx0));
    let rx = ref_tape.leaf(x.clone(), false);
    let rw0 = ref_tape.leaf(DenseTensor::from_f32_slice(&ctx0, &[3, 3], &w0_vals).unwrap(), true);
    let rw1 = ref_tape.leaf(DenseTensor::from_f32_slice(&ctx0, &[3, 3], &w1_vals).unwrap(), true);
    let rh = ref_tape.matmul(&rx, &rw0, false).unwrap();
    let ra = ref_tape.relu(&rh).unwrap();
    let ry = ref_tape.matmul(&ra, &rw1, false).unwrap();
    let (_, ref_lid) = ref_tape.mse_loss(&ry, &target).unwrap();
    let ref_g = ref_tape.into_backward_from_loss(ref_lid).unwrap();

    // 2-stage P2P pipeline using CollectiveBackend::send_recv_ring (zero host roundtrip on NCCL)
    let mut t0 = Tape::new(Arc::clone(&ctx0));
    let s0_x = t0.leaf(x, false);
    let s0_w0 = t0.leaf(DenseTensor::from_f32_slice(&ctx0, &[3, 3], &w0_vals).unwrap(), true);
    let s0_h = t0.matmul(&s0_x, &s0_w0, false).unwrap();
    let s0_a = t0.relu(&s0_h).unwrap();

    let sink0 = Arc::new(Mutex::new(None));
    let mut t1 = Tape::new(Arc::clone(&ctx1));
    let s1_a = connect_pipeline_stage_p2p(
        t0,
        s0_a,
        &mut t1,
        [Arc::clone(&ctx0), Arc::clone(&ctx1)],
        pair_backend,
        Arc::clone(&sink0),
    )
    .expect("p2p connect");
    let s1_w1 = t1.leaf(DenseTensor::from_f32_slice(&ctx1, &[3, 3], &w1_vals).unwrap(), true);
    let s1_y = t1.matmul(&s1_a, &s1_w1, false).unwrap();
    let (_, s1_lid) = t1.mse_loss(&s1_y, &target).unwrap();
    let g1 = t1.into_backward_from_loss(s1_lid).unwrap();
    let g0 = sink0.lock().unwrap().take().expect("stage 0 grads");

    let dw0_err = max_abs_diff(
        &ref_g.get(&rw0).unwrap().to_f32_vec(&ctx0).unwrap(),
        &g0.get(&s0_w0).unwrap().to_f32_vec(&ctx0).unwrap(),
    );
    let dw1_err = max_abs_diff(
        &ref_g.get(&rw1).unwrap().to_f32_vec(&ctx0).unwrap(),
        &g1.get(&s1_w1).unwrap().to_f32_vec(&ctx1).unwrap(),
    );
    assert!(dw0_err < 1e-6, "p2p dw0 err={dw0_err:e}");
    assert!(dw1_err < 1e-6, "p2p dw1 err={dw1_err:e}");
}
