use std::sync::Arc;
use std::thread;
use std::time::Duration;

use synop_compute::{cat_dim, matmul_ex, permute_nd, sdpa, slice_dim, ComputeContext, DenseTensor};
use synop_dist::{
    init_device_mesh, AdvancedPpAction, AsyncTensorParallelLinear, CollectiveBackend,
    DpAttnEpFfnRouter, DualPipeSchedule, HybridUlyssesRingCp, InProcessCollectiveBackend,
    Interleaved1F1BSchedule, NcclUniqueId, PdDisaggregationCoordinator, SpmdEnv, TcpStoreClient,
    TcpStoreServer, ZeroBubblePpSchedule, ZeroBubbleVariant, ZigZagRingAttentionCp,
};

fn cpu_ctxs(n: usize) -> Vec<Arc<ComputeContext>> {
    (0..n)
        .map(|_| ComputeContext::cpu(2).expect("cpu ctx"))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn spmd_tcp_store_barrier_and_nccl_uid_exchange() {
    let env = SpmdEnv::from_env().expect("default spmd env");
    assert_eq!(env.world_size, 1);
    assert!(env.is_master());

    let srv = TcpStoreServer::bind("127.0.0.1:0").expect("bind ephemeral store");
    let addr = srv.local_addr().to_string();

    let mut expected_uid = NcclUniqueId::default();
    for (i, byte) in expected_uid.internal.iter_mut().enumerate() {
        *byte = ((i * 7 + 13) % 127) as core::ffi::c_char;
    }

    let mut handles = Vec::new();
    for rank in 0..4usize {
        let addr_c = addr.clone();
        let uid_opt = if rank == 0 { Some(expected_uid) } else { None };
        handles.push(thread::spawn(move || {
            let cli = TcpStoreClient::new(addr_c, Duration::from_secs(5));
            let uid = cli
                .exchange_nccl_unique_id("world_dp", rank, uid_opt)
                .expect("uid exchange");
            cli.barrier("init_done", 4).expect("4-rank barrier");
            uid
        }));
    }
    for h in handles {
        let got = h.join().expect("thread ok");
        assert_eq!(got.internal, expected_uid.internal);
    }
}

#[test]
fn zigzag_ring_attention_cp_exact_causal_parity_4_ranks() {
    let ctxs = cpu_ctxs(4);
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(4);
    let mesh = init_device_mesh(&ctxs, &[4], &["cp"], backend).unwrap();
    let zz = ZigZagRingAttentionCp::new(Arc::clone(&mesh), "cp", true).unwrap();

    let (b, s, h, d) = (1usize, 16usize, 2usize, 8usize);
    let q_data: Vec<f32> = (0..b * s * h * d).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
    let k_data: Vec<f32> = (0..b * s * h * d).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();
    let v_data: Vec<f32> = (0..b * s * h * d).map(|i| ((i as f32) * 0.07).sin() * 0.6).collect();

    let q_full = DenseTensor::from_f32_slice(&ctxs[0], &[b as i64, s as i64, h as i64, d as i64], &q_data).unwrap();
    let k_full = DenseTensor::from_f32_slice(&ctxs[0], &[b as i64, s as i64, h as i64, d as i64], &k_data).unwrap();
    let v_full = DenseTensor::from_f32_slice(&ctxs[0], &[b as i64, s as i64, h as i64, d as i64], &v_data).unwrap();

    // Reference single-device causal SDPA
    let q_ref = permute_nd(&ctxs[0], &q_full, &[0, 2, 1, 3]).unwrap();
    let k_ref = permute_nd(&ctxs[0], &k_full, &[0, 2, 1, 3]).unwrap();
    let v_ref = permute_nd(&ctxs[0], &v_full, &[0, 2, 1, 3]).unwrap();
    let (ref_bhsd, _) = sdpa(&ctxs[0], &q_ref, &k_ref, &v_ref, true).unwrap();
    let ref_bshd = permute_nd(&ctxs[0], &ref_bhsd, &[0, 2, 1, 3]).unwrap();

    // ZigZag Ring Attention across 4 ranks
    let q_zz = ZigZagRingAttentionCp::pack_zigzag_chunks(&ctxs, &q_full, 4).unwrap();
    let k_zz = ZigZagRingAttentionCp::pack_zigzag_chunks(&ctxs, &k_full, 4).unwrap();
    let v_zz = ZigZagRingAttentionCp::pack_zigzag_chunks(&ctxs, &v_full, 4).unwrap();
    let out_zz = zz.forward(&ctxs, &q_zz, &k_zz, &v_zz).unwrap();
    let out_full = ZigZagRingAttentionCp::unpack_zigzag_chunks(&ctxs[0], &out_zz).unwrap();

    let diff = max_abs_diff(
        &ref_bshd.to_f32_vec(&ctxs[0]).unwrap(),
        &out_full.to_f32_vec(&ctxs[0]).unwrap(),
    );
    assert!(diff < 1e-4, "ZigZag Ring causal mismatch: max_diff={diff}");
}

#[test]
fn hybrid_ulysses_ring_2d_cp_exact_parity_2x2_mesh() {
    let ctxs = cpu_ctxs(4);
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(4);
    let mesh = init_device_mesh(&ctxs, &[2, 2], &["cp_ring", "cp_ulysses"], backend).unwrap();

    for causal in [false, true] {
        let usp = HybridUlyssesRingCp::new(Arc::clone(&mesh), "cp_ring", "cp_ulysses", causal).unwrap();
        let (b, s, h, d) = (1usize, 16usize, 4usize, 8usize);
        let q_data: Vec<f32> = (0..b * s * h * d).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();
        let k_data: Vec<f32> = (0..b * s * h * d).map(|i| ((i as f32) * 0.17).cos() * 0.4).collect();
        let v_data: Vec<f32> = (0..b * s * h * d).map(|i| ((i as f32) * 0.09).sin() * 0.5).collect();

        let q_full = DenseTensor::from_f32_slice(&ctxs[0], &[b as i64, s as i64, h as i64, d as i64], &q_data).unwrap();
        let k_full = DenseTensor::from_f32_slice(&ctxs[0], &[b as i64, s as i64, h as i64, d as i64], &k_data).unwrap();
        let v_full = DenseTensor::from_f32_slice(&ctxs[0], &[b as i64, s as i64, h as i64, d as i64], &v_data).unwrap();

        let q_ref = permute_nd(&ctxs[0], &q_full, &[0, 2, 1, 3]).unwrap();
        let k_ref = permute_nd(&ctxs[0], &k_full, &[0, 2, 1, 3]).unwrap();
        let v_ref = permute_nd(&ctxs[0], &v_full, &[0, 2, 1, 3]).unwrap();
        let (ref_bhsd, _) = sdpa(&ctxs[0], &q_ref, &k_ref, &v_ref, causal).unwrap();
        let ref_bshd = permute_nd(&ctxs[0], &ref_bhsd, &[0, 2, 1, 3]).unwrap();

        let s_loc = s / 4;
        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for r in 0..4usize {
            let st = r * s_loc;
            qs.push(slice_dim(&ctxs[r], &q_full, 1, st, st + s_loc).unwrap());
            ks.push(slice_dim(&ctxs[r], &k_full, 1, st, st + s_loc).unwrap());
            vs.push(slice_dim(&ctxs[r], &v_full, 1, st, st + s_loc).unwrap());
        }
        let outs = usp.forward(&ctxs, &qs, &ks, &vs).unwrap();
        let refs: Vec<&DenseTensor> = outs.iter().collect();
        let cat_out = cat_dim(&ctxs[0], &refs, 1).unwrap();

        let diff = max_abs_diff(
            &ref_bshd.to_f32_vec(&ctxs[0]).unwrap(),
            &cat_out.to_f32_vec(&ctxs[0]).unwrap(),
        );
        assert!(diff < 1e-4, "HybridUlyssesRingCp(causal={causal}) mismatch: max_diff={diff}");
    }
}

#[test]
fn advanced_pp_schedules_bubble_reduction_and_bw_split() {
    let p = 4;
    let m = 12;
    let baseline_1f1b = (p - 1) as f64 / ((p - 1 + m) as f64);

    let il = Interleaved1F1BSchedule::new(p, m, 2).unwrap();
    assert!(il.bubble_fraction() < baseline_1f1b);
    let il_s0 = il.stage_schedule(0).unwrap();
    assert_eq!(
        il_s0.iter().filter(|a| matches!(a, AdvancedPpAction::Forward { .. })).count(),
        m * 2
    );

    let zb1 = ZeroBubblePpSchedule::new(p, m, ZeroBubbleVariant::ZbH1).unwrap();
    let zb2 = ZeroBubblePpSchedule::new(p, m, ZeroBubbleVariant::ZbH2).unwrap();
    assert!(zb2.bubble_fraction() < zb1.bubble_fraction());
    assert!(zb1.bubble_fraction() < baseline_1f1b);
    let (zb2_actions, filled) = zb2.stage_schedule(0).unwrap();
    assert!(filled > 0, "ZB-H2 must defer W into cooldown bubbles");
    assert_eq!(
        zb2_actions.iter().filter(|a| matches!(a, AdvancedPpAction::BackwardWeight { .. })).count(),
        m
    );

    let dp = DualPipeSchedule::new(p, m).unwrap();
    assert!(dp.bubble_fraction() < baseline_1f1b);
    let dp_s1 = dp.stage_schedule(1).unwrap();
    assert!(
        dp_s1.iter().any(|a| matches!(a, AdvancedPpAction::DualForwardBackwardOverlap { .. })),
        "DualPipe must emit overlapped F&B ticks"
    );
}

#[test]
fn async_tensor_parallel_micro_tiled_linear_exact_parity() {
    let ctxs = cpu_ctxs(2);
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(2);
    let mesh = init_device_mesh(&ctxs, &[2], &["tp"], backend).unwrap();

    let (m, k, n) = (3usize, 8usize, 12usize);
    let x_data: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.21).sin()).collect();
    let w_data: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.17).cos()).collect();

    let x_full = DenseTensor::from_f32_slice(&ctxs[0], &[m as i64, k as i64], &x_data).unwrap();
    let w_full = DenseTensor::from_f32_slice(&ctxs[0], &[n as i64, k as i64], &w_data).unwrap();
    let y_ref = matmul_ex(&ctxs[0], &x_full, &w_full, false, true).unwrap();

    let x_sharded = vec![
        slice_dim(&ctxs[0], &x_full, 1, 0, k / 2).unwrap(),
        slice_dim(&ctxs[1], &x_full, 1, k / 2, k).unwrap(),
    ];
    let async_tp =
        AsyncTensorParallelLinear::from_full_weight(mesh, "tp", &ctxs, &w_data, n, k, 4).unwrap();
    let y_tp = async_tp.forward(&ctxs, &x_sharded).unwrap();

    let diff0 = max_abs_diff(
        &y_ref.to_f32_vec(&ctxs[0]).unwrap(),
        &y_tp[0].to_f32_vec(&ctxs[0]).unwrap(),
    );
    let diff1 = max_abs_diff(
        &y_ref.to_f32_vec(&ctxs[0]).unwrap(),
        &y_tp[1].to_f32_vec(&ctxs[1]).unwrap(),
    );
    assert!(diff0 < 1e-4 && diff1 < 1e-4, "AsyncTP mismatch: {diff0}, {diff1}");
}

#[test]
fn pd_disaggregation_and_dp_attn_ep_ffn_serving() {
    let ctxs = cpu_ctxs(4);
    let pd = PdDisaggregationCoordinator::new(vec![0, 1], vec![2, 3]).unwrap();
    let k_data: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
    let v_data: Vec<f32> = (0..32).map(|i| -(i as f32) * 0.125).collect();
    let k_src = DenseTensor::from_f32_slice(&ctxs[0], &[1, 2, 4, 4], &k_data).unwrap();
    let v_src = DenseTensor::from_f32_slice(&ctxs[0], &[1, 2, 4, 4], &v_data).unwrap();

    let pkt = pd.transfer_kv_block(&ctxs, 42, 0, 2, &k_src, &v_src).unwrap();
    assert_eq!(pkt.bytes_transferred, 32 * 4 * 2);
    assert_eq!(pkt.k_block.to_f32_vec(&ctxs[2]).unwrap(), k_data);
    assert_eq!(pkt.v_block.to_f32_vec(&ctxs[2]).unwrap(), v_data);

    // DP-Attn + EP-FFN hybrid serving on 2 ranks
    let ctxs2 = cpu_ctxs(2);
    let backend2: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(2);
    let mesh2 = init_device_mesh(&ctxs2, &[2], &["ep"], backend2).unwrap();
    let d_model = 8usize;
    let expert_ws: Vec<Vec<f32>> = (0..2)
        .map(|e| {
            (0..d_model * d_model)
                .map(|i| if i / d_model == i % d_model { 1.0 + e as f32 } else { 0.0 })
                .collect()
        })
        .collect();
    let router = DpAttnEpFfnRouter::new(mesh2, "ep", &expert_ws, d_model).unwrap();
    let q0 = DenseTensor::from_f32_slice(&ctxs2[0], &[1, 2, 2, 4], &[0.5; 16]).unwrap();
    let q1 = DenseTensor::from_f32_slice(&ctxs2[1], &[1, 2, 2, 4], &[0.25; 16]).unwrap();
    let routes = vec![
        vec![vec![(0, 1.0)], vec![(1, 1.0)]],
        vec![vec![(1, 1.0)], vec![(0, 1.0)]],
    ];
    let outs = router
        .forward(&ctxs2, &[q0.clone(), q1.clone()], &[q0.clone(), q1.clone()], &[q0, q1], true, &routes)
        .unwrap();
    assert_eq!(outs.len(), 2);
    assert_eq!(&outs[0].dims()[..outs[0].rank()], &[2, 8]);
}
