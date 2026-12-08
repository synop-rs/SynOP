//! Multi-GPU (4× RTX 6000 Ada NCCL v2.27.5) + CPU Fallback E2E Verification Suite for:
//! 1. Pillar 3: `LatentMoEAllToAllDispatcher` — exact `4.0x` EP All-to-All payload reduction & parity
//! 2. Pillar 2: `MagiSparseCpEngine` — Zero-Padding `MinHeap`/`TopologyAware` dispatch, Eq. 27
//!    `fragment_indices` exact distributed Shared-KV Rotary-Free-Value causal attention parity,
//!    `MaskAwareKvClipper` traffic reduction, and 2-Stage / 3-Stage `HierarchicalKvExchange`!

use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dist::{
    init_device_mesh, CollectiveBackend, HierarchicalExchangeMode, HierarchicalKvExchange,
    InProcessCollectiveBackend, LatentMoEAllToAllDispatcher, MagiSparseBalancePolicy,
    MagiSparseCpEngine, MagiSparseDispatcher, MaskAwareKvClipper, NcclCollectiveBackend,
};
use synop_hal::CudaDevice;

fn setup_4rank_backend() -> (Vec<Arc<ComputeContext>>, Arc<dyn CollectiveBackend>, bool) {
    let mut cuda_ctxs = Vec::new();
    for ord in 0..4u32 {
        if let Ok(dev) = CudaDevice::open_device(ord) {
            if let Ok(ctx) = ComputeContext::cuda(dev, 1024 * 1024) {
                cuda_ctxs.push(ctx);
            }
        }
    }
    if cuda_ctxs.len() == 4 {
        if let Ok(nccl) = NcclCollectiveBackend::from_cuda_contexts(&cuda_ctxs) {
            return (cuda_ctxs, nccl, true);
        }
    }
    let cpu_ctxs: Vec<Arc<ComputeContext>> = (0..4)
        .map(|_| ComputeContext::cpu(2).unwrap())
        .collect();
    let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(4);
    (cpu_ctxs, backend, false)
}

fn dense_ground_truth_shared_kv_causal(
    doc_lengths: &[usize],
    q_docs: &[Vec<f32>],
    kv_docs: &[Vec<f32>],
    h_q: usize,
    d_h: usize,
    d_r: usize,
) -> Vec<Vec<f32>> {
    let d_v = d_h - d_r;
    let inv_sqrt_d = 1.0f32 / (d_h as f32).sqrt();
    let mut results = Vec::with_capacity(doc_lengths.len());
    for (doc_id, &s) in doc_lengths.iter().enumerate() {
        let qv = &q_docs[doc_id];
        let kv = &kv_docs[doc_id];
        let mut out = vec![0.0f32; h_q * s * d_v];
        for h in 0..h_q {
            for qi in 0..s {
                let q_off = (h * s + qi) * d_h;
                let mut mx = f32::NEG_INFINITY;
                let mut scores = vec![0.0f32; qi + 1];
                for kj in 0..=qi {
                    let mut dot = 0.0f32;
                    for d in 0..d_h {
                        dot += qv[q_off + d] * kv[kj * d_h + d];
                    }
                    scores[kj] = dot * inv_sqrt_d;
                    mx = mx.max(scores[kj]);
                }
                let mut sum_e = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    sum_e += *sc;
                }
                let o_off = (h * s + qi) * d_v;
                for kj in 0..=qi {
                    let w = scores[kj] / sum_e;
                    for d in 0..d_v {
                        out[o_off + d] += w * kv[kj * d_h + d_r + d];
                    }
                }
            }
        }
        results.push(out);
    }
    results
}

#[test]
fn latent_moe_ep_all_to_all_4gpu_nccl_4x_reduction_and_parity() {
    let (ctxs, backend, is_gpu) = setup_4rank_backend();
    let mesh = init_device_mesh(&ctxs, &[4], &["ep"], backend).unwrap();

    let (d_model, d_latent, n_tokens, n_experts) = (64usize, 16usize, 8usize, 8usize);
    let w_down: Vec<f32> = (0..d_latent * d_model)
        .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.01)
        .collect();
    let w_up: Vec<f32> = (0..d_model * d_latent)
        .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.01)
        .collect();
    // 8 experts (2 per EP rank), each `[d_latent, d_latent]`
    let expert_ws: Vec<Vec<f32>> = (0..n_experts)
        .map(|e| {
            (0..d_latent * d_latent)
                .map(|i| (((e * 313 + i * 19 + 5) % 83) as f32 - 41.0) * 0.02)
                .collect()
        })
        .collect();

    let disp = LatentMoEAllToAllDispatcher::new(
        Arc::clone(&mesh),
        "ep",
        &ctxs,
        d_model,
        d_latent,
        &w_down,
        &w_up,
        &expert_ws,
    )
    .unwrap();

    let mut rank_inputs = Vec::with_capacity(4);
    let mut rank_routes = Vec::with_capacity(4);
    for r in 0..4 {
        let data: Vec<f32> = (0..n_tokens * d_model)
            .map(|i| (((r * 1009 + i * 17) % 101) as f32 - 50.0) * 0.02)
            .collect();
        rank_inputs.push(
            DenseTensor::from_f32_slice(&ctxs[r], &[n_tokens as i64, d_model as i64], &data)
                .unwrap(),
        );
        let routes: Vec<Vec<(usize, f32)>> = (0..n_tokens)
            .map(|t| {
                let e1 = (r * 2 + t) % n_experts;
                let e2 = (e1 + 3) % n_experts;
                vec![(e1, 0.65), (e2, 0.35)]
            })
            .collect();
        rank_routes.push(routes);
    }

    let (outputs, stats) = disp.forward(&ctxs, &rank_inputs, &rank_routes).unwrap();

    assert!(
        (stats.compression_ratio - 4.0).abs() < 1e-6,
        "Expected exact 4.0x Latent MoE EP payload reduction, got {}",
        stats.compression_ratio
    );
    assert_eq!(
        stats.standard_payload_bytes_per_rank,
        stats.latent_payload_bytes_per_rank * 4
    );
    assert_eq!(outputs.len(), 4);

    // Exact mathematical parity vs single-device reference `W_up * sum_k (w_k * (W_exp * (W_down * x)))`!
    // Note: `MoEAllToAllDispatcher` applies `z @ W_exp` (`x @ w_e`), matching `matmul(z, w_e, false)`.
    let mut max_err = 0.0f32;
    for r in 0..4 {
        let x_v = rank_inputs[r].to_f32_vec(&ctxs[r]).unwrap();
        let y_v = outputs[r].to_f32_vec(&ctxs[r]).unwrap();
        for t in 0..n_tokens {
            let mut z = vec![0.0f32; d_latent];
            for l in 0..d_latent {
                let mut acc = 0.0f32;
                for c in 0..d_model {
                    acc += x_v[t * d_model + c] * w_down[l * d_model + c];
                }
                z[l] = acc;
            }
            let mut z_comb = vec![0.0f32; d_latent];
            for &(eid, gw) in &rank_routes[r][t] {
                let ew = &expert_ws[eid];
                for o in 0..d_latent {
                    let mut acc = 0.0f32;
                    for i in 0..d_latent {
                        acc += z[i] * ew[o * d_latent + i];
                    }
                    z_comb[o] += gw * acc.max(0.0);
                }
            }
            for c in 0..d_model {
                let mut acc = 0.0f32;
                for l in 0..d_latent {
                    acc += z_comb[l] * w_up[c * d_latent + l];
                }
                max_err = max_err.max((y_v[t * d_model + c] - acc).abs());
            }
        }
    }
    println!(
        "[LatentMoE EP 4-rank is_gpu={is_gpu}] reduction={}x, latent_bytes={}, standard_bytes={}, max_err={max_err:.2e}",
        stats.compression_ratio, stats.latent_payload_bytes_per_rank, stats.standard_payload_bytes_per_rank
    );
    assert!(max_err < 1e-4, "LatentMoE 4-GPU parity error = {max_err}");
}

#[test]
fn magisparse_cp_4gpu_nccl_exact_causal_parity_clipping_and_hierarchy() {
    let (ctxs, backend, is_gpu) = setup_4rank_backend();
    let mesh = init_device_mesh(&ctxs, &[4], &["cp"], backend).unwrap();

    let doc_lengths = [19usize, 13, 16];
    let chunk_size = 4usize;
    let plan = MagiSparseDispatcher::plan(
        &doc_lengths,
        chunk_size,
        4,
        MagiSparseBalancePolicy::MinHeap,
    )
    .unwrap();
    assert_eq!(plan.padding_tokens, 0);
    assert_eq!(plan.total_tokens, doc_lengths.iter().sum::<usize>());
    assert!(
        plan.flop_imbalance_ratio() < 1.25,
        "MinHeap FLOP imbalance too high: {}",
        plan.flop_imbalance_ratio()
    );

    let topo_plan = MagiSparseDispatcher::plan(
        &doc_lengths,
        chunk_size,
        4,
        MagiSparseBalancePolicy::TopologyAware { ranks_per_node: 2 },
    )
    .unwrap();
    assert_eq!(topo_plan.padding_tokens, 0);

    let clip_stats = MaskAwareKvClipper::analyze_plan(&plan);
    assert!(
        clip_stats.saved_ratio > 0.25,
        "MaskAwareKvClipper should save >25% KV transfers, got {}",
        clip_stats.saved_ratio
    );
    let h2 = HierarchicalKvExchange::analyze_exchange(
        &plan,
        HierarchicalExchangeMode::TwoStageNodeCoalesced { ranks_per_node: 2 },
    );
    let h3 = HierarchicalKvExchange::analyze_exchange(
        &plan,
        HierarchicalExchangeMode::ThreeStageNicStriped { ranks_per_node: 2 },
    );
    assert!(
        h2.inter_node_reduction_factor >= 1.2,
        "2-stage coalescing should reduce inter-node traffic: {:?}",
        h2
    );
    assert!(
        h3.peak_nic_tokens <= h2.peak_nic_tokens,
        "3-stage NIC striping should not exceed 2-stage peak NIC load: h3={:?} vs h2={:?}",
        h3,
        h2
    );

    let (h_q, d_h, d_r) = (4usize, 16usize, 4usize);
    let d_v = d_h - d_r;
    let mut q_docs = Vec::new();
    let mut kv_docs = Vec::new();
    for (doc_id, &s) in doc_lengths.iter().enumerate() {
        let qv: Vec<f32> = (0..h_q * s * d_h)
            .map(|i| (((doc_id * 733 + i * 31) % 83) as f32 - 41.0) * 0.03)
            .collect();
        let kv: Vec<f32> = (0..s * d_h)
            .map(|i| (((doc_id * 521 + i * 19) % 79) as f32 - 39.0) * 0.03)
            .collect();
        q_docs.push(qv);
        kv_docs.push(kv);
    }
    let gt_docs =
        dense_ground_truth_shared_kv_causal(&doc_lengths, &q_docs, &kv_docs, h_q, d_h, d_r);

    let s_slot = *plan.rank_tokens.iter().max().unwrap();
    let mut q_locals = Vec::with_capacity(4);
    let mut kv_locals = Vec::with_capacity(4);
    for r in 0..4 {
        let mut q_buf = vec![0.0f32; h_q * s_slot * d_h];
        let mut kv_buf = vec![0.0f32; s_slot * d_h];
        let mut cursor = 0usize;
        for ch in &plan.rank_chunks[r] {
            let doc_s = doc_lengths[ch.doc_id];
            for h in 0..h_q {
                for rel in 0..ch.len {
                    let src = (h * doc_s + ch.doc_offset + rel) * d_h;
                    let dst = (h * s_slot + cursor + rel) * d_h;
                    q_buf[dst..dst + d_h].copy_from_slice(&q_docs[ch.doc_id][src..src + d_h]);
                }
            }
            for rel in 0..ch.len {
                let src = (ch.doc_offset + rel) * d_h;
                let dst = (cursor + rel) * d_h;
                kv_buf[dst..dst + d_h].copy_from_slice(&kv_docs[ch.doc_id][src..src + d_h]);
            }
            cursor += ch.len;
        }
        q_locals.push(
            DenseTensor::from_f32_slice(&ctxs[r], &[h_q as i64, s_slot as i64, d_h as i64], &q_buf)
                .unwrap(),
        );
        kv_locals.push(
            DenseTensor::from_f32_slice(&ctxs[r], &[s_slot as i64, d_h as i64], &kv_buf).unwrap(),
        );
    }

    let cp_engine = MagiSparseCpEngine::new(Arc::clone(&mesh), 0, d_r, 4, 4).unwrap();
    let (cp_outs, stats) = cp_engine
        .forward_shared_kv_causal(&ctxs, &plan, &q_locals, &kv_locals)
        .unwrap();
    assert_eq!(cp_outs.len(), 4);

    let mut max_err = 0.0f32;
    for r in 0..4 {
        let valid_q = plan.rank_tokens[r];
        let out_v = cp_outs[r].to_f32_vec(&ctxs[r]).unwrap();
        let mut cursor = 0usize;
        for ch in &plan.rank_chunks[r] {
            let doc_s = doc_lengths[ch.doc_id];
            for h in 0..h_q {
                for rel in 0..ch.len {
                    let dist_off = (h * valid_q + cursor + rel) * d_v;
                    let gt_off = (h * doc_s + ch.doc_offset + rel) * d_v;
                    for d in 0..d_v {
                        max_err = max_err
                            .max((out_v[dist_off + d] - gt_docs[ch.doc_id][gt_off + d]).abs());
                    }
                }
            }
            cursor += ch.len;
        }
    }
    println!(
        "[MagiSparse CP 4-rank is_gpu={is_gpu}] flop_imbal={:.3}, clip_saved={:.1}%, 2stage_red={:.2}x, max_err={max_err:.2e}",
        plan.flop_imbalance_ratio(),
        stats.saved_ratio * 100.0,
        h2.inter_node_reduction_factor
    );
    assert!(max_err < 1e-5, "MagiSparse 4-GPU causal parity error = {max_err}");
}
