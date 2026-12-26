//! Layer 1 verification tests for model-agnostic KV-cache compression, observation-window
//! token selection, sparse-position RoPE, retrieval-vs-streaming head profiling, and
//! dtype-preserving head-axis weight reordering (`kv_compress_ops`).

use synop_compute::kernels::kv_compress_cuda::KV_COMPRESS_CUDA_SRC;
use synop_compute::{
    compute_head_retrieval_scores, gather_kv_by_head_indices, i32_tensor_from_slice, matmul,
    obs_window_attn_scores, paged_kv_block_minmax_reset, paged_kv_block_minmax_update,
    pool1d_importance_scores, quest_block_sparse_scores, reorder_weight_cols_by_heads,
    reorder_weight_rows_by_heads, rope_with_pos_ids, select_obs_window_indices, ComputeContext,
    DenseTensor, KvPoolKind, ObsWindowSelectParams,
};
use synop_dtype::ScalarDType;

fn pseudo_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u1 = (((s >> 11) as f64) / ((1u64 << 53) as f64)).clamp(1e-7, 1.0 - 1e-7);
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u2 = ((s >> 11) as f64) / ((1u64 << 53) as f64);
            ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn ref_obs_window_attn_scores_f64(
    q: &[f32],
    k: &[f32],
    s: usize,
    h_q: usize,
    h_kv: usize,
    d: usize,
    obs_window: usize,
    scale: f32,
    softcap: Option<f32>,
) -> Vec<f64> {
    let w_obs = obs_window.min(s);
    let q_start = s - w_obs;
    let group = h_q / h_kv;
    let mut out = vec![0.0f64; h_kv * s];
    for kv_hi in 0..h_kv {
        for g in 0..group {
            let hq = kv_hi * group + g;
            for tq in q_start..s {
                let mut logits = vec![0.0f64; tq + 1];
                let mut max_l = f64::NEG_INFINITY;
                for tk in 0..=tq {
                    let mut dot = 0.0f64;
                    for di in 0..d {
                        dot += (q[(tq * h_q + hq) * d + di] as f64)
                            * (k[(tk * h_kv + kv_hi) * d + di] as f64);
                    }
                    let mut sc = dot * (scale as f64);
                    if let Some(cap) = softcap {
                        if cap > 0.0 {
                            let cap64 = cap as f64;
                            sc = cap64 * (sc / cap64).tanh();
                        }
                    }
                    logits[tk] = sc;
                    if sc > max_l {
                        max_l = sc;
                    }
                }
                let mut sum_e = 0.0f64;
                for v in &mut logits {
                    *v = (*v - max_l).exp();
                    sum_e += *v;
                }
                for tk in 0..=tq {
                    out[kv_hi * s + tk] += logits[tk] / sum_e;
                }
            }
        }
        let inv = 1.0 / ((w_obs * group) as f64);
        for tk in 0..s {
            out[kv_hi * s + tk] *= inv;
        }
    }
    out
}

#[test]
fn test_obs_window_attn_scores_causal_gqa_and_softcap() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (s, h_q, h_kv, d) = (24usize, 8usize, 2usize, 16usize);
    let obs_window = 6usize;
    let scale = 1.0f32 / (d as f32).sqrt();
    let q_data = pseudo_vec(s * h_q * d, 1001);
    let k_data = pseudo_vec(s * h_kv * d, 2002);

    let q_t = DenseTensor::from_f32_slice(&ctx, &[s as i64, h_q as i64, d as i64], &q_data).unwrap();
    let k_t = DenseTensor::from_f32_slice(&ctx, &[s as i64, h_kv as i64, d as i64], &k_data).unwrap();

    for softcap in [None, Some(15.0f32)] {
        let scores = obs_window_attn_scores(&ctx, &q_t, &k_t, obs_window, scale, softcap).unwrap();
        assert_eq!(scores.rank(), 2);
        assert_eq!(&scores.dims()[..2], &[h_kv, s]);
        let got = scores.as_host_f32().unwrap();
        let expected = ref_obs_window_attn_scores_f64(
            &q_data, &k_data, s, h_q, h_kv, d, obs_window, scale, softcap,
        );
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(&a, &b)| ((a as f64) - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-5,
            "obs_window_attn_scores softcap={softcap:?} max_err={max_err}"
        );
        for hi in 0..h_kv {
            let row_sum: f64 = got[hi * s..(hi + 1) * s].iter().map(|&v| v as f64).sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-5,
                "row {hi} prob mass should sum to 1.0, got {row_sum}"
            );
        }
    }

    // obs_window > S clamps cleanly to S
    let clamped = obs_window_attn_scores(&ctx, &q_t, &k_t, 999, scale, None).unwrap();
    let clamped_ref =
        ref_obs_window_attn_scores_f64(&q_data, &k_data, s, h_q, h_kv, d, s, scale, None);
    let err = clamped
        .as_host_f32()
        .unwrap()
        .iter()
        .zip(clamped_ref.iter())
        .map(|(&a, &b)| ((a as f64) - b).abs())
        .fold(0.0f64, f64::max);
    assert!(err < 1e-5, "clamped obs_window max_err={err}");
}

#[test]
fn test_pool1d_importance_scores_max_and_avg() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (h, s) = (3usize, 13usize);
    let data = pseudo_vec(h * s, 3003);
    let t = DenseTensor::from_f32_slice(&ctx, &[h as i64, s as i64], &data).unwrap();

    // pool_kernel <= 1 returns exact identity clone
    for k in [0usize, 1usize] {
        let out = pool1d_importance_scores(&ctx, &t, k, KvPoolKind::Max).unwrap();
        assert_eq!(out.as_host_f32().unwrap(), data.as_slice());
    }

    for k in [3usize, 4usize, 5usize] {
        let pad = (k / 2) as isize;
        let out_max = pool1d_importance_scores(&ctx, &t, k, KvPoolKind::Max).unwrap();
        let out_avg = pool1d_importance_scores(&ctx, &t, k, KvPoolKind::Avg).unwrap();
        let got_max = out_max.as_host_f32().unwrap();
        let got_avg = out_avg.as_host_f32().unwrap();

        for hi in 0..h {
            for pos in 0..s {
                let mut ref_max = f32::NEG_INFINITY;
                let mut ref_sum = 0.0f32;
                for j in 0..k {
                    let sp = (pos as isize) + (j as isize) - pad;
                    if sp >= 0 && sp < (s as isize) {
                        let v = data[hi * s + (sp as usize)];
                        ref_max = ref_max.max(v);
                        ref_sum += v;
                    }
                }
                let ref_avg = ref_sum / (k as f32);
                assert!(
                    (got_max[hi * s + pos] - ref_max).abs() < 1e-6,
                    "max pool mismatch at ({hi},{pos}) k={k}"
                );
                assert!(
                    (got_avg[hi * s + pos] - ref_avg).abs() < 1e-6,
                    "avg pool mismatch at ({hi},{pos}) k={k}"
                );
            }
        }
    }
}

#[test]
fn test_select_obs_window_indices_per_head_and_shared_needle() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (s, h_q, h_kv, d) = (64usize, 8usize, 2usize, 16usize);
    let obs_window = 8usize;
    let sink_n = 4usize;
    let budget = 20usize;
    let needle_h0 = 21usize;
    let needle_h1 = 42usize;

    let mut q_data = vec![0.0f32; s * h_q * d];
    let mut k_data = vec![0.0f32; s * h_kv * d];

    // Background keys have small orthogonal-ish noise; needles strongly align with obs queries
    let bg_k = pseudo_vec(s * h_kv * d, 4004);
    for i in 0..k_data.len() {
        k_data[i] = bg_k[i] * 0.05;
    }
    // KV head 0 uses dim 0; KV head 1 uses dim 1
    for tq in (s - obs_window)..s {
        for g in 0..(h_q / h_kv) {
            q_data[(tq * h_q + g) * d] = 8.0;
            q_data[(tq * h_q + (h_q / h_kv) + g) * d + 1] = 8.0;
        }
    }
    k_data[(needle_h0 * h_kv) * d] = 8.0;
    k_data[(needle_h1 * h_kv + 1) * d + 1] = 8.0;

    let q_t = DenseTensor::from_f32_slice(&ctx, &[s as i64, h_q as i64, d as i64], &q_data).unwrap();
    let k_t = DenseTensor::from_f32_slice(&ctx, &[s as i64, h_kv as i64, d as i64], &k_data).unwrap();

    // 1. Per-head selection (SnapKV style)
    let per_head_params = ObsWindowSelectParams {
        obs_window,
        num_sink_tokens: sink_n,
        kv_budget: budget,
        pool_kernel: 5,
        pool_kind: KvPoolKind::Max,
        scale: 1.0 / (d as f32).sqrt(),
        logit_softcap: None,
        shared_across_heads: false,
    };
    let idx_2d = select_obs_window_indices(&ctx, &q_t, &k_t, &per_head_params).unwrap();
    assert_eq!(idx_2d.dtype(), ScalarDType::U32);
    assert_eq!(idx_2d.rank(), 2);
    assert_eq!(&idx_2d.dims()[..2], &[h_kv, budget]);
    let ids_2d = idx_2d.to_u32_vec(&ctx).unwrap();
    let h0_ids = &ids_2d[0..budget];
    let h1_ids = &ids_2d[budget..2 * budget];
    for (hi, row) in [(0, h0_ids), (1, h1_ids)] {
        assert!(row.windows(2).all(|w| w[0] < w[1]), "head {hi} not strictly ascending: {row:?}");
        for (sink, &val) in row.iter().enumerate().take(sink_n) {
            assert_eq!(val, sink as u32, "head {hi} missing pinned sink {sink}");
        }
        for o in 0..obs_window {
            assert_eq!(
                row[budget - obs_window + o],
                (s - obs_window + o) as u32,
                "head {hi} missing pinned obs token"
            );
        }
    }
    assert!(h0_ids.contains(&(needle_h0 as u32)), "head 0 missed needle {needle_h0}: {h0_ids:?}");
    assert!(h1_ids.contains(&(needle_h1 as u32)), "head 1 missed needle {needle_h1}: {h1_ids:?}");

    // 2. Cross-head shared selection (FastKV style)
    let shared_params = ObsWindowSelectParams {
        kv_budget: 24,
        shared_across_heads: true,
        pool_kind: KvPoolKind::Avg,
        ..per_head_params
    };
    let idx_1d = select_obs_window_indices(&ctx, &q_t, &k_t, &shared_params).unwrap();
    assert_eq!(idx_1d.dtype(), ScalarDType::U32);
    assert_eq!(idx_1d.rank(), 1);
    assert_eq!(idx_1d.dims()[0], 24);
    let ids_1d = idx_1d.to_u32_vec(&ctx).unwrap();
    assert!(ids_1d.windows(2).all(|w| w[0] < w[1]), "shared indices not strictly ascending");
    assert_eq!(&ids_1d[0..sink_n], &[0, 1, 2, 3]);
    assert_eq!(
        &ids_1d[24 - obs_window..24],
        &(s - obs_window..s).map(|v| v as u32).collect::<Vec<_>>()[..]
    );
    assert!(ids_1d.contains(&(needle_h0 as u32)), "shared missed needle_h0: {ids_1d:?}");
    assert!(ids_1d.contains(&(needle_h1 as u32)), "shared missed needle_h1: {ids_1d:?}");

    // 3. Deterministic tie-breaking by smaller index when all keys are identical
    let zero_q = DenseTensor::zeros(&ctx, &[s as i64, h_q as i64, d as i64], ScalarDType::F32).unwrap();
    let zero_k = DenseTensor::zeros(&ctx, &[s as i64, h_kv as i64, d as i64], ScalarDType::F32).unwrap();
    let tie_params = ObsWindowSelectParams {
        obs_window: 1,
        num_sink_tokens: 2,
        kv_budget: 7,
        pool_kernel: 1,
        pool_kind: KvPoolKind::Max,
        scale: 1.0,
        logit_softcap: None,
        shared_across_heads: true,
    };
    let tie_ids = select_obs_window_indices(&ctx, &zero_q, &zero_k, &tie_params)
        .unwrap()
        .to_u32_vec(&ctx)
        .unwrap();
    // With obs_window=1 and all logits 0, every key 0..S has identical score 1/S -> smallest middle indices 2,3,4,5 win!
    assert_eq!(tie_ids, vec![0, 1, 2, 3, 4, 5, (s - 1) as u32]);

    // 4. Budget edge cases: sink_n + w_obs >= k_keep prioritizes w_obs tail, then fills from sinks
    let tight_params = ObsWindowSelectParams {
        obs_window: 8,
        num_sink_tokens: 6,
        kv_budget: 10,
        pool_kernel: 1,
        pool_kind: KvPoolKind::Max,
        scale: 1.0,
        logit_softcap: None,
        shared_across_heads: true,
    };
    let tight_ids = select_obs_window_indices(&ctx, &q_t, &k_t, &tight_params)
        .unwrap()
        .to_u32_vec(&ctx)
        .unwrap();
    assert_eq!(tight_ids, vec![0, 1, 56, 57, 58, 59, 60, 61, 62, 63]);

    // w_obs >= k_keep keeps trailing k_keep tokens
    let tiny_params = ObsWindowSelectParams {
        kv_budget: 5,
        ..tight_params
    };
    let tiny_ids = select_obs_window_indices(&ctx, &q_t, &k_t, &tiny_params)
        .unwrap()
        .to_u32_vec(&ctx)
        .unwrap();
    assert_eq!(tiny_ids, vec![59, 60, 61, 62, 63]);

    // kv_budget >= S keeps all tokens 0..S
    let full_params = ObsWindowSelectParams {
        kv_budget: 128,
        ..tight_params
    };
    let full_ids = select_obs_window_indices(&ctx, &q_t, &k_t, &full_params)
        .unwrap()
        .to_u32_vec(&ctx)
        .unwrap();
    assert_eq!(full_ids, (0..s as u32).collect::<Vec<_>>());
}

#[test]
fn test_gather_kv_by_head_indices_1d_and_2d() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (s, h_kv, d, k_keep) = (16usize, 3usize, 8usize, 5usize);
    let x_data = pseudo_vec(s * h_kv * d, 5005);
    let x_t = DenseTensor::from_f32_slice(&ctx, &[s as i64, h_kv as i64, d as i64], &x_data).unwrap();

    // 1D shared gather
    let idx1_vec = vec![0u32, 3, 7, 11, 15];
    let idx1 = DenseTensor::from_u32_slice(&ctx, &[k_keep as i64], &idx1_vec).unwrap();
    let g1 = gather_kv_by_head_indices(&ctx, &x_t, &idx1).unwrap();
    assert_eq!(&g1.dims()[..3], &[k_keep, h_kv, d]);
    let g1s = g1.as_host_f32().unwrap();
    for j in 0..k_keep {
        let src_t = idx1_vec[j] as usize;
        for h in 0..h_kv {
            for di in 0..d {
                assert_eq!(
                    g1s[(j * h_kv + h) * d + di],
                    x_data[(src_t * h_kv + h) * d + di]
                );
            }
        }
    }

    // 2D per-head gather
    let idx2_vec = vec![
        0u32, 2, 4, 6, 8, // head 0
        1, 3, 5, 14, 15, // head 1
        0, 1, 9, 10, 13, // head 2
    ];
    let idx2 = DenseTensor::from_u32_slice(&ctx, &[h_kv as i64, k_keep as i64], &idx2_vec).unwrap();
    let g2 = gather_kv_by_head_indices(&ctx, &x_t, &idx2).unwrap();
    assert_eq!(&g2.dims()[..3], &[k_keep, h_kv, d]);
    let g2s = g2.as_host_f32().unwrap();
    for j in 0..k_keep {
        for h in 0..h_kv {
            let src_t = idx2_vec[h * k_keep + j] as usize;
            for di in 0..d {
                assert_eq!(
                    g2s[(j * h_kv + h) * d + di],
                    x_data[(src_t * h_kv + h) * d + di]
                );
            }
        }
    }

    // Out-of-bounds index must fail cleanly
    let bad_idx = DenseTensor::from_u32_slice(&ctx, &[2], &[0u32, s as u32]).unwrap();
    assert!(gather_kv_by_head_indices(&ctx, &x_t, &bad_idx).is_err());
}

#[test]
fn test_rope_with_pos_ids_sparse_partial_and_interleaved() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (b, h, s, d) = (2usize, 3usize, 4usize, 16usize);
    let theta = 10_000.0f32;
    let x_data = pseudo_vec(b * h * s * d, 6006);
    let x_t =
        DenseTensor::from_f32_slice(&ctx, &[b as i64, h as i64, s as i64, d as i64], &x_data)
            .unwrap();

    let pos_1d_vals = [0i32, 5, 19, 128];
    let pos_1d = i32_tensor_from_slice(&ctx, &[s as i64], &pos_1d_vals).unwrap();
    let pos_2d_vals = [0i32, 5, 19, 128, 2, 17, 64, 511];
    let pos_2d = i32_tensor_from_slice(&ctx, &[b as i64, s as i64], &pos_2d_vals).unwrap();

    for &(rope_dim, interleaved, batched) in &[
        (d, false, false),     // full split-half, 1D sparse pos_ids
        (d / 2, false, false), // partial split-half, 1D sparse pos_ids
        (d, true, false),      // full interleaved, 1D sparse pos_ids
        (d / 2, true, true),   // partial interleaved, 2D batched sparse pos_ids
    ] {
        let pos_t = if batched { &pos_2d } else { &pos_1d };
        let out = rope_with_pos_ids(&ctx, &x_t, pos_t, rope_dim, theta, interleaved).unwrap();
        assert_eq!(&out.dims()[..4], &[b, h, s, d]);
        let got = out.as_host_f32().unwrap();

        let half = rope_dim / 2;
        let mut max_err = 0.0f64;
        for bi in 0..b {
            for hi in 0..h {
                for si in 0..s {
                    let row = ((bi * h + hi) * s + si) * d;
                    let pos = if batched {
                        pos_2d_vals[bi * s + si] as f64
                    } else {
                        pos_1d_vals[si] as f64
                    };
                    for p in 0..half {
                        let inv_freq = 1.0 / (theta as f64).powf((2 * p) as f64 / rope_dim as f64);
                        let ang = pos * inv_freq;
                        let c = ang.cos();
                        let sn = ang.sin();
                        let (i0, i1) = if interleaved {
                            (2 * p, 2 * p + 1)
                        } else {
                            (p, p + half)
                        };
                        let x0 = x_data[row + i0] as f64;
                        let x1 = x_data[row + i1] as f64;
                        let r0 = x0 * c - x1 * sn;
                        let r1 = x0 * sn + x1 * c;
                        max_err = max_err.max((got[row + i0] as f64 - r0).abs());
                        max_err = max_err.max((got[row + i1] as f64 - r1).abs());
                    }
                    // Tail dims beyond rope_dim must pass through bit-for-bit
                    for di in rope_dim..d {
                        assert_eq!(got[row + di], x_data[row + di]);
                    }
                }
            }
        }
        assert!(
            max_err < 1e-4,
            "rope_with_pos_ids(rope_dim={rope_dim}, interleaved={interleaved}, batched={batched}) max_err={max_err}"
        );
    }
}

#[test]
fn test_compute_head_retrieval_scores_distinguishes_retrieval_and_streaming() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (s, h_q, h_kv, d) = (48usize, 8usize, 4usize, 16usize);
    let obs_window = 8usize;
    let sink_tokens = 4usize;
    let recent_window = 6usize;
    let scale = 1.0f32 / (d as f32).sqrt();

    let mut q_data = vec![0.0f32; s * h_q * d];
    let mut k_data = vec![0.0f32; s * h_kv * d];

    // KV head 0 (Retrieval): attends sharply to middle needle at t = 15 (dim 0)
    // KV head 1 (Streaming - Sink): attends sharply to sink token t = 0 (dim 1)
    // KV head 2 (Retrieval): attends sharply to middle needle at t = 24 (dim 2)
    // KV head 3 (Streaming - Recent): each query t_q attends sharply to its local token t_q - 1
    for (wi, tq) in ((s - obs_window)..s).enumerate() {
        for g in 0..(h_q / h_kv) {
            q_data[(tq * h_q + g) * d] = 10.0;
            q_data[(tq * h_q + 2 + g) * d + 1] = 10.0;
            q_data[(tq * h_q + 4 + g) * d + 2] = 10.0;
            q_data[(tq * h_q + 6 + g) * d + wi] = 10.0;
        }
        k_data[((tq - 1) * h_kv + 3) * d + wi] = 10.0;
    }
    k_data[(15 * h_kv) * d] = 10.0;
    k_data[d + 1] = 10.0; // t=0, kv_head=1, dim=1
    k_data[(24 * h_kv + 2) * d + 2] = 10.0;

    let q_t = DenseTensor::from_f32_slice(&ctx, &[s as i64, h_q as i64, d as i64], &q_data).unwrap();
    let k_t = DenseTensor::from_f32_slice(&ctx, &[s as i64, h_kv as i64, d as i64], &k_data).unwrap();

    let scores = compute_head_retrieval_scores(
        &ctx,
        &q_t,
        &k_t,
        obs_window,
        sink_tokens,
        recent_window,
        scale,
        None,
    )
    .unwrap();
    assert_eq!(scores.rank(), 1);
    assert_eq!(scores.dims()[0], h_kv);
    let sv = scores.as_host_f32().unwrap();
    for &v in sv {
        assert!((0.0..=1.0).contains(&v), "score out of [0,1]: {v}");
    }
    assert!(sv[0] > 0.90, "retrieval head 0 expected > 0.90, got {}", sv[0]);
    assert!(sv[1] < 0.05, "sink streaming head 1 expected < 0.05, got {}", sv[1]);
    assert!(sv[2] > 0.90, "retrieval head 2 expected > 0.90, got {}", sv[2]);
    assert!(sv[3] < 0.05, "recent streaming head 3 expected < 0.05, got {}", sv[3]);

    // Softcap verification on random Q/K against naive FP64 reference
    let rq = pseudo_vec(s * h_q * d, 7007);
    let rk = pseudo_vec(s * h_kv * d, 8008);
    let rqt = DenseTensor::from_f32_slice(&ctx, &[s as i64, h_q as i64, d as i64], &rq).unwrap();
    let rkt = DenseTensor::from_f32_slice(&ctx, &[s as i64, h_kv as i64, d as i64], &rk).unwrap();
    let softcap = Some(20.0f32);
    let got_r = compute_head_retrieval_scores(
        &ctx,
        &rqt,
        &rkt,
        obs_window,
        sink_tokens,
        recent_window,
        scale,
        softcap,
    )
    .unwrap();
    let got_rs = got_r.as_host_f32().unwrap();

    let group = h_q / h_kv;
    for kv_hi in 0..h_kv {
        let mut ref_mass = 0.0f64;
        for g in 0..group {
            let hq = kv_hi * group + g;
            for tq in (s - obs_window)..s {
                let mid_end = tq.saturating_sub(recent_window);
                if mid_end <= sink_tokens {
                    continue;
                }
                let mut logits = vec![0.0f64; tq + 1];
                let mut mx = f64::NEG_INFINITY;
                for tk in 0..=tq {
                    let mut dot = 0.0f64;
                    for di in 0..d {
                        dot += (rq[(tq * h_q + hq) * d + di] as f64)
                            * (rk[(tk * h_kv + kv_hi) * d + di] as f64);
                    }
                    let sc = 20.0 * ((dot * scale as f64) / 20.0).tanh();
                    logits[tk] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let exps: Vec<f64> = logits.iter().map(|&v| (v - mx).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                let mid_e: f64 = exps[sink_tokens..mid_end].iter().sum();
                ref_mass += mid_e / sum_e;
            }
        }
        let expected = ref_mass / ((obs_window * group) as f64);
        assert!(
            ((got_rs[kv_hi] as f64) - expected).abs() < 1e-5,
            "head {kv_hi}: got {} vs ref {expected}",
            got_rs[kv_hi]
        );
    }
}

#[test]
fn test_reorder_weight_rows_and_cols_by_heads_f32_and_bf16() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (m, hidden, n_heads, head_dim) = (5usize, 24usize, 4usize, 8usize);
    let proj_dim = n_heads * head_dim;
    let head_order = [2usize, 0, 3, 1];

    let x_v = pseudo_vec(m * hidden, 9001);
    let wq_v = pseudo_vec(proj_dim * hidden, 9002);
    let bq_v = pseudo_vec(proj_dim, 9003);
    let wo_v = pseudo_vec(hidden * proj_dim, 9004);
    let attn_out_v = pseudo_vec(m * proj_dim, 9005);

    let x_t = DenseTensor::from_f32_slice(&ctx, &[m as i64, hidden as i64], &x_v).unwrap();
    let wq_f32 = DenseTensor::from_f32_slice(&ctx, &[proj_dim as i64, hidden as i64], &wq_v).unwrap();
    let bq_f32 = DenseTensor::from_f32_slice(&ctx, &[proj_dim as i64], &bq_v).unwrap();
    let wo_f32 = DenseTensor::from_f32_slice(&ctx, &[hidden as i64, proj_dim as i64], &wo_v).unwrap();
    let attn_out_t =
        DenseTensor::from_f32_slice(&ctx, &[m as i64, proj_dim as i64], &attn_out_v).unwrap();

    // Reorder attn_out columns by head_order to simulate head-reordered attention output
    let attn_out_re = reorder_weight_cols_by_heads(&ctx, &attn_out_t, &head_order, head_dim).unwrap();

    for &dtype in &[ScalarDType::F32, ScalarDType::BF16, ScalarDType::F16] {
        let wq = if dtype == ScalarDType::F32 {
            wq_f32.clone()
        } else {
            wq_f32.cast(&ctx, dtype).unwrap()
        };
        let bq = if dtype == ScalarDType::F32 {
            bq_f32.clone()
        } else {
            bq_f32.cast(&ctx, dtype).unwrap()
        };
        let wo = if dtype == ScalarDType::F32 {
            wo_f32.clone()
        } else {
            wo_f32.cast(&ctx, dtype).unwrap()
        };

        let wq_re = reorder_weight_rows_by_heads(&ctx, &wq, &head_order, head_dim).unwrap();
        let bq_re = reorder_weight_rows_by_heads(&ctx, &bq, &head_order, head_dim).unwrap();
        let wo_re = reorder_weight_cols_by_heads(&ctx, &wo, &head_order, head_dim).unwrap();

        assert_eq!(wq_re.dtype(), dtype);
        assert_eq!(bq_re.dtype(), dtype);
        assert_eq!(wo_re.dtype(), dtype);

        // 1. Verify exact bit preservation for 1D bias reorder
        let bq_orig_f32 = bq.to_f32_vec(&ctx).unwrap();
        let bq_re_f32 = bq_re.to_f32_vec(&ctx).unwrap();
        for (new_h, &old_h) in head_order.iter().enumerate() {
            assert_eq!(
                &bq_re_f32[new_h * head_dim..(new_h + 1) * head_dim],
                &bq_orig_f32[old_h * head_dim..(old_h + 1) * head_dim]
            );
        }

        // 2. Verify x @ W_q_re^T equals head-reordered (x @ W_q^T)
        let wq_eval = wq.cast(&ctx, ScalarDType::F32).unwrap();
        let wq_re_eval = wq_re.cast(&ctx, ScalarDType::F32).unwrap();
        let q_orig = matmul(&ctx, &x_t, &wq_eval, true).unwrap();
        let q_re = matmul(&ctx, &x_t, &wq_re_eval, true).unwrap();
        let q_orig_perm = reorder_weight_cols_by_heads(&ctx, &q_orig, &head_order, head_dim).unwrap();
        let max_q_diff = q_re
            .as_host_f32()
            .unwrap()
            .iter()
            .zip(q_orig_perm.as_host_f32().unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_q_diff < 1e-5,
            "dtype={dtype:?}: x @ W_q_reordered mismatch max_diff={max_q_diff}"
        );

        // 3. Verify attn_out_re @ W_o_re^T == attn_out @ W_o^T (exact output invariance!)
        let wo_eval = wo.cast(&ctx, ScalarDType::F32).unwrap();
        let wo_re_eval = wo_re.cast(&ctx, ScalarDType::F32).unwrap();
        let y_orig = matmul(&ctx, &attn_out_t, &wo_eval, true).unwrap();
        let y_re = matmul(&ctx, &attn_out_re, &wo_re_eval, true).unwrap();
        let max_y_diff = y_orig
            .as_host_f32()
            .unwrap()
            .iter()
            .zip(y_re.as_host_f32().unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_y_diff < 1e-4,
            "dtype={dtype:?}: out_reordered @ W_o_reordered mismatch max_diff={max_y_diff}"
        );
    }

    // Invalid head orders must be rejected cleanly
    assert!(reorder_weight_rows_by_heads(&ctx, &wq_f32, &[0, 1, 2], head_dim).is_err());
    assert!(reorder_weight_rows_by_heads(&ctx, &wq_f32, &[0, 1, 1, 2], head_dim).is_err());
    assert!(reorder_weight_cols_by_heads(&ctx, &wo_f32, &[0, 1, 2, 99], head_dim).is_err());
}

#[test]
fn test_paged_kv_block_minmax_reset_and_update() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (num_blocks, h_kv, d, block_size) = (6usize, 3usize, 8usize, 4usize);
    let stride = h_kv * d;

    let mut k_min = DenseTensor::zeros(
        &ctx,
        &[num_blocks as i64, h_kv as i64, d as i64],
        ScalarDType::F32,
    )
    .unwrap();
    let mut k_max = DenseTensor::zeros(
        &ctx,
        &[num_blocks as i64, h_kv as i64, d as i64],
        ScalarDType::F32,
    )
    .unwrap();

    // 1. Empty R == 0 reset must succeed as a no-op
    let empty_ids = i32_tensor_from_slice(&ctx, &[0], &[]).unwrap();
    paged_kv_block_minmax_reset(&ctx, &empty_ids, &mut k_min, &mut k_max).unwrap();
    assert!(k_min.as_host_f32().unwrap().iter().all(|&v| v == 0.0));
    assert!(k_max.as_host_f32().unwrap().iter().all(|&v| v == 0.0));

    // 2. Selective reset with negative IDs (ignored) and duplicates
    let reset_ids = i32_tensor_from_slice(&ctx, &[5], &[1, -1, 3, 5, 1]).unwrap();
    paged_kv_block_minmax_reset(&ctx, &reset_ids, &mut k_min, &mut k_max).unwrap();
    {
        let min_s = k_min.as_host_f32().unwrap();
        let max_s = k_max.as_host_f32().unwrap();
        for bid in 0..num_blocks {
            let off = bid * stride;
            let expected_min = if matches!(bid, 1 | 3 | 5) {
                f32::MAX
            } else {
                0.0
            };
            let expected_max = if matches!(bid, 1 | 3 | 5) {
                -f32::MAX
            } else {
                0.0
            };
            assert!(
                min_s[off..off + stride].iter().all(|&v| v == expected_min),
                "block {bid} k_min mismatch after reset"
            );
            assert!(
                max_s[off..off + stride].iter().all(|&v| v == expected_max),
                "block {bid} k_max mismatch after reset"
            );
        }
    }

    // Out-of-bounds block_id must error without partial mutation
    let bad_reset = i32_tensor_from_slice(&ctx, &[2], &[0, num_blocks as i32]).unwrap();
    assert!(paged_kv_block_minmax_reset(&ctx, &bad_reset, &mut k_min, &mut k_max).is_err());
    assert_eq!(k_min.as_host_f32().unwrap()[0], 0.0);

    // 3. Multi-token update targeting same physical block (including negative/positive values, NaN, and slot=-1)
    let n_tokens = 8usize;
    let mut k_vals = pseudo_vec(n_tokens * stride, 11_001);
    // Inject explicit negative, positive, and NaN values in tokens mapped to block 1
    k_vals[0] = -4.25;
    k_vals[stride] = 7.5;
    k_vals[2 * stride] = f32::NAN; // must be skipped without poisoning block 1 dim 0
    k_vals[3 * stride] = -9.75;
    // Inject extreme values on a skipped slot (-1) that must NOT affect any block
    for i in 0..stride {
        k_vals[4 * stride + i] = 9999.0;
        k_vals[5 * stride + i] = -9999.0;
    }
    // Tokens 6 & 7 target block 3 (slots 12 and 15 -> 12/4 = 3, 15/4 = 3)
    k_vals[6 * stride + 2] = -3.0;
    k_vals[7 * stride + 2] = -1.25; // both negative -> max must stay negative (-1.25), not 0!

    let slot_vals = [4i32, 5, 6, 7, -1, -3, 12, 15];
    let k_new = DenseTensor::from_f32_slice(
        &ctx,
        &[n_tokens as i64, h_kv as i64, d as i64],
        &k_vals,
    )
    .unwrap();
    let slot_map = i32_tensor_from_slice(&ctx, &[n_tokens as i64], &slot_vals).unwrap();
    paged_kv_block_minmax_update(&ctx, &k_new, &slot_map, block_size, &mut k_min, &mut k_max)
        .unwrap();

    // Compute exact reference bounds for updated blocks (1 and 3)
    let mut ref_min = vec![f32::MAX; num_blocks * stride];
    let mut ref_max = vec![-f32::MAX; num_blocks * stride];
    for bid in [0usize, 2, 4] {
        ref_min[bid * stride..(bid + 1) * stride].fill(0.0);
        ref_max[bid * stride..(bid + 1) * stride].fill(0.0);
    }
    for (tok, &slot) in slot_vals.iter().enumerate() {
        if slot < 0 {
            continue;
        }
        let bid = (slot as usize) / block_size;
        for i in 0..stride {
            let v = k_vals[tok * stride + i];
            if v.is_nan() {
                continue;
            }
            ref_min[bid * stride + i] = ref_min[bid * stride + i].min(v);
            ref_max[bid * stride + i] = ref_max[bid * stride + i].max(v);
        }
    }

    assert_eq!(k_min.as_host_f32().unwrap(), ref_min.as_slice());
    assert_eq!(k_max.as_host_f32().unwrap(), ref_max.as_slice());
    // Specifically verify NaN was ignored, negative max stayed negative, and block 5 remained reset
    assert_eq!(k_min.as_host_f32().unwrap()[stride], -9.75);
    assert_eq!(k_max.as_host_f32().unwrap()[stride], 7.5);
    assert_eq!(k_min.as_host_f32().unwrap()[3 * stride + 2], -3.0);
    assert_eq!(k_max.as_host_f32().unwrap()[3 * stride + 2], -1.25);
    assert_eq!(k_min.as_host_f32().unwrap()[5 * stride], f32::MAX);
    assert_eq!(k_max.as_host_f32().unwrap()[5 * stride], -f32::MAX);

    // 4. Incremental decode update expands bounds monotonically without clobbering prior tokens
    let mut dec_k = vec![0.0f32; stride];
    dec_k[2] = 2.5;
    let dec_t = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, d as i64], &dec_k).unwrap();
    let dec_slot = i32_tensor_from_slice(&ctx, &[1], &[13]).unwrap(); // bid = 13 / 4 = 3
    paged_kv_block_minmax_update(&ctx, &dec_t, &dec_slot, block_size, &mut k_min, &mut k_max)
        .unwrap();
    assert_eq!(k_min.as_host_f32().unwrap()[3 * stride + 2], -3.0);
    assert_eq!(k_max.as_host_f32().unwrap()[3 * stride + 2], 2.5);

    // 5. Re-resetting block 1 restores (+f32::MAX, -f32::MAX) while preserving block 3
    let reset_b1 = i32_tensor_from_slice(&ctx, &[1], &[1]).unwrap();
    paged_kv_block_minmax_reset(&ctx, &reset_b1, &mut k_min, &mut k_max).unwrap();
    assert!(k_min.as_host_f32().unwrap()[stride..2 * stride]
        .iter()
        .all(|&v| v == f32::MAX));
    assert!(k_max.as_host_f32().unwrap()[stride..2 * stride]
        .iter()
        .all(|&v| v == -f32::MAX));
    assert_eq!(k_min.as_host_f32().unwrap()[3 * stride + 2], -3.0);
    assert_eq!(k_max.as_host_f32().unwrap()[3 * stride + 2], 2.5);

    // 6. Parallel multi-core CPU prefill path (large batch >= 32,768 elems) matches sequential ref
    let (lg_blocks, lg_hkv, lg_d, lg_bs, lg_n) = (32usize, 4usize, 64usize, 4usize, 128usize);
    let lg_stride = lg_hkv * lg_d;
    let mut lg_min = DenseTensor::zeros(
        &ctx,
        &[lg_blocks as i64, lg_hkv as i64, lg_d as i64],
        ScalarDType::F32,
    )
    .unwrap();
    let mut lg_max = DenseTensor::zeros(
        &ctx,
        &[lg_blocks as i64, lg_hkv as i64, lg_d as i64],
        ScalarDType::F32,
    )
    .unwrap();
    let all_lg_bids: Vec<i32> = (0..lg_blocks as i32).collect();
    let all_lg_bids_t =
        i32_tensor_from_slice(&ctx, &[lg_blocks as i64], &all_lg_bids).unwrap();
    paged_kv_block_minmax_reset(&ctx, &all_lg_bids_t, &mut lg_min, &mut lg_max).unwrap();

    let lg_k_vals = pseudo_vec(lg_n * lg_stride, 11_002);
    // Map multiple tokens to overlapping physical blocks out of order
    let lg_slots: Vec<i32> = (0..lg_n)
        .map(|i| (((i * 7) % lg_blocks) * lg_bs + (i % lg_bs)) as i32)
        .collect();
    let lg_k_t = DenseTensor::from_f32_slice(
        &ctx,
        &[lg_n as i64, lg_hkv as i64, lg_d as i64],
        &lg_k_vals,
    )
    .unwrap();
    let lg_slots_t = i32_tensor_from_slice(&ctx, &[lg_n as i64], &lg_slots).unwrap();
    paged_kv_block_minmax_update(&ctx, &lg_k_t, &lg_slots_t, lg_bs, &mut lg_min, &mut lg_max)
        .unwrap();

    let mut lg_ref_min = vec![f32::MAX; lg_blocks * lg_stride];
    let mut lg_ref_max = vec![-f32::MAX; lg_blocks * lg_stride];
    for (tok, &slot) in lg_slots.iter().enumerate() {
        let bid = (slot as usize) / lg_bs;
        for i in 0..lg_stride {
            let v = lg_k_vals[tok * lg_stride + i];
            lg_ref_min[bid * lg_stride + i] = lg_ref_min[bid * lg_stride + i].min(v);
            lg_ref_max[bid * lg_stride + i] = lg_ref_max[bid * lg_stride + i].max(v);
        }
    }
    assert_eq!(lg_min.as_host_f32().unwrap(), lg_ref_min.as_slice());
    assert_eq!(lg_max.as_host_f32().unwrap(), lg_ref_max.as_slice());

    // 7. Guardrails: block_size == 0, out-of-bounds slot, and immutable tensors must be rejected
    assert!(
        paged_kv_block_minmax_update(&ctx, &dec_t, &dec_slot, 0, &mut k_min, &mut k_max).is_err()
    );
    let oob_slot = i32_tensor_from_slice(&ctx, &[1], &[(num_blocks * block_size) as i32]).unwrap();
    assert!(paged_kv_block_minmax_update(
        &ctx,
        &dec_t,
        &oob_slot,
        block_size,
        &mut k_min,
        &mut k_max
    )
    .is_err());
    let mut frozen_min = k_min.clone().into_immutable();
    assert!(paged_kv_block_minmax_reset(&ctx, &reset_b1, &mut frozen_min, &mut k_max).is_err());
    assert!(paged_kv_block_minmax_update(
        &ctx,
        &dec_t,
        &dec_slot,
        block_size,
        &mut frozen_min,
        &mut k_max
    )
    .is_err());
}

#[test]
fn test_quest_block_sparse_scores_upper_bound_and_needle() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (b, h_q, h_kv, d) = (2usize, 8usize, 2usize, 32usize);
    let group_size = h_q / h_kv;
    let block_size = 4usize;
    let num_blocks = 12usize;
    let max_blocks = 6usize;
    let scale = 1.0f32 / (d as f32).sqrt();
    let stride = h_kv * d;

    // Reset all physical blocks to unindexed sentinel (+f32::MAX, -f32::MAX)
    let mut k_min = DenseTensor::zeros(
        &ctx,
        &[num_blocks as i64, h_kv as i64, d as i64],
        ScalarDType::F32,
    )
    .unwrap();
    let mut k_max = DenseTensor::zeros(
        &ctx,
        &[num_blocks as i64, h_kv as i64, d as i64],
        ScalarDType::F32,
    )
    .unwrap();
    let all_bids: Vec<i32> = (0..num_blocks as i32).collect();
    let all_bids_t = i32_tensor_from_slice(&ctx, &[num_blocks as i64], &all_bids).unwrap();
    paged_kv_block_minmax_reset(&ctx, &all_bids_t, &mut k_min, &mut k_max).unwrap();

    // Populate blocks 0..10 with random keys (4 tokens per block); leave block 10 unindexed!
    let indexed_blocks = 10usize;
    let n_tokens = indexed_blocks * block_size;
    let mut k_vals = pseudo_vec(n_tokens * stride, 12_001);
    for v in &mut k_vals {
        *v *= 0.4;
    }

    let mut q_vals = pseudo_vec(b * h_q * d, 12_002);
    for v in &mut q_vals {
        *v *= 0.4;
    }

    // Plant needles aligned with specific query heads inside each GQA group:
    // - Seq 0, KV head 0 (hq = 2 inside group [0..4]): needle at physical block 5, token offset 1
    // - Seq 0, KV head 1 (hq = 5 inside group [4..8]): needle at physical block 4, token offset 3
    // - Seq 1, KV head 0 (hq = 3 inside group [0..4]): needle at physical block 7, token offset 2
    // - Seq 1, KV head 1 (hq = 6 inside group [4..8]): needle at physical block 3, token offset 0
    let needle_spec = [
        (0usize, 0usize, 2usize, 5usize, 1usize),
        (0usize, 1usize, 5usize, 4usize, 3usize),
        (1usize, 0usize, 3usize, 7usize, 2usize),
        (1usize, 1usize, 6usize, 3usize, 0usize),
    ];
    for &(bi, hkv, hq, phys_bid, tok_in_blk) in &needle_spec {
        let tok_idx = phys_bid * block_size + tok_in_blk;
        for di in 0..d {
            let sign = if (di + bi + hkv) % 2 == 0 { 1.0f32 } else { -1.0f32 };
            q_vals[(bi * h_q + hq) * d + di] = 3.0 * sign;
            k_vals[(tok_idx * h_kv + hkv) * d + di] = 3.0 * sign;
        }
    }

    let slot_vals: Vec<i32> = (0..n_tokens as i32).collect();
    let k_new = DenseTensor::from_f32_slice(
        &ctx,
        &[n_tokens as i64, h_kv as i64, d as i64],
        &k_vals,
    )
    .unwrap();
    let slot_map = i32_tensor_from_slice(&ctx, &[n_tokens as i64], &slot_vals).unwrap();
    paged_kv_block_minmax_update(&ctx, &k_new, &slot_map, block_size, &mut k_min, &mut k_max)
        .unwrap();

    // Non-contiguous block tables exercising indexed, needle, unindexed, negative, OOB, and padded slots:
    // Seq 0 (num_blocks=5): [2, 0, 5(needle hkv0), 10(unindexed), 4(needle hkv1), 1(padded)]
    // Seq 1 (num_blocks=4): [8, 7(needle hkv0), -1(invalid), 3(needle hkv1), 99(padded), 6(padded)]
    let bt_vals = [
        2i32, 0, 5, 10, 4, 1,
        8, 7, -1, 3, 99, 6,
    ];
    let nblk_vals = [5i32, 4];

    let q_t = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_q as i64, d as i64], &q_vals).unwrap();
    let bt_t = i32_tensor_from_slice(&ctx, &[b as i64, max_blocks as i64], &bt_vals).unwrap();
    let nblk_t = i32_tensor_from_slice(&ctx, &[b as i64], &nblk_vals).unwrap();

    let scores = quest_block_sparse_scores(&ctx, &q_t, &k_min, &k_max, &bt_t, &nblk_t, scale)
        .unwrap();
    assert_eq!(scores.rank(), 3);
    assert_eq!(scores.dtype(), ScalarDType::F32);
    assert_eq!(&scores.dims()[..3], &[b, h_kv, max_blocks]);
    let got = scores.as_host_f32().unwrap();
    let kmin_s = k_min.as_host_f32().unwrap();
    let kmax_s = k_max.as_host_f32().unwrap();

    // 1. Verify exact formula parity (FP64 ref) AND mathematical upper-bound guarantee for every block!
    let mut max_formula_err = 0.0f64;
    for bi in 0..b {
        for hkv in 0..h_kv {
            for j in 0..max_blocks {
                let got_v = got[(bi * h_kv + hkv) * max_blocks + j];
                let valid = nblk_vals[bi] as usize;
                let raw_bid = bt_vals[bi * max_blocks + j];
                if j >= valid || raw_bid < 0 || (raw_bid as usize) >= num_blocks {
                    assert_eq!(
                        got_v, -1.0e30f32,
                        "padded/invalid entry ({bi},{hkv},{j}) expected -1e30, got {got_v}"
                    );
                    continue;
                }
                let bid = raw_bid as usize;
                let kb_off = (bid * h_kv + hkv) * d;
                if kmin_s[kb_off] > kmax_s[kb_off] {
                    assert_eq!(
                        got_v, 1.0e30f32,
                        "unindexed block ({bi},{hkv},{j}) bid={bid} expected +1e30, got {got_v}"
                    );
                    continue;
                }

                // Exact FP64 formula check
                let mut ref_best = f64::NEG_INFINITY;
                for g in 0..group_size {
                    let hq = hkv * group_size + g;
                    let q_off = (bi * h_q + hq) * d;
                    let mut sum = 0.0f64;
                    for di in 0..d {
                        let qv = q_vals[q_off + di] as f64;
                        let p0 = qv * (kmin_s[kb_off + di] as f64);
                        let p1 = qv * (kmax_s[kb_off + di] as f64);
                        sum += p0.max(p1);
                    }
                    ref_best = ref_best.max(sum * (scale as f64));
                }
                max_formula_err = max_formula_err.max(((got_v as f64) - ref_best).abs());

                // Exact mathematical upper bound over ALL tokens in block `bid` and ALL `hq` in group:
                let mut exact_max_dot = f32::NEG_INFINITY;
                for tok_in_blk in 0..block_size {
                    let tok = bid * block_size + tok_in_blk;
                    let k_off = (tok * h_kv + hkv) * d;
                    for g in 0..group_size {
                        let hq = hkv * group_size + g;
                        let q_off = (bi * h_q + hq) * d;
                        let mut dot = 0.0f32;
                        for di in 0..d {
                            dot += q_vals[q_off + di] * k_vals[k_off + di];
                        }
                        exact_max_dot = exact_max_dot.max(dot * scale);
                    }
                }
                assert!(
                    got_v >= exact_max_dot - 1e-4,
                    "upper bound violated at ({bi},{hkv},{j}) bid={bid}: quest={got_v} < exact_max={exact_max_dot}"
                );
            }
        }
    }
    assert!(
        max_formula_err < 1e-5,
        "quest_block_sparse_scores formula max_err={max_formula_err}"
    );

    // 2. Verify needle block ranks #1 among all indexed blocks for every (b, hkv)
    let expected_needle_j = [
        (0usize, 0usize, 2usize), // seq 0, hkv 0 -> logical j=2 (bid=5)
        (0usize, 1usize, 4usize), // seq 0, hkv 1 -> logical j=4 (bid=4)
        (1usize, 0usize, 1usize), // seq 1, hkv 0 -> logical j=1 (bid=7)
        (1usize, 1usize, 3usize), // seq 1, hkv 1 -> logical j=3 (bid=3)
    ];
    for &(bi, hkv, needle_j) in &expected_needle_j {
        let needle_score = got[(bi * h_kv + hkv) * max_blocks + needle_j];
        for j in 0..(nblk_vals[bi] as usize) {
            let raw_bid = bt_vals[bi * max_blocks + j];
            if j == needle_j || raw_bid < 0 || raw_bid == 10 {
                continue;
            }
            let other = got[(bi * h_kv + hkv) * max_blocks + j];
            assert!(
                needle_score > other,
                "needle ({bi},{hkv}) j={needle_j} score {needle_score} failed to beat j={j} score {other}"
            );
        }
    }

    // 3. Explicitly verify unindexed block (seq 0, j=3, bid=10) -> +1e30 and out-of-range bid -> -1e30
    for hkv in 0..h_kv {
        assert_eq!(got[(hkv) * max_blocks + 3], 1.0e30f32);
        assert_eq!(got[(hkv) * max_blocks + 5], -1.0e30f32);
        assert_eq!(got[(h_kv + hkv) * max_blocks + 2], -1.0e30f32);
        assert_eq!(got[(h_kv + hkv) * max_blocks + 4], -1.0e30f32);
    }

    // Also test an active (j < num_blocks_per_seq) out-of-range physical bid >= num_blocks -> -1e30
    let oob_bt = i32_tensor_from_slice(&ctx, &[1, 2], &[num_blocks as i32, 0]).unwrap();
    let oob_nblk = i32_tensor_from_slice(&ctx, &[1], &[2]).unwrap();
    let q1 = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, d as i64], &q_vals[..h_q * d])
        .unwrap();
    let oob_scores =
        quest_block_sparse_scores(&ctx, &q1, &k_min, &k_max, &oob_bt, &oob_nblk, scale).unwrap();
    let oob_s = oob_scores.as_host_f32().unwrap();
    for hkv in 0..h_kv {
        assert_eq!(oob_s[hkv * 2], -1.0e30f32);
        assert!(oob_s[hkv * 2 + 1].is_finite() && oob_s[hkv * 2 + 1] > -1.0e29f32);
    }
}

#[test]
fn test_kv_compress_cuda_shader_entries_and_hygiene() {
    for entry in [
        "synop_kv_zero_f32",
        "synop_kv_clamp_01_f32",
        "synop_obs_window_attn_scores",
        "synop_pool1d_importance_scores",
        "synop_gather_kv_by_head_indices",
        "synop_rope_with_pos_ids",
        "synop_head_retrieval_scores",
        "atomic_min_f32",
        "atomic_max_f32",
        "synop_paged_kv_block_minmax_reset",
        "synop_paged_kv_block_minmax_update",
        "synop_quest_block_sparse_scores",
    ] {
        assert!(
            KV_COMPRESS_CUDA_SRC.contains(entry),
            "missing CUDA kernel entry {entry}"
        );
    }
    assert!(
        !KV_COMPRESS_CUDA_SRC.contains("#include"),
        "NVRTC shader must not include C++ stdlib headers"
    );
}
