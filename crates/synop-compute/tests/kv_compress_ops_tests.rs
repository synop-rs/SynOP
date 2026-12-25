//! Layer 1 verification tests for model-agnostic KV-cache compression, observation-window
//! token selection, sparse-position RoPE, retrieval-vs-streaming head profiling, and
//! dtype-preserving head-axis weight reordering (`kv_compress_ops`).

use synop_compute::kernels::kv_compress_cuda::KV_COMPRESS_CUDA_SRC;
use synop_compute::{
    compute_head_retrieval_scores, gather_kv_by_head_indices, i32_tensor_from_slice, matmul,
    obs_window_attn_scores, pool1d_importance_scores, reorder_weight_cols_by_heads,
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
fn test_kv_compress_cuda_shader_entries_and_hygiene() {
    for entry in [
        "synop_kv_zero_f32",
        "synop_kv_clamp_01_f32",
        "synop_obs_window_attn_scores",
        "synop_pool1d_importance_scores",
        "synop_gather_kv_by_head_indices",
        "synop_rope_with_pos_ids",
        "synop_head_retrieval_scores",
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
