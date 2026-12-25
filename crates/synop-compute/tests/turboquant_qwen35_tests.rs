//! Layer 1 CPU verification tests for TurboQuant × PagedAttention and Qwen3.5 native kernels.

use synop_compute::kernels::turboquant_cpu::{rotate_forward, rotate_inverse};
use synop_compute::{
    i32_tensor_from_slice, paged_attention_splitk, paged_kv_scatter, qwen35_causal_conv1d_silu,
    qwen35_gated_deltanet_recurrence, qwen35_partial_mrope, qwen35_rmsnorm_gated,
    qwen35_rmsnorm_zero_centered, turboquant_dequantize_slots, turboquant_paged_attention_splitk,
    turboquant_paged_kv_scatter, ComputeContext, DenseTensor, KvCacheStorageMode,
    PagedAttentionParams, TurboQuantConfig, TurboQuantPagedKvBuffers,
};
use synop_dtype::ScalarDType;

fn pseudo_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = (((s >> 11) as f64) / ((1u64 << 53) as f64)).clamp(1e-7, 1.0 - 1e-7);
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((s >> 11) as f64) / ((1u64 << 53) as f64);
            ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
        })
        .collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

#[test]
fn test_wht_orthogonality_and_inner_product_preservation() {
    let d = 256usize;
    let q = pseudo_vec(d, 101);
    let k = pseudo_vec(d, 202);
    let mut q_rot = vec![0.0f32; d];
    let mut k_rot = vec![0.0f32; d];
    let seed = 0x1234_5678_9ABC_DEF0;
    rotate_forward(&q, &mut q_rot, seed);
    rotate_forward(&k, &mut k_rot, seed);

    let dot_orig: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
    let dot_rot: f32 = q_rot.iter().zip(k_rot.iter()).map(|(a, b)| a * b).sum();
    assert!((dot_orig - dot_rot).abs() < 1e-4, "dot mismatch: {dot_orig} vs {dot_rot}");

    rotate_inverse(&mut q_rot, seed);
    let max_err = q
        .iter()
        .zip(q_rot.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-5, "inverse WHT roundtrip err={max_err}");
}

#[test]
fn test_turboquant_paged_attention_2_3_4bit_and_qjl_accuracy() {
    let ctx = ComputeContext::cpu(4).unwrap();
    // Exact Qwen3.5-4B full-attention dimensions: H_q=16, H_kv=4 (4:1 GQA), D=256!
    let (b, h_q, h_kv, head_dim) = (2usize, 16usize, 4usize, 256usize);
    let block_size = 16usize;
    let num_blocks = 12usize;
    let ctx_lens = [48i32, 37i32];
    let total_toks: usize = ctx_lens.iter().map(|&c| c as usize).sum();

    let q_data = pseudo_vec(b * h_q * head_dim, 11);
    let k_data = pseudo_vec(total_toks * h_kv * head_dim, 22);
    let v_data = pseudo_vec(total_toks * h_kv * head_dim, 33);

    // Non-contiguous shuffled physical pages: seq0 -> [7, 2, 10], seq1 -> [5, 0, 9]
    let bt_vec = [7i32, 2, 10, 5, 0, 9];
    let mut slots = Vec::with_capacity(total_toks);
    for (bi, &clen) in ctx_lens.iter().enumerate() {
        for t in 0..(clen as usize) {
            let phys = bt_vec[bi * 3 + (t / block_size)];
            slots.push(phys * (block_size as i32) + (t % block_size) as i32);
        }
    }

    let q_t = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_q as i64, head_dim as i64], &q_data).unwrap();
    let k_t = DenseTensor::from_f32_slice(&ctx, &[total_toks as i64, h_kv as i64, head_dim as i64], &k_data).unwrap();
    let v_t = DenseTensor::from_f32_slice(&ctx, &[total_toks as i64, h_kv as i64, head_dim as i64], &v_data).unwrap();
    let sm_t = i32_tensor_from_slice(&ctx, &[total_toks as i64], &slots).unwrap();
    let bt_t = i32_tensor_from_slice(&ctx, &[b as i64, 3], &bt_vec).unwrap();
    let cl_t = i32_tensor_from_slice(&ctx, &[b as i64], &ctx_lens).unwrap();

    // Reference exact F32 PagedAttention
    let mut k_ref = DenseTensor::zeros(&ctx, &[num_blocks as i64, block_size as i64, h_kv as i64, head_dim as i64], ScalarDType::F32).unwrap();
    let mut v_ref = DenseTensor::zeros(&ctx, &[num_blocks as i64, block_size as i64, h_kv as i64, head_dim as i64], ScalarDType::F32).unwrap();
    paged_kv_scatter(&ctx, &k_t, &v_t, &sm_t, &mut k_ref, &mut v_ref, None, None, KvCacheStorageMode::F32).unwrap();
    let mut params = PagedAttentionParams::default_for_head_dim(head_dim);
    params.num_splits = 4;
    let (out_ref, _) = paged_attention_splitk(&ctx, &q_t, &k_ref, &v_ref, None, None, &bt_t, &cl_t, &params).unwrap();
    let ref_slice = out_ref.as_host_f32().unwrap();

    for (label, cfg, min_cos) in [
        ("2bit+QJL", TurboQuantConfig::ultra_2bit_qjl(0), 0.90f32),
        ("3bit-fast", TurboQuantConfig::fast_3bit(1), 0.96f32),
        ("3bit+QJL", TurboQuantConfig::balanced_3bit_qjl(2), 0.97f32),
        ("4bit+QJL", TurboQuantConfig::high_4bit(3, true), 0.99f32),
    ] {
        let mut bufs = TurboQuantPagedKvBuffers::allocate(&ctx, num_blocks, block_size, h_kv, head_dim, cfg).unwrap();
        turboquant_paged_kv_scatter(
            &ctx,
            &k_t,
            &v_t,
            &sm_t,
            &mut bufs.k_packed,
            &mut bufs.v_packed,
            &mut bufs.k_norms,
            &mut bufs.v_norms,
            bufs.k_qjl_signs.as_mut(),
            bufs.k_qjl_gammas.as_mut(),
            &cfg,
        )
        .unwrap();

        let (out_tq, _) = turboquant_paged_attention_splitk(
            &ctx,
            &q_t,
            &bufs.k_packed,
            &bufs.v_packed,
            &bufs.k_norms,
            &bufs.v_norms,
            bufs.k_qjl_signs.as_ref(),
            bufs.k_qjl_gammas.as_ref(),
            &bt_t,
            &cl_t,
            &params,
            &cfg,
        )
        .unwrap();
        let cos = cosine_sim(ref_slice, out_tq.as_host_f32().unwrap());
        let ratio = cfg.compression_ratio_vs_bf16(head_dim);
        println!("  [TurboQuant {label:<9}] cosine_sim={cos:.5} | compression_vs_bf16={ratio:.2}x | bytes={}", bufs.total_bytes());
        assert!(cos >= min_cos, "[{label}] cosine_sim={cos} < {min_cos}");

        // Verify diagnostic slot dequantization roundtrip quality
        let (kd, vd) = turboquant_dequantize_slots(
            &ctx, &sm_t, &bufs.k_packed, &bufs.v_packed, &bufs.k_norms, &bufs.v_norms, head_dim, &cfg,
        )
        .unwrap();
        let k_cos = cosine_sim(&k_data, kd.as_host_f32().unwrap());
        let v_cos = cosine_sim(&v_data, vd.as_host_f32().unwrap());
        assert!(k_cos > 0.93 && v_cos > 0.93, "[{label}] dequant cos k={k_cos}, v={v_cos}");
    }
}

#[test]
fn test_qwen35_native_ops_prefill_vs_step_equivalence() {
    let ctx = ComputeContext::cpu(4).unwrap();

    // 1. Zero-Centered RMSNorm & Gated RMSNorm
    let x_d = pseudo_vec(2 * 64, 1);
    let w_d = pseudo_vec(64, 2);
    let g_d = pseudo_vec(2 * 64, 3);
    let xt = DenseTensor::from_f32_slice(&ctx, &[2, 64], &x_d).unwrap();
    let wt = DenseTensor::from_f32_slice(&ctx, &[64], &w_d).unwrap();
    let gt = DenseTensor::from_f32_slice(&ctx, &[2, 64], &g_d).unwrap();
    let y_zc = qwen35_rmsnorm_zero_centered(&ctx, &xt, &wt, 1e-6).unwrap();
    let y_gt = qwen35_rmsnorm_gated(&ctx, &xt, &gt, &wt, 1e-6).unwrap();
    assert_eq!(&y_zc.dims()[..2], &[2, 64]);
    assert_eq!(&y_gt.dims()[..2], &[2, 64]);
    assert!(y_zc.as_host_f32().unwrap().iter().all(|v| v.is_finite()));
    assert!(y_gt.as_host_f32().unwrap().iter().all(|v| v.is_finite()));

    // 2. Partial Interleaved 3D MRoPE preserves pass-through dims `[rotary_dim..head_dim]` bit-exact!
    let (b, h_q, h_kv, s, d, rot_d) = (2usize, 4, 2, 5, 256, 64);
    let q_v = pseudo_vec(b * h_q * s * d, 4);
    let k_v = pseudo_vec(b * h_kv * s * d, 5);
    let qt = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_q as i64, s as i64, d as i64], &q_v).unwrap();
    let kt = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_kv as i64, s as i64, d as i64], &k_v).unwrap();
    let pos_v: Vec<i32> = (0..(3 * b * s)).map(|i| (i % s) as i32).collect();
    let pos_t = i32_tensor_from_slice(&ctx, &[3, b as i64, s as i64], &pos_v).unwrap();
    let (qr, kr) = qwen35_partial_mrope(&ctx, &qt, &kt, &pos_t, rot_d, 10_000_000.0, [11, 11, 10]).unwrap();
    let qrs = qr.as_host_f32().unwrap();
    let krs = kr.as_host_f32().unwrap();
    for row in 0..(b * h_q * s) {
        assert_eq!(&qrs[row * d + rot_d..(row + 1) * d], &q_v[row * d + rot_d..(row + 1) * d]);
    }
    assert!(krs.iter().all(|v| v.is_finite()));

    // 3. Causal Conv1d + SiLU: full prefill(S=6) == 6 sequential step(S=1) calls (exact state!)
    let (cb, cc, cs, ck) = (2usize, 16, 6, 4);
    let cx = pseudo_vec(cb * cc * cs, 6);
    let cw = pseudo_vec(cc * ck, 7);
    let cxt = DenseTensor::from_f32_slice(&ctx, &[cb as i64, cc as i64, cs as i64], &cx).unwrap();
    let cwt = DenseTensor::from_f32_slice(&ctx, &[cc as i64, ck as i64], &cw).unwrap();
    let mut st_full = DenseTensor::zeros(&ctx, &[cb as i64, cc as i64, (ck - 1) as i64], ScalarDType::F32).unwrap();
    let y_full = qwen35_causal_conv1d_silu(&ctx, &cxt, &cwt, &mut st_full).unwrap();

    let mut st_step = DenseTensor::zeros(&ctx, &[cb as i64, cc as i64, (ck - 1) as i64], ScalarDType::F32).unwrap();
    let mut max_conv_diff = 0.0f32;
    let yf = y_full.as_host_f32().unwrap();
    for t in 0..cs {
        let mut x_t = vec![0.0f32; cb * cc];
        for bc in 0..(cb * cc) {
            x_t[bc] = cx[bc * cs + t];
        }
        let xt1 = DenseTensor::from_f32_slice(&ctx, &[cb as i64, cc as i64, 1], &x_t).unwrap();
        let yt1 = qwen35_causal_conv1d_silu(&ctx, &xt1, &cwt, &mut st_step).unwrap();
        let ys = yt1.as_host_f32().unwrap();
        for bc in 0..(cb * cc) {
            max_conv_diff = max_conv_diff.max((ys[bc] - yf[bc * cs + t]).abs());
        }
    }
    assert!(max_conv_diff < 1e-6, "causal_conv1d prefill vs step diff={max_conv_diff}");

    // 4. Qwen3.5 Gated DeltaNet: full prefill(S=6) == 6 sequential step(S=1) calls!
    let (db, ds, hk, hv, dk, dv) = (2usize, 6, 4, 8, 32, 32);
    let q_dn = pseudo_vec(db * ds * hk * dk, 10);
    let k_dn = pseudo_vec(db * ds * hk * dk, 11);
    let v_dn = pseudo_vec(db * ds * hv * dv, 12);
    let a_dn = pseudo_vec(db * ds * hv, 13);
    let b_dn = pseudo_vec(db * ds * hv, 14);
    let alog_dn = vec![-1.0f32; hv];
    let dtb_dn = vec![0.5f32; hv];

    let qdt = DenseTensor::from_f32_slice(&ctx, &[db as i64, ds as i64, hk as i64, dk as i64], &q_dn).unwrap();
    let kdt = DenseTensor::from_f32_slice(&ctx, &[db as i64, ds as i64, hk as i64, dk as i64], &k_dn).unwrap();
    let vdt = DenseTensor::from_f32_slice(&ctx, &[db as i64, ds as i64, hv as i64, dv as i64], &v_dn).unwrap();
    let adt = DenseTensor::from_f32_slice(&ctx, &[db as i64, ds as i64, hv as i64], &a_dn).unwrap();
    let bdt = DenseTensor::from_f32_slice(&ctx, &[db as i64, ds as i64, hv as i64], &b_dn).unwrap();
    let alogt = DenseTensor::from_f32_slice(&ctx, &[hv as i64], &alog_dn).unwrap();
    let dtbt = DenseTensor::from_f32_slice(&ctx, &[hv as i64], &dtb_dn).unwrap();

    let mut s_full = DenseTensor::zeros(&ctx, &[db as i64, hv as i64, dk as i64, dv as i64], ScalarDType::F32).unwrap();
    let o_full = qwen35_gated_deltanet_recurrence(&ctx, &qdt, &kdt, &vdt, &adt, &bdt, &alogt, &dtbt, &mut s_full).unwrap();

    let mut s_step = DenseTensor::zeros(&ctx, &[db as i64, hv as i64, dk as i64, dv as i64], ScalarDType::F32).unwrap();
    let mut max_dn_diff = 0.0f32;
    let of = o_full.as_host_f32().unwrap();
    for t in 0..ds {
        let mut qt_s = Vec::with_capacity(db * hk * dk);
        let mut kt_s = Vec::with_capacity(db * hk * dk);
        let mut vt_s = Vec::with_capacity(db * hv * dv);
        let mut at_s = Vec::with_capacity(db * hv);
        let mut bt_s = Vec::with_capacity(db * hv);
        for bi in 0..db {
            let qko = (bi * ds + t) * hk * dk;
            qt_s.extend_from_slice(&q_dn[qko..qko + hk * dk]);
            kt_s.extend_from_slice(&k_dn[qko..qko + hk * dk]);
            let vo = (bi * ds + t) * hv * dv;
            vt_s.extend_from_slice(&v_dn[vo..vo + hv * dv]);
            let abo = (bi * ds + t) * hv;
            at_s.extend_from_slice(&a_dn[abo..abo + hv]);
            bt_s.extend_from_slice(&b_dn[abo..abo + hv]);
        }
        let q1 = DenseTensor::from_f32_slice(&ctx, &[db as i64, 1, hk as i64, dk as i64], &qt_s).unwrap();
        let k1 = DenseTensor::from_f32_slice(&ctx, &[db as i64, 1, hk as i64, dk as i64], &kt_s).unwrap();
        let v1 = DenseTensor::from_f32_slice(&ctx, &[db as i64, 1, hv as i64, dv as i64], &vt_s).unwrap();
        let a1 = DenseTensor::from_f32_slice(&ctx, &[db as i64, 1, hv as i64], &at_s).unwrap();
        let b1 = DenseTensor::from_f32_slice(&ctx, &[db as i64, 1, hv as i64], &bt_s).unwrap();
        let o1 = qwen35_gated_deltanet_recurrence(&ctx, &q1, &k1, &v1, &a1, &b1, &alogt, &dtbt, &mut s_step).unwrap();
        let os1 = o1.as_host_f32().unwrap();
        for bi in 0..db {
            let fo = (bi * ds + t) * hv * dv;
            let so = bi * hv * dv;
            for i in 0..(hv * dv) {
                max_dn_diff = max_dn_diff.max((os1[so + i] - of[fo + i]).abs());
            }
        }
    }
    let state_diff = s_full
        .as_host_f32()
        .unwrap()
        .iter()
        .zip(s_step.as_host_f32().unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_dn_diff < 1e-6 && state_diff < 1e-6, "DeltaNet prefill vs step diff out={max_dn_diff}, state={state_diff}");
}
