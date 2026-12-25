//! Layer 1 CPU verification tests for decoupled TurboQuant codec, FlashAttention,
//! PagedAttention Split-K, Attention Sink (StreamingLLM), PagedAttentionSink,
//! and model-agnostic hybrid sequence primitives (`hybrid_ops`).

use synop_compute::kernels::turboquant_cpu::{rotate_forward, rotate_inverse};
use synop_compute::{
    attention_sink_decode, causal_conv1d_silu, embedding_gather_f32, flash_attn_varlen,
    gated_deltanet_recurrence, i32_tensor_from_slice, paged_attention_splitk, paged_kv_scatter,
    partial_mrope, rmsnorm_gated, rmsnorm_zero_centered, turboquant_dequantize_kv,
    turboquant_dequantize_slots, turboquant_flash_attention, turboquant_paged_attention_splitk,
    turboquant_paged_kv_scatter, turboquant_quantize_kv, turboquant_sink_attention,
    ComputeContext, DenseTensor, KvCacheStorageMode, PagedAttentionParams, TurboQuantConfig,
    TurboQuantPagedKvBuffers, VarlenFlashAttnParams,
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
fn test_wht_orthogonality_and_standalone_codec() {
    let ctx = ComputeContext::cpu(4).unwrap();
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

    // Standalone layout-agnostic quantize/dequantize roundtrip
    let n = 16usize;
    let h_kv = 4usize;
    let kd = pseudo_vec(n * h_kv * d, 303);
    let vd = pseudo_vec(n * h_kv * d, 404);
    let kt = DenseTensor::from_f32_slice(&ctx, &[n as i64, h_kv as i64, d as i64], &kd).unwrap();
    let vt = DenseTensor::from_f32_slice(&ctx, &[n as i64, h_kv as i64, d as i64], &vd).unwrap();
    let cfg = TurboQuantConfig::balanced_3bit_qjl(0);
    let (k_tq, v_tq) = turboquant_quantize_kv(&ctx, &kt, &vt, &cfg).unwrap();
    assert!(k_tq.total_bytes() > 0 && v_tq.total_bytes() > 0);
    let (kr, vr) = turboquant_dequantize_kv(&ctx, &k_tq, &v_tq, &cfg).unwrap();
    assert!(cosine_sim(&kd, kr.as_host_f32().unwrap()) > 0.96);
    assert!(cosine_sim(&vd, vr.as_host_f32().unwrap()) > 0.96);
}

#[test]
fn test_turboquant_flash_and_sink_decoupled() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (b, s_q, s_kv, h_q, h_kv, head_dim) = (1usize, 6usize, 48usize, 16usize, 4usize, 256usize);
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let q_v = pseudo_vec(b * s_q * h_q * head_dim, 55);
    let k_v = pseudo_vec(b * s_kv * h_kv * head_dim, 66);
    let v_v = pseudo_vec(b * s_kv * h_kv * head_dim, 77);

    let q_4d = DenseTensor::from_f32_slice(&ctx, &[b as i64, s_q as i64, h_q as i64, head_dim as i64], &q_v).unwrap();
    let k_3d = DenseTensor::from_f32_slice(&ctx, &[(b * s_kv) as i64, h_kv as i64, head_dim as i64], &k_v).unwrap();
    let v_3d = DenseTensor::from_f32_slice(&ctx, &[(b * s_kv) as i64, h_kv as i64, head_dim as i64], &v_v).unwrap();

    // 1. Causal FlashAttention vs TurboQuant FlashAttention
    let q_3d = q_4d.reshape(&[s_q as i64, h_q as i64, head_dim as i64]).unwrap();
    let cu_q = i32_tensor_from_slice(&ctx, &[2], &[0, s_q as i32]).unwrap();
    let cu_k = i32_tensor_from_slice(&ctx, &[2], &[0, s_kv as i32]).unwrap();
    let vp_c = VarlenFlashAttnParams::causal(head_dim);
    let (ref_flash, _) = flash_attn_varlen(&ctx, &q_3d, &k_3d, &v_3d, &cu_q, &cu_k, &vp_c).unwrap();
    let cfg = TurboQuantConfig::balanced_3bit_qjl(1);
    let (k_tq, v_tq) = turboquant_quantize_kv(&ctx, &k_3d, &v_3d, &cfg).unwrap();
    let (tq_flash, _) = turboquant_flash_attention(&ctx, &q_4d, &k_tq, &v_tq, true, scale, &cfg).unwrap();
    let cos_flash = cosine_sim(ref_flash.as_host_f32().unwrap(), tq_flash.as_host_f32().unwrap());
    println!("  [Decoupled TurboQuant FlashAttn causal] cos={cos_flash:.5}");
    assert!(cos_flash > 0.96, "turboquant_flash_attention cos={cos_flash}");

    // 2. Attention Sink (4 FP32 sinks + 16 trailing window tokens) — exact F32 vs FP32-Sink + TQ3-Window
    let sink_n = 4usize;
    let win_n = 16usize;
    let s_off = sink_n * h_kv * head_dim;
    let w_start = (s_kv - win_n) * h_kv * head_dim;
    let k_sink = DenseTensor::from_f32_slice(&ctx, &[sink_n as i64, h_kv as i64, head_dim as i64], &k_v[..s_off]).unwrap();
    let v_sink = DenseTensor::from_f32_slice(&ctx, &[sink_n as i64, h_kv as i64, head_dim as i64], &v_v[..s_off]).unwrap();
    let k_win = DenseTensor::from_f32_slice(&ctx, &[win_n as i64, h_kv as i64, head_dim as i64], &k_v[w_start..]).unwrap();
    let v_win = DenseTensor::from_f32_slice(&ctx, &[win_n as i64, h_kv as i64, head_dim as i64], &v_v[w_start..]).unwrap();
    let q_dec = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, head_dim as i64], &q_v[..h_q * head_dim]).unwrap();

    let (ref_sink, _) = attention_sink_decode(&ctx, &q_dec, &k_sink, &v_sink, &k_win, &v_win, scale).unwrap();
    let (kw_tq, vw_tq) = turboquant_quantize_kv(&ctx, &k_win, &v_win, &cfg).unwrap();
    let (tq_sink, _) = turboquant_sink_attention(&ctx, &q_dec, &k_sink, &v_sink, &kw_tq, &vw_tq, scale, &cfg).unwrap();
    let cos_sink = cosine_sim(ref_sink.as_host_f32().unwrap(), tq_sink.as_host_f32().unwrap());
    println!("  [Decoupled Sink(4 FP32) + TQ3-Win(16)] cos={cos_sink:.5}");
    assert!(cos_sink > 0.96, "turboquant_sink_attention cos={cos_sink}");

    // 3. PagedAttentionSink must match exact attention_sink_decode!
    let block_size = 8usize;
    let num_blocks = 8usize;
    let bt_vec: Vec<i32> = vec![5, 2, 7, 0, 4, 1];
    let slots: Vec<i32> = (0..s_kv)
        .map(|t| bt_vec[t / block_size] * (block_size as i32) + (t % block_size) as i32)
        .collect();
    let sm_t = i32_tensor_from_slice(&ctx, &[s_kv as i64], &slots).unwrap();
    let bt_t = i32_tensor_from_slice(&ctx, &[1, 6], &bt_vec).unwrap();
    let cl_t = i32_tensor_from_slice(&ctx, &[1], &[s_kv as i32]).unwrap();
    let mut k_p = DenseTensor::zeros(&ctx, &[num_blocks as i64, block_size as i64, h_kv as i64, head_dim as i64], ScalarDType::F32).unwrap();
    let mut v_p = DenseTensor::zeros(&ctx, &[num_blocks as i64, block_size as i64, h_kv as i64, head_dim as i64], ScalarDType::F32).unwrap();
    paged_kv_scatter(&ctx, &k_3d, &v_3d, &sm_t, &mut k_p, &mut v_p, None, None, KvCacheStorageMode::F32).unwrap();
    let mut p_sink = PagedAttentionParams::default_for_head_dim(head_dim);
    p_sink.num_splits = 4;
    p_sink.sliding_window = Some(win_n);
    p_sink.num_sink_tokens = sink_n;
    let (paged_sink_f32, _) = paged_attention_splitk(&ctx, &q_dec, &k_p, &v_p, None, None, &bt_t, &cl_t, &p_sink).unwrap();
    let max_diff = ref_sink
        .as_host_f32()
        .unwrap()
        .iter()
        .zip(paged_sink_f32.as_host_f32().unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("  [PagedAttentionSink F32 vs attention_sink_decode] max_diff={max_diff:.3e}");
    assert!(max_diff < 1e-5, "PagedAttentionSink F32 mismatch: {max_diff}");
}

#[test]
fn test_turboquant_paged_attention_2_3_4bit_and_qjl_accuracy() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (b, h_q, h_kv, head_dim) = (2usize, 16usize, 4usize, 256usize);
    let block_size = 16usize;
    let num_blocks = 12usize;
    let ctx_lens = [48i32, 37i32];
    let total_toks: usize = ctx_lens.iter().map(|&c| c as usize).sum();

    let q_data = pseudo_vec(b * h_q * head_dim, 11);
    let k_data = pseudo_vec(total_toks * h_kv * head_dim, 22);
    let v_data = pseudo_vec(total_toks * h_kv * head_dim, 33);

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
            &ctx, &k_t, &v_t, &sm_t,
            &mut bufs.k_packed, &mut bufs.v_packed, &mut bufs.k_norms, &mut bufs.v_norms,
            bufs.k_qjl_signs.as_mut(), bufs.k_qjl_gammas.as_mut(), &cfg,
        ).unwrap();
        let (out_tq, _) = turboquant_paged_attention_splitk(
            &ctx, &q_t,
            &bufs.k_packed, &bufs.v_packed, &bufs.k_norms, &bufs.v_norms,
            bufs.k_qjl_signs.as_ref(), bufs.k_qjl_gammas.as_ref(),
            &bt_t, &cl_t, &params, &cfg,
        ).unwrap();
        let cos = cosine_sim(ref_slice, out_tq.as_host_f32().unwrap());
        let ratio = cfg.compression_ratio_vs_bf16(head_dim);
        println!("  [TurboQuant {label:<9}] cosine_sim={cos:.5} | compression_vs_bf16={ratio:.2}x | bytes={}", bufs.total_bytes());
        assert!(cos >= min_cos, "[{label}] cosine_sim={cos} < {min_cos}");

        let (kd, vd) = turboquant_dequantize_slots(
            &ctx, &sm_t, &bufs.k_packed, &bufs.v_packed, &bufs.k_norms, &bufs.v_norms, head_dim, &cfg,
        ).unwrap();
        assert!(cosine_sim(&k_data, kd.as_host_f32().unwrap()) > 0.93);
        assert!(cosine_sim(&v_data, vd.as_host_f32().unwrap()) > 0.93);
    }
}

#[test]
fn test_hybrid_ops_prefill_vs_step_equivalence() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let x_d = pseudo_vec(2 * 64, 1);
    let w_d = pseudo_vec(64, 2);
    let g_d = pseudo_vec(2 * 64, 3);
    let xt = DenseTensor::from_f32_slice(&ctx, &[2, 64], &x_d).unwrap();
    let wt = DenseTensor::from_f32_slice(&ctx, &[64], &w_d).unwrap();
    let gt = DenseTensor::from_f32_slice(&ctx, &[2, 64], &g_d).unwrap();
    let y_zc = rmsnorm_zero_centered(&ctx, &xt, &wt, 1e-6).unwrap();
    let y_gt = rmsnorm_gated(&ctx, &xt, &gt, &wt, 1e-6).unwrap();
    assert!(y_zc.as_host_f32().unwrap().iter().all(|v| v.is_finite()));
    assert!(y_gt.as_host_f32().unwrap().iter().all(|v| v.is_finite()));

    let (b, h_q, h_kv, s, d, rot_d) = (2usize, 4, 2, 5, 256, 64);
    let q_v = pseudo_vec(b * h_q * s * d, 4);
    let k_v = pseudo_vec(b * h_kv * s * d, 5);
    let qt = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_q as i64, s as i64, d as i64], &q_v).unwrap();
    let kt = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_kv as i64, s as i64, d as i64], &k_v).unwrap();
    let pos_v: Vec<i32> = (0..(3 * b * s)).map(|i| (i % s) as i32).collect();
    let pos_t = i32_tensor_from_slice(&ctx, &[3, b as i64, s as i64], &pos_v).unwrap();
    let (qr, kr) = partial_mrope(&ctx, &qt, &kt, &pos_t, rot_d, 10_000_000.0, [11, 11, 10]).unwrap();
    let qrs = qr.as_host_f32().unwrap();
    for row in 0..(b * h_q * s) {
        assert_eq!(&qrs[row * d + rot_d..(row + 1) * d], &q_v[row * d + rot_d..(row + 1) * d]);
    }
    assert!(kr.as_host_f32().unwrap().iter().all(|v| v.is_finite()));

    let (cb, cc, cs, ck) = (2usize, 16, 6, 4);
    let cx = pseudo_vec(cb * cc * cs, 6);
    let cw = pseudo_vec(cc * ck, 7);
    let cxt = DenseTensor::from_f32_slice(&ctx, &[cb as i64, cc as i64, cs as i64], &cx).unwrap();
    let cwt = DenseTensor::from_f32_slice(&ctx, &[cc as i64, ck as i64], &cw).unwrap();
    let mut st_full = DenseTensor::zeros(&ctx, &[cb as i64, cc as i64, (ck - 1) as i64], ScalarDType::F32).unwrap();
    let y_full = causal_conv1d_silu(&ctx, &cxt, &cwt, &mut st_full).unwrap();
    let mut st_step = DenseTensor::zeros(&ctx, &[cb as i64, cc as i64, (ck - 1) as i64], ScalarDType::F32).unwrap();
    let yf = y_full.as_host_f32().unwrap();
    for t in 0..cs {
        let x_t: Vec<f32> = (0..(cb * cc)).map(|bc| cx[bc * cs + t]).collect();
        let xt1 = DenseTensor::from_f32_slice(&ctx, &[cb as i64, cc as i64, 1], &x_t).unwrap();
        let yt1 = causal_conv1d_silu(&ctx, &xt1, &cwt, &mut st_step).unwrap();
        for bc in 0..(cb * cc) {
            assert!((yt1.as_host_f32().unwrap()[bc] - yf[bc * cs + t]).abs() < 1e-6);
        }
    }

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
    let o_full = gated_deltanet_recurrence(&ctx, &qdt, &kdt, &vdt, &adt, &bdt, &alogt, &dtbt, &mut s_full).unwrap();
    let mut s_step = DenseTensor::zeros(&ctx, &[db as i64, hv as i64, dk as i64, dv as i64], ScalarDType::F32).unwrap();
    let of = o_full.as_host_f32().unwrap();
    for t in 0..ds {
        let mut qt_s = Vec::new();
        let mut kt_s = Vec::new();
        let mut vt_s = Vec::new();
        let mut at_s = Vec::new();
        let mut bt_s = Vec::new();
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
        let o1 = gated_deltanet_recurrence(&ctx, &q1, &k1, &v1, &a1, &b1, &alogt, &dtbt, &mut s_step).unwrap();
        let os1 = o1.as_host_f32().unwrap();
        for bi in 0..db {
            let fo = (bi * ds + t) * hv * dv;
            let so = bi * hv * dv;
            for i in 0..(hv * dv) {
                assert!((os1[so + i] - of[fo + i]).abs() < 1e-6);
            }
        }
    }

    // Embedding gather (BF16 table -> F32 row without full-table cast)
    let tbl_f32 = pseudo_vec(8 * 16, 99);
    let tbl = DenseTensor::from_f32_slice(&ctx, &[8, 16], &tbl_f32).unwrap().cast(&ctx, ScalarDType::BF16).unwrap();
    let ids = DenseTensor::from_u32_slice(&ctx, &[3], &[1, 5, 3]).unwrap();
    let emb = embedding_gather_f32(&ctx, &tbl, &ids).unwrap();
    assert_eq!(&emb.dims()[..2], &[3, 16]);
    assert!(emb.as_host_f32().unwrap().iter().all(|v| v.is_finite()));
}
