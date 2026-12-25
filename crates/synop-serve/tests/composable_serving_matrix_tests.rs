//! Layer 5 Model-Agnostic Composable Serving Matrix Tests (`AttentionExecutionMode × KvCompressionCodec`).

use synop_compute::{ComputeContext, DenseTensor};
use synop_serve::{
    AttentionExecutionMode, ComposableKvCache, KvCompressionCodec, LayerKvConfig,
    MlaLatentKvCache, RecurrentStatePool, ServingComboSpec,
};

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

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[test]
fn composable_matrix_flash_paged_sink_paged_sink_all_codecs() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (h_q, h_kv, head_dim) = (8usize, 2usize, 64usize);
    let pre_s = 24usize;
    let dec_steps = 8usize;

    let qp = DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, h_q as i64, head_dim as i64], &pseudo_vec(pre_s * h_q * head_dim, 1)).unwrap();
    let kp = DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, h_kv as i64, head_dim as i64], &pseudo_vec(pre_s * h_kv * head_dim, 2)).unwrap();
    let vp = DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, h_kv as i64, head_dim as i64], &pseudo_vec(pre_s * h_kv * head_dim, 3)).unwrap();
    let qd = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, head_dim as i64], &pseudo_vec(h_q * head_dim, 4)).unwrap();
    let kd = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &pseudo_vec(h_kv * head_dim, 5)).unwrap();
    let vd = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &pseudo_vec(h_kv * head_dim, 6)).unwrap();

    // Reference: FlashAttention + F32
    let mut ref_cache = ComposableKvCache::new(
        &ctx,
        ServingComboSpec::new(AttentionExecutionMode::FlashAttention, KvCompressionCodec::F32).unwrap(),
        1,
        h_kv,
        head_dim,
    )
    .unwrap();
    ref_cache.init_sequence(1);
    ref_cache.begin_append(1, pre_s).unwrap();
    let _ = ref_cache.prefill_layer(&ctx, 0, 1, &qp, &kp, &vp).unwrap();
    let mut ref_out = Vec::new();
    for _ in 0..dec_steps {
        ref_cache.begin_append(1, 1).unwrap();
        ref_out = ref_cache
            .decode_layer_batch(&ctx, 0, &[1], &qd, &kd, &vd)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
    }

    // All full-context combos (Flash × TQ*, Paged × F32/INT8/FP8/TQ*)
    let combos = [
        (AttentionExecutionMode::FlashAttention, KvCompressionCodec::TurboQuant3BitQjl, 0.94),
        (AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 32, num_splits: 2 }, KvCompressionCodec::F32, 0.99999),
        (AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 32, num_splits: 2 }, KvCompressionCodec::Int8PerToken, 0.999),
        (AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 32, num_splits: 2 }, KvCompressionCodec::Fp8E4M3PerToken, 0.995),
        (AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 32, num_splits: 2 }, KvCompressionCodec::TurboQuant2BitQjl, 0.88),
        (AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 32, num_splits: 2 }, KvCompressionCodec::TurboQuant3BitFast, 0.93),
        (AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 32, num_splits: 2 }, KvCompressionCodec::TurboQuant3BitQjl, 0.94),
        (AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 32, num_splits: 2 }, KvCompressionCodec::TurboQuant4BitQjl, 0.98),
    ];

    for (mode, codec, min_cos) in combos {
        let spec = ServingComboSpec::new(mode, codec).unwrap();
        let mut cache = ComposableKvCache::new(&ctx, spec, 1, h_kv, head_dim).unwrap();
        cache.init_sequence(1);
        cache.begin_append(1, pre_s).unwrap();
        let _ = cache.prefill_layer(&ctx, 0, 1, &qp, &kp, &vp).unwrap();
        let mut out = Vec::new();
        for _ in 0..dec_steps {
            cache.begin_append(1, 1).unwrap();
            out = cache.decode_layer_batch(&ctx, 0, &[1], &qd, &kd, &vd).unwrap().to_f32_vec(&ctx).unwrap();
        }
        let cos = cosine_sim(&ref_out, &out);
        let st = cache.memory_stats();
        println!(
            "  [{:18}] cos={cos:.5}, ratio_vs_bf16={:.2}x, active={}B",
            st.combo_label, st.kv_compression_ratio, st.kv_active_used_bytes
        );
        assert!(cos >= min_cos, "{} cos={cos} < {min_cos}", st.combo_label);
    }

    // AttentionSink & PagedAttentionSink bounded visibility equivalence
    let mut sink_f32 = ComposableKvCache::new(
        &ctx,
        ServingComboSpec::new(
            AttentionExecutionMode::AttentionSink { num_sink_tokens: 4, window_size: 8, fp32_sinks: true },
            KvCompressionCodec::F32,
        ).unwrap(),
        1, h_kv, head_dim,
    ).unwrap();
    let mut sink_tq3 = ComposableKvCache::new(
        &ctx,
        ServingComboSpec::new(
            AttentionExecutionMode::AttentionSink { num_sink_tokens: 4, window_size: 8, fp32_sinks: true },
            KvCompressionCodec::TurboQuant3BitQjl,
        ).unwrap(),
        1, h_kv, head_dim,
    ).unwrap();
    let mut paged_sink_f32 = ComposableKvCache::new(
        &ctx,
        ServingComboSpec::new(
            AttentionExecutionMode::PagedAttentionSink { block_size: 4, num_blocks: 32, num_splits: 2, num_sink_tokens: 4, window_size: 8 },
            KvCompressionCodec::F32,
        ).unwrap(),
        1, h_kv, head_dim,
    ).unwrap();

    sink_f32.init_sequence(1); sink_tq3.init_sequence(1); paged_sink_f32.init_sequence(1);
    sink_f32.begin_append(1, pre_s).unwrap(); sink_tq3.begin_append(1, pre_s).unwrap(); paged_sink_f32.begin_append(1, pre_s).unwrap();
    let _ = sink_f32.prefill_layer(&ctx, 0, 1, &qp, &kp, &vp).unwrap();
    let _ = sink_tq3.prefill_layer(&ctx, 0, 1, &qp, &kp, &vp).unwrap();
    let _ = paged_sink_f32.prefill_layer(&ctx, 0, 1, &qp, &kp, &vp).unwrap();

    let (mut o_sf, mut o_stq, mut o_psf) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..dec_steps {
        sink_f32.begin_append(1, 1).unwrap(); sink_tq3.begin_append(1, 1).unwrap(); paged_sink_f32.begin_append(1, 1).unwrap();
        o_sf = sink_f32.decode_layer_batch(&ctx, 0, &[1], &qd, &kd, &vd).unwrap().to_f32_vec(&ctx).unwrap();
        o_stq = sink_tq3.decode_layer_batch(&ctx, 0, &[1], &qd, &kd, &vd).unwrap().to_f32_vec(&ctx).unwrap();
        o_psf = paged_sink_f32.decode_layer_batch(&ctx, 0, &[1], &qd, &kd, &vd).unwrap().to_f32_vec(&ctx).unwrap();
    }
    let sink_vs_paged_sink = cosine_sim(&o_sf, &o_psf);
    let sink_f32_vs_tq3 = cosine_sim(&o_sf, &o_stq);
    println!("  [sink+f32 vs paged_sink+f32] cos={sink_vs_paged_sink:.7} | evictions={}", sink_f32.memory_stats().window_evictions);
    println!("  [sink+f32 vs sink(FP32)+tq3] cos={sink_f32_vs_tq3:.5} | sink_pinned={}", sink_tq3.memory_stats().sink_tokens_pinned);
    assert!(sink_vs_paged_sink > 0.999999);
    assert!(sink_f32_vs_tq3 > 0.94);
    assert!(sink_f32.memory_stats().window_evictions > 0);
    assert_eq!(sink_tq3.memory_stats().sink_tokens_pinned, 4);

    // Invalid combo validation check (`FlashAttention + INT8` must fail cleanly)
    assert!(ServingComboSpec::new(AttentionExecutionMode::FlashAttention, KvCompressionCodec::Int8PerToken).is_err());

    // RecurrentStatePool CoW snapshot/restore check
    let mut rpool = RecurrentStatePool::new(2, 16, 3, 4, 8, 8);
    rpool.init_sequence(&ctx, 7).unwrap();
    let snap = rpool.snapshot(&ctx, 7).unwrap();
    assert!(rpool.total_bytes() > 0);
    rpool.restore(7, snap).unwrap();
    rpool.free_sequence(7);
    assert_eq!(rpool.total_bytes(), 0);
}

#[test]
fn heterogeneous_layer_kv_config_softcap_nonpow2_and_mla_latent_cache() {
    let ctx = ComputeContext::cpu(4).unwrap();
    // Layer 0: non-power-of-two head_dim=96 + sliding_window=6 + softcap=30.0
    // Layer 1: asymmetric qk_head_dim=192, v_head_dim=128 + custom scale
    let layers = vec![
        LayerKvConfig {
            num_kv_heads: 2,
            qk_head_dim: 96,
            v_head_dim: 96,
            attn_scale: None,
            sliding_window: Some(6),
            logit_softcap: Some(30.0),
        },
        LayerKvConfig {
            num_kv_heads: 2,
            qk_head_dim: 192,
            v_head_dim: 128,
            attn_scale: Some(1.0 / (192.0f32).sqrt()),
            sliding_window: None,
            logit_softcap: Some(50.0),
        },
    ];
    let pre_s = 12usize;
    let h_q = 4usize;

    let q0 = DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, h_q as i64, 96], &pseudo_vec(pre_s * h_q * 96, 11)).unwrap();
    let k0 = DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, 2, 96], &pseudo_vec(pre_s * 2 * 96, 12)).unwrap();
    let v0 = DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, 2, 96], &pseudo_vec(pre_s * 2 * 96, 13)).unwrap();
    let q0d = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, 96], &pseudo_vec(h_q * 96, 14)).unwrap();
    let k0d = DenseTensor::from_f32_slice(&ctx, &[1, 2, 96], &pseudo_vec(2 * 96, 15)).unwrap();
    let v0d = DenseTensor::from_f32_slice(&ctx, &[1, 2, 96], &pseudo_vec(2 * 96, 16)).unwrap();

    let q1 = DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, h_q as i64, 192], &pseudo_vec(pre_s * h_q * 192, 21)).unwrap();
    let k1 = DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, 2, 192], &pseudo_vec(pre_s * 2 * 192, 22)).unwrap();
    let v1 = DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, 2, 128], &pseudo_vec(pre_s * 2 * 128, 23)).unwrap();
    let q1d = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, 192], &pseudo_vec(h_q * 192, 24)).unwrap();
    let k1d = DenseTensor::from_f32_slice(&ctx, &[1, 2, 192], &pseudo_vec(2 * 192, 25)).unwrap();
    let v1d = DenseTensor::from_f32_slice(&ctx, &[1, 2, 128], &pseudo_vec(2 * 128, 26)).unwrap();

    let mut c_flash = ComposableKvCache::new_with_layer_configs(
        &ctx,
        ServingComboSpec::new(AttentionExecutionMode::FlashAttention, KvCompressionCodec::F32).unwrap(),
        &layers,
    ).unwrap();
    let mut c_paged_tq = ComposableKvCache::new_with_layer_configs(
        &ctx,
        ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 32, num_splits: 2 },
            KvCompressionCodec::TurboQuant3BitQjl,
        ).unwrap(),
        &layers,
    ).unwrap();
    let mut c_flash_tq = ComposableKvCache::new_with_layer_configs(
        &ctx,
        ServingComboSpec::new(AttentionExecutionMode::FlashAttention, KvCompressionCodec::TurboQuant3BitQjl).unwrap(),
        &layers,
    ).unwrap();

    for c in [&mut c_flash, &mut c_paged_tq, &mut c_flash_tq] {
        c.init_sequence(1);
        c.begin_append(1, pre_s).unwrap();
    }
    let p0_ref = c_flash.prefill_layer(&ctx, 0, 1, &q0, &k0, &v0).unwrap();
    let p1_ref = c_flash.prefill_layer(&ctx, 1, 1, &q1, &k1, &v1).unwrap();
    let p0_ftq = c_flash_tq.prefill_layer(&ctx, 0, 1, &q0, &k0, &v0).unwrap();
    let p1_ftq = c_flash_tq.prefill_layer(&ctx, 1, 1, &q1, &k1, &v1).unwrap();
    let _ = c_paged_tq.prefill_layer(&ctx, 0, 1, &q0, &k0, &v0).unwrap();
    let _ = c_paged_tq.prefill_layer(&ctx, 1, 1, &q1, &k1, &v1).unwrap();

    assert_eq!(&p0_ref.dims()[..3], &[pre_s, h_q, 96]);
    assert_eq!(&p1_ref.dims()[..3], &[pre_s, h_q, 128]);
    assert!(cosine_sim(&p0_ref.to_f32_vec(&ctx).unwrap(), &p0_ftq.to_f32_vec(&ctx).unwrap()) > 0.90);
    assert!(cosine_sim(&p1_ref.to_f32_vec(&ctx).unwrap(), &p1_ftq.to_f32_vec(&ctx).unwrap()) > 0.90);

    for c in [&mut c_flash, &mut c_paged_tq, &mut c_flash_tq] {
        c.begin_append(1, 1).unwrap();
    }
    let d0_ref = c_flash.decode_layer_batch(&ctx, 0, &[1], &q0d, &k0d, &v0d).unwrap().to_f32_vec(&ctx).unwrap();
    let d1_ref = c_flash.decode_layer_batch(&ctx, 1, &[1], &q1d, &k1d, &v1d).unwrap().to_f32_vec(&ctx).unwrap();
    let d0_ptq = c_paged_tq.decode_layer_batch(&ctx, 0, &[1], &q0d, &k0d, &v0d).unwrap().to_f32_vec(&ctx).unwrap();
    let d1_ptq = c_paged_tq.decode_layer_batch(&ctx, 1, &[1], &q1d, &k1d, &v1d).unwrap().to_f32_vec(&ctx).unwrap();
    let d0_ftq = c_flash_tq.decode_layer_batch(&ctx, 0, &[1], &q0d, &k0d, &v0d).unwrap().to_f32_vec(&ctx).unwrap();
    assert_eq!(d0_ref.len(), h_q * 96);
    assert_eq!(d1_ref.len(), h_q * 128);
    let cos0 = cosine_sim(&d0_ref, &d0_ptq);
    let cos1 = cosine_sim(&d1_ref, &d1_ptq);
    let cos0f = cosine_sim(&d0_ref, &d0_ftq);
    println!("  [hetero non-pow2 sw+softcap] layer0 paged_tq={cos0:.5} flash_tq={cos0f:.5} | layer1 asym={cos1:.5}");
    assert!(cos0 > 0.90 && cos1 > 0.90 && cos0f > 0.90);

    // MlaLatentKvCache parity: Fused F32 vs Split F32 vs TurboQuant Latent
    let (r, d_pe, seq_len) = (32usize, 16usize, 10usize);
    let c_kv_pre = DenseTensor::from_f32_slice(&ctx, &[seq_len as i64, r as i64], &pseudo_vec(seq_len * r, 31)).unwrap();
    let k_pe_pre = DenseTensor::from_f32_slice(&ctx, &[seq_len as i64, d_pe as i64], &pseudo_vec(seq_len * d_pe, 32)).unwrap();
    let q_abs = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, r as i64], &pseudo_vec(h_q * r, 33)).unwrap();
    let q_pe = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, d_pe as i64], &pseudo_vec(h_q * d_pe, 34)).unwrap();
    let scale = 1.0f32 / ((r + d_pe) as f32).sqrt();

    let mut mla_f32 = MlaLatentKvCache::new(&ctx, 1, r, d_pe, 4, 16, KvCompressionCodec::F32).unwrap();
    let mut mla_tq = MlaLatentKvCache::new(&ctx, 1, r, d_pe, 4, 16, KvCompressionCodec::TurboQuant3BitQjl).unwrap();
    mla_f32.init_sequence(1);
    mla_tq.init_sequence(1);
    mla_f32.begin_append(1, seq_len).unwrap();
    mla_tq.begin_append(1, seq_len).unwrap();
    mla_f32.scatter_layer(&ctx, 0, 1, &c_kv_pre, Some(&k_pe_pre)).unwrap();
    mla_tq.scatter_layer(&ctx, 0, 1, &c_kv_pre, Some(&k_pe_pre)).unwrap();

    let o_f32 = mla_f32.attend_absorbed_decode(&ctx, 0, &[1], &q_abs, Some(&q_pe), scale).unwrap().to_f32_vec(&ctx).unwrap();
    let o_tq = mla_tq.attend_absorbed_decode(&ctx, 0, &[1], &q_abs, Some(&q_pe), scale).unwrap().to_f32_vec(&ctx).unwrap();
    let c_v = c_kv_pre.to_f32_vec(&ctx).unwrap();
    let p_v = k_pe_pre.to_f32_vec(&ctx).unwrap();
    let qa_v = q_abs.to_f32_vec(&ctx).unwrap();
    let qp_v = q_pe.to_f32_vec(&ctx).unwrap();
    let o_tq_chk = mla_tq.attend_absorbed_decode(&ctx, 0, &[1], &q_abs, Some(&q_pe), scale).unwrap();
    let _ = o_tq_chk;
    let mut ref_out = vec![0.0f32; h_q * r];
    for hi in 0..h_q {
        let mut sc = vec![0.0f32; seq_len];
        let mut mx = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let mut dot = 0.0f32;
            for d in 0..r { dot += qa_v[hi * r + d] * c_v[t * r + d]; }
            for d in 0..d_pe { dot += qp_v[hi * d_pe + d] * p_v[t * d_pe + d]; }
            sc[t] = dot * scale;
            mx = mx.max(sc[t]);
        }
        let mut sm = 0.0f32;
        for v in &mut sc { *v = (*v - mx).exp(); sm += *v; }
        for d in 0..r {
            let mut acc = 0.0f32;
            for t in 0..seq_len { acc += (sc[t] / sm) * c_v[t * r + d]; }
            ref_out[hi * r + d] = acc;
        }
    }
    let mla_exact_cos = cosine_sim(&ref_out, &o_f32);
    let mla_tq_cos = cosine_sim(&ref_out, &o_tq);
    println!("  [MlaLatentKvCache] f32_vs_ref={mla_exact_cos:.7} | tq3_vs_ref={mla_tq_cos:.5}");
    assert!(mla_exact_cos > 0.999999);
    assert!(mla_tq_cos > 0.90);
}
