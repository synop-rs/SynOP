//! Layer 5 Model-Agnostic Composable Serving Matrix Tests (`AttentionExecutionMode × KvCompressionCodec`).

use synop_compute::{ComputeContext, DenseTensor};
use synop_serve::{
    AttentionExecutionMode, ComposableKvCache, DuoHeadProfile, FastKvTspConfig,
    KvCompressionCodec, KvPruningPolicy, KvScorePoolMode, LayerKvConfig, MlaLatentKvCache,
    RecurrentStatePool, ServingComboSpec, SnapKvConfig,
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

#[test]
fn paged_attention_sink_physical_eviction_o1_blocks_and_bit_exact_logits() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (h_q, h_kv, head_dim) = (8usize, 2usize, 32usize);

    // Case A: Aligned sink/window (sink=4, win=8, blk=4) over 40 prefill + 64 decode = 104 tokens
    // Evicted pool only has 6 physical blocks (24-token ceiling << 104 tokens)!
    let pre_s = 40usize;
    let dec_steps = 64usize;
    let qp = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_s as i64, h_q as i64, head_dim as i64],
        &pseudo_vec(pre_s * h_q * head_dim, 101),
    )
    .unwrap();
    let kp = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_s as i64, h_kv as i64, head_dim as i64],
        &pseudo_vec(pre_s * h_kv * head_dim, 102),
    )
    .unwrap();
    let vp = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_s as i64, h_kv as i64, head_dim as i64],
        &pseudo_vec(pre_s * h_kv * head_dim, 103),
    )
    .unwrap();

    let mut ev_cache = ComposableKvCache::new(
        &ctx,
        ServingComboSpec::new(
            AttentionExecutionMode::PagedAttentionSink {
                block_size: 4,
                num_blocks: 6,
                num_splits: 2,
                num_sink_tokens: 4,
                window_size: 8,
            },
            KvCompressionCodec::F32,
        )
        .unwrap(),
        1,
        h_kv,
        head_dim,
    )
    .unwrap();
    assert!(ev_cache.physical_evict);

    let mut noev_cache = ComposableKvCache::new(
        &ctx,
        ServingComboSpec::new(
            AttentionExecutionMode::PagedAttentionSink {
                block_size: 4,
                num_blocks: 32,
                num_splits: 2,
                num_sink_tokens: 4,
                window_size: 8,
            },
            KvCompressionCodec::F32,
        )
        .unwrap(),
        1,
        h_kv,
        head_dim,
    )
    .unwrap();
    noev_cache.set_physical_evict(false);

    ev_cache.init_sequence(1);
    noev_cache.init_sequence(1);
    ev_cache.begin_append(1, pre_s).unwrap();
    noev_cache.begin_append(1, pre_s).unwrap();

    let pre_ev = ev_cache
        .prefill_layer(&ctx, 0, 1, &qp, &kp, &vp)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let pre_noev = noev_cache
        .prefill_layer(&ctx, 0, 1, &qp, &kp, &vp)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert_eq!(pre_ev.len(), pre_noev.len());
    for (a, b) in pre_ev.iter().zip(pre_noev.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "prefill output must be bit-exact");
    }
    // Prefill compacted 40 -> 12 tokens = 3 blocks!
    assert_eq!(ev_cache.kv_seq_len(1), 12);
    assert_eq!(ev_cache.layer_used_blocks(0), 3);
    assert_eq!(noev_cache.layer_used_blocks(0), 10);

    for step in 0..dec_steps {
        let seed_base = 200 + (step as u64) * 10;
        let qd = DenseTensor::from_f32_slice(
            &ctx,
            &[1, h_q as i64, head_dim as i64],
            &pseudo_vec(h_q * head_dim, seed_base),
        )
        .unwrap();
        let kd = DenseTensor::from_f32_slice(
            &ctx,
            &[1, h_kv as i64, head_dim as i64],
            &pseudo_vec(h_kv * head_dim, seed_base + 1),
        )
        .unwrap();
        let vd = DenseTensor::from_f32_slice(
            &ctx,
            &[1, h_kv as i64, head_dim as i64],
            &pseudo_vec(h_kv * head_dim, seed_base + 2),
        )
        .unwrap();

        ev_cache.begin_append(1, 1).unwrap();
        noev_cache.begin_append(1, 1).unwrap();
        let out_ev = ev_cache
            .decode_layer_batch(&ctx, 0, &[1], &qd, &kd, &vd)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let out_noev = noev_cache
            .decode_layer_batch(&ctx, 0, &[1], &qd, &kd, &vd)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();

        for (idx, (a, b)) in out_ev.iter().zip(out_noev.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "decode step {step} elem {idx} diverged: {a} vs {b}"
            );
        }
        let st = ev_cache.memory_stats();
        assert_eq!(st.used_blocks + st.free_blocks, 6);
        // Bounded O(sink + window): sink_blocks(1) + win_blocks(2) + 1 partial = max 4 blocks
        assert!(
            st.used_blocks <= 4,
            "step {step}: used_blocks={} exceeded O(sink+window) bound 4",
            st.used_blocks
        );
    }

    let st_ev = ev_cache.memory_stats();
    let st_noev = noev_cache.memory_stats();
    println!(
        "  [PagedAttentionSink phys_evict] seen={} used_blocks={}/{} (noev={}) evictions={} sink_pinned={}",
        st_ev.total_seen_tokens,
        st_ev.used_blocks,
        st_ev.used_blocks + st_ev.free_blocks,
        st_noev.used_blocks,
        st_ev.window_evictions,
        st_ev.sink_tokens_pinned,
    );
    assert_eq!(st_ev.total_seen_tokens, pre_s + dec_steps);
    assert_eq!(st_ev.sink_tokens_pinned, 4);
    assert!(st_ev.window_evictions >= (pre_s - 12) + (dec_steps - 4));
    assert!(st_ev.kv_active_used_bytes < st_noev.kv_active_used_bytes);
    assert!(st_noev.used_blocks >= 26);

    ev_cache.free_sequence(1);
    assert_eq!(ev_cache.memory_stats().used_blocks, 0);
    assert_eq!(ev_cache.memory_stats().free_blocks, 6);

    // Case B: Unaligned sink=3, win=7, blk=4 with rollback_margin=1 + TurboQuant3BitQjl bit-exactness
    let pre_u = 29usize;
    let dec_u = 28usize;
    let qpu = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_u as i64, h_q as i64, head_dim as i64],
        &pseudo_vec(pre_u * h_q * head_dim, 501),
    )
    .unwrap();
    let kpu = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_u as i64, h_kv as i64, head_dim as i64],
        &pseudo_vec(pre_u * h_kv * head_dim, 502),
    )
    .unwrap();
    let vpu = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_u as i64, h_kv as i64, head_dim as i64],
        &pseudo_vec(pre_u * h_kv * head_dim, 503),
    )
    .unwrap();

    for codec in [KvCompressionCodec::F32, KvCompressionCodec::TurboQuant3BitQjl] {
        let mut ev_u = ComposableKvCache::new(
            &ctx,
            ServingComboSpec::new(
                AttentionExecutionMode::PagedAttentionSink {
                    block_size: 4,
                    num_blocks: 8,
                    num_splits: 0, // also verifies auto-splits parity!
                    num_sink_tokens: 3,
                    window_size: 7,
                },
                codec,
            )
            .unwrap(),
            1,
            h_kv,
            head_dim,
        )
        .unwrap();
        ev_u.set_evict_rollback_margin_blocks(1);

        let mut noev_u = ComposableKvCache::new(
            &ctx,
            ServingComboSpec::new(
                AttentionExecutionMode::PagedAttentionSink {
                    block_size: 4,
                    num_blocks: 24,
                    num_splits: 0,
                    num_sink_tokens: 3,
                    window_size: 7,
                },
                codec,
            )
            .unwrap(),
            1,
            h_kv,
            head_dim,
        )
        .unwrap();
        noev_u.set_physical_evict(false);

        ev_u.init_sequence(7);
        noev_u.init_sequence(7);
        ev_u.begin_append(7, pre_u).unwrap();
        noev_u.begin_append(7, pre_u).unwrap();
        let _ = ev_u.prefill_layer(&ctx, 0, 7, &qpu, &kpu, &vpu).unwrap();
        let _ = noev_u.prefill_layer(&ctx, 0, 7, &qpu, &kpu, &vpu).unwrap();

        for step in 0..dec_u {
            let sb = 700 + (step as u64) * 7;
            let qd = DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_q as i64, head_dim as i64],
                &pseudo_vec(h_q * head_dim, sb),
            )
            .unwrap();
            let kd = DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_kv as i64, head_dim as i64],
                &pseudo_vec(h_kv * head_dim, sb + 1),
            )
            .unwrap();
            let vd = DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_kv as i64, head_dim as i64],
                &pseudo_vec(h_kv * head_dim, sb + 2),
            )
            .unwrap();
            ev_u.begin_append(7, 1).unwrap();
            noev_u.begin_append(7, 1).unwrap();
            let o1 = ev_u
                .decode_layer_batch(&ctx, 0, &[7], &qd, &kd, &vd)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let o2 = noev_u
                .decode_layer_batch(&ctx, 0, &[7], &qd, &kd, &vd)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            for (idx, (a, b)) in o1.iter().zip(o2.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "unaligned codec={} step={step} idx={idx}: {a} vs {b}",
                    codec.as_str()
                );
            }
            assert!(ev_u.layer_used_blocks(0) <= 6);
        }
    }

    // Case C: Heterogeneous per-layer physical block pools & kv_lens
    let hetero_layers = vec![
        LayerKvConfig {
            num_kv_heads: h_kv,
            qk_head_dim: head_dim,
            v_head_dim: head_dim,
            attn_scale: None,
            sliding_window: Some(4),
            logit_softcap: None,
        },
        LayerKvConfig {
            num_kv_heads: h_kv,
            qk_head_dim: head_dim,
            v_head_dim: head_dim,
            attn_scale: None,
            sliding_window: None, // inherits global window_size=12
            logit_softcap: None,
        },
    ];
    let mut hetero = ComposableKvCache::new_with_layer_configs(
        &ctx,
        ServingComboSpec::new(
            AttentionExecutionMode::PagedAttentionSink {
                block_size: 4,
                num_blocks: 12,
                num_splits: 2,
                num_sink_tokens: 4,
                window_size: 12,
            },
            KvCompressionCodec::F32,
        )
        .unwrap(),
        &hetero_layers,
    )
    .unwrap();
    hetero.init_sequence(9);
    hetero.begin_append(9, pre_s).unwrap();
    let _ = hetero.prefill_layer(&ctx, 0, 9, &qp, &kp, &vp).unwrap();
    let _ = hetero.prefill_layer(&ctx, 1, 9, &qp, &kp, &vp).unwrap();
    // Layer 0 keeps 4+4=8 tokens (2 blocks), Layer 1 keeps 4+12=16 tokens (4 blocks)
    assert_eq!(hetero.layer_kv_seq_len(9, 0), 8);
    assert_eq!(hetero.layer_kv_seq_len(9, 1), 16);
    assert_eq!(hetero.layer_used_blocks(0), 2);
    assert_eq!(hetero.layer_used_blocks(1), 4);
    assert_eq!(hetero.layer_free_blocks(0), 10);
    assert_eq!(hetero.layer_free_blocks(1), 8);
    let hst = hetero.memory_stats();
    assert_eq!(hst.used_blocks, 4);
    assert_eq!(hst.free_blocks, 8);
    assert_eq!(hst.used_blocks + hst.free_blocks, 12);

    // Rewind delta applies consistently to both heterogeneous layers
    hetero.rewind_sequence(&ctx, 9, 4).unwrap();
    assert_eq!(hetero.layer_kv_seq_len(9, 0), 4);
    assert_eq!(hetero.layer_kv_seq_len(9, 1), 12);
    assert_eq!(hetero.layer_used_blocks(0), 1);
    assert_eq!(hetero.layer_used_blocks(1), 3);

    hetero.free_sequence(9);
    assert_eq!(hetero.layer_used_blocks(0), 0);
    assert_eq!(hetero.layer_used_blocks(1), 0);
}

#[test]
fn kv_pruning_policies_and_duo_head_profile_json_and_gqa_permutation() {
    // 1. SnapKvConfig validation & defaults
    let default_snap = SnapKvConfig::default();
    assert_eq!(default_snap.obs_window, 32);
    assert_eq!(default_snap.kv_budget, 256);
    assert_eq!(default_snap.num_sink_tokens, 4);
    assert_eq!(default_snap.pool_kernel, 7);
    assert_eq!(default_snap.pool_mode, KvScorePoolMode::Max);
    assert!(!default_snap.shared_across_heads);
    default_snap.validate().unwrap();

    let bad_snap = SnapKvConfig {
        obs_window: 32,
        kv_budget: 24,
        ..default_snap
    };
    assert!(bad_snap.validate().is_err());

    // 2. FastKvTspConfig target_tsp_len + decoupled SnapKV
    let tsp_only = FastKvTspConfig {
        tsp_layer: 15,
        tsp_rate: 0.25,
        obs_window: 32,
        num_sink_tokens: 4,
        pool_kernel: 7,
        pool_mode: KvScorePoolMode::Avg,
        min_seq_len: 128,
        snap_kv: None,
    };
    tsp_only.validate().unwrap();
    assert_eq!(tsp_only.target_tsp_len(100), 100);
    assert_eq!(tsp_only.target_tsp_len(128), 128);
    assert_eq!(tsp_only.target_tsp_len(2048), 512);
    assert_eq!(tsp_only.target_tsp_len(130), 36); // clamped up to obs_window(32) + sink(4)

    let fast_decoupled = FastKvTspConfig {
        snap_kv: Some(SnapKvConfig {
            kv_budget: 192,
            ..default_snap
        }),
        ..tsp_only
    };
    let pol_none = KvPruningPolicy::None;
    let pol_snap = KvPruningPolicy::SnapKv(default_snap);
    let pol_tsp_only = KvPruningPolicy::FastKv(tsp_only);
    let pol_fast_dec = KvPruningPolicy::FastKv(fast_decoupled);

    assert_eq!(pol_none.snap_kv_config(), None);
    assert_eq!(pol_none.fast_kv_config(), None);
    assert_eq!(pol_none.effective_prefill_kv_len(2048), 2048);

    assert_eq!(pol_snap.snap_kv_config(), Some(default_snap));
    assert_eq!(pol_snap.fast_kv_config(), None);
    assert_eq!(pol_snap.effective_prefill_kv_len(2048), 256);
    assert_eq!(pol_snap.effective_prefill_kv_len(100), 100);

    assert_eq!(pol_tsp_only.snap_kv_config(), None);
    assert_eq!(pol_tsp_only.fast_kv_config(), Some(tsp_only));
    assert_eq!(pol_tsp_only.effective_prefill_kv_len(2048), 512);
    assert_eq!(pol_tsp_only.effective_layer_prefill_kv_len(0, 2048), 2048);
    assert_eq!(pol_tsp_only.effective_layer_prefill_kv_len(16, 2048), 512);

    assert_eq!(pol_fast_dec.snap_kv_config(), fast_decoupled.snap_kv);
    assert_eq!(pol_fast_dec.effective_prefill_kv_len(2048), 192);

    // Attach validated policy to ComposableKvCache
    let ctx = ComputeContext::cpu(2).unwrap();
    let mut cache = ComposableKvCache::new(
        &ctx,
        ServingComboSpec::new(AttentionExecutionMode::FlashAttention, KvCompressionCodec::F32)
            .unwrap(),
        2,
        2,
        32,
    )
    .unwrap();
    assert_eq!(cache.pruning_policy, KvPruningPolicy::None);
    cache.set_pruning_policy(pol_fast_dec.clone()).unwrap();
    assert_eq!(cache.pruning_policy, pol_fast_dec);
    assert!(cache
        .set_pruning_policy(KvPruningPolicy::SnapKv(bad_snap))
        .is_err());

    // 3. DuoHeadProfile global ranking across layers, GQA permutation, and zero-dep JSON roundtrip
    // 3 layers × 4 KV heads = 12 heads total; top 50% = 6 global retrieval heads:
    //   layer 0: scores [0.95, 0.12, 0.88, 0.77] -> 3 retrieval: [0, 2, 3], 1 streaming: [1]
    //   layer 1: scores [0.05, 0.81, 0.15, 0.22] -> 1 retrieval: [1],       3 streaming: [0, 2, 3]
    //   layer 2: scores [0.65, 0.40, 0.91, 0.30] -> 2 retrieval: [0, 2],    2 streaming: [1, 3]
    let scores = vec![
        vec![0.95, 0.12, 0.88, 0.77],
        vec![0.05, 0.81, 0.15, 0.22],
        vec![0.65, 0.40, 0.91, 0.30],
    ];
    let profile = DuoHeadProfile::from_scores(&scores, 0.5, 4, 128).unwrap();
    assert_eq!(profile.total_kv_heads(), 12);
    assert_eq!(profile.total_retrieval_heads(), 6);

    assert_eq!(profile.layers[0].retrieval_kv_heads, 3);
    assert_eq!(profile.layers[0].streaming_kv_heads(), 1);
    assert_eq!(profile.layers[0].kv_head_order, vec![0, 2, 3, 1]);

    assert_eq!(profile.layers[1].retrieval_kv_heads, 1);
    assert_eq!(profile.layers[1].streaming_kv_heads(), 3);
    assert_eq!(profile.layers[1].kv_head_order, vec![1, 0, 2, 3]);

    assert_eq!(profile.layers[2].retrieval_kv_heads, 2);
    assert_eq!(profile.layers[2].streaming_kv_heads(), 2);
    assert_eq!(profile.layers[2].kv_head_order, vec![0, 2, 1, 3]);

    // GQA head expansion (16 Q heads, 4 KV heads -> group size 4)
    let q_ord = profile.layers[2].q_head_order(16).unwrap();
    assert_eq!(
        q_ord,
        vec![0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15]
    );
    let q_inv = profile.layers[2].inverse_q_head_order(16).unwrap();
    for (new_idx, &orig_idx) in q_ord.iter().enumerate() {
        assert_eq!(q_inv[orig_idx], new_idx);
    }
    assert!(profile.layers[2].q_head_order(14).is_err());

    // Zero-dep JSON roundtrip
    let json = profile.to_json();
    let parsed = DuoHeadProfile::from_json(&json).unwrap();
    assert_eq!(parsed, profile);

    // Flexible JSON parsing: reordered keys, scientific notation, unknown extra field
    let custom_json = r#"
    {
      "extra_meta": {"version": 1, "active": true, "note": "ok\n"},
      "layers": [
        {
          "head_scores": [1.5e-1, 9.0e-1],
          "kv_head_order": [1, 0],
          "retrieval_kv_heads": 1,
          "num_kv_heads": 2,
          "layer_idx": 0
        }
      ],
      "retrieval_ratio": 0.5,
      "window_size": 64,
      "sink_tokens": 4
    }
    "#;
    let custom = DuoHeadProfile::from_json(custom_json).unwrap();
    assert_eq!(custom.total_retrieval_heads(), 1);
    assert_eq!(custom.layers[0].kv_head_order, vec![1, 0]);
    assert!((custom.layers[0].head_scores[0] - 0.15).abs() < 1e-6);

    // Invalid JSON / duplicate head permutation rejected cleanly
    let bad_perm_json = r#"
    {
      "sink_tokens": 4,
      "window_size": 64,
      "retrieval_ratio": 0.5,
      "layers": [
        {
          "layer_idx": 0,
          "num_kv_heads": 2,
          "retrieval_kv_heads": 1,
          "kv_head_order": [0, 0],
          "head_scores": [0.9, 0.1]
        }
      ]
    }
    "#;
    assert!(DuoHeadProfile::from_json(bad_perm_json).is_err());
    assert!(DuoHeadProfile::from_json("{ \"sink_tokens\": 4 }").is_err());
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn normalized_signal(dim: usize, seed: u64, norm: f32) -> Vec<f32> {
    let mut v = pseudo_vec(dim, seed);
    let n = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut v {
        *x = (*x / n) * norm;
    }
    v
}

fn permute_shd_heads(
    src: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    order: &[usize],
) -> Vec<f32> {
    assert_eq!(order.len(), num_heads);
    let mut out = vec![0.0f32; src.len()];
    for t in 0..seq_len {
        for (new_h, &old_h) in order.iter().enumerate() {
            let src_off = (t * num_heads + old_h) * head_dim;
            let dst_off = (t * num_heads + new_h) * head_dim;
            out[dst_off..dst_off + head_dim].copy_from_slice(&src[src_off..src_off + head_dim]);
        }
    }
    out
}

#[test]
fn snapkv_prefill_compression_paged_flash_and_turboquant_needle_retention() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (pre_s, h_q, h_kv, head_dim) = (128usize, 4usize, 2usize, 64usize);
    let group = h_q / h_kv;
    let needle_pos = 35usize;

    let snap = SnapKvConfig {
        obs_window: 8,
        kv_budget: 32,
        num_sink_tokens: 4,
        pool_kernel: 5,
        pool_mode: KvScorePoolMode::Max,
        shared_across_heads: false,
    };

    // Modest background Q/K/V with a high-attention needle injected at position 35.
    let mut q_pre_vec: Vec<f32> = pseudo_vec(pre_s * h_q * head_dim, 901)
        .into_iter()
        .map(|x| x * 0.25)
        .collect();
    let mut k_pre_vec: Vec<f32> = pseudo_vec(pre_s * h_kv * head_dim, 902)
        .into_iter()
        .map(|x| x * 0.25)
        .collect();
    let mut v_pre_vec: Vec<f32> = pseudo_vec(pre_s * h_kv * head_dim, 903)
        .into_iter()
        .map(|x| x * 0.25)
        .collect();

    let needle_keys: Vec<Vec<f32>> = (0..h_kv)
        .map(|kh| normalized_signal(head_dim, 950 + kh as u64, 6.0))
        .collect();
    let needle_vals: Vec<Vec<f32>> = (0..h_kv)
        .map(|kh| normalized_signal(head_dim, 970 + kh as u64, 5.0))
        .collect();

    for kh in 0..h_kv {
        let off = (needle_pos * h_kv + kh) * head_dim;
        k_pre_vec[off..off + head_dim].copy_from_slice(&needle_keys[kh]);
        v_pre_vec[off..off + head_dim].copy_from_slice(&needle_vals[kh]);
    }
    // Align observation-window queries [pre_s - obs_window .. pre_s) with the needle keys.
    for t in (pre_s - snap.obs_window)..pre_s {
        for qh in 0..h_q {
            let kh = qh / group;
            let off = (t * h_q + qh) * head_dim;
            for d in 0..head_dim {
                q_pre_vec[off + d] = q_pre_vec[off + d] * 0.2 + needle_keys[kh][d];
            }
        }
    }

    // Subsequent decode query attending strongly to the middle needle.
    let mut q_dec_vec = vec![0.0f32; h_q * head_dim];
    for qh in 0..h_q {
        let kh = qh / group;
        let off = qh * head_dim;
        for d in 0..head_dim {
            q_dec_vec[off + d] = needle_keys[kh][d] * 1.5;
        }
    }
    let k_dec_vec: Vec<f32> = pseudo_vec(h_kv * head_dim, 991)
        .into_iter()
        .map(|x| x * 0.25)
        .collect();
    let v_dec_vec: Vec<f32> = pseudo_vec(h_kv * head_dim, 992)
        .into_iter()
        .map(|x| x * 0.25)
        .collect();

    let qp = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_s as i64, h_q as i64, head_dim as i64],
        &q_pre_vec,
    )
    .unwrap();
    let kp = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_s as i64, h_kv as i64, head_dim as i64],
        &k_pre_vec,
    )
    .unwrap();
    let vp = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_s as i64, h_kv as i64, head_dim as i64],
        &v_pre_vec,
    )
    .unwrap();
    let qd = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, head_dim as i64], &q_dec_vec)
        .unwrap();
    let kd = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &k_dec_vec)
        .unwrap();
    let vd = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &v_dec_vec)
        .unwrap();

    // Uncompressed F32 baseline (full 128-token KV cache).
    let mut ref_cache = ComposableKvCache::new(
        &ctx,
        ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size: 8,
                num_blocks: 32,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
        )
        .unwrap(),
        1,
        h_kv,
        head_dim,
    )
    .unwrap();
    ref_cache.init_sequence(1);
    ref_cache.begin_append(1, pre_s).unwrap();
    let ref_pre = ref_cache
        .prefill_layer(&ctx, 0, 1, &qp, &kp, &vp)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    ref_cache.begin_append(1, 1).unwrap();
    let ref_dec = ref_cache
        .decode_layer_batch(&ctx, 0, &[1], &qd, &kd, &vd)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();

    // Uncompressed Flash+TQ3 baseline for lossless prefill parity check on Flash+TQ3+SnapKV.
    let mut ref_flash_tq = ComposableKvCache::new(
        &ctx,
        ServingComboSpec::new(
            AttentionExecutionMode::FlashAttention,
            KvCompressionCodec::TurboQuant3BitQjl,
        )
        .unwrap(),
        1,
        h_kv,
        head_dim,
    )
    .unwrap();
    ref_flash_tq.init_sequence(1);
    ref_flash_tq.begin_append(1, pre_s).unwrap();
    let ref_flash_tq_pre = ref_flash_tq
        .prefill_layer(&ctx, 0, 1, &qp, &kp, &vp)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();

    let cases = [
        (
            "paged+f32+snapkv",
            AttentionExecutionMode::PagedAttention {
                block_size: 8,
                num_blocks: 32,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
            0.98f64,
            false,
            false,
        ),
        (
            "paged+tq3_qjl+snapkv",
            AttentionExecutionMode::PagedAttention {
                block_size: 8,
                num_blocks: 32,
                num_splits: 2,
            },
            KvCompressionCodec::TurboQuant3BitQjl,
            0.95f64,
            true,
            false,
        ),
        (
            "flash+f32+snapkv",
            AttentionExecutionMode::FlashAttention,
            KvCompressionCodec::F32,
            0.98f64,
            false,
            false,
        ),
        (
            "flash+tq3_qjl+snapkv",
            AttentionExecutionMode::FlashAttention,
            KvCompressionCodec::TurboQuant3BitQjl,
            0.95f64,
            true,
            true,
        ),
    ];

    for (label, mode, codec, min_cos, expect_gt_12x, cmp_flash_tq_pre) in cases {
        let mut cache = ComposableKvCache::new(
            &ctx,
            ServingComboSpec::new(mode, codec).unwrap(),
            1,
            h_kv,
            head_dim,
        )
        .unwrap();
        cache
            .set_pruning_policy(KvPruningPolicy::SnapKv(snap))
            .unwrap();
        cache.init_sequence(1);
        cache.begin_append(1, pre_s).unwrap();

        let pre_out = cache
            .prefill_layer(&ctx, 0, 1, &qp, &kp, &vp)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let pre_baseline = if cmp_flash_tq_pre {
            &ref_flash_tq_pre
        } else {
            &ref_pre
        };
        let pre_err = max_abs_diff(pre_baseline, &pre_out);
        assert!(
            pre_err < 1e-6,
            "{label}: prefill output diverged from lossless baseline: max_err={pre_err}"
        );

        // Cached KV tokens dropped from 128 -> 32!
        assert_eq!(cache.kv_seq_len(1), snap.kv_budget);
        let st_pre = cache.memory_stats();
        assert_eq!(st_pre.total_seen_tokens, pre_s);
        assert_eq!(st_pre.total_cached_tokens, snap.kv_budget);
        assert_eq!(st_pre.window_evictions, pre_s - snap.kv_budget);
        if mode.is_paged() {
            // 32 tokens / block_size 8 = exactly 4 blocks allocated (not 16!)
            assert_eq!(cache.layer_used_blocks(0), 4);
        }
        if expect_gt_12x {
            assert!(
                st_pre.kv_compression_ratio > 12.0,
                "{label}: expected >12x combined compression vs BF16, got {:.2}x",
                st_pre.kv_compression_ratio
            );
        }

        // Decode attending to the middle needle at pos 35.
        cache.begin_append(1, 1).unwrap();
        let dec_out = cache
            .decode_layer_batch(&ctx, 0, &[1], &qd, &kd, &vd)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        assert_eq!(cache.kv_seq_len(1), snap.kv_budget + 1);
        let cos = cosine_sim(&ref_dec, &dec_out);
        let st_dec = cache.memory_stats();
        println!(
            "  [{label:22}] pre_err={pre_err:.2e}, needle_cos={cos:.5}, cached={}/{}, ratio_vs_bf16={:.2}x",
            st_dec.total_cached_tokens, st_dec.total_seen_tokens, st_dec.kv_compression_ratio
        );
        assert!(
            cos > min_cos,
            "{label}: needle decode cos={cos:.5} <= {min_cos}"
        );
    }
}

#[test]
fn duo_attention_contiguous_split_and_calibration_tap() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (num_layers, h_q, h_kv, head_dim) = (2usize, 8usize, 4usize, 64usize);
    let group = h_q / h_kv;
    let (pre_s, dec_steps) = (64usize, 20usize);
    let (obs_window, sink_tokens, recent_window) = (8usize, 4usize, 8usize);
    let needle_pos = 24usize;

    let layer_configs = vec![LayerKvConfig::uniform(h_kv, head_dim); num_layers];

    // Build synthetic 2-layer prefill Q/K/V where:
    //   KV heads 0 & 2 attend to middle needle (Retrieval)
    //   KV heads 1 & 3 attend to initial sinks + recent window (Streaming)
    let mut q_pre_raw = Vec::with_capacity(num_layers);
    let mut k_pre_raw = Vec::with_capacity(num_layers);
    let mut v_pre_raw = Vec::with_capacity(num_layers);
    let mut ret_needle_keys = Vec::with_capacity(num_layers);

    for li in 0..num_layers {
        let base = 2000 + (li as u64) * 100;
        let mut qv: Vec<f32> = pseudo_vec(pre_s * h_q * head_dim, base + 1)
            .into_iter()
            .map(|x| x * 0.2)
            .collect();
        let mut kv: Vec<f32> = pseudo_vec(pre_s * h_kv * head_dim, base + 2)
            .into_iter()
            .map(|x| x * 0.2)
            .collect();
        let mut vv: Vec<f32> = pseudo_vec(pre_s * h_kv * head_dim, base + 3)
            .into_iter()
            .map(|x| x * 0.25)
            .collect();

        let mut layer_needles = Vec::new();
        for kh in 0..h_kv {
            let sig = normalized_signal(head_dim, base + 20 + kh as u64, 6.5);
            let val_sig = normalized_signal(head_dim, base + 40 + kh as u64, 5.0);
            layer_needles.push(sig.clone());

            if kh == 0 || kh == 2 {
                // Retrieval head: strong needle in middle context (4 <= 24 < 48).
                let k_off = (needle_pos * h_kv + kh) * head_dim;
                kv[k_off..k_off + head_dim].copy_from_slice(&sig);
                vv[k_off..k_off + head_dim].copy_from_slice(&val_sig);
            } else {
                // Streaming head: strong attention targets strictly in sinks (0..4) and recent (56..64).
                for t in (0..sink_tokens).chain((pre_s - recent_window)..pre_s) {
                    let k_off = (t * h_kv + kh) * head_dim;
                    kv[k_off..k_off + head_dim].copy_from_slice(&sig);
                    vv[k_off..k_off + head_dim].copy_from_slice(&val_sig);
                }
            }
            for t in (pre_s - obs_window)..pre_s {
                for g in 0..group {
                    let qh = kh * group + g;
                    let q_off = (t * h_q + qh) * head_dim;
                    for d in 0..head_dim {
                        qv[q_off + d] = qv[q_off + d] * 0.15 + sig[d];
                    }
                }
            }
        }
        q_pre_raw.push(qv);
        k_pre_raw.push(kv);
        v_pre_raw.push(vv);
        ret_needle_keys.push(layer_needles);
    }

    // 1. Run DuoAttention Calibration Tap on a standard ComposableKvCache.
    let mut cal_cache = ComposableKvCache::new_with_layer_configs(
        &ctx,
        ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size: 4,
                num_blocks: 32,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
        )
        .unwrap(),
        &layer_configs,
    )
    .unwrap();
    assert!(!cal_cache.is_duo_calibrating());
    assert!(cal_cache.finish_duo_calibration(0.5).is_err());

    cal_cache.start_duo_calibration(obs_window, sink_tokens, recent_window);
    assert!(cal_cache.is_duo_calibrating());
    cal_cache.init_sequence(1);
    cal_cache.begin_append(1, pre_s).unwrap();
    for li in 0..num_layers {
        let qp = DenseTensor::from_f32_slice(
            &ctx,
            &[pre_s as i64, h_q as i64, head_dim as i64],
            &q_pre_raw[li],
        )
        .unwrap();
        let kp = DenseTensor::from_f32_slice(
            &ctx,
            &[pre_s as i64, h_kv as i64, head_dim as i64],
            &k_pre_raw[li],
        )
        .unwrap();
        let vp = DenseTensor::from_f32_slice(
            &ctx,
            &[pre_s as i64, h_kv as i64, head_dim as i64],
            &v_pre_raw[li],
        )
        .unwrap();
        let _ = cal_cache.prefill_layer(&ctx, li, 1, &qp, &kp, &vp).unwrap();
    }
    let profile = cal_cache.finish_duo_calibration(0.5).unwrap();
    assert!(!cal_cache.is_duo_calibrating());
    assert_eq!(profile.sink_tokens, sink_tokens);
    assert_eq!(profile.window_size, recent_window);
    assert_eq!(profile.total_retrieval_heads(), 4);
    for li in 0..num_layers {
        let ls = &profile.layers[li];
        assert_eq!(ls.retrieval_kv_heads, 2);
        assert_eq!(ls.streaming_kv_heads(), 2);
        assert_eq!(
            ls.kv_head_order,
            vec![0, 2, 1, 3],
            "layer {li} scores={:?}",
            ls.head_scores
        );
        assert!(ls.head_scores[0] > 0.5 && ls.head_scores[2] > 0.5);
        assert!(ls.head_scores[1] < 0.2 && ls.head_scores[3] < 0.2);
    }

    // Permute Q/K/V once according to `profile` (modeling offline head-weight permutation):
    // Retrieval heads occupy contiguous [0..2) KV / [0..4) Q; Streaming heads occupy [2..4) KV / [4..8) Q.
    let mut qp_perm = Vec::with_capacity(num_layers);
    let mut kp_perm = Vec::with_capacity(num_layers);
    let mut vp_perm = Vec::with_capacity(num_layers);
    for li in 0..num_layers {
        let q_ord = profile.layers[li].q_head_order(h_q).unwrap();
        let kv_ord = &profile.layers[li].kv_head_order;
        qp_perm.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[pre_s as i64, h_q as i64, head_dim as i64],
                &permute_shd_heads(&q_pre_raw[li], pre_s, h_q, head_dim, &q_ord),
            )
            .unwrap(),
        );
        kp_perm.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[pre_s as i64, h_kv as i64, head_dim as i64],
                &permute_shd_heads(&k_pre_raw[li], pre_s, h_kv, head_dim, kv_ord),
            )
            .unwrap(),
        );
        vp_perm.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[pre_s as i64, h_kv as i64, head_dim as i64],
                &permute_shd_heads(&v_pre_raw[li], pre_s, h_kv, head_dim, kv_ord),
            )
            .unwrap(),
        );
    }

    // Pre-generate 20 decode steps (permuted) where retrieval Q heads also query the middle needle.
    let mut dec_tensors: Vec<Vec<(DenseTensor, DenseTensor, DenseTensor)>> =
        Vec::with_capacity(dec_steps);
    for step in 0..dec_steps {
        let mut step_layers = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let sb = 3000 + (step as u64) * 50 + (li as u64) * 10;
            let mut qv: Vec<f32> = pseudo_vec(h_q * head_dim, sb)
                .into_iter()
                .map(|x| x * 0.25)
                .collect();
            for kh in [0usize, 2usize] {
                for g in 0..group {
                    let qh = kh * group + g;
                    let off = qh * head_dim;
                    for d in 0..head_dim {
                        qv[off + d] += ret_needle_keys[li][kh][d];
                    }
                }
            }
            let kv: Vec<f32> = pseudo_vec(h_kv * head_dim, sb + 1)
                .into_iter()
                .map(|x| x * 0.25)
                .collect();
            let vv: Vec<f32> = pseudo_vec(h_kv * head_dim, sb + 2)
                .into_iter()
                .map(|x| x * 0.25)
                .collect();

            let q_ord = profile.layers[li].q_head_order(h_q).unwrap();
            let kv_ord = &profile.layers[li].kv_head_order;
            let qt = DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_q as i64, head_dim as i64],
                &permute_shd_heads(&qv, 1, h_q, head_dim, &q_ord),
            )
            .unwrap();
            let kt = DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_kv as i64, head_dim as i64],
                &permute_shd_heads(&kv, 1, h_kv, head_dim, kv_ord),
            )
            .unwrap();
            let vt = DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_kv as i64, head_dim as i64],
                &permute_shd_heads(&vv, 1, h_kv, head_dim, kv_ord),
            )
            .unwrap();
            step_layers.push((qt, kt, vt));
        }
        dec_tensors.push(step_layers);
    }

    // 2. Evaluate DuoAttention contiguous split under Paged+F32 and Paged+TurboQuant3BitQjl.
    for codec in [KvCompressionCodec::F32, KvCompressionCodec::TurboQuant3BitQjl] {
        let spec = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size: 4,
                num_blocks: 32,
                num_splits: 2,
            },
            codec,
        )
        .unwrap();

        let mut full_cache =
            ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_configs).unwrap();
        let mut duo_cache = ComposableKvCache::new_with_duo_profile(
            &ctx,
            spec,
            &layer_configs,
            profile.clone(),
        )
        .unwrap();
        assert_eq!(duo_cache.duo_profile(), Some(&profile));

        full_cache.init_sequence(1);
        duo_cache.init_sequence(1);
        full_cache.begin_append(1, pre_s).unwrap();
        duo_cache.begin_append(1, pre_s).unwrap();

        for li in 0..num_layers {
            let f_pre = full_cache
                .prefill_layer(&ctx, li, 1, &qp_perm[li], &kp_perm[li], &vp_perm[li])
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let d_pre = duo_cache
                .prefill_layer(&ctx, li, 1, &qp_perm[li], &kp_perm[li], &vp_perm[li])
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert!(
                max_abs_diff(&f_pre, &d_pre) < 1e-6,
                "codec={} layer={li}: DuoAttention prefill must be lossless",
                codec.as_str()
            );
        }

        let mut last_full = vec![Vec::new(); num_layers];
        let mut last_duo = vec![Vec::new(); num_layers];
        for step in &dec_tensors {
            full_cache.begin_append(1, 1).unwrap();
            duo_cache.begin_append(1, 1).unwrap();
            for li in 0..num_layers {
                let (ref qt, ref kt, ref vt) = step[li];
                last_full[li] = full_cache
                    .decode_layer_batch(&ctx, li, &[1], qt, kt, vt)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                last_duo[li] = duo_cache
                    .decode_layer_batch(&ctx, li, &[1], qt, kt, vt)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
            }
        }

        let r_q_elems = (2 * group) * head_dim;
        for li in 0..num_layers {
            let ret_cos = cosine_sim(&last_full[li][..r_q_elems], &last_duo[li][..r_q_elems]);
            assert!(
                ret_cos > 0.9999,
                "codec={} layer={li}: retrieval heads cos={ret_cos:.6} <= 0.9999",
                codec.as_str()
            );
        }

        let full_st = full_cache.memory_stats();
        let duo_st = duo_cache.memory_stats();
        println!(
            "  [{}] active={}B vs full={}B ({:.1}% saved) | evictions={} sink_pinned={} ratio={:.2}x (full={:.2}x)",
            duo_st.combo_label,
            duo_st.kv_active_used_bytes,
            full_st.kv_active_used_bytes,
            100.0 * (1.0 - (duo_st.kv_active_used_bytes as f64) / (full_st.kv_active_used_bytes as f64)),
            duo_st.window_evictions,
            duo_st.sink_tokens_pinned,
            duo_st.kv_compression_ratio,
            full_st.kv_compression_ratio,
        );
        assert_eq!(duo_st.total_seen_tokens, pre_s + dec_steps);
        assert_eq!(duo_st.kv_bf16_equiv_used_bytes, full_st.kv_bf16_equiv_used_bytes);
        assert!(duo_st.window_evictions > 0);
        assert_eq!(duo_st.sink_tokens_pinned, sink_tokens);
        assert!(
            duo_st.kv_active_used_bytes * 10 < full_st.kv_active_used_bytes * 7,
            "codec={}: expected >30% active KV byte reduction from streaming eviction ({} vs {})",
            codec.as_str(),
            duo_st.kv_active_used_bytes,
            full_st.kv_active_used_bytes
        );
        assert!(duo_st.kv_compression_ratio > full_st.kv_compression_ratio * 1.4);

        // Verify rewind_sequence and free_sequence cleanly release all physical pages.
        let cur_len = duo_cache.kv_seq_len(1);
        assert_eq!(cur_len, pre_s + dec_steps);
        duo_cache.rewind_sequence(&ctx, 1, cur_len - 4).unwrap();
        assert_eq!(duo_cache.kv_seq_len(1), cur_len - 4);
        duo_cache.free_sequence(1);
        assert_eq!(duo_cache.memory_stats().used_blocks, 0);
    }
}
