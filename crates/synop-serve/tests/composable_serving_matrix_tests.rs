//! Layer 5 Model-Agnostic Composable Serving Matrix Tests (`AttentionExecutionMode × KvCompressionCodec`).

use synop_compute::{cat_dim, slice_dim, ComputeContext, DenseTensor};
use synop_serve::{
    AttentionExecutionMode, BlockSparseConfig, ComposableKvCache, DuoHeadProfile,
    DuoLayerHeadSpec, FastKvTspConfig, KvCompressionCodec, KvPruningPolicy, KvScorePoolMode,
    LayerKvConfig, MlaLatentKvCache, OffloadedKvSequence, OffloadedMlaSequence,
    OffloadedRecurrentSequence, RecurrentStatePool, ServeError, ServingComboSpec, SnapKvConfig,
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

fn make_duo_half_profile(
    num_layers: usize,
    num_kv_heads: usize,
    sink_tokens: usize,
    window_size: usize,
) -> DuoHeadProfile {
    let ret_heads = num_kv_heads / 2;
    let layers = (0..num_layers)
        .map(|li| DuoLayerHeadSpec {
            layer_idx: li,
            num_kv_heads,
            retrieval_kv_heads: ret_heads,
            kv_head_order: (0..num_kv_heads).collect(),
            head_scores: (0..num_kv_heads)
                .map(|h| if h < ret_heads { 1.0 } else { 0.0 })
                .collect(),
        })
        .collect();
    DuoHeadProfile {
        retrieval_ratio: (ret_heads as f32) / (num_kv_heads as f32),
        sink_tokens,
        window_size,
        layers,
    }
}

#[test]
fn incremental_append_prefill_matches_full_prefill_across_layouts_and_codecs() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (num_layers, h_q, h_kv, head_dim) = (2usize, 8usize, 4usize, 64usize);
    let p_len = 16usize;
    let c_len = 12usize;
    let total_len = p_len + c_len;
    let dec_steps = 4usize;
    let layer_cfgs = vec![LayerKvConfig::uniform(h_kv, head_dim); num_layers];

    // Build correlated Q/K/V streams (strong directional signal + realistic variance) across layers.
    let mut q_all = Vec::with_capacity(num_layers);
    let mut k_all = Vec::with_capacity(num_layers);
    let mut v_all = Vec::with_capacity(num_layers);
    let mut dec_steps_t = Vec::with_capacity(dec_steps);

    for li in 0..num_layers {
        let base = 5000 + (li as u64) * 100;
        let q = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, h_q as i64, head_dim as i64],
            &pseudo_vec(total_len * h_q * head_dim, base + 1),
        )
        .unwrap();
        let k = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, h_kv as i64, head_dim as i64],
            &pseudo_vec(total_len * h_kv * head_dim, base + 2),
        )
        .unwrap();
        let v = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, h_kv as i64, head_dim as i64],
            &pseudo_vec(total_len * h_kv * head_dim, base + 3),
        )
        .unwrap();
        q_all.push(q);
        k_all.push(k);
        v_all.push(v);
    }
    for st in 0..dec_steps {
        let mut layer_step = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let base = 6000 + (st as u64) * 50 + (li as u64) * 10;
            let qd = DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_q as i64, head_dim as i64],
                &pseudo_vec(h_q * head_dim, base + 1),
            )
            .unwrap();
            let kd = DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_kv as i64, head_dim as i64],
                &pseudo_vec(h_kv * head_dim, base + 2),
            )
            .unwrap();
            let vd = DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_kv as i64, head_dim as i64],
                &pseudo_vec(h_kv * head_dim, base + 3),
            )
            .unwrap();
            layer_step.push((qd, kd, vd));
        }
        dec_steps_t.push(layer_step);
    }

    // 1. Reference full single-shot prefill + decode under Paged+F32.
    let paged_f32_spec = ServingComboSpec::new(
        AttentionExecutionMode::PagedAttention {
            block_size: 4,
            num_blocks: 32,
            num_splits: 2,
        },
        KvCompressionCodec::F32,
    )
    .unwrap();
    let mut ref_full =
        ComposableKvCache::new_with_layer_configs(&ctx, paged_f32_spec, &layer_cfgs).unwrap();
    ref_full.init_sequence(1);
    ref_full.begin_append(1, total_len).unwrap();
    let mut ref_pref_tail = Vec::with_capacity(num_layers);
    for li in 0..num_layers {
        let out_full = ref_full
            .prefill_layer(&ctx, li, 1, &q_all[li], &k_all[li], &v_all[li])
            .unwrap();
        let tail = slice_dim(&ctx, &out_full, 0, p_len, total_len)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        ref_pref_tail.push(tail);
    }
    let mut ref_dec = vec![Vec::new(); num_layers];
    for step in &dec_steps_t {
        ref_full.begin_append(1, 1).unwrap();
        for li in 0..num_layers {
            let (ref qd, ref kd, ref vd) = step[li];
            ref_dec[li] = ref_full
                .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
        }
    }

    // 2. Full-context layouts: Paged+F32, Flash+F32, and Paged+TQ3_QJL.
    let full_specs = [
        ("Paged+F32", paged_f32_spec, true),
        (
            "Flash+F32",
            ServingComboSpec::new(
                AttentionExecutionMode::FlashAttention,
                KvCompressionCodec::F32,
            )
            .unwrap(),
            true,
        ),
        (
            "Paged+TQ3_QJL",
            ServingComboSpec::new(
                AttentionExecutionMode::PagedAttention {
                    block_size: 4,
                    num_blocks: 32,
                    num_splits: 2,
                },
                KvCompressionCodec::TurboQuant3BitQjl,
            )
            .unwrap(),
            false,
        ),
    ];

    for (label, spec, is_exact_f32) in full_specs {
        let mut inc = ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();
        let mut single =
            ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();

        // Single-shot prefill for same spec (needed to verify exact subsequent decode parity for TQ3).
        single.init_sequence(1);
        single.begin_append(1, total_len).unwrap();
        for li in 0..num_layers {
            let _ = single
                .prefill_layer(&ctx, li, 1, &q_all[li], &k_all[li], &v_all[li])
                .unwrap();
        }

        // Incremental turn 1: append_prefill_layer on empty seq delegates to prefill_layer.
        inc.init_sequence(1);
        inc.begin_append(1, p_len).unwrap();
        for li in 0..num_layers {
            let qp = slice_dim(&ctx, &q_all[li], 0, 0, p_len).unwrap();
            let kp = slice_dim(&ctx, &k_all[li], 0, 0, p_len).unwrap();
            let vp = slice_dim(&ctx, &v_all[li], 0, 0, p_len).unwrap();
            let _ = inc.append_prefill_layer(&ctx, li, 1, &qp, &kp, &vp).unwrap();
            assert_eq!(inc.layer_kv_seq_len(1, li), p_len);
        }

        // Incremental turn 2: append_prefill_layer on [16..28) attends over [0..28) without recomputing prefix!
        inc.begin_append(1, c_len).unwrap();
        for li in 0..num_layers {
            let qc = slice_dim(&ctx, &q_all[li], 0, p_len, total_len).unwrap();
            let kc = slice_dim(&ctx, &k_all[li], 0, p_len, total_len).unwrap();
            let vc = slice_dim(&ctx, &v_all[li], 0, p_len, total_len).unwrap();
            let out_c = inc
                .append_prefill_layer(&ctx, li, 1, &qc, &kc, &vc)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_eq!(inc.layer_kv_seq_len(1, li), total_len);
            if is_exact_f32 {
                let err = max_abs_diff(&ref_pref_tail[li], &out_c);
                println!("  [append_prefill {label} L{li}] max_err={err:.3e}");
                assert!(err < 1e-5, "{label} L{li} append_prefill err={err}");
            } else {
                let cos = cosine_sim(&ref_pref_tail[li], &out_c);
                println!("  [append_prefill {label} L{li}] cos_vs_f32={cos:.5}");
                assert!(cos > 0.94, "{label} L{li} append_prefill cos={cos}");
            }
        }

        // Subsequent decode parity vs single-shot prefill of the exact same spec.
        for (step_idx, step) in dec_steps_t.iter().enumerate() {
            inc.begin_append(1, 1).unwrap();
            single.begin_append(1, 1).unwrap();
            for li in 0..num_layers {
                let (ref qd, ref kd, ref vd) = step[li];
                let d_inc = inc
                    .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                let d_sin = single
                    .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                let err = max_abs_diff(&d_inc, &d_sin);
                assert!(
                    err < 1e-5,
                    "{label} L{li} post-append decode mismatch vs single prefill: {err}"
                );
                if is_exact_f32 && step_idx + 1 == dec_steps {
                    let ref_err = max_abs_diff(&d_inc, &ref_dec[li]);
                    assert!(
                        ref_err < 1e-5,
                        "{label} L{li} final decode mismatch vs Paged+F32 ref: {ref_err}"
                    );
                }
            }
        }
    }

    // 2b. Verify TQ3_QJL high-SNR cosine (> 0.98) on structured attention (128D) where attention
    // concentrates on salient prefix + appended keys.
    {
        let (hd_tq, hq_tq, hkv_tq) = (128usize, 4usize, 2usize);
        let mut qv = pseudo_vec(total_len * hq_tq * hd_tq, 7101);
        let mut kv = pseudo_vec(total_len * hkv_tq * hd_tq, 7102);
        let vv = pseudo_vec(total_len * hkv_tq * hd_tq, 7103);
        // Inject a shared salient direction on token 4 (prefix) and query rows [16..28) for clean SNR.
        let sig = normalized_signal(hd_tq, 7199, 10.0);
        for kh in 0..hkv_tq {
            let off = (4 * hkv_tq + kh) * hd_tq;
            for d in 0..hd_tq {
                kv[off + d] += sig[d];
            }
        }
        for t in p_len..total_len {
            for qh in 0..hq_tq {
                let off = (t * hq_tq + qh) * hd_tq;
                for d in 0..hd_tq {
                    qv[off + d] += sig[d];
                }
            }
        }
        let q128 = DenseTensor::from_f32_slice(&ctx, &[total_len as i64, hq_tq as i64, hd_tq as i64], &qv).unwrap();
        let k128 = DenseTensor::from_f32_slice(&ctx, &[total_len as i64, hkv_tq as i64, hd_tq as i64], &kv).unwrap();
        let v128 = DenseTensor::from_f32_slice(&ctx, &[total_len as i64, hkv_tq as i64, hd_tq as i64], &vv).unwrap();

        let f32_s = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 32, num_splits: 2 },
            KvCompressionCodec::F32,
        ).unwrap();
        let tq3_s = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 32, num_splits: 2 },
            KvCompressionCodec::TurboQuant3BitQjl,
        ).unwrap();
        let mut c_ref = ComposableKvCache::new(&ctx, f32_s, 1, hkv_tq, hd_tq).unwrap();
        let mut c_tq = ComposableKvCache::new(&ctx, tq3_s, 1, hkv_tq, hd_tq).unwrap();
        c_ref.init_sequence(1);
        c_ref.begin_append(1, total_len).unwrap();
        let o_ref = slice_dim(
            &ctx,
            &c_ref.prefill_layer(&ctx, 0, 1, &q128, &k128, &v128).unwrap(),
            0,
            p_len,
            total_len,
        )
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();

        c_tq.init_sequence(1);
        c_tq.begin_append(1, p_len).unwrap();
        let _ = c_tq
            .append_prefill_layer(
                &ctx,
                0,
                1,
                &slice_dim(&ctx, &q128, 0, 0, p_len).unwrap(),
                &slice_dim(&ctx, &k128, 0, 0, p_len).unwrap(),
                &slice_dim(&ctx, &v128, 0, 0, p_len).unwrap(),
            )
            .unwrap();
        c_tq.begin_append(1, c_len).unwrap();
        let o_tq = c_tq
            .append_prefill_layer(
                &ctx,
                0,
                1,
                &slice_dim(&ctx, &q128, 0, p_len, total_len).unwrap(),
                &slice_dim(&ctx, &k128, 0, p_len, total_len).unwrap(),
                &slice_dim(&ctx, &v128, 0, p_len, total_len).unwrap(),
            )
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let cos_tq = cosine_sim(&o_ref, &o_tq);
        println!("  [append_prefill Paged+TQ3_QJL 128D salient] cos={cos_tq:.5}");
        assert!(cos_tq > 0.98, "TQ3_QJL append_prefill cos={cos_tq} <= 0.98");
    }

    // 3. PagedAttentionSink with physical_evict = true: verify O(sink + window) block reclamation,
    // rollback margin respect, exact causal match vs step-by-step decode, and post-append decode parity.
    {
        let sink_spec = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttentionSink {
                block_size: 4,
                num_blocks: 16,
                num_splits: 2,
                num_sink_tokens: 4,
                window_size: 8,
            },
            KvCompressionCodec::F32,
        )
        .unwrap();
        let mut sink_inc =
            ComposableKvCache::new_with_layer_configs(&ctx, sink_spec, &layer_cfgs).unwrap();
        let mut sink_step =
            ComposableKvCache::new_with_layer_configs(&ctx, sink_spec, &layer_cfgs).unwrap();
        let mut sink_full =
            ComposableKvCache::new_with_layer_configs(&ctx, sink_spec, &layer_cfgs).unwrap();
        let mut sink_margin =
            ComposableKvCache::new_with_layer_configs(&ctx, sink_spec, &layer_cfgs).unwrap();
        sink_margin.set_evict_rollback_margin_blocks(1);

        for c in [&mut sink_inc, &mut sink_step, &mut sink_margin] {
            c.init_sequence(1);
            c.begin_append(1, p_len).unwrap();
            for li in 0..num_layers {
                let qp = slice_dim(&ctx, &q_all[li], 0, 0, p_len).unwrap();
                let kp = slice_dim(&ctx, &k_all[li], 0, 0, p_len).unwrap();
                let vp = slice_dim(&ctx, &v_all[li], 0, 0, p_len).unwrap();
                let _ = c.append_prefill_layer(&ctx, li, 1, &qp, &kp, &vp).unwrap();
            }
        }
        sink_full.init_sequence(1);
        sink_full.begin_append(1, total_len).unwrap();
        for li in 0..num_layers {
            let _ = sink_full
                .prefill_layer(&ctx, li, 1, &q_all[li], &k_all[li], &v_all[li])
                .unwrap();
        }

        // Append [16..28) via append_prefill_layer vs 12 single-token decode steps.
        sink_inc.begin_append(1, c_len).unwrap();
        sink_margin.begin_append(1, c_len).unwrap();
        let mut step_outs = vec![Vec::new(); num_layers];
        for t in p_len..total_len {
            sink_step.begin_append(1, 1).unwrap();
            for li in 0..num_layers {
                let qt = slice_dim(&ctx, &q_all[li], 0, t, t + 1).unwrap();
                let kt = slice_dim(&ctx, &k_all[li], 0, t, t + 1).unwrap();
                let vt = slice_dim(&ctx, &v_all[li], 0, t, t + 1).unwrap();
                step_outs[li].push(
                    sink_step
                        .decode_layer_batch(&ctx, li, &[1], &qt, &kt, &vt)
                        .unwrap(),
                );
            }
        }
        for li in 0..num_layers {
            let qc = slice_dim(&ctx, &q_all[li], 0, p_len, total_len).unwrap();
            let kc = slice_dim(&ctx, &k_all[li], 0, p_len, total_len).unwrap();
            let vc = slice_dim(&ctx, &v_all[li], 0, p_len, total_len).unwrap();
            let inc_v = sink_inc
                .append_prefill_layer(&ctx, li, 1, &qc, &kc, &vc)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let margin_v = sink_margin
                .append_prefill_layer(&ctx, li, 1, &qc, &kc, &vc)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let refs: Vec<&DenseTensor> = step_outs[li].iter().collect();
            let step_v = cat_dim(&ctx, &refs, 0).unwrap().to_f32_vec(&ctx).unwrap();
            let err = max_abs_diff(&inc_v, &step_v);
            let m_err = max_abs_diff(&margin_v, &step_v);
            println!(
                "  [append_prefill PagedAttentionSink L{li}] err={err:.3e} used_blocks={} margin_blocks={}",
                sink_inc.layer_used_blocks(li),
                sink_margin.layer_used_blocks(li),
            );
            assert!(err < 1e-5, "PagedAttentionSink L{li} append err={err}");
            assert!(m_err < 1e-5, "PagedAttentionSink margin L{li} append err={m_err}");
            // Strictly O(sink + window) = (4 + 8) / 4 = 3 blocks!
            assert_eq!(sink_inc.layer_used_blocks(li), 3);
            assert_eq!(sink_inc.layer_kv_seq_len(1, li), 12);
            // Rollback margin = 1 retains 1 extra safety block (4 blocks total).
            assert_eq!(sink_margin.layer_used_blocks(li), 4);
        }
        assert!(sink_inc.memory_stats().window_evictions > 0);

        // Subsequent decode parity vs single full prefill(0..28).
        for step in &dec_steps_t {
            sink_inc.begin_append(1, 1).unwrap();
            sink_full.begin_append(1, 1).unwrap();
            for li in 0..num_layers {
                let (ref qd, ref kd, ref vd) = step[li];
                let d_inc = sink_inc
                    .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                let d_full = sink_full
                    .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                assert!(
                    max_abs_diff(&d_inc, &d_full) < 1e-5,
                    "PagedAttentionSink L{li} post-append decode mismatch"
                );
            }
        }
    }

    // 4. DuoSplit incremental prefill + decode parity.
    {
        let profile = make_duo_half_profile(num_layers, h_kv, 4, 8);
        let mut duo_inc = ComposableKvCache::new_with_duo_profile(
            &ctx,
            paged_f32_spec,
            &layer_cfgs,
            profile.clone(),
        )
        .unwrap();
        let mut duo_full =
            ComposableKvCache::new_with_duo_profile(&ctx, paged_f32_spec, &layer_cfgs, profile)
                .unwrap();

        duo_full.init_sequence(1);
        duo_full.begin_append(1, total_len).unwrap();
        for li in 0..num_layers {
            let _ = duo_full
                .prefill_layer(&ctx, li, 1, &q_all[li], &k_all[li], &v_all[li])
                .unwrap();
        }

        duo_inc.init_sequence(1);
        duo_inc.begin_append(1, p_len).unwrap();
        for li in 0..num_layers {
            let qp = slice_dim(&ctx, &q_all[li], 0, 0, p_len).unwrap();
            let kp = slice_dim(&ctx, &k_all[li], 0, 0, p_len).unwrap();
            let vp = slice_dim(&ctx, &v_all[li], 0, 0, p_len).unwrap();
            let _ = duo_inc
                .append_prefill_layer(&ctx, li, 1, &qp, &kp, &vp)
                .unwrap();
        }
        duo_inc.begin_append(1, c_len).unwrap();
        let ret_q_heads = (h_kv / 2) * (h_q / h_kv);
        for li in 0..num_layers {
            let qc = slice_dim(&ctx, &q_all[li], 0, p_len, total_len).unwrap();
            let kc = slice_dim(&ctx, &k_all[li], 0, p_len, total_len).unwrap();
            let vc = slice_dim(&ctx, &v_all[li], 0, p_len, total_len).unwrap();
            let out_c = duo_inc
                .append_prefill_layer(&ctx, li, 1, &qc, &kc, &vc)
                .unwrap();
            let out_ret = slice_dim(&ctx, &out_c, 1, 0, ret_q_heads)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let ref_t = DenseTensor::from_f32_slice(
                &ctx,
                &[c_len as i64, h_q as i64, head_dim as i64],
                &ref_pref_tail[li],
            )
            .unwrap();
            let ref_ret = slice_dim(&ctx, &ref_t, 1, 0, ret_q_heads)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let err = max_abs_diff(&out_ret, &ref_ret);
            println!("  [append_prefill DuoSplit L{li}] retrieval_max_err={err:.3e}");
            assert!(err < 1e-5, "DuoSplit L{li} retrieval append_prefill err={err}");
        }
        assert!(duo_inc.memory_stats().window_evictions > 0);
        for step in &dec_steps_t {
            duo_inc.begin_append(1, 1).unwrap();
            duo_full.begin_append(1, 1).unwrap();
            for li in 0..num_layers {
                let (ref qd, ref kd, ref vd) = step[li];
                let d_inc = duo_inc
                    .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                let d_full = duo_full
                    .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                assert!(
                    max_abs_diff(&d_inc, &d_full) < 1e-5,
                    "DuoSplit L{li} post-append decode mismatch"
                );
            }
        }
    }

    // 5. MlaLatentKvCache incremental append_prefill_layer across FusedF32, SplitF32, and TQ3_QJL.
    let mla_cases = [
        ("FusedF32", 32usize, 16usize, KvCompressionCodec::F32),
        ("SplitF32", 480usize, 64usize, KvCompressionCodec::F32),
        ("TQ3_QJL", 64usize, 16usize, KvCompressionCodec::TurboQuant3BitQjl),
    ];
    for (label, r, d_pe, codec) in mla_cases {
        let scale = 1.0f32 / ((r + d_pe) as f32).sqrt();
        let qa = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, 4, r as i64],
            &pseudo_vec(total_len * 4 * r, 8101),
        )
        .unwrap();
        let qp = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, 4, d_pe as i64],
            &pseudo_vec(total_len * 4 * d_pe, 8102),
        )
        .unwrap();
        let ck = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, r as i64],
            &pseudo_vec(total_len * r, 8103),
        )
        .unwrap();
        let kp = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, d_pe as i64],
            &pseudo_vec(total_len * d_pe, 8104),
        )
        .unwrap();

        let mut mla_full = MlaLatentKvCache::new(&ctx, 1, r, d_pe, 4, 24, codec).unwrap();
        let mut mla_inc = MlaLatentKvCache::new(&ctx, 1, r, d_pe, 4, 24, codec).unwrap();
        mla_full.init_sequence(1);
        mla_full.begin_append(1, total_len).unwrap();
        let o_full = mla_full
            .append_prefill_layer(&ctx, 0, 1, &qa, Some(&qp), &ck, Some(&kp), scale)
            .unwrap();
        let o_full_tail = slice_dim(&ctx, &o_full, 0, p_len, total_len)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();

        mla_inc.init_sequence(1);
        mla_inc.begin_append(1, p_len).unwrap();
        let _ = mla_inc
            .append_prefill_layer(
                &ctx,
                0,
                1,
                &slice_dim(&ctx, &qa, 0, 0, p_len).unwrap(),
                Some(&slice_dim(&ctx, &qp, 0, 0, p_len).unwrap()),
                &slice_dim(&ctx, &ck, 0, 0, p_len).unwrap(),
                Some(&slice_dim(&ctx, &kp, 0, 0, p_len).unwrap()),
                scale,
            )
            .unwrap();
        mla_inc.begin_append(1, c_len).unwrap();
        let o_inc_tail = mla_inc
            .append_prefill_layer(
                &ctx,
                0,
                1,
                &slice_dim(&ctx, &qa, 0, p_len, total_len).unwrap(),
                Some(&slice_dim(&ctx, &qp, 0, p_len, total_len).unwrap()),
                &slice_dim(&ctx, &ck, 0, p_len, total_len).unwrap(),
                Some(&slice_dim(&ctx, &kp, 0, p_len, total_len).unwrap()),
                scale,
            )
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let err = max_abs_diff(&o_full_tail, &o_inc_tail);
        println!("  [append_prefill MLA {label}] max_err={err:.3e}");
        assert!(err < 1e-5, "MLA {label} append_prefill err={err}");

        // Follow-up decode parity
        let qd_a = DenseTensor::from_f32_slice(&ctx, &[1, 4, r as i64], &pseudo_vec(4 * r, 8201))
            .unwrap();
        let qd_p =
            DenseTensor::from_f32_slice(&ctx, &[1, 4, d_pe as i64], &pseudo_vec(4 * d_pe, 8202))
                .unwrap();
        let d_full = mla_full
            .attend_absorbed_decode(&ctx, 0, &[1], &qd_a, Some(&qd_p), scale)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let d_inc = mla_inc
            .attend_absorbed_decode(&ctx, 0, &[1], &qd_a, Some(&qd_p), scale)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        assert!(max_abs_diff(&d_full, &d_inc) < 1e-5);
    }
}

#[test]
fn fork_sequence_cow_isolation_and_divergence() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (num_layers, h_q, h_kv, head_dim) = (2usize, 8usize, 4usize, 64usize);
    let pref_len = 16usize;
    let br_len = 10usize;
    let total_len = pref_len + br_len;
    let layer_cfgs = vec![LayerKvConfig::uniform(h_kv, head_dim); num_layers];

    // Prepare shared prefix + two distinct continuation branches + distinct decode probes.
    let mut pref_qkv = Vec::with_capacity(num_layers);
    let mut br_a_qkv = Vec::with_capacity(num_layers);
    let mut br_b_qkv = Vec::with_capacity(num_layers);
    let mut dec_a_qkv = Vec::with_capacity(num_layers);
    let mut dec_b_qkv = Vec::with_capacity(num_layers);
    let mut full_a_qkv = Vec::with_capacity(num_layers);
    let mut full_b_qkv = Vec::with_capacity(num_layers);

    for li in 0..num_layers {
        let s0 = 9000 + (li as u64) * 100;
        let pq = DenseTensor::from_f32_slice(&ctx, &[pref_len as i64, h_q as i64, head_dim as i64], &pseudo_vec(pref_len * h_q * head_dim, s0 + 1)).unwrap();
        let pk = DenseTensor::from_f32_slice(&ctx, &[pref_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(pref_len * h_kv * head_dim, s0 + 2)).unwrap();
        let pv = DenseTensor::from_f32_slice(&ctx, &[pref_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(pref_len * h_kv * head_dim, s0 + 3)).unwrap();

        let aq = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, h_q as i64, head_dim as i64], &pseudo_vec(br_len * h_q * head_dim, s0 + 11)).unwrap();
        let ak = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(br_len * h_kv * head_dim, s0 + 12)).unwrap();
        let av = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(br_len * h_kv * head_dim, s0 + 13)).unwrap();

        let bq = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, h_q as i64, head_dim as i64], &pseudo_vec(br_len * h_q * head_dim, s0 + 21)).unwrap();
        let bk = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(br_len * h_kv * head_dim, s0 + 22)).unwrap();
        let bv = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(br_len * h_kv * head_dim, s0 + 23)).unwrap();

        let daq = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, head_dim as i64], &pseudo_vec(h_q * head_dim, s0 + 31)).unwrap();
        let dak = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &pseudo_vec(h_kv * head_dim, s0 + 32)).unwrap();
        let dav = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &pseudo_vec(h_kv * head_dim, s0 + 33)).unwrap();

        let dbq = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, head_dim as i64], &pseudo_vec(h_q * head_dim, s0 + 41)).unwrap();
        let dbk = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &pseudo_vec(h_kv * head_dim, s0 + 42)).unwrap();
        let dbv = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &pseudo_vec(h_kv * head_dim, s0 + 43)).unwrap();

        full_a_qkv.push((
            cat_dim(&ctx, &[&pq, &aq], 0).unwrap(),
            cat_dim(&ctx, &[&pk, &ak], 0).unwrap(),
            cat_dim(&ctx, &[&pv, &av], 0).unwrap(),
        ));
        full_b_qkv.push((
            cat_dim(&ctx, &[&pq, &bq], 0).unwrap(),
            cat_dim(&ctx, &[&pk, &bk], 0).unwrap(),
            cat_dim(&ctx, &[&pv, &bv], 0).unwrap(),
        ));
        pref_qkv.push((pq, pk, pv));
        br_a_qkv.push((aq, ak, av));
        br_b_qkv.push((bq, bk, bv));
        dec_a_qkv.push((daq, dak, dav));
        dec_b_qkv.push((dbq, dbk, dbv));
    }

    // Helper closure to test any ComposableKvCache constructor end-to-end.
    let run_fork_check = |label: &str, mut cache: ComposableKvCache, mut ref_cache: ComposableKvCache| {
        // Fresh single-shot reference caches for branch A and branch B.
        ref_cache.init_sequence(101);
        ref_cache.init_sequence(102);
        ref_cache.begin_append(101, total_len).unwrap();
        ref_cache.begin_append(102, total_len).unwrap();
        for li in 0..num_layers {
            let (ref qa, ref ka, ref va) = full_a_qkv[li];
            let (ref qb, ref kb, ref vb) = full_b_qkv[li];
            let _ = ref_cache.prefill_layer(&ctx, li, 101, qa, ka, va).unwrap();
            let _ = ref_cache.prefill_layer(&ctx, li, 102, qb, kb, vb).unwrap();
        }
        ref_cache.begin_append(101, 1).unwrap();
        ref_cache.begin_append(102, 1).unwrap();
        let mut ref_out_a = Vec::with_capacity(num_layers);
        let mut ref_out_b = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let (ref daq, ref dak, ref dav) = dec_a_qkv[li];
            let (ref dbq, ref dbk, ref dbv) = dec_b_qkv[li];
            ref_out_a.push(
                ref_cache
                    .decode_layer_batch(&ctx, li, &[101], daq, dak, dav)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap(),
            );
            ref_out_b.push(
                ref_cache
                    .decode_layer_batch(&ctx, li, &[102], dbq, dbk, dbv)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap(),
            );
        }

        // Prefill src (seq 1) with shared 16-token prefix, then fork into dst (seq 2).
        cache.init_sequence(1);
        cache.begin_append(1, pref_len).unwrap();
        for li in 0..num_layers {
            let (ref pq, ref pk, ref pv) = pref_qkv[li];
            let _ = cache.prefill_layer(&ctx, li, 1, pq, pk, pv).unwrap();
        }
        cache.fork_sequence(&ctx, 1, 2).unwrap();
        // Re-forking onto existing dst (seq 2) must cleanly release prior dst blocks first.
        cache.fork_sequence(&ctx, 1, 2).unwrap();
        // Self-fork must be a safe no-op.
        cache.fork_sequence(&ctx, 1, 1).unwrap();
        assert_eq!(cache.kv_seq_len(1), cache.kv_seq_len(2));

        // Diverge src (1) with branch A and dst (2) with branch B!
        cache.begin_append(1, br_len).unwrap();
        cache.begin_append(2, br_len).unwrap();
        for li in 0..num_layers {
            let (ref aq, ref ak, ref av) = br_a_qkv[li];
            let (ref bq, ref bk, ref bv) = br_b_qkv[li];
            let _ = cache.append_prefill_layer(&ctx, li, 1, aq, ak, av).unwrap();
            let _ = cache.append_prefill_layer(&ctx, li, 2, bq, bk, bv).unwrap();
        }

        // Batched decode on both diverged sequences.
        cache.begin_append(1, 1).unwrap();
        cache.begin_append(2, 1).unwrap();
        for li in 0..num_layers {
            let (ref daq, ref dak, ref dav) = dec_a_qkv[li];
            let (ref dbq, ref dbk, ref dbv) = dec_b_qkv[li];
            let oa = cache
                .decode_layer_batch(&ctx, li, &[1], daq, dak, dav)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let ob = cache
                .decode_layer_batch(&ctx, li, &[2], dbq, dbk, dbv)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let err_a = max_abs_diff(&oa, &ref_out_a[li]);
            let err_b = max_abs_diff(&ob, &ref_out_b[li]);
            let div = max_abs_diff(&oa, &ob);
            println!("  [fork {label} L{li}] err_src={err_a:.3e} err_dst={err_b:.3e} divergence={div:.4}");
            assert!(err_a < 1e-5, "{label} L{li} src polluted by fork: err={err_a}");
            assert!(err_b < 1e-5, "{label} L{li} dst mismatch vs fresh prefill: err={err_b}");
            assert!(div > 1e-2, "{label} L{li} src & dst failed to diverge");
        }

        // Freeing src (1) must leave dst (2) completely intact; freeing dst (2) releases all blocks.
        cache.free_sequence(1);
        cache.begin_append(2, 1).unwrap();
        for li in 0..num_layers {
            let (ref dbq, ref dbk, ref dbv) = dec_b_qkv[li];
            let _ = cache
                .decode_layer_batch(&ctx, li, &[2], dbq, dbk, dbv)
                .unwrap();
        }
        cache.free_sequence(2);
        assert_eq!(cache.memory_stats().used_blocks, 0);
    };

    // 1. Paged+F32
    let s_pf32 = ServingComboSpec::new(
        AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 40, num_splits: 2 },
        KvCompressionCodec::F32,
    ).unwrap();
    run_fork_check(
        "Paged+F32",
        ComposableKvCache::new_with_layer_configs(&ctx, s_pf32, &layer_cfgs).unwrap(),
        ComposableKvCache::new_with_layer_configs(&ctx, s_pf32, &layer_cfgs).unwrap(),
    );

    // 2. Paged+TQ3_QJL
    let s_ptq3 = ServingComboSpec::new(
        AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 40, num_splits: 2 },
        KvCompressionCodec::TurboQuant3BitQjl,
    ).unwrap();
    run_fork_check(
        "Paged+TQ3_QJL",
        ComposableKvCache::new_with_layer_configs(&ctx, s_ptq3, &layer_cfgs).unwrap(),
        ComposableKvCache::new_with_layer_configs(&ctx, s_ptq3, &layer_cfgs).unwrap(),
    );

    // 3. Flash+F32 (linear CoW handle clone)
    let s_flash = ServingComboSpec::new(
        AttentionExecutionMode::FlashAttention,
        KvCompressionCodec::F32,
    ).unwrap();
    run_fork_check(
        "Flash+F32",
        ComposableKvCache::new_with_layer_configs(&ctx, s_flash, &layer_cfgs).unwrap(),
        ComposableKvCache::new_with_layer_configs(&ctx, s_flash, &layer_cfgs).unwrap(),
    );

    // 4. DuoSplit
    let profile = make_duo_half_profile(num_layers, h_kv, 4, 8);
    run_fork_check(
        "DuoSplit",
        ComposableKvCache::new_with_duo_profile(&ctx, s_pf32, &layer_cfgs, profile.clone()).unwrap(),
        ComposableKvCache::new_with_duo_profile(&ctx, s_pf32, &layer_cfgs, profile).unwrap(),
    );

    // 5. MlaLatentKvCache fork isolation across FusedF32 & TurboQuant3BitQjl
    for (label, codec) in [
        ("MLA-FusedF32", KvCompressionCodec::F32),
        ("MLA-TQ3_QJL", KvCompressionCodec::TurboQuant3BitQjl),
    ] {
        let (r, d_pe) = (32usize, 16usize);
        let scale = 1.0f32 / ((r + d_pe) as f32).sqrt();
        let mut mla = MlaLatentKvCache::new(&ctx, num_layers, r, d_pe, 4, 40, codec).unwrap();
        let mut mla_ref = MlaLatentKvCache::new(&ctx, num_layers, r, d_pe, 4, 40, codec).unwrap();

        let p_qa = DenseTensor::from_f32_slice(&ctx, &[pref_len as i64, 4, r as i64], &pseudo_vec(pref_len * 4 * r, 9501)).unwrap();
        let p_qp = DenseTensor::from_f32_slice(&ctx, &[pref_len as i64, 4, d_pe as i64], &pseudo_vec(pref_len * 4 * d_pe, 9502)).unwrap();
        let p_ck = DenseTensor::from_f32_slice(&ctx, &[pref_len as i64, r as i64], &pseudo_vec(pref_len * r, 9503)).unwrap();
        let p_kp = DenseTensor::from_f32_slice(&ctx, &[pref_len as i64, d_pe as i64], &pseudo_vec(pref_len * d_pe, 9504)).unwrap();

        let a_qa = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, 4, r as i64], &pseudo_vec(br_len * 4 * r, 9601)).unwrap();
        let a_qp = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, 4, d_pe as i64], &pseudo_vec(br_len * 4 * d_pe, 9602)).unwrap();
        let a_ck = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, r as i64], &pseudo_vec(br_len * r, 9603)).unwrap();
        let a_kp = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, d_pe as i64], &pseudo_vec(br_len * d_pe, 9604)).unwrap();

        let b_qa = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, 4, r as i64], &pseudo_vec(br_len * 4 * r, 9701)).unwrap();
        let b_qp = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, 4, d_pe as i64], &pseudo_vec(br_len * 4 * d_pe, 9702)).unwrap();
        let b_ck = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, r as i64], &pseudo_vec(br_len * r, 9703)).unwrap();
        let b_kp = DenseTensor::from_f32_slice(&ctx, &[br_len as i64, d_pe as i64], &pseudo_vec(br_len * d_pe, 9704)).unwrap();

        let fa_qa = cat_dim(&ctx, &[&p_qa, &a_qa], 0).unwrap();
        let fa_qp = cat_dim(&ctx, &[&p_qp, &a_qp], 0).unwrap();
        let fa_ck = cat_dim(&ctx, &[&p_ck, &a_ck], 0).unwrap();
        let fa_kp = cat_dim(&ctx, &[&p_kp, &a_kp], 0).unwrap();

        let fb_qa = cat_dim(&ctx, &[&p_qa, &b_qa], 0).unwrap();
        let fb_qp = cat_dim(&ctx, &[&p_qp, &b_qp], 0).unwrap();
        let fb_ck = cat_dim(&ctx, &[&p_ck, &b_ck], 0).unwrap();
        let fb_kp = cat_dim(&ctx, &[&p_kp, &b_kp], 0).unwrap();

        mla_ref.init_sequence(101);
        mla_ref.init_sequence(102);
        mla_ref.begin_append(101, total_len).unwrap();
        mla_ref.begin_append(102, total_len).unwrap();
        for li in 0..num_layers {
            let _ = mla_ref.append_prefill_layer(&ctx, li, 101, &fa_qa, Some(&fa_qp), &fa_ck, Some(&fa_kp), scale).unwrap();
            let _ = mla_ref.append_prefill_layer(&ctx, li, 102, &fb_qa, Some(&fb_qp), &fb_ck, Some(&fb_kp), scale).unwrap();
        }

        mla.init_sequence(1);
        mla.begin_append(1, pref_len).unwrap();
        for li in 0..num_layers {
            let _ = mla.append_prefill_layer(&ctx, li, 1, &p_qa, Some(&p_qp), &p_ck, Some(&p_kp), scale).unwrap();
        }
        mla.fork_sequence(&ctx, 1, 2).unwrap();
        assert_eq!(mla.kv_seq_len(1), pref_len);
        assert_eq!(mla.kv_seq_len(2), pref_len);

        mla.begin_append(1, br_len).unwrap();
        mla.begin_append(2, br_len).unwrap();
        for li in 0..num_layers {
            let _ = mla.append_prefill_layer(&ctx, li, 1, &a_qa, Some(&a_qp), &a_ck, Some(&a_kp), scale).unwrap();
            let _ = mla.append_prefill_layer(&ctx, li, 2, &b_qa, Some(&b_qp), &b_ck, Some(&b_kp), scale).unwrap();
        }

        let probe_qa = DenseTensor::from_f32_slice(&ctx, &[1, 4, r as i64], &pseudo_vec(4 * r, 9801)).unwrap();
        let probe_qp = DenseTensor::from_f32_slice(&ctx, &[1, 4, d_pe as i64], &pseudo_vec(4 * d_pe, 9802)).unwrap();
        for li in 0..num_layers {
            let o1 = mla.attend_absorbed_decode(&ctx, li, &[1], &probe_qa, Some(&probe_qp), scale).unwrap().to_f32_vec(&ctx).unwrap();
            let o2 = mla.attend_absorbed_decode(&ctx, li, &[2], &probe_qa, Some(&probe_qp), scale).unwrap().to_f32_vec(&ctx).unwrap();
            let r1 = mla_ref.attend_absorbed_decode(&ctx, li, &[101], &probe_qa, Some(&probe_qp), scale).unwrap().to_f32_vec(&ctx).unwrap();
            let r2 = mla_ref.attend_absorbed_decode(&ctx, li, &[102], &probe_qa, Some(&probe_qp), scale).unwrap().to_f32_vec(&ctx).unwrap();
            let err1 = max_abs_diff(&o1, &r1);
            let err2 = max_abs_diff(&o2, &r2);
            let div = max_abs_diff(&o1, &o2);
            println!("  [fork {label} L{li}] err_src={err1:.3e} err_dst={err2:.3e} divergence={div:.4}");
            assert!(err1 < 1e-5 && err2 < 1e-5);
            assert!(div > 1e-2);
        }
        mla.free_sequence(1);
        mla.free_sequence(2);
        assert_eq!(mla.memory_stats().used_blocks, 0);
    }

    // 6. Verify transactional OOM rollback on fork_sequence (zero leaked blocks).
    {
        let tight = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention { block_size: 4, num_blocks: 6, num_splits: 2 },
            KvCompressionCodec::F32,
        ).unwrap();
        let mut tc = ComposableKvCache::new_with_layer_configs(&ctx, tight, &layer_cfgs).unwrap();
        tc.init_sequence(1);
        tc.begin_append(1, pref_len).unwrap();
        for li in 0..num_layers {
            let (ref pq, ref pk, ref pv) = pref_qkv[li];
            let _ = tc.prefill_layer(&ctx, li, 1, pq, pk, pv).unwrap();
        }
        assert_eq!(tc.layer_free_blocks(0), 2);
        assert_eq!(tc.layer_free_blocks(1), 2);
        let err = tc.fork_sequence(&ctx, 1, 2).unwrap_err();
        assert!(matches!(err, ServeError::KvPoolExhausted { requested: 4, free: 2 }));
        // Free blocks remain untouched across all layers!
        assert_eq!(tc.layer_free_blocks(0), 2);
        assert_eq!(tc.layer_free_blocks(1), 2);
        assert_eq!(tc.kv_seq_len(2), 0);

        let mut tmla = MlaLatentKvCache::new(&ctx, 2, 32, 16, 4, 6, KvCompressionCodec::F32).unwrap();
        tmla.init_sequence(1);
        tmla.begin_append(1, pref_len).unwrap();
        assert_eq!(tmla.memory_stats().free_blocks, 2);
        let merr = tmla.fork_sequence(&ctx, 1, 2).unwrap_err();
        assert!(matches!(merr, ServeError::KvPoolExhausted { requested: 4, free: 2 }));
        assert_eq!(tmla.memory_stats().free_blocks, 2);
    }
}

#[test]
fn cascade_prefix_lse_merge_zero_copy_rag_parity() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (num_layers, h_q, h_kv, head_dim) = (2usize, 8usize, 4usize, 64usize);
    let pref_len = 48usize;
    let suff_pre_len = 15usize; // 15 prefilled suffix tokens + 1 cascade-decoded token = 16 suffix tokens (64 total!)
    let extra_dec_steps = 2usize; // +2 more multi-step cascade decode rounds (up to 66 tokens)
    let layer_cfgs = vec![LayerKvConfig::uniform(h_kv, head_dim); num_layers];

    // Generate shared 48-token prefix + two distinct 15-token suffix prefills + 3 decode steps per suffix.
    let mut pref_qkv = Vec::with_capacity(num_layers);
    let mut suff_a_qkv = Vec::with_capacity(num_layers);
    let mut suff_b_qkv = Vec::with_capacity(num_layers);
    let mut cat_a_qkv = Vec::with_capacity(num_layers);
    let mut cat_b_qkv = Vec::with_capacity(num_layers);
    let mut dec_batches = Vec::with_capacity(1 + extra_dec_steps);

    for li in 0..num_layers {
        let s0 = 11000 + (li as u64) * 100;
        let pq = DenseTensor::from_f32_slice(&ctx, &[pref_len as i64, h_q as i64, head_dim as i64], &pseudo_vec(pref_len * h_q * head_dim, s0 + 1)).unwrap();
        let pk = DenseTensor::from_f32_slice(&ctx, &[pref_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(pref_len * h_kv * head_dim, s0 + 2)).unwrap();
        let pv = DenseTensor::from_f32_slice(&ctx, &[pref_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(pref_len * h_kv * head_dim, s0 + 3)).unwrap();

        let aq = DenseTensor::from_f32_slice(&ctx, &[suff_pre_len as i64, h_q as i64, head_dim as i64], &pseudo_vec(suff_pre_len * h_q * head_dim, s0 + 11)).unwrap();
        let ak = DenseTensor::from_f32_slice(&ctx, &[suff_pre_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(suff_pre_len * h_kv * head_dim, s0 + 12)).unwrap();
        let av = DenseTensor::from_f32_slice(&ctx, &[suff_pre_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(suff_pre_len * h_kv * head_dim, s0 + 13)).unwrap();

        let bq = DenseTensor::from_f32_slice(&ctx, &[suff_pre_len as i64, h_q as i64, head_dim as i64], &pseudo_vec(suff_pre_len * h_q * head_dim, s0 + 21)).unwrap();
        let bk = DenseTensor::from_f32_slice(&ctx, &[suff_pre_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(suff_pre_len * h_kv * head_dim, s0 + 22)).unwrap();
        let bv = DenseTensor::from_f32_slice(&ctx, &[suff_pre_len as i64, h_kv as i64, head_dim as i64], &pseudo_vec(suff_pre_len * h_kv * head_dim, s0 + 23)).unwrap();

        cat_a_qkv.push((
            cat_dim(&ctx, &[&pq, &aq], 0).unwrap(),
            cat_dim(&ctx, &[&pk, &ak], 0).unwrap(),
            cat_dim(&ctx, &[&pv, &av], 0).unwrap(),
        ));
        cat_b_qkv.push((
            cat_dim(&ctx, &[&pq, &bq], 0).unwrap(),
            cat_dim(&ctx, &[&pk, &bk], 0).unwrap(),
            cat_dim(&ctx, &[&pv, &bv], 0).unwrap(),
        ));
        pref_qkv.push((pq, pk, pv));
        suff_a_qkv.push((aq, ak, av));
        suff_b_qkv.push((bq, bk, bv));
    }

    for step in 0..(1 + extra_dec_steps) {
        let mut layer_step = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let s0 = 12000 + (step as u64) * 50 + (li as u64) * 10;
            let qb = DenseTensor::from_f32_slice(&ctx, &[2, h_q as i64, head_dim as i64], &pseudo_vec(2 * h_q * head_dim, s0 + 1)).unwrap();
            let kb = DenseTensor::from_f32_slice(&ctx, &[2, h_kv as i64, head_dim as i64], &pseudo_vec(2 * h_kv * head_dim, s0 + 2)).unwrap();
            let vb = DenseTensor::from_f32_slice(&ctx, &[2, h_kv as i64, head_dim as i64], &pseudo_vec(2 * h_kv * head_dim, s0 + 3)).unwrap();
            layer_step.push((qb, kb, vb));
        }
        dec_batches.push(layer_step);
    }

    // 1. CascadePrefixPaged+F32 and CascadePrefixPaged+TQ3_QJL vs full 64-token PagedAttention.
    let mut ref_f32_first_step = Vec::with_capacity(num_layers);
    for codec in [KvCompressionCodec::F32, KvCompressionCodec::TurboQuant3BitQjl] {
        let cascade_spec = ServingComboSpec::new(
            AttentionExecutionMode::CascadePrefixPaged {
                block_size: 4,
                num_blocks: 48,
                num_splits: 2,
            },
            codec,
        )
        .unwrap();
        let ref_spec = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size: 4,
                num_blocks: 48,
                num_splits: 2,
            },
            codec,
        )
        .unwrap();

        let mut casc =
            ComposableKvCache::new_with_layer_configs(&ctx, cascade_spec, &layer_cfgs).unwrap();
        let mut full =
            ComposableKvCache::new_with_layer_configs(&ctx, ref_spec, &layer_cfgs).unwrap();

        // Store shared 48-token prefix ONCE in seq 10, and distinct 15-token suffixes in seq 20 & 21.
        casc.init_sequence(10);
        casc.init_sequence(20);
        casc.init_sequence(21);
        casc.begin_append(10, pref_len).unwrap();
        casc.begin_append(20, suff_pre_len).unwrap();
        casc.begin_append(21, suff_pre_len).unwrap();

        full.init_sequence(20);
        full.init_sequence(21);
        full.begin_append(20, pref_len + suff_pre_len).unwrap();
        full.begin_append(21, pref_len + suff_pre_len).unwrap();

        for li in 0..num_layers {
            let (ref pq, ref pk, ref pv) = pref_qkv[li];
            let (ref aq, ref ak, ref av) = suff_a_qkv[li];
            let (ref bq, ref bk, ref bv) = suff_b_qkv[li];
            let _ = casc.prefill_layer(&ctx, li, 10, pq, pk, pv).unwrap();
            let _ = casc.prefill_layer(&ctx, li, 20, aq, ak, av).unwrap();
            let _ = casc.prefill_layer(&ctx, li, 21, bq, bk, bv).unwrap();

            let (ref caq, ref cak, ref cav) = cat_a_qkv[li];
            let (ref cbq, ref cbk, ref cbv) = cat_b_qkv[li];
            let _ = full.prefill_layer(&ctx, li, 20, caq, cak, cav).unwrap();
            let _ = full.prefill_layer(&ctx, li, 21, cbq, cbk, cbv).unwrap();
        }

        for (step_idx, step_layers) in dec_batches.iter().enumerate() {
            casc.begin_append(20, 1).unwrap();
            casc.begin_append(21, 1).unwrap();
            full.begin_append(20, 1).unwrap();
            full.begin_append(21, 1).unwrap();

            for li in 0..num_layers {
                let (ref qb, ref kb, ref vb) = step_layers[li];
                let o_casc = casc
                    .attend_cascade_prefix_batch(&ctx, li, 10, &[20, 21], qb, kb, vb)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                let o_full = full
                    .decode_layer_batch(&ctx, li, &[20, 21], qb, kb, vb)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                let err = max_abs_diff(&o_casc, &o_full);
                if step_idx == 0 {
                    if codec == KvCompressionCodec::F32 {
                        ref_f32_first_step.push(o_full.clone());
                        println!("  [cascade_lse F32 L{li} 48+16=64] max_err={err:.3e}");
                        assert!(err < 1e-5, "CascadePrefixPaged+F32 L{li} max_err={err}");
                    } else {
                        let cos_vs_f32 = cosine_sim(&ref_f32_first_step[li], &o_casc);
                        println!(
                            "  [cascade_lse TQ3_QJL L{li} 48+16=64] max_err_vs_concat_tq3={err:.3e} cos_vs_f32={cos_vs_f32:.5}"
                        );
                        assert!(err < 1e-4, "CascadePrefixPaged+TQ3_QJL L{li} merge err={err}");
                        assert!(cos_vs_f32 > 0.93, "CascadePrefixPaged+TQ3_QJL L{li} cos={cos_vs_f32}");
                    }
                } else {
                    let tol = if codec == KvCompressionCodec::F32 { 1e-5 } else { 1e-4 };
                    assert!(err < tol, "step={step_idx} codec={} L{li} err={err}", codec.as_str());
                }
            }

            // At step 0 (48 + 16 = 64 tokens each), assert ZERO prefix block duplication!
            if step_idx == 0 {
                assert_eq!(casc.kv_seq_len(10), pref_len);
                assert_eq!(casc.kv_seq_len(20), 16);
                assert_eq!(casc.kv_seq_len(21), 16);
                for li in 0..num_layers {
                    assert_eq!(casc.seq_layer_block_count(10, li), 12); // 48 / 4
                    assert_eq!(casc.seq_layer_block_count(20, li), 4);  // 16 / 4
                    assert_eq!(casc.seq_layer_block_count(21, li), 4);  // 16 / 4
                    assert_eq!(casc.layer_used_blocks(li), 20);         // vs 32 blocks in `full`!
                    assert_eq!(full.layer_used_blocks(li), 32);
                }
            }
        }
    }

    // 2. DuoSplit delegation over CascadePrefixPaged+F32 (retrieval heads exact match vs 64-token concat).
    {
        let cascade_spec = ServingComboSpec::new(
            AttentionExecutionMode::CascadePrefixPaged {
                block_size: 4,
                num_blocks: 48,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
        )
        .unwrap();
        let profile = make_duo_half_profile(num_layers, h_kv, 4, 8);
        let mut duo_casc = ComposableKvCache::new_with_duo_profile(
            &ctx,
            cascade_spec,
            &layer_cfgs,
            profile,
        )
        .unwrap();
        duo_casc.init_sequence(10);
        duo_casc.init_sequence(20);
        duo_casc.init_sequence(21);
        duo_casc.begin_append(10, pref_len).unwrap();
        duo_casc.begin_append(20, suff_pre_len).unwrap();
        duo_casc.begin_append(21, suff_pre_len).unwrap();
        for li in 0..num_layers {
            let (ref pq, ref pk, ref pv) = pref_qkv[li];
            let (ref aq, ref ak, ref av) = suff_a_qkv[li];
            let (ref bq, ref bk, ref bv) = suff_b_qkv[li];
            let _ = duo_casc.prefill_layer(&ctx, li, 10, pq, pk, pv).unwrap();
            let _ = duo_casc.prefill_layer(&ctx, li, 20, aq, ak, av).unwrap();
            let _ = duo_casc.prefill_layer(&ctx, li, 21, bq, bk, bv).unwrap();
        }
        duo_casc.begin_append(20, 1).unwrap();
        duo_casc.begin_append(21, 1).unwrap();
        let ret_q_heads = (h_kv / 2) * (h_q / h_kv);
        for li in 0..num_layers {
            let (ref qb, ref kb, ref vb) = dec_batches[0][li];
            let o_duo = duo_casc
                .attend_cascade_prefix_batch(&ctx, li, 10, &[20, 21], qb, kb, vb)
                .unwrap();
            let o_duo_ret = slice_dim(&ctx, &o_duo, 1, 0, ret_q_heads)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let ref_t = DenseTensor::from_f32_slice(
                &ctx,
                &[2, h_q as i64, head_dim as i64],
                &ref_f32_first_step[li],
            )
            .unwrap();
            let ref_ret = slice_dim(&ctx, &ref_t, 1, 0, ret_q_heads)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let err = max_abs_diff(&o_duo_ret, &ref_ret);
            println!("  [cascade_lse DuoSplit L{li}] retrieval_max_err={err:.3e}");
            assert!(err < 1e-5, "DuoSplit cascade L{li} retrieval err={err}");
        }
    }

    // 3. Non-paged mode cleanly rejects attend_cascade_prefix_batch.
    {
        let flash_spec = ServingComboSpec::new(
            AttentionExecutionMode::FlashAttention,
            KvCompressionCodec::F32,
        )
        .unwrap();
        let mut fc =
            ComposableKvCache::new_with_layer_configs(&ctx, flash_spec, &layer_cfgs).unwrap();
        fc.init_sequence(10);
        fc.init_sequence(20);
        let (ref qb, ref kb, ref vb) = dec_batches[0][0];
        let q1 = slice_dim(&ctx, qb, 0, 0, 1).unwrap();
        let k1 = slice_dim(&ctx, kb, 0, 0, 1).unwrap();
        let v1 = slice_dim(&ctx, vb, 0, 0, 1).unwrap();
        assert!(matches!(
            fc.attend_cascade_prefix_batch(&ctx, 0, 10, &[20], &q1, &k1, &v1),
            Err(ServeError::InvalidConfig { .. })
        ));
    }
}

#[test]
fn two_stage_chunked_append_prefill_exact_parity_vs_full_and_verify() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (num_layers, h_q, h_kv, head_dim) = (2usize, 8usize, 4usize, 64usize);
    let p_len = 48usize;
    let c_len = 32usize;
    let total_len = p_len + c_len; // 80 tokens
    let dec_steps = 3usize;
    let layer_cfgs = vec![LayerKvConfig::uniform(h_kv, head_dim); num_layers];

    // Generate deterministic 80-token full Q/K/V + 3 follow-up decode steps.
    let mut q_all = Vec::with_capacity(num_layers);
    let mut k_all = Vec::with_capacity(num_layers);
    let mut v_all = Vec::with_capacity(num_layers);
    for li in 0..num_layers {
        let s0 = 13000 + (li as u64) * 100;
        q_all.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[total_len as i64, h_q as i64, head_dim as i64],
                &pseudo_vec(total_len * h_q * head_dim, s0 + 1),
            )
            .unwrap(),
        );
        k_all.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[total_len as i64, h_kv as i64, head_dim as i64],
                &pseudo_vec(total_len * h_kv * head_dim, s0 + 2),
            )
            .unwrap(),
        );
        v_all.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[total_len as i64, h_kv as i64, head_dim as i64],
                &pseudo_vec(total_len * h_kv * head_dim, s0 + 3),
            )
            .unwrap(),
        );
    }
    let mut dec_steps_t = Vec::with_capacity(dec_steps);
    for step in 0..dec_steps {
        let mut per_layer = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let s0 = 13500 + (step as u64) * 50 + (li as u64) * 10;
            per_layer.push((
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[1, h_q as i64, head_dim as i64],
                    &pseudo_vec(h_q * head_dim, s0 + 1),
                )
                .unwrap(),
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[1, h_kv as i64, head_dim as i64],
                    &pseudo_vec(h_kv * head_dim, s0 + 2),
                )
                .unwrap(),
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[1, h_kv as i64, head_dim as i64],
                    &pseudo_vec(h_kv * head_dim, s0 + 3),
                )
                .unwrap(),
            ));
        }
        dec_steps_t.push(per_layer);
    }

    // 1. Single-shot reference prefill(80) with Paged+F32.
    let paged_f32_spec = ServingComboSpec::new(
        AttentionExecutionMode::PagedAttention {
            block_size: 8,
            num_blocks: 32,
            num_splits: 2,
        },
        KvCompressionCodec::F32,
    )
    .unwrap();
    let mut ref_full =
        ComposableKvCache::new_with_layer_configs(&ctx, paged_f32_spec, &layer_cfgs).unwrap();
    assert_eq!(ref_full.chunked_two_stage_threshold, 16);
    ref_full.init_sequence(1);
    ref_full.begin_append(1, total_len).unwrap();
    let mut ref_tail = Vec::with_capacity(num_layers);
    for li in 0..num_layers {
        let out_full = ref_full
            .prefill_layer(&ctx, li, 1, &q_all[li], &k_all[li], &v_all[li])
            .unwrap();
        ref_tail.push(
            slice_dim(&ctx, &out_full, 0, p_len, total_len)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap(),
        );
    }
    let mut ref_dec = vec![Vec::new(); num_layers];
    for step in &dec_steps_t {
        ref_full.begin_append(1, 1).unwrap();
        for li in 0..num_layers {
            let (ref qd, ref kd, ref vd) = step[li];
            ref_dec[li] = ref_full
                .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
        }
    }

    // 2. Compare prefill(48) + append_prefill(32) [2-stage cascade_merge_lse] vs full prefill(80)
    //    AND vs verify_layer_causal path (threshold = usize::MAX) across Paged+F32,
    //    CascadePrefixPaged+F32, Paged+Fp8E4M3PerToken, and Paged+TurboQuant3BitQjl.
    let specs = [
        ("Paged+F32", paged_f32_spec, true, 0.999999f64),
        (
            "CascadePrefixPaged+F32",
            ServingComboSpec::new(
                AttentionExecutionMode::CascadePrefixPaged {
                    block_size: 8,
                    num_blocks: 32,
                    num_splits: 2,
                },
                KvCompressionCodec::F32,
            )
            .unwrap(),
            true,
            0.999999f64,
        ),
        (
            "Paged+Fp8E4M3PerToken",
            ServingComboSpec::new(
                AttentionExecutionMode::PagedAttention {
                    block_size: 8,
                    num_blocks: 32,
                    num_splits: 2,
                },
                KvCompressionCodec::Fp8E4M3PerToken,
            )
            .unwrap(),
            false,
            0.995f64,
        ),
        (
            "Paged+TQ3_QJL",
            ServingComboSpec::new(
                AttentionExecutionMode::PagedAttention {
                    block_size: 8,
                    num_blocks: 32,
                    num_splits: 2,
                },
                KvCompressionCodec::TurboQuant3BitQjl,
            )
            .unwrap(),
            false,
            0.94f64,
        ),
    ];

    for (label, spec, is_exact_f32, min_cos) in specs {
        let mut two_stage =
            ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();
        let mut verify_path =
            ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();
        verify_path.set_chunked_two_stage_threshold(usize::MAX);
        let mut single =
            ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();

        single.init_sequence(1);
        single.begin_append(1, total_len).unwrap();
        for li in 0..num_layers {
            let _ = single
                .prefill_layer(&ctx, li, 1, &q_all[li], &k_all[li], &v_all[li])
                .unwrap();
        }

        for c in [&mut two_stage, &mut verify_path] {
            c.init_sequence(1);
            c.begin_append(1, p_len).unwrap();
            for li in 0..num_layers {
                let qp = slice_dim(&ctx, &q_all[li], 0, 0, p_len).unwrap();
                let kp = slice_dim(&ctx, &k_all[li], 0, 0, p_len).unwrap();
                let vp = slice_dim(&ctx, &v_all[li], 0, 0, p_len).unwrap();
                let _ = c.prefill_layer(&ctx, li, 1, &qp, &kp, &vp).unwrap();
                assert_eq!(c.layer_kv_seq_len(1, li), p_len);
            }
            c.begin_append(1, c_len).unwrap();
        }

        for li in 0..num_layers {
            let qc = slice_dim(&ctx, &q_all[li], 0, p_len, total_len).unwrap();
            let kc = slice_dim(&ctx, &k_all[li], 0, p_len, total_len).unwrap();
            let vc = slice_dim(&ctx, &v_all[li], 0, p_len, total_len).unwrap();
            let out_2s = two_stage
                .append_prefill_layer(&ctx, li, 1, &qc, &kc, &vc)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let out_vf = verify_path
                .append_prefill_layer(&ctx, li, 1, &qc, &kc, &vc)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_eq!(two_stage.layer_kv_seq_len(1, li), total_len);
            assert_eq!(two_stage.layer_used_blocks(li), total_len.div_ceil(8));

            if is_exact_f32 {
                let err_full = max_abs_diff(&ref_tail[li], &out_2s);
                let err_ver = max_abs_diff(&out_vf, &out_2s);
                println!(
                    "  [2-stage {label} L{li} 48+32] err_vs_full={err_full:.3e} err_vs_verify={err_ver:.3e}"
                );
                assert!(err_full < 1e-5, "{label} L{li} err_vs_full={err_full}");
                assert!(err_ver < 1e-5, "{label} L{li} err_vs_verify={err_ver}");
            } else {
                let cos = cosine_sim(&ref_tail[li], &out_2s);
                println!("  [2-stage {label} L{li} 48+32] cos_vs_f32={cos:.5}");
                assert!(cos > min_cos, "{label} L{li} cos={cos} <= {min_cos}");
            }
        }

        // Subsequent decode parity vs single-shot prefill(80) of the exact same spec!
        for (step_idx, step) in dec_steps_t.iter().enumerate() {
            two_stage.begin_append(1, 1).unwrap();
            single.begin_append(1, 1).unwrap();
            for li in 0..num_layers {
                let (ref qd, ref kd, ref vd) = step[li];
                let d_2s = two_stage
                    .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                let d_sin = single
                    .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                let err = max_abs_diff(&d_2s, &d_sin);
                assert!(err < 1e-5, "{label} L{li} decode parity err={err}");
                if is_exact_f32 && step_idx + 1 == dec_steps {
                    assert!(max_abs_diff(&d_2s, &ref_dec[li]) < 1e-5);
                }
            }
        }
    }

    // 3. Structured 128D salient TQ3_QJL 2-stage append_prefill(48 + 32): verify cosine > 0.98!
    {
        let (hd_tq, hq_tq, hkv_tq) = (128usize, 4usize, 2usize);
        let mut qv = pseudo_vec(total_len * hq_tq * hd_tq, 13701);
        let mut kv = pseudo_vec(total_len * hkv_tq * hd_tq, 13702);
        let vv = pseudo_vec(total_len * hkv_tq * hd_tq, 13703);
        let sig = normalized_signal(hd_tq, 13799, 10.0);
        for kh in 0..hkv_tq {
            let off = (6 * hkv_tq + kh) * hd_tq;
            for d in 0..hd_tq {
                kv[off + d] += sig[d];
            }
        }
        for t in p_len..total_len {
            for qh in 0..hq_tq {
                let off = (t * hq_tq + qh) * hd_tq;
                for d in 0..hd_tq {
                    qv[off + d] += sig[d];
                }
            }
        }
        let q128 = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, hq_tq as i64, hd_tq as i64],
            &qv,
        )
        .unwrap();
        let k128 = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, hkv_tq as i64, hd_tq as i64],
            &kv,
        )
        .unwrap();
        let v128 = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, hkv_tq as i64, hd_tq as i64],
            &vv,
        )
        .unwrap();

        let f32_s = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size: 8,
                num_blocks: 32,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
        )
        .unwrap();
        let tq3_s = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size: 8,
                num_blocks: 32,
                num_splits: 2,
            },
            KvCompressionCodec::TurboQuant3BitQjl,
        )
        .unwrap();
        let mut c_ref = ComposableKvCache::new(&ctx, f32_s, 1, hkv_tq, hd_tq).unwrap();
        let mut c_tq = ComposableKvCache::new(&ctx, tq3_s, 1, hkv_tq, hd_tq).unwrap();

        c_ref.init_sequence(1);
        c_ref.begin_append(1, total_len).unwrap();
        let o_ref = slice_dim(
            &ctx,
            &c_ref.prefill_layer(&ctx, 0, 1, &q128, &k128, &v128).unwrap(),
            0,
            p_len,
            total_len,
        )
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();

        c_tq.init_sequence(1);
        c_tq.begin_append(1, p_len).unwrap();
        let _ = c_tq
            .prefill_layer(
                &ctx,
                0,
                1,
                &slice_dim(&ctx, &q128, 0, 0, p_len).unwrap(),
                &slice_dim(&ctx, &k128, 0, 0, p_len).unwrap(),
                &slice_dim(&ctx, &v128, 0, 0, p_len).unwrap(),
            )
            .unwrap();
        c_tq.begin_append(1, c_len).unwrap();
        let o_tq = c_tq
            .append_prefill_layer(
                &ctx,
                0,
                1,
                &slice_dim(&ctx, &q128, 0, p_len, total_len).unwrap(),
                &slice_dim(&ctx, &k128, 0, p_len, total_len).unwrap(),
                &slice_dim(&ctx, &v128, 0, p_len, total_len).unwrap(),
            )
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let cos_tq = cosine_sim(&o_ref, &o_tq);
        println!("  [2-stage Paged+TQ3_QJL 128D salient 48+32] cos={cos_tq:.5}");
        assert!(cos_tq > 0.98, "2-stage TQ3_QJL cos={cos_tq} <= 0.98");
    }

    // 4. DuoSplit: Retrieval heads execute 2-stage cascade_merge_lse (exact < 1e-5 vs full),
    //    while Streaming heads keep exact bounded PagedAttentionSink eviction.
    {
        let profile = make_duo_half_profile(num_layers, h_kv, 8, 16);
        let mut duo_2s = ComposableKvCache::new_with_duo_profile(
            &ctx,
            paged_f32_spec,
            &layer_cfgs,
            profile.clone(),
        )
        .unwrap();
        let mut duo_full =
            ComposableKvCache::new_with_duo_profile(&ctx, paged_f32_spec, &layer_cfgs, profile)
                .unwrap();

        duo_full.init_sequence(1);
        duo_full.begin_append(1, total_len).unwrap();
        for li in 0..num_layers {
            let _ = duo_full
                .prefill_layer(&ctx, li, 1, &q_all[li], &k_all[li], &v_all[li])
                .unwrap();
        }

        duo_2s.init_sequence(1);
        duo_2s.begin_append(1, p_len).unwrap();
        for li in 0..num_layers {
            let qp = slice_dim(&ctx, &q_all[li], 0, 0, p_len).unwrap();
            let kp = slice_dim(&ctx, &k_all[li], 0, 0, p_len).unwrap();
            let vp = slice_dim(&ctx, &v_all[li], 0, 0, p_len).unwrap();
            let _ = duo_2s.prefill_layer(&ctx, li, 1, &qp, &kp, &vp).unwrap();
        }
        duo_2s.begin_append(1, c_len).unwrap();
        let ret_q_heads = (h_kv / 2) * (h_q / h_kv);
        for li in 0..num_layers {
            let qc = slice_dim(&ctx, &q_all[li], 0, p_len, total_len).unwrap();
            let kc = slice_dim(&ctx, &k_all[li], 0, p_len, total_len).unwrap();
            let vc = slice_dim(&ctx, &v_all[li], 0, p_len, total_len).unwrap();
            let out_c = duo_2s
                .append_prefill_layer(&ctx, li, 1, &qc, &kc, &vc)
                .unwrap();
            let out_ret = slice_dim(&ctx, &out_c, 1, 0, ret_q_heads)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let ref_t = DenseTensor::from_f32_slice(
                &ctx,
                &[c_len as i64, h_q as i64, head_dim as i64],
                &ref_tail[li],
            )
            .unwrap();
            let ref_ret = slice_dim(&ctx, &ref_t, 1, 0, ret_q_heads)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let err = max_abs_diff(&out_ret, &ref_ret);
            println!("  [2-stage DuoSplit L{li} 48+32] retrieval_max_err={err:.3e}");
            assert!(err < 1e-5, "DuoSplit 2-stage L{li} err={err}");
        }
        assert!(duo_2s.memory_stats().window_evictions > 0);
        for step in &dec_steps_t {
            duo_2s.begin_append(1, 1).unwrap();
            duo_full.begin_append(1, 1).unwrap();
            for (li, (qd, kd, vd)) in step.iter().enumerate() {
                let d_2s = duo_2s
                    .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                let d_full = duo_full
                    .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                assert!(
                    max_abs_diff(&d_2s, &d_full) < 1e-5,
                    "DuoSplit 2-stage L{li} decode parity failed"
                );
            }
        }
    }

    // 5. Asymmetric qk_head_dim != v_head_dim + logit_softcap = Some(30.0) (Layer 0 global 2-stage)
    //    AND sliding_window = Some(16) + softcap (Layer 1 falls back to exact sliding-window verify).
    {
        let hetero_cfgs = vec![
            LayerKvConfig {
                num_kv_heads: 2,
                qk_head_dim: 192,
                v_head_dim: 128,
                attn_scale: None,
                sliding_window: None,
                logit_softcap: Some(30.0),
            },
            LayerKvConfig {
                num_kv_heads: 2,
                qk_head_dim: 96,
                v_head_dim: 64,
                attn_scale: None,
                sliding_window: Some(16),
                logit_softcap: Some(30.0),
            },
        ];
        let h_q_a = 4usize;
        let q0 = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, h_q_a as i64, 192],
            &pseudo_vec(total_len * h_q_a * 192, 13801),
        )
        .unwrap();
        let k0 = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, 2, 192],
            &pseudo_vec(total_len * 2 * 192, 13802),
        )
        .unwrap();
        let v0 = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, 2, 128],
            &pseudo_vec(total_len * 2 * 128, 13803),
        )
        .unwrap();
        let q1 = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, h_q_a as i64, 96],
            &pseudo_vec(total_len * h_q_a * 96, 13811),
        )
        .unwrap();
        let k1 = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, 2, 96],
            &pseudo_vec(total_len * 2 * 96, 13812),
        )
        .unwrap();
        let v1 = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, 2, 64],
            &pseudo_vec(total_len * 2 * 64, 13813),
        )
        .unwrap();

        let mut c_full =
            ComposableKvCache::new_with_layer_configs(&ctx, paged_f32_spec, &hetero_cfgs).unwrap();
        let mut c_2s =
            ComposableKvCache::new_with_layer_configs(&ctx, paged_f32_spec, &hetero_cfgs).unwrap();

        c_full.init_sequence(1);
        c_full.begin_append(1, total_len).unwrap();
        let f0 = slice_dim(
            &ctx,
            &c_full.prefill_layer(&ctx, 0, 1, &q0, &k0, &v0).unwrap(),
            0,
            p_len,
            total_len,
        )
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
        let f1 = slice_dim(
            &ctx,
            &c_full.prefill_layer(&ctx, 1, 1, &q1, &k1, &v1).unwrap(),
            0,
            p_len,
            total_len,
        )
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();

        c_2s.init_sequence(1);
        c_2s.begin_append(1, p_len).unwrap();
        let _ = c_2s
            .prefill_layer(
                &ctx,
                0,
                1,
                &slice_dim(&ctx, &q0, 0, 0, p_len).unwrap(),
                &slice_dim(&ctx, &k0, 0, 0, p_len).unwrap(),
                &slice_dim(&ctx, &v0, 0, 0, p_len).unwrap(),
            )
            .unwrap();
        let _ = c_2s
            .prefill_layer(
                &ctx,
                1,
                1,
                &slice_dim(&ctx, &q1, 0, 0, p_len).unwrap(),
                &slice_dim(&ctx, &k1, 0, 0, p_len).unwrap(),
                &slice_dim(&ctx, &v1, 0, 0, p_len).unwrap(),
            )
            .unwrap();

        c_2s.begin_append(1, c_len).unwrap();
        let a0_t = c_2s
            .append_prefill_layer(
                &ctx,
                0,
                1,
                &slice_dim(&ctx, &q0, 0, p_len, total_len).unwrap(),
                &slice_dim(&ctx, &k0, 0, p_len, total_len).unwrap(),
                &slice_dim(&ctx, &v0, 0, p_len, total_len).unwrap(),
            )
            .unwrap();
        let a1_t = c_2s
            .append_prefill_layer(
                &ctx,
                1,
                1,
                &slice_dim(&ctx, &q1, 0, p_len, total_len).unwrap(),
                &slice_dim(&ctx, &k1, 0, p_len, total_len).unwrap(),
                &slice_dim(&ctx, &v1, 0, p_len, total_len).unwrap(),
            )
            .unwrap();
        assert_eq!(&a0_t.dims()[..3], &[c_len, h_q_a, 128]);
        assert_eq!(&a1_t.dims()[..3], &[c_len, h_q_a, 64]);
        let err0 = max_abs_diff(&f0, &a0_t.to_f32_vec(&ctx).unwrap());
        let err1 = max_abs_diff(&f1, &a1_t.to_f32_vec(&ctx).unwrap());
        println!(
            "  [2-stage asym+softcap(30)] L0(192->128 global)={err0:.3e} | L1(96->64 sw=16)={err1:.3e}"
        );
        assert!(err0 < 1e-5, "asym softcap L0 err={err0}");
        assert!(err1 < 1e-5, "asym softcap sw L1 err={err1}");

        // Follow-up decode parity on asymmetric softcap layers.
        let q0d = DenseTensor::from_f32_slice(&ctx, &[1, h_q_a as i64, 192], &pseudo_vec(h_q_a * 192, 13821)).unwrap();
        let k0d = DenseTensor::from_f32_slice(&ctx, &[1, 2, 192], &pseudo_vec(2 * 192, 13822)).unwrap();
        let v0d = DenseTensor::from_f32_slice(&ctx, &[1, 2, 128], &pseudo_vec(2 * 128, 13823)).unwrap();
        let q1d = DenseTensor::from_f32_slice(&ctx, &[1, h_q_a as i64, 96], &pseudo_vec(h_q_a * 96, 13831)).unwrap();
        let k1d = DenseTensor::from_f32_slice(&ctx, &[1, 2, 96], &pseudo_vec(2 * 96, 13832)).unwrap();
        let v1d = DenseTensor::from_f32_slice(&ctx, &[1, 2, 64], &pseudo_vec(2 * 64, 13833)).unwrap();
        c_full.begin_append(1, 1).unwrap();
        c_2s.begin_append(1, 1).unwrap();
        let d0_f = c_full.decode_layer_batch(&ctx, 0, &[1], &q0d, &k0d, &v0d).unwrap().to_f32_vec(&ctx).unwrap();
        let d0_2 = c_2s.decode_layer_batch(&ctx, 0, &[1], &q0d, &k0d, &v0d).unwrap().to_f32_vec(&ctx).unwrap();
        let d1_f = c_full.decode_layer_batch(&ctx, 1, &[1], &q1d, &k1d, &v1d).unwrap().to_f32_vec(&ctx).unwrap();
        let d1_2 = c_2s.decode_layer_batch(&ctx, 1, &[1], &q1d, &k1d, &v1d).unwrap().to_f32_vec(&ctx).unwrap();
        assert!(max_abs_diff(&d0_f, &d0_2) < 1e-5);
        assert!(max_abs_diff(&d1_f, &d1_2) < 1e-5);
    }

    // 6. Verify exact 2-stage parity across chunk sizes c = 16, 32, 64, 512 + OOM rollback safety!
    {
        let (hq_s, hkv_s, hd_s) = (2usize, 1usize, 32usize);
        let past_p = 32usize;
        for chunk_c in [16usize, 32, 64, 512] {
            let tot = past_p + chunk_c;
            let q = DenseTensor::from_f32_slice(
                &ctx,
                &[tot as i64, hq_s as i64, hd_s as i64],
                &pseudo_vec(tot * hq_s * hd_s, 13900 + chunk_c as u64),
            )
            .unwrap();
            let k = DenseTensor::from_f32_slice(
                &ctx,
                &[tot as i64, hkv_s as i64, hd_s as i64],
                &pseudo_vec(tot * hkv_s * hd_s, 13950 + chunk_c as u64),
            )
            .unwrap();
            let v = DenseTensor::from_f32_slice(
                &ctx,
                &[tot as i64, hkv_s as i64, hd_s as i64],
                &pseudo_vec(tot * hkv_s * hd_s, 13990 + chunk_c as u64),
            )
            .unwrap();

            let spec_c = ServingComboSpec::new(
                AttentionExecutionMode::PagedAttention {
                    block_size: 8,
                    num_blocks: tot.div_ceil(8) + 4,
                    num_splits: 2,
                },
                KvCompressionCodec::F32,
            )
            .unwrap();
            let mut cf = ComposableKvCache::new(&ctx, spec_c, 1, hkv_s, hd_s).unwrap();
            let mut c2 = ComposableKvCache::new(&ctx, spec_c, 1, hkv_s, hd_s).unwrap();
            cf.init_sequence(1);
            cf.begin_append(1, tot).unwrap();
            let ref_v = slice_dim(
                &ctx,
                &cf.prefill_layer(&ctx, 0, 1, &q, &k, &v).unwrap(),
                0,
                past_p,
                tot,
            )
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();

            c2.init_sequence(1);
            c2.begin_append(1, past_p).unwrap();
            let _ = c2
                .prefill_layer(
                    &ctx,
                    0,
                    1,
                    &slice_dim(&ctx, &q, 0, 0, past_p).unwrap(),
                    &slice_dim(&ctx, &k, 0, 0, past_p).unwrap(),
                    &slice_dim(&ctx, &v, 0, 0, past_p).unwrap(),
                )
                .unwrap();
            c2.begin_append(1, chunk_c).unwrap();
            let out_v = c2
                .append_prefill_layer(
                    &ctx,
                    0,
                    1,
                    &slice_dim(&ctx, &q, 0, past_p, tot).unwrap(),
                    &slice_dim(&ctx, &k, 0, past_p, tot).unwrap(),
                    &slice_dim(&ctx, &v, 0, past_p, tot).unwrap(),
                )
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let err = max_abs_diff(&ref_v, &out_v);
            println!("  [2-stage sweep P={past_p} + C={chunk_c}] max_err={err:.3e}");
            assert!(err < 1e-5, "2-stage sweep C={chunk_c} err={err}");
        }

        // Transactional OOM check on 2-stage append_prefill_layer (zero block leaks).
        let tight_spec = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size: 8,
                num_blocks: 5, // fits 32 tokens (4 blocks) + only 1 spare block, cannot fit +32 tokens (needs 4 more)
                num_splits: 2,
            },
            KvCompressionCodec::F32,
        )
        .unwrap();
        let mut tight = ComposableKvCache::new(&ctx, tight_spec, 1, hkv_s, hd_s).unwrap();
        let qp = DenseTensor::from_f32_slice(&ctx, &[32, hq_s as i64, hd_s as i64], &pseudo_vec(32 * hq_s * hd_s, 14001)).unwrap();
        let kp = DenseTensor::from_f32_slice(&ctx, &[32, hkv_s as i64, hd_s as i64], &pseudo_vec(32 * hkv_s * hd_s, 14002)).unwrap();
        let vp = DenseTensor::from_f32_slice(&ctx, &[32, hkv_s as i64, hd_s as i64], &pseudo_vec(32 * hkv_s * hd_s, 14003)).unwrap();
        tight.init_sequence(1);
        tight.begin_append(1, 32).unwrap();
        let _ = tight.prefill_layer(&ctx, 0, 1, &qp, &kp, &vp).unwrap();
        assert_eq!(tight.layer_used_blocks(0), 4);
        assert_eq!(tight.layer_free_blocks(0), 1);
        assert!(matches!(
            tight.append_prefill_layer(&ctx, 0, 1, &qp, &kp, &vp),
            Err(ServeError::KvPoolExhausted { requested: 4, free: 1 })
        ));
        assert_eq!(tight.layer_used_blocks(0), 4);
        assert_eq!(tight.layer_free_blocks(0), 1);
        assert_eq!(tight.kv_seq_len(1), 32);
        tight.free_sequence(1);
        assert_eq!(tight.layer_used_blocks(0), 0);
        assert_eq!(tight.layer_free_blocks(0), 5);
    }
}

#[test]
fn turn_boundary_pinned_prefix_compaction_reclaims_middle_blocks_across_codecs() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (num_layers, h_q, h_kv, head_dim) = (2usize, 8usize, 4usize, 64usize);
    let num_turns = 5usize;
    let turn_len = 32usize;
    let total_len = num_turns * turn_len; // 160 tokens = 20 blocks of block_size=8
    let block_size = 8usize;
    let pool_blocks = 32usize;
    let pinned_prefix = 24usize; // blocks 0..3
    let recent_window = 32usize; // blocks 16..20
    let expected_evicted_blocks = 13usize; // blocks 3..16
    let expected_evicted_tokens = expected_evicted_blocks * block_size; // 104 tokens
    let expected_kept_tokens = total_len - expected_evicted_tokens; // 56 tokens (7 blocks)
    let layer_cfgs = vec![LayerKvConfig::uniform(h_kv, head_dim); num_layers];

    // Generate 160 tokens of multi-turn Q/K/V + post-compaction decode probe per layer.
    let mut q_all = Vec::with_capacity(num_layers);
    let mut k_all = Vec::with_capacity(num_layers);
    let mut v_all = Vec::with_capacity(num_layers);
    let mut q_comp = Vec::with_capacity(num_layers);
    let mut k_comp = Vec::with_capacity(num_layers);
    let mut v_comp = Vec::with_capacity(num_layers);
    let mut dec_probe = Vec::with_capacity(num_layers);

    for li in 0..num_layers {
        let s0 = 15000 + (li as u64) * 100;
        let q = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, h_q as i64, head_dim as i64],
            &pseudo_vec(total_len * h_q * head_dim, s0 + 1),
        )
        .unwrap();
        let k = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, h_kv as i64, head_dim as i64],
            &pseudo_vec(total_len * h_kv * head_dim, s0 + 2),
        )
        .unwrap();
        let v = DenseTensor::from_f32_slice(
            &ctx,
            &[total_len as i64, h_kv as i64, head_dim as i64],
            &pseudo_vec(total_len * h_kv * head_dim, s0 + 3),
        )
        .unwrap();

        // Exact expected retained KV: [0..24) ++ [128..160)
        let qp = slice_dim(&ctx, &q, 0, 0, pinned_prefix).unwrap();
        let qr = slice_dim(&ctx, &q, 0, total_len - recent_window, total_len).unwrap();
        let kp = slice_dim(&ctx, &k, 0, 0, pinned_prefix).unwrap();
        let kr = slice_dim(&ctx, &k, 0, total_len - recent_window, total_len).unwrap();
        let vp = slice_dim(&ctx, &v, 0, 0, pinned_prefix).unwrap();
        let vr = slice_dim(&ctx, &v, 0, total_len - recent_window, total_len).unwrap();
        q_comp.push(cat_dim(&ctx, &[&qp, &qr], 0).unwrap());
        k_comp.push(cat_dim(&ctx, &[&kp, &kr], 0).unwrap());
        v_comp.push(cat_dim(&ctx, &[&vp, &vr], 0).unwrap());

        dec_probe.push((
            DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_q as i64, head_dim as i64],
                &pseudo_vec(h_q * head_dim, s0 + 51),
            )
            .unwrap(),
            DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_kv as i64, head_dim as i64],
                &pseudo_vec(h_kv * head_dim, s0 + 52),
            )
            .unwrap(),
            DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_kv as i64, head_dim as i64],
                &pseudo_vec(h_kv * head_dim, s0 + 53),
            )
            .unwrap(),
        ));
        q_all.push(q);
        k_all.push(k);
        v_all.push(v);
    }

    // 1. Paged+F32, Paged+TurboQuant3BitQjl, and Flash+F32:
    //    5 turns x 32 tokens = 160 tokens -> compact(pinned=24, recent=32) -> 56 tokens!
    let specs = [
        (
            "Paged+F32",
            ServingComboSpec::new(
                AttentionExecutionMode::PagedAttention {
                    block_size,
                    num_blocks: pool_blocks,
                    num_splits: 2,
                },
                KvCompressionCodec::F32,
            )
            .unwrap(),
            true,
        ),
        (
            "Paged+TQ3_QJL",
            ServingComboSpec::new(
                AttentionExecutionMode::PagedAttention {
                    block_size,
                    num_blocks: pool_blocks,
                    num_splits: 2,
                },
                KvCompressionCodec::TurboQuant3BitQjl,
            )
            .unwrap(),
            true,
        ),
        (
            "Flash+F32",
            ServingComboSpec::new(
                AttentionExecutionMode::FlashAttention,
                KvCompressionCodec::F32,
            )
            .unwrap(),
            false,
        ),
    ];

    for (label, spec, is_paged) in specs {
        let mut cache =
            ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();
        let mut expected_ref =
            ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();

        // Fresh reference cache populated ONLY with [0..24) ++ [128..160) using the exact same codec!
        expected_ref.init_sequence(99);
        expected_ref.begin_append(99, expected_kept_tokens).unwrap();
        for li in 0..num_layers {
            let _ = expected_ref
                .prefill_layer(&ctx, li, 99, &q_comp[li], &k_comp[li], &v_comp[li])
                .unwrap();
        }

        // Feed 5 turns (160 tokens total) via append_prefill_layer.
        cache.init_sequence(1);
        for turn in 0..num_turns {
            let start = turn * turn_len;
            let end = start + turn_len;
            cache.begin_append(1, turn_len).unwrap();
            for li in 0..num_layers {
                let qt = slice_dim(&ctx, &q_all[li], 0, start, end).unwrap();
                let kt = slice_dim(&ctx, &k_all[li], 0, start, end).unwrap();
                let vt = slice_dim(&ctx, &v_all[li], 0, start, end).unwrap();
                let _ = cache.append_prefill_layer(&ctx, li, 1, &qt, &kt, &vt).unwrap();
            }
        }
        assert_eq!(cache.kv_seq_len(1), total_len);
        if is_paged {
            for li in 0..num_layers {
                assert_eq!(cache.layer_used_blocks(li), 20);
                assert_eq!(cache.layer_free_blocks(li), pool_blocks - 20);
                assert_eq!(cache.seq_layer_block_count(1, li), 20);
            }
        }

        // Compact dead middle blocks [3..16) -> 13 blocks = 104 tokens reclaimed immediately!
        let evicted = cache
            .compact_sequence_pinned_prefix(&ctx, 1, pinned_prefix, recent_window)
            .unwrap();
        assert_eq!(evicted, expected_evicted_tokens, "{label} evicted mismatch");
        assert_eq!(cache.kv_seq_len(1), expected_kept_tokens);
        for li in 0..num_layers {
            assert_eq!(cache.layer_kv_seq_len(1, li), expected_kept_tokens);
            if is_paged {
                assert_eq!(cache.layer_used_blocks(li), 7);
                assert_eq!(cache.layer_free_blocks(li), pool_blocks - 7);
                assert_eq!(cache.seq_layer_block_count(1, li), 7);
            }
        }
        let st = cache.memory_stats();
        assert_eq!(st.window_evictions, expected_evicted_tokens * num_layers);
        if is_paged {
            assert_eq!(st.used_blocks, 7);
            assert_eq!(st.free_blocks, pool_blocks - 7);
        }

        // Idempotent second call when already within budget must evict 0 tokens.
        assert_eq!(
            cache
                .compact_sequence_pinned_prefix(&ctx, 1, pinned_prefix, recent_window)
                .unwrap(),
            0
        );

        // Post-compaction decode matches fresh [0..24) ++ [128..160) cache with ZERO re-quant drift!
        cache.begin_append(1, 1).unwrap();
        expected_ref.begin_append(99, 1).unwrap();
        for (li, (qd, kd, vd)) in dec_probe.iter().enumerate() {
            let out_c = cache
                .decode_layer_batch(&ctx, li, &[1], qd, kd, vd)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let out_r = expected_ref
                .decode_layer_batch(&ctx, li, &[99], qd, kd, vd)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert!(out_c.iter().all(|v| v.is_finite()));
            let err = max_abs_diff(&out_c, &out_r);
            println!(
                "  [compact {label} L{li}] evicted={evicted} used_blocks={} decode_err_vs_fresh={err:.3e}",
                cache.layer_used_blocks(li)
            );
            assert!(err < 1e-5, "{label} L{li} post-compaction decode err={err}");
        }

        // Unknown seq_id rejected cleanly; free_sequence leaks 0 blocks!
        assert!(matches!(
            cache.compact_sequence_pinned_prefix(&ctx, 9999, pinned_prefix, recent_window),
            Err(ServeError::InvalidConfig { .. })
        ));
        cache.free_sequence(1);
        assert_eq!(cache.memory_stats().used_blocks, 0);
        if is_paged {
            for li in 0..num_layers {
                assert_eq!(cache.layer_used_blocks(li), 0);
                assert_eq!(cache.layer_free_blocks(li), pool_blocks);
            }
        }
    }

    // 2. DuoSplit compaction: delegates to retrieval sub-cache (20 -> 7 blocks) while streaming
    //    sub-cache remains bounded O(sink + window); retrieval decode matches exact [0..24) ++ [128..160)!
    {
        let paged_f32 = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks: pool_blocks,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
        )
        .unwrap();
        let profile = make_duo_half_profile(num_layers, h_kv, 8, 16);
        let mut duo =
            ComposableKvCache::new_with_duo_profile(&ctx, paged_f32, &layer_cfgs, profile).unwrap();
        let mut ref_ret_cache =
            ComposableKvCache::new_with_layer_configs(&ctx, paged_f32, &layer_cfgs).unwrap();

        ref_ret_cache.init_sequence(99);
        ref_ret_cache.begin_append(99, expected_kept_tokens).unwrap();
        for li in 0..num_layers {
            let _ = ref_ret_cache
                .prefill_layer(&ctx, li, 99, &q_comp[li], &k_comp[li], &v_comp[li])
                .unwrap();
        }

        duo.init_sequence(1);
        for turn in 0..num_turns {
            let start = turn * turn_len;
            let end = start + turn_len;
            duo.begin_append(1, turn_len).unwrap();
            for li in 0..num_layers {
                let qt = slice_dim(&ctx, &q_all[li], 0, start, end).unwrap();
                let kt = slice_dim(&ctx, &k_all[li], 0, start, end).unwrap();
                let vt = slice_dim(&ctx, &v_all[li], 0, start, end).unwrap();
                let _ = duo.append_prefill_layer(&ctx, li, 1, &qt, &kt, &vt).unwrap();
            }
        }
        assert_eq!(duo.kv_seq_len(1), total_len);
        let before_blocks: Vec<usize> = (0..num_layers).map(|li| duo.layer_used_blocks(li)).collect();

        let evicted = duo
            .compact_sequence_pinned_prefix(&ctx, 1, pinned_prefix, recent_window)
            .unwrap();
        assert_eq!(evicted, expected_evicted_tokens);
        assert_eq!(duo.kv_seq_len(1), expected_kept_tokens);
        for (li, &before) in before_blocks.iter().enumerate() {
            // Retrieval sub-cache dropped by exactly 13 blocks (20 -> 7)!
            assert_eq!(before - duo.layer_used_blocks(li), expected_evicted_blocks);
        }

        let ret_q_heads = (h_kv / 2) * (h_q / h_kv);
        duo.begin_append(1, 1).unwrap();
        ref_ret_cache.begin_append(99, 1).unwrap();
        for li in 0..num_layers {
            let (ref qd, ref kd, ref vd) = dec_probe[li];
            let out_duo = duo.decode_layer_batch(&ctx, li, &[1], qd, kd, vd).unwrap();
            let out_duo_all = out_duo.to_f32_vec(&ctx).unwrap();
            assert!(out_duo_all.iter().all(|v| v.is_finite()));
            let out_duo_ret = slice_dim(&ctx, &out_duo, 1, 0, ret_q_heads)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let out_ref_full = ref_ret_cache
                .decode_layer_batch(&ctx, li, &[99], qd, kd, vd)
                .unwrap();
            let out_ref_ret = slice_dim(&ctx, &out_ref_full, 1, 0, ret_q_heads)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let err = max_abs_diff(&out_duo_ret, &out_ref_ret);
            println!(
                "  [compact DuoSplit L{li}] evicted={evicted} blocks={}->{} ret_decode_err={err:.3e}",
                before_blocks[li],
                duo.layer_used_blocks(li)
            );
            assert!(err < 1e-5, "DuoSplit L{li} post-compaction retrieval err={err}");
        }

        duo.free_sequence(1);
        assert_eq!(duo.memory_stats().used_blocks, 0);
        for li in 0..num_layers {
            assert_eq!(duo.layer_used_blocks(li), 0);
        }
    }

    // 3. Unaligned partial tail block (163 tokens, block_size=8 -> 21 blocks -> 8 blocks, 59 tokens):
    //    verifies partial trailing page stays aligned with zero data copy!
    {
        let paged_f32 = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks: pool_blocks,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
        )
        .unwrap();
        let mut cache = ComposableKvCache::new(&ctx, paged_f32, 1, h_kv, head_dim).unwrap();
        let mut fresh = ComposableKvCache::new(&ctx, paged_f32, 1, h_kv, head_dim).unwrap();
        let extra = 3usize;
        let qe = DenseTensor::from_f32_slice(&ctx, &[extra as i64, h_q as i64, head_dim as i64], &pseudo_vec(extra * h_q * head_dim, 15901)).unwrap();
        let ke = DenseTensor::from_f32_slice(&ctx, &[extra as i64, h_kv as i64, head_dim as i64], &pseudo_vec(extra * h_kv * head_dim, 15902)).unwrap();
        let ve = DenseTensor::from_f32_slice(&ctx, &[extra as i64, h_kv as i64, head_dim as i64], &pseudo_vec(extra * h_kv * head_dim, 15903)).unwrap();

        cache.init_sequence(1);
        cache.begin_append(1, total_len).unwrap();
        let _ = cache.prefill_layer(&ctx, 0, 1, &q_all[0], &k_all[0], &v_all[0]).unwrap();
        cache.begin_append(1, extra).unwrap();
        let _ = cache.append_prefill_layer(&ctx, 0, 1, &qe, &ke, &ve).unwrap();
        assert_eq!(cache.kv_seq_len(1), 163);
        assert_eq!(cache.layer_used_blocks(0), 21);

        // cur_len=163, recent=32 -> first_win_block = (163 - 32)/8 = 16 -> evicts blocks 3..16 (104 toks)
        // Leaves blocks [0,1,2, 16,17,18,19,20] = 8 blocks, 59 tokens!
        let evicted = cache
            .compact_sequence_pinned_prefix(&ctx, 1, pinned_prefix, recent_window)
            .unwrap();
        assert_eq!(evicted, 104);
        assert_eq!(cache.kv_seq_len(1), 59);
        assert_eq!(cache.layer_used_blocks(0), 8);

        // Reference with [0..24) ++ [128..160) ++ [extra 3] = 59 tokens.
        let q_59 = cat_dim(&ctx, &[&q_comp[0], &qe], 0).unwrap();
        let k_59 = cat_dim(&ctx, &[&k_comp[0], &ke], 0).unwrap();
        let v_59 = cat_dim(&ctx, &[&v_comp[0], &ve], 0).unwrap();
        fresh.init_sequence(2);
        fresh.begin_append(2, 59).unwrap();
        let _ = fresh.prefill_layer(&ctx, 0, 2, &q_59, &k_59, &v_59).unwrap();

        let (ref qd, ref kd, ref vd) = dec_probe[0];
        cache.begin_append(1, 1).unwrap();
        fresh.begin_append(2, 1).unwrap();
        let o_c = cache.decode_layer_batch(&ctx, 0, &[1], qd, kd, vd).unwrap().to_f32_vec(&ctx).unwrap();
        let o_f = fresh.decode_layer_batch(&ctx, 0, &[2], qd, kd, vd).unwrap().to_f32_vec(&ctx).unwrap();
        assert!(max_abs_diff(&o_c, &o_f) < 1e-5);
        cache.free_sequence(1);
        assert_eq!(cache.layer_used_blocks(0), 0);
    }
}

fn assert_bit_exact_f32(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: output length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (idx, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: bit mismatch at elem {idx}: actual={a} (0x{:08x}) vs expected={b} (0x{:08x})",
            a.to_bits(),
            b.to_bits()
        );
    }
    assert_eq!(max_abs_diff(actual, expected), 0.0, "{label}: non-zero diff");
}

#[test]
fn host_kv_offload_and_bit_exact_restore_across_layouts_codecs_mla_and_recurrent() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (num_layers, h_q, h_kv, head_dim) = (2usize, 8usize, 4usize, 64usize);
    let block_size = 4usize;
    let pool_blocks = 8usize; // 32-token pool capacity
    let pre_s1 = 16usize; // 4 blocks
    let pre_s2 = pool_blocks * block_size; // 32 tokens = fills 100% of physical pool!
    let dummy_s = block_size; // 1 block to force restored seq 1 onto shifted physical block IDs
    let layer_cfgs = vec![LayerKvConfig::uniform(h_kv, head_dim); num_layers];

    // Build deterministic per-layer tensors for seq 1, seq 2 (pool overwrite), dummy seq, and 2 decode steps.
    let mut q1 = Vec::with_capacity(num_layers);
    let mut k1 = Vec::with_capacity(num_layers);
    let mut v1 = Vec::with_capacity(num_layers);
    let mut q2 = Vec::with_capacity(num_layers);
    let mut k2 = Vec::with_capacity(num_layers);
    let mut v2 = Vec::with_capacity(num_layers);
    let mut qd_steps = Vec::with_capacity(num_layers);
    let mut kd_steps = Vec::with_capacity(num_layers);
    let mut vd_steps = Vec::with_capacity(num_layers);
    let mut q_dum = Vec::with_capacity(num_layers);
    let mut k_dum = Vec::with_capacity(num_layers);
    let mut v_dum = Vec::with_capacity(num_layers);

    for li in 0..num_layers {
        let b = 21000 + (li as u64) * 100;
        q1.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[pre_s1 as i64, h_q as i64, head_dim as i64],
                &pseudo_vec(pre_s1 * h_q * head_dim, b + 1),
            )
            .unwrap(),
        );
        k1.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[pre_s1 as i64, h_kv as i64, head_dim as i64],
                &pseudo_vec(pre_s1 * h_kv * head_dim, b + 2),
            )
            .unwrap(),
        );
        v1.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[pre_s1 as i64, h_kv as i64, head_dim as i64],
                &pseudo_vec(pre_s1 * h_kv * head_dim, b + 3),
            )
            .unwrap(),
        );
        q2.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[pre_s2 as i64, h_q as i64, head_dim as i64],
                &pseudo_vec(pre_s2 * h_q * head_dim, b + 11),
            )
            .unwrap(),
        );
        k2.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[pre_s2 as i64, h_kv as i64, head_dim as i64],
                &pseudo_vec(pre_s2 * h_kv * head_dim, b + 12),
            )
            .unwrap(),
        );
        v2.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[pre_s2 as i64, h_kv as i64, head_dim as i64],
                &pseudo_vec(pre_s2 * h_kv * head_dim, b + 13),
            )
            .unwrap(),
        );
        q_dum.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[dummy_s as i64, h_q as i64, head_dim as i64],
                &pseudo_vec(dummy_s * h_q * head_dim, b + 21),
            )
            .unwrap(),
        );
        k_dum.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[dummy_s as i64, h_kv as i64, head_dim as i64],
                &pseudo_vec(dummy_s * h_kv * head_dim, b + 22),
            )
            .unwrap(),
        );
        v_dum.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[dummy_s as i64, h_kv as i64, head_dim as i64],
                &pseudo_vec(dummy_s * h_kv * head_dim, b + 23),
            )
            .unwrap(),
        );
        let mut qds = Vec::new();
        let mut kds = Vec::new();
        let mut vds = Vec::new();
        for step in 0..2u64 {
            qds.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[1, h_q as i64, head_dim as i64],
                    &pseudo_vec(h_q * head_dim, b + 40 + step * 10 + 1),
                )
                .unwrap(),
            );
            kds.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[1, h_kv as i64, head_dim as i64],
                    &pseudo_vec(h_kv * head_dim, b + 40 + step * 10 + 2),
                )
                .unwrap(),
            );
            vds.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[1, h_kv as i64, head_dim as i64],
                    &pseudo_vec(h_kv * head_dim, b + 40 + step * 10 + 3),
                )
                .unwrap(),
            );
        }
        qd_steps.push(qds);
        kd_steps.push(kds);
        vd_steps.push(vds);
    }

    // 1. PagedAttention across F32, FP8_E4M3, and TurboQuant3BitQjl:
    //    Prefill seq 1 -> reference decode -> offload -> used_blocks == 0 -> seq 2 overwrites
    //    ENTIRE pool -> transactional KvPoolExhausted rollback -> restore into shifted pages ->
    //    BIT-EXACT 0.000e0 decode across both layers & steps!
    let paged_codecs = [
        ("Paged+F32", KvCompressionCodec::F32),
        ("Paged+FP8", KvCompressionCodec::Fp8E4M3PerToken),
        ("Paged+TQ3_QJL", KvCompressionCodec::TurboQuant3BitQjl),
    ];
    let mut host_bytes_by_codec = Vec::new();
    for (label, codec) in paged_codecs {
        let spec = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks: pool_blocks,
                num_splits: 2,
            },
            codec,
        )
        .unwrap();
        let mut cache = ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();
        let mut ref_cache =
            ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();

        cache.init_sequence(1);
        ref_cache.init_sequence(1);
        cache.begin_append(1, pre_s1).unwrap();
        ref_cache.begin_append(1, pre_s1).unwrap();
        for li in 0..num_layers {
            let _ = cache.prefill_layer(&ctx, li, 1, &q1[li], &k1[li], &v1[li]).unwrap();
            let _ = ref_cache
                .prefill_layer(&ctx, li, 1, &q1[li], &k1[li], &v1[li])
                .unwrap();
        }
        assert_eq!(cache.memory_stats().used_blocks, 4);

        // Capture exact reference decode outputs (2 steps) on twin cache.
        let mut ref_outs = vec![Vec::new(); 2];
        for step in 0..2 {
            ref_cache.begin_append(1, 1).unwrap();
            for li in 0..num_layers {
                ref_outs[step].push(
                    ref_cache
                        .decode_layer_batch(
                            &ctx,
                            li,
                            &[1],
                            &qd_steps[li][step],
                            &kd_steps[li][step],
                            &vd_steps[li][step],
                        )
                        .unwrap()
                        .to_f32_vec(&ctx)
                        .unwrap(),
                );
            }
        }

        // Offload seq 1 to host RAM -> ALL device pages must return immediately!
        let offloaded: OffloadedKvSequence = cache.offload_sequence_to_host(&ctx, 1).unwrap();
        assert!(offloaded.host_bytes() > 0);
        assert_eq!(offloaded.seen_len(), pre_s1);
        assert_eq!(offloaded.cached_tokens(), pre_s1);
        host_bytes_by_codec.push(offloaded.host_bytes());
        assert_eq!(cache.memory_stats().used_blocks, 0);
        assert_eq!(cache.memory_stats().free_blocks, pool_blocks);
        assert_eq!(cache.memory_stats().active_sequences, 0);
        for li in 0..num_layers {
            assert_eq!(cache.layer_used_blocks(li), 0);
            assert_eq!(cache.layer_free_blocks(li), pool_blocks);
        }

        // Run a DIFFERENT seq 2 filling 100% of the physical pool (overwriting every physical page!).
        cache.init_sequence(2);
        cache.begin_append(2, pre_s2).unwrap();
        for li in 0..num_layers {
            let _ = cache.prefill_layer(&ctx, li, 2, &q2[li], &k2[li], &v2[li]).unwrap();
        }
        assert_eq!(cache.memory_stats().used_blocks, pool_blocks);
        assert_eq!(cache.memory_stats().free_blocks, 0);

        // Transactional KvPoolExhausted check: full pool (free=0) and partial pool (free=2 < 4).
        assert!(matches!(
            cache.restore_sequence_from_host(&ctx, 1, &offloaded),
            Err(ServeError::KvPoolExhausted {
                requested: 4,
                free: 0
            })
        ));
        cache.rewind_sequence(&ctx, 2, 24).unwrap(); // 6 blocks used, 2 blocks free
        assert_eq!(cache.memory_stats().free_blocks, 2);
        assert!(matches!(
            cache.restore_sequence_from_host(&ctx, 1, &offloaded),
            Err(ServeError::KvPoolExhausted {
                requested: 4,
                free: 2
            })
        ));
        // Zero leaked blocks & seq 2 untouched after transactional rollback!
        for li in 0..num_layers {
            assert_eq!(cache.layer_used_blocks(li), 6);
            assert_eq!(cache.layer_free_blocks(li), 2);
        }
        assert_eq!(cache.kv_seq_len(1), 0);
        assert_eq!(cache.kv_seq_len(2), 24);

        // Free seq 2, occupy block 0 with dummy seq 99 so seq 1 restores into shifted physical blocks!
        cache.free_sequence(2);
        assert_eq!(cache.memory_stats().used_blocks, 0);
        cache.init_sequence(99);
        cache.begin_append(99, dummy_s).unwrap();
        for li in 0..num_layers {
            let _ = cache
                .prefill_layer(&ctx, li, 99, &q_dum[li], &k_dum[li], &v_dum[li])
                .unwrap();
        }
        assert_eq!(cache.memory_stats().used_blocks, 1);

        // Restore seq 1 from host RAM and verify BIT-EXACT 0.000e0 decode!
        cache.restore_sequence_from_host(&ctx, 1, &offloaded).unwrap();
        assert_eq!(cache.kv_seq_len(1), pre_s1);
        assert_eq!(cache.memory_stats().used_blocks, 1 + 4);
        for step in 0..2 {
            cache.begin_append(1, 1).unwrap();
            for li in 0..num_layers {
                let got = cache
                    .decode_layer_batch(
                        &ctx,
                        li,
                        &[1],
                        &qd_steps[li][step],
                        &kd_steps[li][step],
                        &vd_steps[li][step],
                    )
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                assert_bit_exact_f32(&format!("{label} step={step} L{li}"), &got, &ref_outs[step][li]);
            }
        }
        println!(
            "  [host offload {label:14}] host_bytes={}B | restored decode diff=0.000e0 (bit-exact)",
            offloaded.host_bytes()
        );
        cache.free_sequence(1);
        cache.free_sequence(99);
        assert_eq!(cache.memory_stats().used_blocks, 0);
        assert_eq!(cache.memory_stats().free_blocks, pool_blocks);
    }
    // Verify compressed codecs actually shrink host RAM offload footprint: TQ3_QJL < FP8 < F32!
    assert!(host_bytes_by_codec[1] < host_bytes_by_codec[0]);
    assert!(host_bytes_by_codec[2] < host_bytes_by_codec[1]);

    // 2. Linear modes: Flash+F32 and AttentionSink+F32
    for (label, mode) in [
        ("Flash+F32", AttentionExecutionMode::FlashAttention),
        (
            "Sink+F32",
            AttentionExecutionMode::AttentionSink {
                num_sink_tokens: 4,
                window_size: 8,
                fp32_sinks: true,
            },
        ),
    ] {
        let spec = ServingComboSpec::new(mode, KvCompressionCodec::F32).unwrap();
        let mut cache = ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();
        let mut ref_cache =
            ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();

        cache.init_sequence(1);
        ref_cache.init_sequence(1);
        cache.begin_append(1, pre_s1).unwrap();
        ref_cache.begin_append(1, pre_s1).unwrap();
        for li in 0..num_layers {
            let _ = cache.prefill_layer(&ctx, li, 1, &q1[li], &k1[li], &v1[li]).unwrap();
            let _ = ref_cache
                .prefill_layer(&ctx, li, 1, &q1[li], &k1[li], &v1[li])
                .unwrap();
        }
        let expected_cached = cache.kv_seq_len(1);
        let expected_evictions = cache.memory_stats().window_evictions;

        ref_cache.begin_append(1, 1).unwrap();
        let mut ref_outs = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            ref_outs.push(
                ref_cache
                    .decode_layer_batch(
                        &ctx,
                        li,
                        &[1],
                        &qd_steps[li][0],
                        &kd_steps[li][0],
                        &vd_steps[li][0],
                    )
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap(),
            );
        }

        let offloaded = cache.offload_sequence_to_host(&ctx, 1).unwrap();
        assert!(offloaded.host_bytes() > 0);
        assert_eq!(offloaded.seen_len(), pre_s1);
        assert_eq!(offloaded.cached_tokens(), expected_cached);
        assert_eq!(cache.memory_stats().active_sequences, 0);
        assert_eq!(cache.memory_stats().kv_active_used_bytes, 0);

        // Run seq 2 then free it.
        cache.init_sequence(2);
        cache.begin_append(2, pre_s2).unwrap();
        for li in 0..num_layers {
            let _ = cache.prefill_layer(&ctx, li, 2, &q2[li], &k2[li], &v2[li]).unwrap();
        }
        cache.free_sequence(2);
        assert_eq!(cache.memory_stats().kv_active_used_bytes, 0);

        // Restore seq 1 -> bit-exact decode!
        cache.restore_sequence_from_host(&ctx, 1, &offloaded).unwrap();
        assert_eq!(cache.kv_seq_len(1), expected_cached);
        assert_eq!(cache.memory_stats().window_evictions, expected_evictions);
        cache.begin_append(1, 1).unwrap();
        for li in 0..num_layers {
            let got = cache
                .decode_layer_batch(
                    &ctx,
                    li,
                    &[1],
                    &qd_steps[li][0],
                    &kd_steps[li][0],
                    &vd_steps[li][0],
                )
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_bit_exact_f32(&format!("{label} L{li}"), &got, &ref_outs[li]);
        }
        println!(
            "  [host offload {label:14}] host_bytes={}B | restored decode diff=0.000e0 (bit-exact)",
            offloaded.host_bytes()
        );
        cache.free_sequence(1);
    }

    // 3. PagedAttentionSink with physical_evict=true
    {
        let sink_pool_blocks = 6usize;
        let pre_sink = 24usize; // physically evicts 24 -> 4 sink + 8 window = 12 tokens (3 blocks)
        let spec = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttentionSink {
                block_size: 4,
                num_blocks: sink_pool_blocks,
                num_splits: 2,
                num_sink_tokens: 4,
                window_size: 8,
            },
            KvCompressionCodec::F32,
        )
        .unwrap();
        let mut cache = ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();
        let mut ref_cache =
            ComposableKvCache::new_with_layer_configs(&ctx, spec, &layer_cfgs).unwrap();
        assert!(cache.physical_evict);

        let mut q_ps = Vec::with_capacity(num_layers);
        let mut k_ps = Vec::with_capacity(num_layers);
        let mut v_ps = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            q_ps.push(slice_dim(&ctx, &q2[li], 0, 0, pre_sink).unwrap());
            k_ps.push(slice_dim(&ctx, &k2[li], 0, 0, pre_sink).unwrap());
            v_ps.push(slice_dim(&ctx, &v2[li], 0, 0, pre_sink).unwrap());
        }

        cache.init_sequence(1);
        ref_cache.init_sequence(1);
        cache.begin_append(1, pre_sink).unwrap();
        ref_cache.begin_append(1, pre_sink).unwrap();
        for li in 0..num_layers {
            let _ = cache
                .prefill_layer(&ctx, li, 1, &q_ps[li], &k_ps[li], &v_ps[li])
                .unwrap();
            let _ = ref_cache
                .prefill_layer(&ctx, li, 1, &q_ps[li], &k_ps[li], &v_ps[li])
                .unwrap();
        }
        assert_eq!(cache.kv_seq_len(1), 12);
        assert_eq!(cache.memory_stats().used_blocks, 3);
        assert_eq!(cache.memory_stats().window_evictions, 12 * num_layers);

        ref_cache.begin_append(1, 1).unwrap();
        let mut ref_outs = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            ref_outs.push(
                ref_cache
                    .decode_layer_batch(
                        &ctx,
                        li,
                        &[1],
                        &qd_steps[li][0],
                        &kd_steps[li][0],
                        &vd_steps[li][0],
                    )
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap(),
            );
        }

        let offloaded = cache.offload_sequence_to_host(&ctx, 1).unwrap();
        assert_eq!(offloaded.seen_len(), pre_sink);
        assert_eq!(offloaded.cached_tokens(), 12);
        assert!(offloaded.host_bytes() > 0);
        assert_eq!(cache.memory_stats().used_blocks, 0);
        assert_eq!(cache.memory_stats().free_blocks, sink_pool_blocks);

        // Overwrite ALL 6 physical blocks via two active sequences (3 + 3 = 6 blocks).
        for sid in [2u64, 3u64] {
            cache.init_sequence(sid);
            cache.begin_append(sid, pre_sink).unwrap();
            for li in 0..num_layers {
                let _ = cache
                    .prefill_layer(
                        &ctx,
                        li,
                        sid,
                        &slice_dim(&ctx, &q2[li], 0, 8, 8 + pre_sink).unwrap(),
                        &slice_dim(&ctx, &k2[li], 0, 8, 8 + pre_sink).unwrap(),
                        &slice_dim(&ctx, &v2[li], 0, 8, 8 + pre_sink).unwrap(),
                    )
                    .unwrap();
            }
        }
        assert_eq!(cache.memory_stats().used_blocks, sink_pool_blocks);
        assert_eq!(cache.memory_stats().free_blocks, 0);

        // Free seq 3 and occupy 1 block with seq 4 -> 4 used, 2 free < 3 needed -> KvPoolExhausted!
        cache.free_sequence(3);
        cache.init_sequence(4);
        cache.begin_append(4, dummy_s).unwrap();
        for li in 0..num_layers {
            let _ = cache
                .prefill_layer(&ctx, li, 4, &q_dum[li], &k_dum[li], &v_dum[li])
                .unwrap();
        }
        assert!(matches!(
            cache.restore_sequence_from_host(&ctx, 1, &offloaded),
            Err(ServeError::KvPoolExhausted {
                requested: 3,
                free: 2
            })
        ));
        assert_eq!(cache.memory_stats().used_blocks, 4);
        assert_eq!(cache.memory_stats().free_blocks, 2);

        // Free seq 2 (keeping 1-block seq 4 so seq 1 restores into shifted pages), restore seq 1!
        cache.free_sequence(2);
        cache.restore_sequence_from_host(&ctx, 1, &offloaded).unwrap();
        assert_eq!(cache.kv_seq_len(1), 12);
        assert_eq!(cache.memory_stats().window_evictions, 12 * num_layers);
        cache.begin_append(1, 1).unwrap();
        for li in 0..num_layers {
            let got = cache
                .decode_layer_batch(
                    &ctx,
                    li,
                    &[1],
                    &qd_steps[li][0],
                    &kd_steps[li][0],
                    &vd_steps[li][0],
                )
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_bit_exact_f32(&format!("PagedSink(phys_evict) L{li}"), &got, &ref_outs[li]);
        }
        println!(
            "  [host offload PagedSink(ev)]  host_bytes={}B | restored decode diff=0.000e0 (bit-exact)",
            offloaded.host_bytes()
        );
        cache.free_sequence(1);
        cache.free_sequence(4);
        assert_eq!(cache.memory_stats().used_blocks, 0);
        assert_eq!(cache.memory_stats().free_blocks, sink_pool_blocks);
    }

    // 4. DuoSplit (Retrieval PagedAttention + Streaming PagedAttentionSink)
    {
        let paged_f32 = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks: pool_blocks,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
        )
        .unwrap();
        let profile = make_duo_half_profile(num_layers, h_kv, 4, 8);
        let mut duo = ComposableKvCache::new_with_duo_profile(
            &ctx,
            paged_f32,
            &layer_cfgs,
            profile.clone(),
        )
        .unwrap();
        let mut ref_duo =
            ComposableKvCache::new_with_duo_profile(&ctx, paged_f32, &layer_cfgs, profile).unwrap();

        let pre_duo = 20usize; // 5 retrieval blocks + 3 streaming blocks (evicts 20->12)
        duo.init_sequence(1);
        ref_duo.init_sequence(1);
        duo.begin_append(1, pre_duo).unwrap();
        ref_duo.begin_append(1, pre_duo).unwrap();
        for li in 0..num_layers {
            let qp = slice_dim(&ctx, &q2[li], 0, 0, pre_duo).unwrap();
            let kp = slice_dim(&ctx, &k2[li], 0, 0, pre_duo).unwrap();
            let vp = slice_dim(&ctx, &v2[li], 0, 0, pre_duo).unwrap();
            let _ = duo.prefill_layer(&ctx, li, 1, &qp, &kp, &vp).unwrap();
            let _ = ref_duo.prefill_layer(&ctx, li, 1, &qp, &kp, &vp).unwrap();
        }

        ref_duo.begin_append(1, 1).unwrap();
        let mut ref_outs = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            ref_outs.push(
                ref_duo
                    .decode_layer_batch(
                        &ctx,
                        li,
                        &[1],
                        &qd_steps[li][0],
                        &kd_steps[li][0],
                        &vd_steps[li][0],
                    )
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap(),
            );
        }

        let offloaded = duo.offload_sequence_to_host(&ctx, 1).unwrap();
        assert!(offloaded.host_bytes() > 0);
        assert_eq!(offloaded.seen_len(), pre_duo);
        assert_eq!(offloaded.cached_tokens(), pre_duo);
        assert_eq!(duo.memory_stats().used_blocks, 0);
        assert_eq!(duo.memory_stats().active_sequences, 0);
        for li in 0..num_layers {
            assert_eq!(duo.layer_used_blocks(li), 0);
        }

        // Fill retrieval pool completely (32 tokens = 8 ret blocks) + overwrite streaming pool blocks!
        duo.init_sequence(2);
        duo.begin_append(2, pre_s2).unwrap();
        for li in 0..num_layers {
            let _ = duo.prefill_layer(&ctx, li, 2, &q2[li], &k2[li], &v2[li]).unwrap();
        }
        // Rewind seq 2 to 20 tokens (5 ret blocks used, 3 ret free < 5 needed) while streaming pool has free blocks:
        // verifies transactional Duo restore leaks 0 blocks across BOTH sub-caches!
        duo.rewind_sequence(&ctx, 2, 20).unwrap();
        let blocks_before: Vec<usize> = (0..num_layers).map(|li| duo.layer_used_blocks(li)).collect();
        assert!(matches!(
            duo.restore_sequence_from_host(&ctx, 1, &offloaded),
            Err(ServeError::KvPoolExhausted {
                requested: 5,
                free: 3
            })
        ));
        for li in 0..num_layers {
            assert_eq!(duo.layer_used_blocks(li), blocks_before[li]);
        }

        // Free seq 2 -> restore seq 1 -> bit-exact across ALL retrieval + streaming heads!
        duo.free_sequence(2);
        assert_eq!(duo.memory_stats().used_blocks, 0);
        duo.restore_sequence_from_host(&ctx, 1, &offloaded).unwrap();
        assert_eq!(duo.kv_seq_len(1), pre_duo);
        duo.begin_append(1, 1).unwrap();
        for li in 0..num_layers {
            let got = duo
                .decode_layer_batch(
                    &ctx,
                    li,
                    &[1],
                    &qd_steps[li][0],
                    &kd_steps[li][0],
                    &vd_steps[li][0],
                )
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_bit_exact_f32(&format!("DuoSplit L{li}"), &got, &ref_outs[li]);
        }
        println!(
            "  [host offload DuoSplit      ] host_bytes={}B | restored decode diff=0.000e0 (bit-exact)",
            offloaded.host_bytes()
        );
        duo.free_sequence(1);
        assert_eq!(duo.memory_stats().used_blocks, 0);
    }

    // 5. MlaLatentKvCache: FusedF32 & TurboQuant3BitQjl
    {
        let (r, d_pe, mla_h_q) = (32usize, 16usize, 4usize);
        let scale = 1.0f32 / ((r + d_pe) as f32).sqrt();
        let mut c1 = Vec::with_capacity(num_layers);
        let mut p1 = Vec::with_capacity(num_layers);
        let mut c2 = Vec::with_capacity(num_layers);
        let mut p2 = Vec::with_capacity(num_layers);
        let mut c_dum = Vec::with_capacity(num_layers);
        let mut p_dum = Vec::with_capacity(num_layers);
        let mut qa = Vec::with_capacity(num_layers);
        let mut qp = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let b = 25000 + (li as u64) * 100;
            c1.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[pre_s1 as i64, r as i64],
                    &pseudo_vec(pre_s1 * r, b + 1),
                )
                .unwrap(),
            );
            p1.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[pre_s1 as i64, d_pe as i64],
                    &pseudo_vec(pre_s1 * d_pe, b + 2),
                )
                .unwrap(),
            );
            c2.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[pre_s2 as i64, r as i64],
                    &pseudo_vec(pre_s2 * r, b + 11),
                )
                .unwrap(),
            );
            p2.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[pre_s2 as i64, d_pe as i64],
                    &pseudo_vec(pre_s2 * d_pe, b + 12),
                )
                .unwrap(),
            );
            c_dum.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[dummy_s as i64, r as i64],
                    &pseudo_vec(dummy_s * r, b + 21),
                )
                .unwrap(),
            );
            p_dum.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[dummy_s as i64, d_pe as i64],
                    &pseudo_vec(dummy_s * d_pe, b + 22),
                )
                .unwrap(),
            );
            qa.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[1, mla_h_q as i64, r as i64],
                    &pseudo_vec(mla_h_q * r, b + 31),
                )
                .unwrap(),
            );
            qp.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[1, mla_h_q as i64, d_pe as i64],
                    &pseudo_vec(mla_h_q * d_pe, b + 32),
                )
                .unwrap(),
            );
        }

        for (label, codec) in [
            ("MLA+FusedF32", KvCompressionCodec::F32),
            ("MLA+TQ3_QJL", KvCompressionCodec::TurboQuant3BitQjl),
        ] {
            let mut mla =
                MlaLatentKvCache::new(&ctx, num_layers, r, d_pe, block_size, pool_blocks, codec)
                    .unwrap();
            mla.init_sequence(1);
            mla.begin_append(1, pre_s1).unwrap();
            for li in 0..num_layers {
                mla.scatter_layer(&ctx, li, 1, &c1[li], Some(&p1[li])).unwrap();
            }
            let mut ref_outs = Vec::with_capacity(num_layers);
            for li in 0..num_layers {
                ref_outs.push(
                    mla.attend_absorbed_decode(&ctx, li, &[1], &qa[li], Some(&qp[li]), scale)
                        .unwrap()
                        .to_f32_vec(&ctx)
                        .unwrap(),
                );
            }

            let offloaded: OffloadedMlaSequence = mla.offload_sequence_to_host(&ctx, 1).unwrap();
            assert!(offloaded.host_bytes() > 0);
            assert_eq!(offloaded.kv_len(), pre_s1);
            assert_eq!(offloaded.num_blocks(), 4);
            assert_eq!(mla.memory_stats().used_blocks, 0);
            assert_eq!(mla.memory_stats().free_blocks, pool_blocks);

            // Fill 100% of MLA pool with seq 2 (overwriting all 8 physical pages!).
            mla.init_sequence(2);
            mla.begin_append(2, pre_s2).unwrap();
            for li in 0..num_layers {
                mla.scatter_layer(&ctx, li, 2, &c2[li], Some(&p2[li])).unwrap();
            }
            assert_eq!(mla.memory_stats().used_blocks, pool_blocks);
            assert_eq!(mla.memory_stats().free_blocks, 0);

            // Rewind seq 2 to 6 blocks (2 free < 4 needed) -> transactional KvPoolExhausted rollback!
            mla.rewind_sequence(2, 24).unwrap();
            assert!(matches!(
                mla.restore_sequence_from_host(&ctx, 1, &offloaded),
                Err(ServeError::KvPoolExhausted {
                    requested: 4,
                    free: 2
                })
            ));
            assert_eq!(mla.memory_stats().used_blocks, 6);
            assert_eq!(mla.memory_stats().free_blocks, 2);

            // Free seq 2, shift physical page allocation with 1-block seq 99, restore seq 1!
            mla.free_sequence(2);
            mla.init_sequence(99);
            mla.begin_append(99, dummy_s).unwrap();
            for li in 0..num_layers {
                mla.scatter_layer(&ctx, li, 99, &c_dum[li], Some(&p_dum[li]))
                    .unwrap();
            }
            mla.restore_sequence_from_host(&ctx, 1, &offloaded).unwrap();
            assert_eq!(mla.kv_seq_len(1), pre_s1);
            for li in 0..num_layers {
                let got = mla
                    .attend_absorbed_decode(&ctx, li, &[1], &qa[li], Some(&qp[li]), scale)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                assert_bit_exact_f32(&format!("{label} L{li}"), &got, &ref_outs[li]);
            }
            println!(
                "  [host offload {label:14}] host_bytes={}B | restored decode diff=0.000e0 (bit-exact)",
                offloaded.host_bytes()
            );
            mla.free_sequence(1);
            mla.free_sequence(99);
            assert_eq!(mla.memory_stats().used_blocks, 0);
            assert_eq!(mla.memory_stats().free_blocks, pool_blocks);
        }

        // Also cover SplitF32 MLA path (`kv_lora_rank + qk_rope_head_dim > 512`)!
        let (r_sp, d_pe_sp) = (512usize, 32usize);
        let scale_sp = 1.0f32 / ((r_sp + d_pe_sp) as f32).sqrt();
        let mut mla_sp =
            MlaLatentKvCache::new(&ctx, 1, r_sp, d_pe_sp, 4, 4, KvCompressionCodec::F32).unwrap();
        let c1_sp = DenseTensor::from_f32_slice(&ctx, &[8, r_sp as i64], &pseudo_vec(8 * r_sp, 26101))
            .unwrap();
        let p1_sp = DenseTensor::from_f32_slice(&ctx, &[8, d_pe_sp as i64], &pseudo_vec(8 * d_pe_sp, 26102))
            .unwrap();
        let c2_sp = DenseTensor::from_f32_slice(&ctx, &[16, r_sp as i64], &pseudo_vec(16 * r_sp, 26111))
            .unwrap();
        let p2_sp = DenseTensor::from_f32_slice(&ctx, &[16, d_pe_sp as i64], &pseudo_vec(16 * d_pe_sp, 26112))
            .unwrap();
        let qa_sp = DenseTensor::from_f32_slice(&ctx, &[1, 2, r_sp as i64], &pseudo_vec(2 * r_sp, 26121))
            .unwrap();
        let qp_sp = DenseTensor::from_f32_slice(&ctx, &[1, 2, d_pe_sp as i64], &pseudo_vec(2 * d_pe_sp, 26122))
            .unwrap();
        mla_sp.init_sequence(1);
        mla_sp.begin_append(1, 8).unwrap();
        mla_sp.scatter_layer(&ctx, 0, 1, &c1_sp, Some(&p1_sp)).unwrap();
        let ref_sp = mla_sp
            .attend_absorbed_decode(&ctx, 0, &[1], &qa_sp, Some(&qp_sp), scale_sp)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let off_sp = mla_sp.offload_sequence_to_host(&ctx, 1).unwrap();
        assert_eq!(mla_sp.memory_stats().used_blocks, 0);
        mla_sp.init_sequence(2);
        mla_sp.begin_append(2, 16).unwrap();
        mla_sp.scatter_layer(&ctx, 0, 2, &c2_sp, Some(&p2_sp)).unwrap();
        assert_eq!(mla_sp.memory_stats().free_blocks, 0);
        mla_sp.free_sequence(2);
        mla_sp.restore_sequence_from_host(&ctx, 1, &off_sp).unwrap();
        let got_sp = mla_sp
            .attend_absorbed_decode(&ctx, 0, &[1], &qa_sp, Some(&qp_sp), scale_sp)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        assert_bit_exact_f32("MLA+SplitF32 L0", &got_sp, &ref_sp);
        println!(
            "  [host offload MLA+SplitF32   ] host_bytes={}B | restored decode diff=0.000e0 (bit-exact)",
            off_sp.host_bytes()
        );
        mla_sp.free_sequence(1);
        assert_eq!(mla_sp.memory_stats().used_blocks, 0);
    }

    // 6. RecurrentStatePool: bit-exact D2H offload + device free + H2D restore (including -0.0 bits!)
    {
        let (conv_dim, conv_win, num_v_heads, hk, hv) = (16usize, 3usize, 4usize, 8usize, 8usize);
        let mut rpool = RecurrentStatePool::new(num_layers, conv_dim, conv_win, num_v_heads, hk, hv);
        rpool.init_sequence(&ctx, 1).unwrap();

        let mut ref_conv = Vec::with_capacity(num_layers);
        let mut ref_rec = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let mut cv = pseudo_vec(conv_dim * conv_win, 29000 + (li as u64) * 10 + 1);
            cv[0] = -0.0f32; // verify sign-bit exact raw byte preservation!
            let mut rv = pseudo_vec(num_v_heads * hk * hv, 29000 + (li as u64) * 10 + 2);
            rv[0] = -0.0f32;
            let st = rpool.layer_state_mut(1, li).unwrap();
            st.conv_state =
                DenseTensor::from_f32_slice(&ctx, &[1, conv_dim as i64, conv_win as i64], &cv)
                    .unwrap();
            st.rec_state = DenseTensor::from_f32_slice(
                &ctx,
                &[1, num_v_heads as i64, hk as i64, hv as i64],
                &rv,
            )
            .unwrap();
            ref_conv.push(cv);
            ref_rec.push(rv);
        }
        let expected_bytes = rpool.total_bytes();
        assert!(expected_bytes > 0);

        let offloaded: OffloadedRecurrentSequence =
            rpool.offload_sequence_to_host(&ctx, 1).unwrap();
        assert_eq!(offloaded.host_bytes(), expected_bytes);
        assert_eq!(offloaded.num_layers(), num_layers);
        assert_eq!(rpool.total_bytes(), 0);
        assert!(rpool.layer_state(1, 0).is_err());

        // Allocate and overwrite a different seq 2, then free it.
        rpool.init_sequence(&ctx, 2).unwrap();
        for li in 0..num_layers {
            let st = rpool.layer_state_mut(2, li).unwrap();
            st.conv_state = DenseTensor::from_f32_slice(
                &ctx,
                &[1, conv_dim as i64, conv_win as i64],
                &pseudo_vec(conv_dim * conv_win, 29500 + li as u64),
            )
            .unwrap();
        }
        assert_eq!(rpool.total_bytes(), expected_bytes);
        rpool.free_sequence(2);
        assert_eq!(rpool.total_bytes(), 0);

        // Restore seq 1 and verify BIT-EXACT IEEE-754 identity across both layers!
        rpool.restore_sequence_from_host(&ctx, 1, &offloaded).unwrap();
        assert_eq!(rpool.total_bytes(), expected_bytes);
        for li in 0..num_layers {
            let st = rpool.layer_state(1, li).unwrap();
            let got_conv = st.conv_state.to_f32_vec(&ctx).unwrap();
            let got_rec = st.rec_state.to_f32_vec(&ctx).unwrap();
            assert_bit_exact_f32(&format!("Recurrent conv L{li}"), &got_conv, &ref_conv[li]);
            assert_bit_exact_f32(&format!("Recurrent rec L{li}"), &got_rec, &ref_rec[li]);
        }
        println!(
            "  [host offload Recurrent     ] host_bytes={}B | restored state diff=0.000e0 (bit-exact)",
            offloaded.host_bytes()
        );

        // Mismatched recurrent pool geometry rejected cleanly!
        let mut wrong_pool = RecurrentStatePool::new(num_layers + 1, conv_dim, conv_win, num_v_heads, hk, hv);
        assert!(matches!(
            wrong_pool.restore_sequence_from_host(&ctx, 1, &offloaded),
            Err(ServeError::InvalidConfig { .. })
        ));
        assert!(matches!(
            rpool.offload_sequence_to_host(&ctx, 9999),
            Err(ServeError::InvalidConfig { .. })
        ));
        rpool.free_sequence(1);
        assert_eq!(rpool.total_bytes(), 0);
    }
}

#[test]
fn test_block_sparse_paged_needle_retrieval_and_multi_turn_zero_drift() {
    let ctx = ComputeContext::cpu(4).unwrap();

    // 1. BlockSparseConfig defaults, validation, and effective_min_blocks
    let def_cfg = BlockSparseConfig::default();
    assert_eq!(def_cfg.top_k_blocks, 8);
    assert_eq!(def_cfg.sink_blocks, 1);
    assert_eq!(def_cfg.local_blocks, 2);
    assert_eq!(def_cfg.min_blocks_to_activate, 0);
    def_cfg.validate().unwrap();
    assert_eq!(def_cfg.effective_min_blocks(), 12);
    assert!(BlockSparseConfig {
        top_k_blocks: 0,
        ..def_cfg
    }
    .validate()
    .is_err());
    assert!(BlockSparseConfig {
        local_blocks: 0,
        ..def_cfg
    }
    .validate()
    .is_err());

    let (h_q, h_kv, head_dim) = (4usize, 2usize, 32usize);
    let block_size = 16usize;
    let pre_s = 256usize; // 16 blocks (0..16)
    let pool_blocks = 32usize;
    let needle1_pos = 68usize; // middle block 4 (4 * 16 + 4)
    let needle2_pos = 165usize; // middle block 10 (10 * 16 + 5)

    // Build prefill K/V:
    // - KV head 0 (retrieval head): small background keys + TWO orthogonal high-norm needle keys
    //   at t=68 (block 4) and t=165 (block 10) with distinct values.
    // - KV head 1 (noisy high-baseline head): flat large positive keys across ALL blocks so its
    //   raw Quest score (~51) exceeds head 0's needle spike (~45), verifying head-centered max!
    let noise_k = pseudo_vec(pre_s * h_kv * head_dim, 31001);
    let noise_v = pseudo_vec(pre_s * h_kv * head_dim, 31002);
    let mut k_pre_data = vec![0.0f32; pre_s * h_kv * head_dim];
    let mut v_pre_data = vec![0.0f32; pre_s * h_kv * head_dim];
    for t in 0..pre_s {
        for d in 0..head_dim {
            let idx0 = (t * h_kv + 0) * head_dim + d;
            k_pre_data[idx0] = noise_k[idx0] * 0.15;
            v_pre_data[idx0] = noise_v[idx0] * 0.2;

            let idx1 = (t * h_kv + 1) * head_dim + d;
            k_pre_data[idx1] = 3.0 + noise_k[idx1] * 0.04;
            v_pre_data[idx1] = 1.5 + ((d % 4) as f32) * 0.25 + noise_v[idx1] * 0.01;
        }
    }
    // Plant needle 1 at block 4 (t = 68) on KV head 0
    for d in 0..head_dim {
        let idx = (needle1_pos * h_kv + 0) * head_dim + d;
        k_pre_data[idx] = if d < 8 {
            4.0
        } else if d < 16 {
            -4.0
        } else {
            0.0
        };
        v_pre_data[idx] = if d < 16 { 9.5 } else { -1.5 };
    }
    // Plant needle 2 at block 10 (t = 165) on KV head 0
    for d in 0..head_dim {
        let idx = (needle2_pos * h_kv + 0) * head_dim + d;
        k_pre_data[idx] = if d < 16 {
            0.0
        } else if d < 24 {
            4.0
        } else {
            -4.0
        };
        v_pre_data[idx] = if d < 16 { -2.5 } else { 11.0 };
    }

    let q_pre = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_s as i64, h_q as i64, head_dim as i64],
        &pseudo_vec(pre_s * h_q * head_dim, 31003),
    )
    .unwrap();
    let k_pre = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_s as i64, h_kv as i64, head_dim as i64],
        &k_pre_data,
    )
    .unwrap();
    let v_pre = DenseTensor::from_f32_slice(
        &ctx,
        &[pre_s as i64, h_kv as i64, head_dim as i64],
        &v_pre_data,
    )
    .unwrap();

    // Turn 1 decode query aligns with needle 1 on Q heads 0..2, high baseline on Q heads 2..4.
    let mut q_t1_data = vec![0.0f32; h_q * head_dim];
    let mut q_t2_data = vec![0.0f32; h_q * head_dim];
    for hq in 0..h_q {
        for d in 0..head_dim {
            let idx = hq * head_dim + d;
            if hq < 2 {
                q_t1_data[idx] = if d < 8 {
                    4.0
                } else if d < 16 {
                    -4.0
                } else {
                    0.0
                };
                q_t2_data[idx] = if d < 16 {
                    0.0
                } else if d < 24 {
                    4.0
                } else {
                    -4.0
                };
            } else {
                q_t1_data[idx] = 3.0;
                q_t2_data[idx] = 3.0;
            }
        }
    }
    let q_t1 =
        DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, head_dim as i64], &q_t1_data).unwrap();
    let q_t2 =
        DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, head_dim as i64], &q_t2_data).unwrap();

    // Neutral decode tokens appended during Turn 1 & Turn 2 (small noise on head 0, baseline on head 1)
    let make_dec_kv = |seed: u64| {
        let nk = pseudo_vec(h_kv * head_dim, seed);
        let nv = pseudo_vec(h_kv * head_dim, seed + 1);
        let mut kd = vec![0.0f32; h_kv * head_dim];
        let mut vd = vec![0.0f32; h_kv * head_dim];
        for d in 0..head_dim {
            kd[d] = nk[d] * 0.1;
            vd[d] = nv[d] * 0.1;
            kd[head_dim + d] = 3.0 + nk[head_dim + d] * 0.04;
            vd[head_dim + d] = 1.5 + ((d % 4) as f32) * 0.25 + nv[head_dim + d] * 0.01;
        }
        (
            DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &kd).unwrap(),
            DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &vd).unwrap(),
        )
    };
    let (k_t1, v_t1) = make_dec_kv(31100);
    let (k_t2, v_t2) = make_dec_kv(31200);

    let spec = ServingComboSpec::new(
        AttentionExecutionMode::PagedAttention {
            block_size,
            num_blocks: pool_blocks,
            num_splits: 2,
        },
        KvCompressionCodec::F32,
    )
    .unwrap();
    let bs_cfg = BlockSparseConfig {
        top_k_blocks: 2,
        sink_blocks: 1,
        local_blocks: 2,
        min_blocks_to_activate: 8,
    };

    let mut full_cache = ComposableKvCache::new(&ctx, spec, 1, h_kv, head_dim).unwrap();
    let mut sparse_cache = ComposableKvCache::new(&ctx, spec, 1, h_kv, head_dim).unwrap();
    assert_eq!(sparse_cache.block_sparse_config(), None);
    let base_pool_bytes = sparse_cache.memory_stats().kv_pool_allocated_bytes;
    sparse_cache.set_block_sparse(&ctx, Some(bs_cfg)).unwrap();
    assert_eq!(sparse_cache.block_sparse_config(), Some(bs_cfg));
    assert!(
        sparse_cache.memory_stats().kv_pool_allocated_bytes > base_pool_bytes,
        "enabling block_sparse must account for k_block_min/max bytes in total_bytes"
    );

    full_cache.init_sequence(1);
    sparse_cache.init_sequence(1);
    full_cache.begin_append(1, pre_s).unwrap();
    sparse_cache.begin_append(1, pre_s).unwrap();
    let _ = full_cache
        .prefill_layer(&ctx, 0, 1, &q_pre, &k_pre, &v_pre)
        .unwrap();
    let _ = sparse_cache
        .prefill_layer(&ctx, 0, 1, &q_pre, &k_pre, &v_pre)
        .unwrap();
    assert_eq!(sparse_cache.memory_stats().sparse_decode_calls, 0);

    // Turn 1: query Needle 1 (block 4)
    full_cache.begin_append(1, 1).unwrap();
    sparse_cache.begin_append(1, 1).unwrap();
    let out_full_t1 = full_cache
        .decode_layer_batch(&ctx, 0, &[1], &q_t1, &k_t1, &v_t1)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let out_sparse_t1 = sparse_cache
        .decode_layer_batch(&ctx, 0, &[1], &q_t1, &k_t1, &v_t1)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();

    let cos_t1 = cosine_sim(&out_full_t1, &out_sparse_t1);
    let st1 = sparse_cache.memory_stats();
    println!(
        "  [BlockSparse Turn 1 needle@blk4 ] cos={cos_t1:.6} attended={}/{} calls={}",
        st1.sparse_attended_blocks, st1.sparse_candidate_blocks, st1.sparse_decode_calls
    );
    assert!(cos_t1 > 0.999, "Turn 1 needle retrieval cos={cos_t1} <= 0.999");
    assert_eq!(st1.sparse_decode_calls, 1);
    assert_eq!(st1.sparse_attended_blocks, 5);
    assert!(st1.sparse_attended_blocks < 16);
    assert_eq!(st1.sparse_candidate_blocks, 17);
    assert_eq!(full_cache.memory_stats().sparse_decode_calls, 0);

    // Turn 2: query Needle 2 (block 10) — verifies ZERO multi-turn eviction drift!
    full_cache.begin_append(1, 1).unwrap();
    sparse_cache.begin_append(1, 1).unwrap();
    let out_full_t2 = full_cache
        .decode_layer_batch(&ctx, 0, &[1], &q_t2, &k_t2, &v_t2)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let out_sparse_t2 = sparse_cache
        .decode_layer_batch(&ctx, 0, &[1], &q_t2, &k_t2, &v_t2)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();

    let cos_t2 = cosine_sim(&out_full_t2, &out_sparse_t2);
    let st2 = sparse_cache.memory_stats();
    println!(
        "  [BlockSparse Turn 2 needle@blk10] cos={cos_t2:.6} total_attended={}/{} calls={}",
        st2.sparse_attended_blocks, st2.sparse_candidate_blocks, st2.sparse_decode_calls
    );
    assert!(cos_t2 > 0.999, "Turn 2 needle retrieval cos={cos_t2} <= 0.999");
    assert_eq!(st2.sparse_decode_calls, 2);
    assert_eq!(st2.sparse_attended_blocks, 10);
    assert_eq!(st2.sparse_candidate_blocks, 34);
}

#[test]
fn test_block_sparse_orthogonality_turboquant_duo_and_host_offload() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (num_layers, h_q, h_kv, head_dim) = (2usize, 8usize, 4usize, 32usize);
    let block_size = 16usize;
    let pre_s = 160usize; // 10 blocks (0..10)
    let pool_blocks = 24usize;
    let needle_pos = 68usize; // block 4
    let bs_cfg = BlockSparseConfig {
        top_k_blocks: 2,
        sink_blocks: 1,
        local_blocks: 2,
        min_blocks_to_activate: 6,
    };

    // Per-layer needle-planted prefill + query data (needle on KV head 0 at block 4).
    let mut q_pre_l = Vec::with_capacity(num_layers);
    let mut k_pre_l = Vec::with_capacity(num_layers);
    let mut v_pre_l = Vec::with_capacity(num_layers);
    let mut q_dec_l = Vec::with_capacity(num_layers);
    let mut k_dec_l = Vec::with_capacity(num_layers);
    let mut v_dec_l = Vec::with_capacity(num_layers);
    let mut q_clob_l = Vec::with_capacity(num_layers);
    let mut k_clob_l = Vec::with_capacity(num_layers);
    let mut v_clob_l = Vec::with_capacity(num_layers);
    let clob_s = pool_blocks * block_size;

    for li in 0..num_layers {
        let base = 32000 + (li as u64) * 100;
        let nk = pseudo_vec(pre_s * h_kv * head_dim, base + 1);
        let nv = pseudo_vec(pre_s * h_kv * head_dim, base + 2);
        let mut kd = vec![0.0f32; pre_s * h_kv * head_dim];
        let mut vd = vec![0.0f32; pre_s * h_kv * head_dim];
        for t in 0..pre_s {
            for hk in 0..h_kv {
                for d in 0..head_dim {
                    let idx = (t * h_kv + hk) * head_dim + d;
                    kd[idx] = nk[idx] * 0.2;
                    vd[idx] = nv[idx] * 0.25;
                }
            }
        }
        for d in 0..head_dim {
            let idx = (needle_pos * h_kv + 0) * head_dim + d;
            kd[idx] = if d < 16 { 4.0 } else { -4.0 };
            vd[idx] = if d % 2 == 0 { 8.0 } else { -6.0 };
        }
        q_pre_l.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[pre_s as i64, h_q as i64, head_dim as i64],
                &pseudo_vec(pre_s * h_q * head_dim, base + 3),
            )
            .unwrap(),
        );
        k_pre_l.push(
            DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, h_kv as i64, head_dim as i64], &kd)
                .unwrap(),
        );
        v_pre_l.push(
            DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, h_kv as i64, head_dim as i64], &vd)
                .unwrap(),
        );

        let mut qd = pseudo_vec(h_q * head_dim, base + 4);
        for v in &mut qd {
            *v *= 0.2;
        }
        let g = h_q / h_kv;
        for hq in 0..g {
            for d in 0..head_dim {
                qd[hq * head_dim + d] = if d < 16 { 4.0 } else { -4.0 };
            }
        }
        q_dec_l.push(
            DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, head_dim as i64], &qd).unwrap(),
        );
        k_dec_l.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_kv as i64, head_dim as i64],
                &pseudo_vec(h_kv * head_dim, base + 5)
                    .into_iter()
                    .map(|x| x * 0.1)
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        );
        v_dec_l.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[1, h_kv as i64, head_dim as i64],
                &pseudo_vec(h_kv * head_dim, base + 6)
                    .into_iter()
                    .map(|x| x * 0.1)
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        );
        q_clob_l.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[clob_s as i64, h_q as i64, head_dim as i64],
                &pseudo_vec(clob_s * h_q * head_dim, base + 20),
            )
            .unwrap(),
        );
        k_clob_l.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[clob_s as i64, h_kv as i64, head_dim as i64],
                &pseudo_vec(clob_s * h_kv * head_dim, base + 21),
            )
            .unwrap(),
        );
        v_clob_l.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[clob_s as i64, h_kv as i64, head_dim as i64],
                &pseudo_vec(clob_s * h_kv * head_dim, base + 22),
            )
            .unwrap(),
        );
    }

    // 1. TurboQuant 3-bit QJL + Dynamic Block-Sparse + fork_sequence + bit-exact Host Offload/Restore
    {
        let tq_spec = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks: pool_blocks,
                num_splits: 2,
            },
            KvCompressionCodec::TurboQuant3BitQjl,
        )
        .unwrap();
        let f32_spec = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks: pool_blocks,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
        )
        .unwrap();

        let mut f32_full = ComposableKvCache::new(&ctx, f32_spec, num_layers, h_kv, head_dim).unwrap();
        let mut tq_sparse = ComposableKvCache::new(&ctx, tq_spec, num_layers, h_kv, head_dim).unwrap();
        tq_sparse.set_block_sparse(&ctx, Some(bs_cfg)).unwrap();

        f32_full.init_sequence(1);
        tq_sparse.init_sequence(1);
        f32_full.begin_append(1, pre_s).unwrap();
        tq_sparse.begin_append(1, pre_s).unwrap();
        for li in 0..num_layers {
            let _ = f32_full
                .prefill_layer(&ctx, li, 1, &q_pre_l[li], &k_pre_l[li], &v_pre_l[li])
                .unwrap();
            let _ = tq_sparse
                .prefill_layer(&ctx, li, 1, &q_pre_l[li], &k_pre_l[li], &v_pre_l[li])
                .unwrap();
        }

        // Fork seq 1 -> seq 2 BEFORE offload to verify D2D block_bounds copy + bit-exact decode!
        tq_sparse.fork_sequence(&ctx, 1, 2).unwrap();

        // Decode seq 2 (forked) and f32_full reference.
        f32_full.begin_append(1, 1).unwrap();
        tq_sparse.begin_append(2, 1).unwrap();
        let mut ref_tq_outs = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let o_f32 = f32_full
                .decode_layer_batch(&ctx, li, &[1], &q_dec_l[li], &k_dec_l[li], &v_dec_l[li])
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let o_tq = tq_sparse
                .decode_layer_batch(&ctx, li, &[2], &q_dec_l[li], &k_dec_l[li], &v_dec_l[li])
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            // Retrieval group heads (0..2) recover the planted needle accurately under 3-bit TQ + BlockSparse!
            let g_elems = (h_q / h_kv) * head_dim;
            let cos_ret = cosine_sim(&o_f32[..g_elems], &o_tq[..g_elems]);
            assert!(
                cos_ret > 0.94,
                "TQ3+BlockSparse L{li} retrieval head cos={cos_ret} <= 0.94"
            );
            ref_tq_outs.push(o_tq);
        }
        let st_fork = tq_sparse.memory_stats();
        assert_eq!(st_fork.sparse_decode_calls, num_layers as u64);
        assert_eq!(st_fork.sparse_attended_blocks, (5 * num_layers) as u64);
        assert_eq!(st_fork.sparse_candidate_blocks, (11 * num_layers) as u64);

        // Offload seq 1 to host RAM, free seq 2, clobber 100% of device pages & bounds with seq 99,
        // shift physical block IDs with 1-block seq 88, then restore seq 1 -> MUST be bit-exact!
        let offloaded = tq_sparse.offload_sequence_to_host(&ctx, 1).unwrap();
        assert!(offloaded.host_bytes() > 0);
        tq_sparse.free_sequence(2);
        assert_eq!(tq_sparse.memory_stats().used_blocks, 0);

        tq_sparse.init_sequence(99);
        tq_sparse.begin_append(99, clob_s).unwrap();
        for li in 0..num_layers {
            let _ = tq_sparse
                .prefill_layer(&ctx, li, 99, &q_clob_l[li], &k_clob_l[li], &v_clob_l[li])
                .unwrap();
        }
        assert_eq!(tq_sparse.memory_stats().free_blocks, 0);
        tq_sparse.free_sequence(99);

        // Shift free list by 1 block so restored blocks land at distinct physical IDs.
        tq_sparse.init_sequence(88);
        tq_sparse.begin_append(88, block_size).unwrap();
        for li in 0..num_layers {
            let qs = slice_dim(&ctx, &q_clob_l[li], 0, 0, block_size).unwrap();
            let ks = slice_dim(&ctx, &k_clob_l[li], 0, 0, block_size).unwrap();
            let vs = slice_dim(&ctx, &v_clob_l[li], 0, 0, block_size).unwrap();
            let _ = tq_sparse.prefill_layer(&ctx, li, 88, &qs, &ks, &vs).unwrap();
        }

        tq_sparse
            .restore_sequence_from_host(&ctx, 1, &offloaded)
            .unwrap();
        tq_sparse.begin_append(1, 1).unwrap();
        for li in 0..num_layers {
            let got = tq_sparse
                .decode_layer_batch(&ctx, li, &[1], &q_dec_l[li], &k_dec_l[li], &v_dec_l[li])
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_bit_exact_f32(
                &format!("TQ3+BlockSparse Offload/Restore L{li}"),
                &got,
                &ref_tq_outs[li],
            );
        }
        println!(
            "  [BlockSparse + TQ3_QJL + fork + offload] host_bytes={}B | bit-exact diff=0.0",
            offloaded.host_bytes()
        );

        // Also verify restoring an offload captured WITHOUT bounds into a sparse-enabled pool
        // resets allocated blocks to sentinel (+MAX/-MAX) and decodes safely!
        let mut plain_tq = ComposableKvCache::new(&ctx, tq_spec, num_layers, h_kv, head_dim).unwrap();
        plain_tq.init_sequence(7);
        plain_tq.begin_append(7, pre_s).unwrap();
        for li in 0..num_layers {
            let _ = plain_tq
                .prefill_layer(&ctx, li, 7, &q_pre_l[li], &k_pre_l[li], &v_pre_l[li])
                .unwrap();
        }
        let off_no_bounds = plain_tq.offload_sequence_to_host(&ctx, 7).unwrap();
        assert!(off_no_bounds.host_bytes() < offloaded.host_bytes());
        tq_sparse.free_sequence(1);
        tq_sparse
            .restore_sequence_from_host(&ctx, 7, &off_no_bounds)
            .unwrap();
        tq_sparse.begin_append(7, 1).unwrap();
        for li in 0..num_layers {
            let got = tq_sparse
                .decode_layer_batch(&ctx, li, &[7], &q_dec_l[li], &k_dec_l[li], &v_dec_l[li])
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert!(got.iter().all(|v| v.is_finite()));
        }
    }

    // 2. DuoAttention (DuoSplitRuntime) + Dynamic Block-Sparse + bit-exact Host Offload/Restore
    {
        let layer_cfgs = vec![LayerKvConfig::uniform(h_kv, head_dim); num_layers];
        let ret_spec = ServingComboSpec::new(
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks: pool_blocks,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
        )
        .unwrap();
        let profile = make_duo_half_profile(num_layers, h_kv, 4, 16);

        let mut duo_full = ComposableKvCache::new_with_duo_profile(
            &ctx,
            ret_spec,
            &layer_cfgs,
            profile.clone(),
        )
        .unwrap();
        let mut duo_sparse =
            ComposableKvCache::new_with_duo_profile(&ctx, ret_spec, &layer_cfgs, profile).unwrap();
        duo_sparse.set_block_sparse(&ctx, Some(bs_cfg)).unwrap();
        assert_eq!(duo_sparse.block_sparse_config(), Some(bs_cfg));

        duo_full.init_sequence(1);
        duo_sparse.init_sequence(1);
        duo_full.begin_append(1, pre_s).unwrap();
        duo_sparse.begin_append(1, pre_s).unwrap();
        for li in 0..num_layers {
            let _ = duo_full
                .prefill_layer(&ctx, li, 1, &q_pre_l[li], &k_pre_l[li], &v_pre_l[li])
                .unwrap();
            let _ = duo_sparse
                .prefill_layer(&ctx, li, 1, &q_pre_l[li], &k_pre_l[li], &v_pre_l[li])
                .unwrap();
        }

        // Fork seq 1 -> seq 2 inside DuoSplit + BlockSparse, decode seq 2 as reference
        duo_sparse.fork_sequence(&ctx, 1, 2).unwrap();
        duo_full.begin_append(1, 1).unwrap();
        duo_sparse.begin_append(2, 1).unwrap();
        let mut duo_ref_outs = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let o_full = duo_full
                .decode_layer_batch(&ctx, li, &[1], &q_dec_l[li], &k_dec_l[li], &v_dec_l[li])
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let o_sp = duo_sparse
                .decode_layer_batch(&ctx, li, &[2], &q_dec_l[li], &k_dec_l[li], &v_dec_l[li])
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let g_elems = (h_q / h_kv) * head_dim;
            let cos_ret0 = cosine_sim(&o_full[..g_elems], &o_sp[..g_elems]);
            assert!(
                cos_ret0 > 0.999,
                "Duo+BlockSparse L{li} retrieval needle head cos={cos_ret0} <= 0.999"
            );
            // Streaming heads (second half of Q heads) are completely unaffected -> bit-exact!
            let half = o_full.len() / 2;
            assert_bit_exact_f32(
                &format!("Duo+BlockSparse streaming heads L{li}"),
                &o_sp[half..],
                &o_full[half..],
            );
            duo_ref_outs.push(o_sp);
        }
        let dst = duo_sparse.memory_stats();
        assert_eq!(dst.sparse_decode_calls, num_layers as u64);
        assert_eq!(dst.sparse_attended_blocks, (5 * num_layers) as u64);
        assert_eq!(dst.sparse_candidate_blocks, (11 * num_layers) as u64);

        // Offload Duo+BlockSparse seq 1 -> clobber pool -> restore -> bit-exact!
        let off_duo = duo_sparse.offload_sequence_to_host(&ctx, 1).unwrap();
        duo_sparse.free_sequence(2);
        assert_eq!(duo_sparse.memory_stats().used_blocks, 0);

        duo_sparse.init_sequence(99);
        duo_sparse.begin_append(99, clob_s).unwrap();
        for li in 0..num_layers {
            let _ = duo_sparse
                .prefill_layer(&ctx, li, 99, &q_clob_l[li], &k_clob_l[li], &v_clob_l[li])
                .unwrap();
        }
        duo_sparse.free_sequence(99);

        duo_sparse
            .restore_sequence_from_host(&ctx, 1, &off_duo)
            .unwrap();
        duo_sparse.begin_append(1, 1).unwrap();
        for li in 0..num_layers {
            let got = duo_sparse
                .decode_layer_batch(&ctx, li, &[1], &q_dec_l[li], &k_dec_l[li], &v_dec_l[li])
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_bit_exact_f32(
                &format!("Duo+BlockSparse Offload/Restore L{li}"),
                &got,
                &duo_ref_outs[li],
            );
        }
        println!(
            "  [BlockSparse + DuoSplit + offload     ] host_bytes={}B | bit-exact diff=0.0",
            off_duo.host_bytes()
        );
    }
}

#[test]
fn test_mla_latent_block_sparse_needle_and_offload() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (num_layers, r, d_pe, h_q) = (2usize, 32usize, 16usize, 4usize);
    let block_size = 16usize;
    let pre_s = 192usize; // 12 blocks (0..12)
    let pool_blocks = 24usize;
    let clob_s = pool_blocks * block_size;
    let needle1_pos = 52usize; // middle block 3 (3 * 16 + 4)
    let needle2_pos = 133usize; // middle block 8 (8 * 16 + 5)
    let scale = 1.0f32 / ((r + d_pe) as f32).sqrt();
    let bs_cfg = BlockSparseConfig {
        top_k_blocks: 2,
        sink_blocks: 1,
        local_blocks: 2,
        min_blocks_to_activate: 8,
    };

    let mut c_pre_l = Vec::with_capacity(num_layers);
    let mut p_pre_l = Vec::with_capacity(num_layers);
    let mut c_clob_l = Vec::with_capacity(num_layers);
    let mut p_clob_l = Vec::with_capacity(num_layers);
    for li in 0..num_layers {
        let base = 35000 + (li as u64) * 100;
        let nc = pseudo_vec(pre_s * r, base + 1);
        let np = pseudo_vec(pre_s * d_pe, base + 2);
        let mut cd: Vec<f32> = nc.into_iter().map(|x| x * 0.15).collect();
        let mut pd: Vec<f32> = np.into_iter().map(|x| x * 0.15).collect();
        // Plant Needle 1 at block 3 (t = 52)
        for d in 0..r {
            cd[needle1_pos * r + d] = if d < 8 {
                4.0
            } else if d < 16 {
                -4.0
            } else {
                0.0
            };
        }
        for d in 0..d_pe {
            pd[needle1_pos * d_pe + d] = if d < 8 { 3.5 } else { -3.5 };
        }
        // Plant Needle 2 at block 8 (t = 133)
        for d in 0..r {
            cd[needle2_pos * r + d] = if d < 16 {
                0.0
            } else if d < 24 {
                4.0
            } else {
                -4.0
            };
        }
        for d in 0..d_pe {
            pd[needle2_pos * d_pe + d] = if d < 8 { -3.5 } else { 3.5 };
        }
        c_pre_l.push(DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, r as i64], &cd).unwrap());
        p_pre_l.push(DenseTensor::from_f32_slice(&ctx, &[pre_s as i64, d_pe as i64], &pd).unwrap());
        c_clob_l.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[clob_s as i64, r as i64],
                &pseudo_vec(clob_s * r, base + 21),
            )
            .unwrap(),
        );
        p_clob_l.push(
            DenseTensor::from_f32_slice(
                &ctx,
                &[clob_s as i64, d_pe as i64],
                &pseudo_vec(clob_s * d_pe, base + 22),
            )
            .unwrap(),
        );
    }

    // Queries matching Needle 1 and Needle 2
    let mut qa1_d = vec![0.0f32; h_q * r];
    let mut qp1_d = vec![0.0f32; h_q * d_pe];
    let mut qa2_d = vec![0.0f32; h_q * r];
    let mut qp2_d = vec![0.0f32; h_q * d_pe];
    for hi in 0..h_q {
        for d in 0..r {
            qa1_d[hi * r + d] = if d < 8 {
                4.0
            } else if d < 16 {
                -4.0
            } else {
                0.0
            };
            qa2_d[hi * r + d] = if d < 16 {
                0.0
            } else if d < 24 {
                4.0
            } else {
                -4.0
            };
        }
        for d in 0..d_pe {
            qp1_d[hi * d_pe + d] = if d < 8 { 3.5 } else { -3.5 };
            qp2_d[hi * d_pe + d] = if d < 8 { -3.5 } else { 3.5 };
        }
    }
    let qa1 = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, r as i64], &qa1_d).unwrap();
    let qp1 = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, d_pe as i64], &qp1_d).unwrap();
    let qa2 = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, r as i64], &qa2_d).unwrap();
    let qp2 = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, d_pe as i64], &qp2_d).unwrap();

    for (label, codec, min_cos) in [
        ("MLA+FusedF32", KvCompressionCodec::F32, 0.999),
        ("MLA+TQ3_QJL", KvCompressionCodec::TurboQuant3BitQjl, 0.99),
    ] {
        let mut mla_full =
            MlaLatentKvCache::new(&ctx, num_layers, r, d_pe, block_size, pool_blocks, codec)
                .unwrap();
        let mut mla_sparse =
            MlaLatentKvCache::new(&ctx, num_layers, r, d_pe, block_size, pool_blocks, codec)
                .unwrap();
        let base_bytes = mla_sparse.memory_stats().pool_allocated_bytes;
        mla_sparse.set_block_sparse(&ctx, Some(bs_cfg)).unwrap();
        assert_eq!(mla_sparse.block_sparse_config(), Some(bs_cfg));
        assert!(mla_sparse.memory_stats().pool_allocated_bytes > base_bytes);

        mla_full.init_sequence(1);
        mla_sparse.init_sequence(1);
        mla_full.begin_append(1, pre_s).unwrap();
        mla_sparse.begin_append(1, pre_s).unwrap();
        for li in 0..num_layers {
            mla_full
                .scatter_layer(&ctx, li, 1, &c_pre_l[li], Some(&p_pre_l[li]))
                .unwrap();
            mla_sparse
                .scatter_layer(&ctx, li, 1, &c_pre_l[li], Some(&p_pre_l[li]))
                .unwrap();
        }

        // Turn 1: Needle 1 @ block 3, Turn 2: Needle 2 @ block 8
        let mut ref_t1 = Vec::with_capacity(num_layers);
        let mut ref_t2 = Vec::with_capacity(num_layers);
        for li in 0..num_layers {
            let f1 = mla_full
                .attend_absorbed_decode(&ctx, li, &[1], &qa1, Some(&qp1), scale)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let s1 = mla_sparse
                .attend_absorbed_decode(&ctx, li, &[1], &qa1, Some(&qp1), scale)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let cos1 = cosine_sim(&f1, &s1);
            assert!(
                cos1 > min_cos,
                "{label} L{li} needle 1 cos={cos1} <= {min_cos}"
            );
            ref_t1.push(s1);

            let f2 = mla_full
                .attend_absorbed_decode(&ctx, li, &[1], &qa2, Some(&qp2), scale)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let s2 = mla_sparse
                .attend_absorbed_decode(&ctx, li, &[1], &qa2, Some(&qp2), scale)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let cos2 = cosine_sim(&f2, &s2);
            assert!(
                cos2 > min_cos,
                "{label} L{li} needle 2 cos={cos2} <= {min_cos}"
            );
            ref_t2.push(s2);
        }
        let st = mla_sparse.memory_stats();
        assert_eq!(st.sparse_decode_calls, (2 * num_layers) as u64);
        assert_eq!(st.sparse_candidate_blocks, (2 * num_layers * 12) as u64);
        assert_eq!(st.sparse_attended_blocks, (2 * num_layers * 5) as u64);

        // Fork seq 1 -> seq 2 and verify bit-exact bounds copy
        mla_sparse.fork_sequence(&ctx, 1, 2).unwrap();
        for li in 0..num_layers {
            let f_o1 = mla_sparse
                .attend_absorbed_decode(&ctx, li, &[2], &qa1, Some(&qp1), scale)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_bit_exact_f32(&format!("{label} fork L{li}"), &f_o1, &ref_t1[li]);
        }
        mla_sparse.free_sequence(2);

        // Host offload -> clobber 100% of device pool + bounds -> shift physical IDs -> restore!
        let off = mla_sparse.offload_sequence_to_host(&ctx, 1).unwrap();
        assert_eq!(mla_sparse.memory_stats().used_blocks, 0);

        mla_sparse.init_sequence(99);
        mla_sparse.begin_append(99, clob_s).unwrap();
        for li in 0..num_layers {
            mla_sparse
                .scatter_layer(&ctx, li, 99, &c_clob_l[li], Some(&p_clob_l[li]))
                .unwrap();
        }
        assert_eq!(mla_sparse.memory_stats().free_blocks, 0);
        mla_sparse.free_sequence(99);

        mla_sparse.init_sequence(88);
        mla_sparse.begin_append(88, block_size).unwrap();
        for li in 0..num_layers {
            let cs = slice_dim(&ctx, &c_clob_l[li], 0, 0, block_size).unwrap();
            let ps = slice_dim(&ctx, &p_clob_l[li], 0, 0, block_size).unwrap();
            mla_sparse
                .scatter_layer(&ctx, li, 88, &cs, Some(&ps))
                .unwrap();
        }

        mla_sparse.restore_sequence_from_host(&ctx, 1, &off).unwrap();
        for li in 0..num_layers {
            let r1 = mla_sparse
                .attend_absorbed_decode(&ctx, li, &[1], &qa1, Some(&qp1), scale)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let r2 = mla_sparse
                .attend_absorbed_decode(&ctx, li, &[1], &qa2, Some(&qp2), scale)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_bit_exact_f32(&format!("{label} restore needle1 L{li}"), &r1, &ref_t1[li]);
            assert_bit_exact_f32(&format!("{label} restore needle2 L{li}"), &r2, &ref_t2[li]);
        }
        println!(
            "  [MLA BlockSparse {label:12}] attended=5/12 | host_bytes={}B | bit-exact diff=0.0",
            off.host_bytes()
        );
    }
}
