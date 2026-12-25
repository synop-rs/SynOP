//! Layer 5 Model-Agnostic Composable Serving Matrix Tests (`AttentionExecutionMode × KvCompressionCodec`).

use synop_compute::{ComputeContext, DenseTensor};
use synop_serve::{
    AttentionExecutionMode, ComposableKvCache, KvCompressionCodec, RecurrentStatePool,
    ServingComboSpec,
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
