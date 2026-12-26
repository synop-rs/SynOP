//! Layer 5 model-agnostic looped KV caching (`RecurrentKvCacheMode`, `ComposableKvCache::rewind_layer_sequence`,
//! `ComposableKvCache::seq_layer_len`) and self-speculative strategy (`SpecDraftStrategy::SelfLoopDraft`) tests.

use synop_compute::{ComputeContext, DenseTensor};
use synop_serve::{
    AttentionExecutionMode, ComposableKvCache, DuoHeadProfile, DuoLayerHeadSpec,
    KvCompressionCodec, LayerKvConfig, RecurrentKvCacheMode, ServeError, ServingComboSpec,
    SpecDraftStrategy,
};

fn pseudo_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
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
            (((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32) * scale
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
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
fn recurrent_kv_cache_mode_parsing_strings_and_loop_slots() {
    assert_eq!(RecurrentKvCacheMode::default(), RecurrentKvCacheMode::PerLoop);

    for name in ["per_loop", "per-loop", "perloop", " PER_LOOP ", "Per-Loop"] {
        assert_eq!(
            RecurrentKvCacheMode::from_str_name(name).unwrap(),
            RecurrentKvCacheMode::PerLoop,
            "failed parsing {name}"
        );
    }
    for name in [
        "last_loop",
        "last-loop",
        "lastloop",
        " LAST_LOOP ",
        "Last-Loop",
    ] {
        assert_eq!(
            RecurrentKvCacheMode::from_str_name(name).unwrap(),
            RecurrentKvCacheMode::LastLoop,
            "failed parsing {name}"
        );
    }
    for bad in ["", "first_loop", "shared", "loop_2"] {
        assert!(
            matches!(
                RecurrentKvCacheMode::from_str_name(bad),
                Err(ServeError::InvalidConfig { .. })
            ),
            "expected InvalidConfig for {bad:?}"
        );
    }

    assert_eq!(RecurrentKvCacheMode::PerLoop.as_str(), "per_loop");
    assert_eq!(RecurrentKvCacheMode::LastLoop.as_str(), "last_loop");

    assert_eq!(RecurrentKvCacheMode::PerLoop.effective_loop_slots(0), 1);
    assert_eq!(RecurrentKvCacheMode::PerLoop.effective_loop_slots(1), 1);
    assert_eq!(RecurrentKvCacheMode::PerLoop.effective_loop_slots(4), 4);
    assert_eq!(RecurrentKvCacheMode::PerLoop.effective_loop_slots(8), 8);

    assert_eq!(RecurrentKvCacheMode::LastLoop.effective_loop_slots(0), 1);
    assert_eq!(RecurrentKvCacheMode::LastLoop.effective_loop_slots(1), 1);
    assert_eq!(RecurrentKvCacheMode::LastLoop.effective_loop_slots(4), 1);
    assert_eq!(RecurrentKvCacheMode::LastLoop.effective_loop_slots(8), 1);
}

#[test]
fn spec_draft_strategy_self_loop_draft_validation() {
    let valid = SpecDraftStrategy::SelfLoopDraft {
        draft_loops: 1,
        target_loops: 4,
        max_draft_tokens: 4,
    };
    assert!(valid.validate().is_ok());
    assert_eq!(valid.max_candidate_nodes(), 4);

    let valid_min = SpecDraftStrategy::SelfLoopDraft {
        draft_loops: 2,
        target_loops: 3,
        max_draft_tokens: 1,
    };
    assert!(valid_min.validate().is_ok());
    assert_eq!(valid_min.max_candidate_nodes(), 1);

    // Reject draft_loops == 0
    let zero_draft = SpecDraftStrategy::SelfLoopDraft {
        draft_loops: 0,
        target_loops: 4,
        max_draft_tokens: 4,
    };
    assert!(matches!(
        zero_draft.validate(),
        Err(ServeError::SpeculativeFailed(_))
    ));

    // Reject target_loops == draft_loops
    let eq_loops = SpecDraftStrategy::SelfLoopDraft {
        draft_loops: 2,
        target_loops: 2,
        max_draft_tokens: 4,
    };
    assert!(matches!(
        eq_loops.validate(),
        Err(ServeError::SpeculativeFailed(_))
    ));

    // Reject target_loops < draft_loops
    let target_lt_draft = SpecDraftStrategy::SelfLoopDraft {
        draft_loops: 4,
        target_loops: 2,
        max_draft_tokens: 4,
    };
    assert!(matches!(
        target_lt_draft.validate(),
        Err(ServeError::SpeculativeFailed(_))
    ));

    // Reject max_draft_tokens == 0
    let zero_tokens = SpecDraftStrategy::SelfLoopDraft {
        draft_loops: 1,
        target_loops: 4,
        max_draft_tokens: 0,
    };
    assert!(matches!(
        zero_tokens.validate(),
        Err(ServeError::SpeculativeFailed(_))
    ));
}

#[test]
fn rewind_layer_sequence_last_loop_3layer_all_modes() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let num_layers = 3usize; // layer 0 = input prelude, layer 1 = recurrent (4 loops), layer 2 = output coda
    let (h_q, h_kv, head_dim) = (4usize, 2usize, 32usize);
    let prefill_len = 4usize;
    let decode_steps = 3usize;
    let total_tokens = prefill_len + decode_steps;
    let num_loops = 4usize;
    let block_size = 4usize;
    let num_blocks = 16usize;

    let make_qkv = |t: usize, seed: u64, scale: f32| -> (DenseTensor, DenseTensor, DenseTensor) {
        let q = DenseTensor::from_f32_slice(
            &ctx,
            &[t as i64, h_q as i64, head_dim as i64],
            &pseudo_vec(t * h_q * head_dim, seed, scale),
        )
        .unwrap();
        let k = DenseTensor::from_f32_slice(
            &ctx,
            &[t as i64, h_kv as i64, head_dim as i64],
            &pseudo_vec(t * h_kv * head_dim, seed + 100, scale),
        )
        .unwrap();
        let v = DenseTensor::from_f32_slice(
            &ctx,
            &[t as i64, h_kv as i64, head_dim as i64],
            &pseudo_vec(t * h_kv * head_dim, seed + 200, scale),
        )
        .unwrap();
        (q, k, v)
    };

    // Layer 0 & Layer 2 prefill + decode Q/K/V (non-recurrent, executed once per step).
    let l0_pre = make_qkv(prefill_len, 10, 1.0);
    let l2_pre = make_qkv(prefill_len, 20, 1.0);
    let l0_dec: Vec<_> = (0..decode_steps)
        .map(|s| make_qkv(1, 30 + s as u64, 1.0))
        .collect();
    let l2_dec: Vec<_> = (0..decode_steps)
        .map(|s| make_qkv(1, 40 + s as u64, 1.0))
        .collect();

    // Layer 1 (recurrent) prefill + decode Q/K/V per loop pass.
    // Deliberately make loops 0..3 large-magnitude distractors so any stale KV leak is immediately caught!
    let l1_pre_loops: Vec<_> = (0..num_loops)
        .map(|l| {
            let scale = if l + 1 == num_loops { 1.0 } else { 8.0 };
            make_qkv(prefill_len, 1000 + l as u64 * 17, scale)
        })
        .collect();
    let l1_dec_loops: Vec<Vec<_>> = (0..decode_steps)
        .map(|s| {
            (0..num_loops)
                .map(|l| {
                    let scale = if l + 1 == num_loops { 1.0 } else { 8.0 };
                    make_qkv(1, 2000 + s as u64 * 100 + l as u64 * 17, scale)
                })
                .collect()
        })
        .collect();

    // Ground-truth F32 FlashAttention reference (fed ONLY final loop's K/V on Layer 1).
    let run_clean_reference = |spec: ServingComboSpec| -> [Vec<f32>; 3] {
        let mut ref_cache =
            ComposableKvCache::new(&ctx, spec, num_layers, h_kv, head_dim).unwrap();
        let seq = 77u64;
        ref_cache.init_sequence(seq);
        ref_cache.begin_append(seq, prefill_len).unwrap();
        let _ = ref_cache
            .prefill_layer(&ctx, 0, seq, &l0_pre.0, &l0_pre.1, &l0_pre.2)
            .unwrap();
        let last_pre = &l1_pre_loops[num_loops - 1];
        let _ = ref_cache
            .prefill_layer(&ctx, 1, seq, &last_pre.0, &last_pre.1, &last_pre.2)
            .unwrap();
        let _ = ref_cache
            .prefill_layer(&ctx, 2, seq, &l2_pre.0, &l2_pre.1, &l2_pre.2)
            .unwrap();

        let mut last_outs = [Vec::new(), Vec::new(), Vec::new()];
        for s in 0..decode_steps {
            ref_cache.begin_append(seq, 1).unwrap();
            last_outs[0] = ref_cache
                .decode_layer_batch(&ctx, 0, &[seq], &l0_dec[s].0, &l0_dec[s].1, &l0_dec[s].2)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            let last_dec = &l1_dec_loops[s][num_loops - 1];
            last_outs[1] = ref_cache
                .decode_layer_batch(&ctx, 1, &[seq], &last_dec.0, &last_dec.1, &last_dec.2)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            last_outs[2] = ref_cache
                .decode_layer_batch(&ctx, 2, &[seq], &l2_dec[s].0, &l2_dec[s].1, &l2_dec[s].2)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
        }
        last_outs
    };

    let f32_flash_truth = run_clean_reference(
        ServingComboSpec::new(
            AttentionExecutionMode::FlashAttention,
            KvCompressionCodec::F32,
        )
        .unwrap(),
    );

    let cases = [
        (
            "Flash+F32",
            AttentionExecutionMode::FlashAttention,
            KvCompressionCodec::F32,
            0.9999f64,
        ),
        (
            "Flash+TQ3_QJL",
            AttentionExecutionMode::FlashAttention,
            KvCompressionCodec::TurboQuant3BitQjl,
            0.93f64,
        ),
        (
            "Paged+F32",
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
            0.9999f64,
        ),
        (
            "Paged+Int8",
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks,
                num_splits: 2,
            },
            KvCompressionCodec::Int8PerToken,
            0.998f64,
        ),
        (
            "Paged+Fp8",
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks,
                num_splits: 2,
            },
            KvCompressionCodec::Fp8E4M3PerToken,
            0.99f64,
        ),
        (
            "Paged+TQ3_QJL",
            AttentionExecutionMode::PagedAttention {
                block_size,
                num_blocks,
                num_splits: 2,
            },
            KvCompressionCodec::TurboQuant3BitQjl,
            0.93f64,
        ),
        (
            "Sink+F32",
            AttentionExecutionMode::AttentionSink {
                num_sink_tokens: 2,
                window_size: 8,
                fp32_sinks: true,
            },
            KvCompressionCodec::F32,
            0.9999f64,
        ),
        (
            "Sink+TQ3_QJL",
            AttentionExecutionMode::AttentionSink {
                num_sink_tokens: 2,
                window_size: 8,
                fp32_sinks: true,
            },
            KvCompressionCodec::TurboQuant3BitQjl,
            0.93f64,
        ),
        (
            "PagedSink+F32",
            AttentionExecutionMode::PagedAttentionSink {
                block_size,
                num_blocks,
                num_splits: 2,
                num_sink_tokens: 2,
                window_size: 8,
            },
            KvCompressionCodec::F32,
            0.9999f64,
        ),
        (
            "PagedSink+TQ3_QJL",
            AttentionExecutionMode::PagedAttentionSink {
                block_size,
                num_blocks,
                num_splits: 2,
                num_sink_tokens: 2,
                window_size: 8,
            },
            KvCompressionCodec::TurboQuant3BitQjl,
            0.93f64,
        ),
        (
            "CascadePaged+F32",
            AttentionExecutionMode::CascadePrefixPaged {
                block_size,
                num_blocks,
                num_splits: 2,
            },
            KvCompressionCodec::F32,
            0.9999f64,
        ),
    ];

    for (label, mode, codec, min_cos_vs_truth) in cases {
        let spec = ServingComboSpec::new(mode, codec).unwrap();
        let same_mode_ref = run_clean_reference(spec);
        let mut cache = ComposableKvCache::new(&ctx, spec, num_layers, h_kv, head_dim).unwrap();
        let seq = 1u64;
        cache.init_sequence(seq);

        // Validation guards on empty sequence
        assert!(matches!(
            cache.rewind_layer_sequence(&ctx, seq, num_layers, 0),
            Err(ServeError::LayerIndexOutOfBounds { .. })
        ));
        assert!(matches!(
            cache.rewind_layer_sequence(&ctx, 9999, 1, 0),
            Err(ServeError::InvalidConfig { .. })
        ));
        assert!(matches!(
            cache.rewind_layer_sequence(&ctx, seq, 1, 1),
            Err(ServeError::InvalidConfig { .. })
        ));
        // No-op when new_len == cur_len
        cache.rewind_layer_sequence(&ctx, seq, 1, 0).unwrap();

        // Prefill step: layer 0 once, layer 1 looped 4x with LastLoop rewind, layer 2 once.
        cache.begin_append(seq, prefill_len).unwrap();
        let _ = cache
            .prefill_layer(&ctx, 0, seq, &l0_pre.0, &l0_pre.1, &l0_pre.2)
            .unwrap();
        assert_eq!(cache.seq_layer_len(seq, 0), prefill_len);
        assert_eq!(cache.seq_layer_len(seq, 1), 0);
        assert_eq!(cache.seq_layer_len(seq, 2), 0);

        let pre_base_l1 = cache.seq_layer_len(seq, 1);
        for (l, qkv) in l1_pre_loops.iter().enumerate() {
            if l > 0 {
                cache
                    .rewind_layer_sequence(&ctx, seq, 1, pre_base_l1)
                    .unwrap();
                assert_eq!(cache.seq_layer_len(seq, 1), pre_base_l1);
                // Layer 0 and Layer 2 MUST remain completely untouched!
                assert_eq!(cache.seq_layer_len(seq, 0), prefill_len);
                assert_eq!(cache.seq_layer_len(seq, 2), 0);
            }
            let out_l1 = cache
                .prefill_layer(&ctx, 1, seq, &qkv.0, &qkv.1, &qkv.2)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert!(
                out_l1.iter().all(|v| v.is_finite()),
                "{label} prefill loop {l} produced non-finite output"
            );
            assert_eq!(cache.seq_layer_len(seq, 1), prefill_len);
        }

        let _ = cache
            .prefill_layer(&ctx, 2, seq, &l2_pre.0, &l2_pre.1, &l2_pre.2)
            .unwrap();
        assert_eq!(cache.seq_layer_len(seq, 0), prefill_len);
        assert_eq!(cache.seq_layer_len(seq, 1), prefill_len);
        assert_eq!(cache.seq_layer_len(seq, 2), prefill_len);

        // 3 decode tokens: layer 0 once, layer 1 looped 4x with LastLoop rewind, layer 2 once.
        let mut final_outs = [Vec::new(), Vec::new(), Vec::new()];
        for s in 0..decode_steps {
            let prev_len = prefill_len + s;
            let expected_len = prev_len + 1;
            cache.begin_append(seq, 1).unwrap();

            final_outs[0] = cache
                .decode_layer_batch(&ctx, 0, &[seq], &l0_dec[s].0, &l0_dec[s].1, &l0_dec[s].2)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_eq!(cache.seq_layer_len(seq, 0), expected_len);
            assert_eq!(cache.seq_layer_len(seq, 1), prev_len);
            assert_eq!(cache.seq_layer_len(seq, 2), prev_len);

            let dec_base_l1 = cache.seq_layer_len(seq, 1);
            assert_eq!(dec_base_l1, prev_len);
            for (l, qkv) in l1_dec_loops[s].iter().enumerate() {
                if l > 0 {
                    cache
                        .rewind_layer_sequence(&ctx, seq, 1, dec_base_l1)
                        .unwrap();
                    assert_eq!(cache.seq_layer_len(seq, 1), dec_base_l1);
                    // Layer 0 already advanced; Layer 2 still at prev_len; neither touched!
                    assert_eq!(cache.seq_layer_len(seq, 0), expected_len);
                    assert_eq!(cache.seq_layer_len(seq, 2), prev_len);
                }
                final_outs[1] = cache
                    .decode_layer_batch(&ctx, 1, &[seq], &qkv.0, &qkv.1, &qkv.2)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                assert_eq!(cache.seq_layer_len(seq, 1), expected_len);
            }

            final_outs[2] = cache
                .decode_layer_batch(&ctx, 2, &[seq], &l2_dec[s].0, &l2_dec[s].1, &l2_dec[s].2)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_eq!(cache.seq_layer_len(seq, 2), expected_len);
        }

        // Verify final lengths and telemetry
        for li in 0..num_layers {
            assert_eq!(
                cache.seq_layer_len(seq, li),
                total_tokens,
                "{label} layer {li} final len mismatch"
            );
        }
        assert_eq!(cache.memory_stats().total_seen_tokens, total_tokens);

        // Verify exact match vs clean 1-loop reference of the SAME mode/codec (0 stale KV leakage!)
        for li in 0..num_layers {
            assert!(
                final_outs[li].iter().all(|v| v.is_finite()),
                "{label} layer {li} non-finite final output"
            );
            let diff = max_abs_diff(&final_outs[li], &same_mode_ref[li]);
            assert!(
                diff < 1e-5,
                "{label} layer {li} diverged from clean 1-loop reference: max_abs_diff={diff}"
            );
            let cos = cosine_sim(&final_outs[li], &f32_flash_truth[li]);
            assert!(
                cos > min_cos_vs_truth,
                "{label} layer {li} cosine_sim={cos:.5} <= {min_cos_vs_truth}"
            );
        }

        // Verify ZERO leaked pages in paged modes!
        if mode.is_paged() {
            let expected_blocks = total_tokens.div_ceil(block_size);
            for li in 0..num_layers {
                assert_eq!(
                    cache.seq_layer_block_count(seq, li),
                    expected_blocks,
                    "{label} layer {li} block table len mismatch"
                );
                assert_eq!(
                    cache.layer_used_blocks(li),
                    expected_blocks,
                    "{label} layer {li} leaked pages"
                );
                assert_eq!(
                    cache.layer_free_blocks(li),
                    num_blocks - expected_blocks,
                    "{label} layer {li} free block count mismatch"
                );
            }
            cache.free_sequence(seq);
            for li in 0..num_layers {
                assert_eq!(
                    cache.layer_used_blocks(li),
                    0,
                    "{label} layer {li} leaked pages after free_sequence"
                );
                assert_eq!(
                    cache.layer_free_blocks(li),
                    num_blocks,
                    "{label} layer {li} free blocks not fully reclaimed"
                );
            }
        }
    }
}

#[test]
fn rewind_layer_sequence_sink_boundary_layer0_and_duo_runtime() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (h_q, h_kv, head_dim) = (4usize, 2usize, 32usize);

    // 1. AttentionSink rewinding INTO sink tokens (new_len < sink_len) & AT sink boundary (new_len == sink_len)
    //    AND rewinding layer_idx == 0 (no prelude layer) without corrupting seen_len.
    let sink_spec = ServingComboSpec::new(
        AttentionExecutionMode::AttentionSink {
            num_sink_tokens: 4,
            window_size: 8,
            fp32_sinks: true,
        },
        KvCompressionCodec::F32,
    )
    .unwrap();
    let mut sink_cache = ComposableKvCache::new(&ctx, sink_spec, 2, h_kv, head_dim).unwrap();
    sink_cache.init_sequence(1);
    sink_cache.begin_append(1, 5).unwrap();
    let q5 = DenseTensor::from_f32_slice(&ctx, &[5, h_q as i64, head_dim as i64], &pseudo_vec(5 * h_q * head_dim, 1, 1.0)).unwrap();
    let k5 = DenseTensor::from_f32_slice(&ctx, &[5, h_kv as i64, head_dim as i64], &pseudo_vec(5 * h_kv * head_dim, 2, 1.0)).unwrap();
    let v5 = DenseTensor::from_f32_slice(&ctx, &[5, h_kv as i64, head_dim as i64], &pseudo_vec(5 * h_kv * head_dim, 3, 1.0)).unwrap();
    let _ = sink_cache.prefill_layer(&ctx, 0, 1, &q5, &k5, &v5).unwrap();
    let _ = sink_cache.prefill_layer(&ctx, 1, 1, &q5, &k5, &v5).unwrap();
    assert_eq!(sink_cache.seq_layer_len(1, 0), 5);
    assert_eq!(sink_cache.seq_layer_len(1, 1), 5);

    // Rewind layer 0 to exact sink boundary (4) -> clears k_win, preserves k_sink, layer 1 & seen_len untouched
    sink_cache.rewind_layer_sequence(&ctx, 1, 0, 4).unwrap();
    assert_eq!(sink_cache.seq_layer_len(1, 0), 4);
    assert_eq!(sink_cache.seq_layer_len(1, 1), 5);
    assert_eq!(sink_cache.memory_stats().total_seen_tokens, 5);

    // Rewind layer 0 strictly inside k_sink (2 < 4)
    sink_cache.rewind_layer_sequence(&ctx, 1, 0, 2).unwrap();
    assert_eq!(sink_cache.seq_layer_len(1, 0), 2);
    assert_eq!(sink_cache.seq_layer_len(1, 1), 5);
    assert_eq!(sink_cache.memory_stats().total_seen_tokens, 5);

    // Decode 1 token back into layer 0's sink slot
    let q1 = DenseTensor::from_f32_slice(&ctx, &[1, h_q as i64, head_dim as i64], &pseudo_vec(h_q * head_dim, 11, 1.0)).unwrap();
    let k1 = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &pseudo_vec(h_kv * head_dim, 12, 1.0)).unwrap();
    let v1 = DenseTensor::from_f32_slice(&ctx, &[1, h_kv as i64, head_dim as i64], &pseudo_vec(h_kv * head_dim, 13, 1.0)).unwrap();
    let out_sink = sink_cache
        .decode_layer_batch(&ctx, 0, &[1], &q1, &k1, &v1)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert!(out_sink.iter().all(|v| v.is_finite()));
    assert_eq!(sink_cache.seq_layer_len(1, 0), 3);
    assert_eq!(sink_cache.seq_layer_len(1, 1), 5);

    // 2. DuoSplitRuntime delegation (mixed retrieval + streaming heads in PagedAttention mode)
    let layer_cfgs = vec![LayerKvConfig::uniform(h_kv, head_dim); 3];
    let profile = DuoHeadProfile {
        sink_tokens: 2,
        window_size: 8,
        retrieval_ratio: 0.5,
        layers: vec![
            DuoLayerHeadSpec {
                layer_idx: 0,
                num_kv_heads: h_kv,
                retrieval_kv_heads: h_kv, // pure retrieval
                kv_head_order: vec![0, 1],
                head_scores: vec![1.0, 0.9],
            },
            DuoLayerHeadSpec {
                layer_idx: 1,
                num_kv_heads: h_kv,
                retrieval_kv_heads: 1, // mixed: 1 retrieval + 1 streaming
                kv_head_order: vec![0, 1],
                head_scores: vec![0.8, 0.2],
            },
            DuoLayerHeadSpec {
                layer_idx: 2,
                num_kv_heads: h_kv,
                retrieval_kv_heads: 0, // pure streaming
                kv_head_order: vec![0, 1],
                head_scores: vec![0.1, 0.05],
            },
        ],
    };
    let duo_spec = ServingComboSpec::new(
        AttentionExecutionMode::PagedAttention {
            block_size: 4,
            num_blocks: 16,
            num_splits: 2,
        },
        KvCompressionCodec::F32,
    )
    .unwrap();
    let mut duo_cache =
        ComposableKvCache::new_with_duo_profile(&ctx, duo_spec, &layer_cfgs, profile).unwrap();
    duo_cache.init_sequence(42);
    duo_cache.begin_append(42, 4).unwrap();

    let q4 = DenseTensor::from_f32_slice(&ctx, &[4, h_q as i64, head_dim as i64], &pseudo_vec(4 * h_q * head_dim, 51, 1.0)).unwrap();
    let k4 = DenseTensor::from_f32_slice(&ctx, &[4, h_kv as i64, head_dim as i64], &pseudo_vec(4 * h_kv * head_dim, 52, 1.0)).unwrap();
    let v4 = DenseTensor::from_f32_slice(&ctx, &[4, h_kv as i64, head_dim as i64], &pseudo_vec(4 * h_kv * head_dim, 53, 1.0)).unwrap();
    let _ = duo_cache.prefill_layer(&ctx, 0, 42, &q4, &k4, &v4).unwrap();
    let _ = duo_cache.prefill_layer(&ctx, 1, 42, &q4, &k4, &v4).unwrap();
    let _ = duo_cache.prefill_layer(&ctx, 2, 42, &q4, &k4, &v4).unwrap();

    // Rewind ONLY mixed layer 1 back to 0 and re-prefill, verifying layers 0 & 2 untouched and zero leaked blocks!
    assert!(matches!(
        duo_cache.rewind_layer_sequence(&ctx, 42, 3, 0),
        Err(ServeError::LayerIndexOutOfBounds { .. })
    ));
    assert!(matches!(
        duo_cache.rewind_layer_sequence(&ctx, 42, 1, 5),
        Err(ServeError::InvalidConfig { .. })
    ));
    duo_cache.rewind_layer_sequence(&ctx, 42, 1, 0).unwrap();
    assert_eq!(duo_cache.seq_layer_len(42, 0), 4);
    assert_eq!(duo_cache.seq_layer_len(42, 1), 0);
    assert_eq!(duo_cache.seq_layer_len(42, 2), 4);
    assert_eq!(duo_cache.layer_used_blocks(1), 0);

    let _ = duo_cache.prefill_layer(&ctx, 1, 42, &q4, &k4, &v4).unwrap();
    assert_eq!(duo_cache.seq_layer_len(42, 1), 4);
    // 1 block in ret_cache + 1 block in str_cache = 2 total blocks on mixed layer 1
    assert_eq!(duo_cache.layer_used_blocks(1), 2);

    // Decode 1 token on all 3 layers, rewind ONLY layer 1 back to 4, then re-decode layer 1!
    duo_cache.begin_append(42, 1).unwrap();
    let _ = duo_cache
        .decode_layer_batch(&ctx, 0, &[42], &q1, &k1, &v1)
        .unwrap();
    let _ = duo_cache
        .decode_layer_batch(&ctx, 1, &[42], &q1, &k1, &v1)
        .unwrap();
    assert_eq!(duo_cache.seq_layer_len(42, 1), 5);
    assert_eq!(duo_cache.layer_used_blocks(1), 4); // 2 blocks in ret + 2 blocks in str

    duo_cache.rewind_layer_sequence(&ctx, 42, 1, 4).unwrap();
    assert_eq!(duo_cache.seq_layer_len(42, 0), 5);
    assert_eq!(duo_cache.seq_layer_len(42, 1), 4);
    assert_eq!(duo_cache.seq_layer_len(42, 2), 4);
    assert_eq!(duo_cache.layer_used_blocks(1), 2); // freed trailing block in BOTH sub-caches!

    let out_duo = duo_cache
        .decode_layer_batch(&ctx, 1, &[42], &q1, &k1, &v1)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert!(out_duo.iter().all(|v| v.is_finite()));
    let _ = duo_cache
        .decode_layer_batch(&ctx, 2, &[42], &q1, &k1, &v1)
        .unwrap();
    assert_eq!(duo_cache.seq_layer_len(42, 0), 5);
    assert_eq!(duo_cache.seq_layer_len(42, 1), 5);
    assert_eq!(duo_cache.seq_layer_len(42, 2), 5);
    assert_eq!(duo_cache.memory_stats().total_seen_tokens, 5);

    duo_cache.free_sequence(42);
    assert_eq!(duo_cache.layer_used_blocks(0), 0);
    assert_eq!(duo_cache.layer_used_blocks(1), 0);
    assert_eq!(duo_cache.layer_used_blocks(2), 0);
}
