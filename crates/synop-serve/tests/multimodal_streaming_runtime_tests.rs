//! Phase 2 integration verification suite for Layer 5 Multimodal, Looped Diffusion,
//! InternVL3.5 DvD, Physical AI Dual-System + Real-Time Chunking (RTC), and
//! Unified Streaming ASR Runtime (`synop_serve::exec::multimodal_runtime`).

use synop_serve::{
    ActionSafetySpec, AsrExecutionMode, AsrVadState, AsyncDualSystemCoordinator,
    DecoupledVisionPrefillPipeline, DiffusionCachePolicy, DiffusionStepCacheRuntime,
    FramePackConfig, FramePackContextCompressor, RollingVideoKvCache, RtcChunkConfig, ServeError,
    System2LatentPlan, UnifiedAsrStreamController, VideoFrameSlot, VisionEncodeTicket,
};

// ============================================================================
// 1. RollingVideoKvCache & FramePackContextCompressor Tests
// ============================================================================

#[test]
fn rolling_video_kv_cache_enforces_o1_budget_over_200_and_1000_frames_preserving_sinks_and_exact_rewind()
{
    let cfg = FramePackConfig {
        num_sink_frames: 2,
        recent_window_frames: 4,
        compression_strides: vec![2, 4, 8],
        max_total_context_tokens: 160,
        tokens_per_frame: 16,
    };
    let mut cache = RollingVideoKvCache::new(cfg.clone()).unwrap();

    let make_frame_features = |frame_idx: usize| -> Vec<f32> {
        // Shape [16 tokens, 4 feat_dim] = 64 floats per frame.
        let mut out = Vec::with_capacity(64);
        for tok in 0..16 {
            for d in 0..4 {
                out.push(frame_idx as f32 * 0.1 + tok as f32 * 0.01 + d as f32 * 0.001);
            }
        }
        out
    };

    let mut snapshot_slots_at_50: Option<Vec<VideoFrameSlot>> = None;
    let mut snapshot_stats_at_50 = None;

    for f in 0..200 {
        let noise_t = if f < 196 { 0.0 } else { (f - 195) as f32 * 0.2 };
        cache
            .push_frame(f, noise_t, make_frame_features(f))
            .unwrap();
        let stats = cache.context_summary();
        assert!(
            stats.active_context_tokens <= cfg.max_total_context_tokens,
            "frame {f}: active tokens {} exceeded budget {}",
            stats.active_context_tokens,
            cfg.max_total_context_tokens
        );
        if f == 50 {
            snapshot_slots_at_50 = Some(cache.active_slots().to_vec());
            snapshot_stats_at_50 = Some(stats);
        }
    }

    let stats_200 = cache.context_summary();
    assert_eq!(stats_200.total_frames_seen, 200);
    assert!(stats_200.active_context_tokens <= 160);
    assert!(
        stats_200.compression_ratio >= 20.0,
        "expected >= 20x compression ratio over 200 frames, got {}",
        stats_200.compression_ratio
    );

    let active = cache.active_slots();
    // Pinned sink frames 0 and 1 must be untouched at 1x resolution.
    assert_eq!(active[0].frame_idx, 0);
    assert_eq!(active[0].compression_level, 0);
    assert_eq!(active[0].token_count, 16);
    assert_eq!(active[0].features, make_frame_features(0));
    assert_eq!(active[1].frame_idx, 1);
    assert_eq!(active[1].compression_level, 0);
    assert_eq!(active[1].token_count, 16);
    assert_eq!(active[1].features, make_frame_features(1));

    // Latest 4 frames (196..200) must be at 1x resolution.
    let n = active.len();
    for (offset, expected_idx) in (196..200).enumerate() {
        let slot = &active[n - 4 + offset];
        assert_eq!(slot.frame_idx, expected_idx);
        assert_eq!(slot.compression_level, 0);
        assert_eq!(slot.token_count, 16);
        assert_eq!(slot.features, make_frame_features(expected_idx));
    }

    // Middle frames must be chronologically sorted with non-increasing compression level
    // (older middle frames are compressed at least as aggressively as newer middle frames).
    let middle = &active[2..n - 4];
    assert!(!middle.is_empty());
    let mut levels_seen = std::collections::BTreeSet::new();
    for w in middle.windows(2) {
        assert!(w[0].frame_idx < w[1].frame_idx);
        assert!(w[0].compression_level >= w[1].compression_level);
    }
    for slot in middle {
        assert!(slot.compression_level >= 1 && slot.compression_level <= 3);
        levels_seen.insert(slot.compression_level);
    }
    assert_eq!(
        levels_seen.len(),
        3,
        "all 3 hierarchical compression strides [2, 4, 8] should be utilized"
    );

    // Exact world-model rollback to frame 50!
    cache.rewind_to_frame(50).unwrap();
    assert_eq!(cache.active_slots(), snapshot_slots_at_50.unwrap().as_slice());
    assert_eq!(cache.context_summary(), snapshot_stats_at_50.unwrap());

    // Branch B diverging from frame 50 through frame 1,000 must still hold strict O(1) budget!
    for f in 51..1000 {
        let branch_feat = vec![(f as f32) * 0.5; 64];
        cache.push_frame(f, 0.125, branch_feat).unwrap();
        assert!(cache.context_summary().active_context_tokens <= cfg.max_total_context_tokens);
    }
    let stats_1000 = cache.context_summary();
    assert_eq!(stats_1000.total_frames_seen, 1000);
    assert!(stats_1000.active_context_tokens <= 160);
    assert!(stats_1000.compression_ratio >= 100.0);
    assert_eq!(cache.active_slots()[0].frame_idx, 0);
    assert_eq!(cache.active_slots()[1].frame_idx, 1);
}

#[test]
fn frame_pack_compressor_average_pooling_and_noise_update_are_exact() {
    let cfg = FramePackConfig {
        num_sink_frames: 1,
        recent_window_frames: 1,
        compression_strides: vec![2, 4],
        max_total_context_tokens: 64,
        tokens_per_frame: 4,
    };
    let compressor = FramePackContextCompressor::new(cfg.clone()).unwrap();
    // 4 tokens x 2 dims: [1, 10], [3, 20], [5, 30], [7, 40]
    let raw = VideoFrameSlot {
        frame_idx: 7,
        noise_level_t: 0.25,
        compression_level: 0,
        token_count: 4,
        features: vec![1.0, 10.0, 3.0, 20.0, 5.0, 30.0, 7.0, 40.0],
    };

    // Level 1 (stride 2): averages (t0, t1) -> [2, 15] and (t2, t3) -> [6, 35].
    let l1 = compressor.compress_frame(&raw, 1).unwrap();
    assert_eq!(l1.token_count, 2);
    assert_eq!(l1.compression_level, 1);
    assert_eq!(l1.features, vec![2.0, 15.0, 6.0, 35.0]);

    // Level 2 (stride 4): averages all 4 tokens -> [4, 25].
    let l2 = compressor.compress_frame(&raw, 2).unwrap();
    assert_eq!(l2.token_count, 1);
    assert_eq!(l2.compression_level, 2);
    assert_eq!(l2.features, vec![4.0, 25.0]);

    // Diffusion Forcing in-place noise update lowers mean_active_noise_t.
    let mut cache = RollingVideoKvCache::new(cfg).unwrap();
    cache.push_frame(0, 0.0, vec![1.0; 8]).unwrap();
    cache.push_frame(1, 0.8, vec![2.0; 8]).unwrap();
    assert!((cache.context_summary().mean_active_noise_t - 0.4).abs() < 1e-6);
    cache.update_frame_noise(1, 0.2, vec![2.5; 8]).unwrap();
    assert!((cache.context_summary().mean_active_noise_t - 0.1).abs() < 1e-6);

    // Invalid rewind target fails cleanly.
    assert!(matches!(
        cache.rewind_to_frame(99),
        Err(ServeError::InvalidConfig { .. })
    ));
}

// ============================================================================
// 2. DiffusionStepCacheRuntime (TaylorSeer + TeaCache) Tests
// ============================================================================

#[test]
fn taylor_seer_order2_forecasts_quadratic_trajectory_under_1e_4_error() {
    let mut runtime = DiffusionStepCacheRuntime::new(DiffusionCachePolicy::TaylorSeer {
        order: 2,
        compute_interval: 4,
        max_extrapolation_steps: 4,
    })
    .unwrap();

    // Multi-channel quadratic trajectory: f_d(t) = a_d * t^2 + b_d * t + c_d.
    let coeffs: [(f64, f64, f64); 6] = [
        (0.25, -1.5, 3.0),
        (-0.12, 0.8, -2.5),
        (0.05, 0.1, 1.2),
        (1.0, -4.0, 7.5),
        (-0.33, 2.2, 0.0),
        (0.0, 0.75, -1.0),
    ];
    let exact_fn = |step: usize| -> Vec<f32> {
        let t = step as f64;
        coeffs
            .iter()
            .map(|&(a, b, c)| (a * t * t + b * t + c) as f32)
            .collect()
    };

    let mut max_abs_err = 0.0_f32;
    for step in 0..30 {
        let exact = exact_fn(step);
        if runtime.should_compute_step(step, 0.0) {
            runtime.record_computed_features(step, &exact).unwrap();
        } else {
            let pred = runtime.predict_or_get_features(step).unwrap();
            assert_eq!(pred.len(), exact.len());
            for (&p, &e) in pred.iter().zip(exact.iter()) {
                let err = (p - e).abs();
                if err > max_abs_err {
                    max_abs_err = err;
                }
                assert!(
                    err < 1e-4,
                    "TaylorSeer(order=2) error at step {step}: pred={p}, exact={e}, err={err}"
                );
            }
        }
    }

    let tel = runtime.telemetry();
    assert_eq!(tel.total_steps, 30);
    assert_eq!(tel.computed_steps + tel.skipped_steps, 30);
    assert!(tel.skipped_steps >= 18);
    assert!(
        tel.speedup_factor > 2.5,
        "expected > 2.5x speedup, got {}",
        tel.speedup_factor
    );
    assert!(max_abs_err < 1e-4);
}

#[test]
fn taylor_seer_order3_forecasts_cubic_trajectory_and_guards_extrapolation_limit() {
    let mut runtime = DiffusionStepCacheRuntime::new(DiffusionCachePolicy::TaylorSeer {
        order: 3,
        compute_interval: 3,
        max_extrapolation_steps: 2,
    })
    .unwrap();

    // Cubic polynomial f(t) = 0.02 t^3 - 0.3 t^2 + 1.1 t - 4.0.
    let exact_fn = |step: usize| -> Vec<f32> {
        let t = step as f64;
        vec![
            (0.02 * t * t * t - 0.3 * t * t + 1.1 * t - 4.0) as f32,
            (-0.01 * t * t * t + 0.15 * t * t - 0.5 * t + 2.0) as f32,
        ]
    };

    for step in 0..16 {
        let exact = exact_fn(step);
        if runtime.should_compute_step(step, 0.0) {
            runtime.record_computed_features(step, &exact).unwrap();
        } else {
            let pred = runtime.predict_or_get_features(step).unwrap();
            for (&p, &e) in pred.iter().zip(exact.iter()) {
                assert!(
                    (p - e).abs() < 1e-4,
                    "TaylorSeer(order=3) step {step}: pred={p}, exact={e}"
                );
            }
        }
    }

    // Requesting extrapolation far beyond max_extrapolation_steps must fail cleanly.
    assert!(matches!(
        runtime.predict_or_get_features(100),
        Err(ServeError::InvalidConfig { .. })
    ));
}

#[test]
fn tea_cache_achieves_over_2x_speedup_on_smooth_steps_and_recomputes_on_sharp_drift() {
    let mut runtime = DiffusionStepCacheRuntime::new(DiffusionCachePolicy::TeaCache {
        l1_drift_threshold: 0.25,
        rescale_poly: [0.005, 0.90, 0.15, 0.05],
    })
    .unwrap();

    let mut last_exact = Vec::new();
    for step in 0..32 {
        let delta_l1 = 0.065;
        if runtime.should_compute_step(step, delta_l1) {
            last_exact = vec![step as f32 * 0.5, -(step as f32) * 0.25, 1.0];
            runtime.record_computed_features(step, &last_exact).unwrap();
        } else {
            let cached = runtime.predict_or_get_features(step).unwrap();
            assert_eq!(cached, last_exact);
        }
    }

    let tel = runtime.telemetry();
    assert_eq!(tel.total_steps, 32);
    assert_eq!(tel.computed_steps + tel.skipped_steps, 32);
    assert!(
        tel.speedup_factor > 2.0,
        "TeaCache expected > 2.0x speedup on smooth steps, got {}",
        tel.speedup_factor
    );

    // A sudden large timestep drift must immediately trigger exact recomputation.
    assert!(runtime.should_compute_step(32, 0.75));
}

// ============================================================================
// 3. DecoupledVisionPrefillPipeline (InternVL3.5 DvD) Tests
// ============================================================================

#[test]
fn dvd_pipeline_deduplicates_modality_hash_and_packs_budgets_without_hol_blocking() {
    let mut dvd = DecoupledVisionPrefillPipeline::with_cache_capacity(16).unwrap();

    let img_a_hash = 0xAA11_2233_4455_6677;
    let img_b_hash = 0xBB88_9900_1122_3344;
    let img_c_hash = 0xCC12_3456_789A_BCDE;

    // Fresh ViT encode for image A (256 raw patches -> 64 routed visual tokens = 4x reduction).
    let ticket_a1 =
        VisionEncodeTicket::new(1, img_a_hash, 256, 64, vec![0.25, 0.5, 0.75, 1.0]).unwrap();
    assert!((ticket_a1.resolution_compression_ratio - 4.0).abs() < 1e-6);
    assert!(!dvd.submit_vision_encoded(ticket_a1).unwrap());
    assert!(dvd.contains_cached_modality(img_a_hash));

    // Request 2 shares identical image A: zero ViT encode via fast-path vision cache lookup!
    assert!(dvd.submit_cached_for_request(2, img_a_hash).unwrap());

    // Request 3 also submits duplicate modality_hash via submit_vision_encoded -> cache hit reuse!
    let dup_a3 = VisionEncodeTicket::new(3, img_a_hash, 256, 64, vec![99.0, 99.0, 99.0, 99.0])
        .unwrap();
    assert!(dvd.submit_vision_encoded(dup_a3).unwrap());

    // Image B is a large high-res image (512 patches -> 128 tokens) placed ahead of smaller Image C (128 -> 32).
    let ticket_b = VisionEncodeTicket::new(4, img_b_hash, 512, 128, vec![2.0; 4]).unwrap();
    let ticket_c = VisionEncodeTicket::new(5, img_c_hash, 128, 32, vec![3.0; 4]).unwrap();
    assert!(!dvd.submit_vision_encoded(ticket_b).unwrap());
    assert!(!dvd.submit_vision_encoded(ticket_c).unwrap());
    assert_eq!(dvd.pending_count(), 5);

    // Pop with budget 96: should take req 1 (64) + req 5 (32) = 96, skipping req 2 (64), req 3 (64), req 4 (128)
    // with ZERO head-of-line blocking!
    let batch1 = dvd.pop_ready_for_prefill(96);
    assert_eq!(batch1.len(), 2);
    assert_eq!(batch1[0].req_id, 1);
    assert_eq!(batch1[1].req_id, 5);
    assert_eq!(
        batch1.iter().map(|t| t.routed_token_count).sum::<usize>(),
        96
    );

    // Next pop with budget 128: packs req 2 (64) + req 3 (64) = 128, and BOTH carry canonical
    // cached embeddings of image A (`[0.25, 0.5, 0.75, 1.0]`) rather than duplicate payload!
    let batch2 = dvd.pop_ready_for_prefill(128);
    assert_eq!(batch2.len(), 2);
    assert_eq!(batch2[0].req_id, 2);
    assert_eq!(batch2[1].req_id, 3);
    assert_eq!(batch2[0].embeddings, vec![0.25, 0.5, 0.75, 1.0]);
    assert_eq!(batch2[1].embeddings, vec![0.25, 0.5, 0.75, 1.0]);

    // Final pop drains the large 128-token image B.
    let batch3 = dvd.pop_ready_for_prefill(128);
    assert_eq!(batch3.len(), 1);
    assert_eq!(batch3[0].req_id, 4);
    assert_eq!(dvd.pending_count(), 0);

    let tel = dvd.telemetry();
    assert_eq!(tel.vision_cache_hits, 2);
    assert_eq!(tel.unique_vision_encodes, 3);
    assert_eq!(tel.total_raw_patches, 256 * 3 + 512 + 128);
    assert_eq!(tel.total_routed_tokens, 64 * 3 + 128 + 32);
    assert!((tel.vision_token_reduction_ratio - 4.0).abs() < 1e-9);
    assert_eq!(tel.pending_prefill_tickets, 0);
}

// ============================================================================
// 4. AsyncDualSystemCoordinator (Physical AI Dual-System + RTC) Tests
// ============================================================================

#[test]
fn async_dual_system_200hz_with_8hz_s2_rtc_stitching_safety_watchdog_and_estop() {
    let safety = ActionSafetySpec {
        action_dim: 4,
        max_abs_action: 1.0,
        max_delta_per_tick: 0.15,
        emergency_stop: false,
    };
    let rtc = RtcChunkConfig {
        chunk_horizon: 12,
        committed_prefix_len: 3,
        inference_delay_steps: 4,
        soft_mask_decay: 0.5,
    };
    // 200Hz control (5.0ms ticks), 150ms stale-plan watchdog (allows 8Hz = 125ms S2 cadence).
    let mut coord = AsyncDualSystemCoordinator::new(safety, rtc, 5.0, 150.0).unwrap();

    // Helper to synthesize a smooth System 1 chunk conditioned on epoch.
    let make_chunk = |epoch: u64, base: f32| -> Vec<Vec<f32>> {
        (0..12)
            .map(|k| {
                let s = base + (k as f32) * 0.02 + (epoch as f32) * 0.03;
                vec![s, -s * 0.5, s * 0.25, -s * 0.1]
            })
            .collect()
    };

    // Publish initial S2 plan (epoch 1 at t=0ms) and initial S1 chunk.
    coord
        .publish_system2_plan(System2LatentPlan {
            epoch: 1,
            issued_at_ms: 0.0,
            latent_goal: vec![0.1, 0.2, 0.3],
            subtask_tag: "reach_cup".to_string(),
        })
        .unwrap();
    coord
        .submit_system1_chunk(1, &make_chunk(1, 0.05), 0.0)
        .unwrap();

    let mut prev_action = vec![0.0_f32; 4];
    let mut current_epoch = 1u64;

    // Execute 100 ticks at 200Hz (0ms .. 495ms) with 8Hz S2 updates (every 25 ticks = 125ms)
    // and 40Hz S1 chunk re-planning (every 5 ticks = 25ms).
    for tick in 0..100usize {
        let now_ms = tick as f64 * 5.0;

        if tick > 0 && tick % 25 == 0 {
            current_epoch += 1;
            coord
                .publish_system2_plan(System2LatentPlan {
                    epoch: current_epoch,
                    issued_at_ms: now_ms,
                    latent_goal: vec![current_epoch as f32 * 0.25; 3],
                    subtask_tag: format!("subtask_epoch_{current_epoch}"),
                })
                .unwrap();
        }

        if tick > 0 && tick % 5 == 0 {
            // Capture already-committed prefix steps before RTC stitch.
            let cursor = coord.chunk_cursor();
            let remaining = coord.active_chunk()[cursor..].to_vec();
            let expected_prefix: Vec<Vec<f32>> = remaining
                .iter()
                .take(rtc.committed_prefix_len)
                .cloned()
                .collect();
            let expected_old_blend_0 = remaining[rtc.committed_prefix_len].clone();

            let new_chunk = make_chunk(current_epoch, 0.35);
            let new_blend_0 = new_chunk[rtc.committed_prefix_len].clone();
            coord
                .submit_system1_chunk(current_epoch, &new_chunk, now_ms)
                .unwrap();

            // Prove exact committed prefix preservation (0..committed_prefix_len).
            for (k, expected) in expected_prefix.iter().enumerate() {
                assert_eq!(
                    &coord.active_chunk()[k],
                    expected,
                    "tick {tick}: RTC committed prefix step {k} was mutated!"
                );
            }

            // Prove exponential soft-mask decay blend at first transition step k = committed_prefix_len.
            let w_old = (-rtc.soft_mask_decay as f64 * 1.0).exp();
            let expected_blended_0: Vec<f32> = expected_old_blend_0
                .iter()
                .zip(new_blend_0.iter())
                .map(|(&o, &n)| (w_old * o as f64 + (1.0 - w_old) * n as f64) as f32)
                .collect();
            let actual_blended_0 = &coord.active_chunk()[rtc.committed_prefix_len];
            // If within safety delta envelope, blend matches exact exponential weight to < 1e-5.
            let prev_prefix_last = &expected_prefix[rtc.committed_prefix_len - 1];
            let within_delta = expected_blended_0
                .iter()
                .zip(prev_prefix_last.iter())
                .all(|(&b, &p)| (b - p).abs() <= safety.max_delta_per_tick && b.abs() <= safety.max_abs_action);
            if within_delta {
                for (a, e) in actual_blended_0.iter().zip(expected_blended_0.iter()) {
                    assert!(
                        (a - e).abs() < 1e-5,
                        "tick {tick}: RTC soft-mask blend mismatch actual={a}, expected={e}"
                    );
                }
            }
        }

        let out = coord.control_tick(now_ms).unwrap();
        assert_eq!(out.action.len(), 4);
        assert!(!out.stale_plan_fallback);
        assert!(!out.emergency_stopped);
        assert_eq!(out.active_plan_epoch, current_epoch);

        // Enforce magnitude & per-tick velocity/jerk invariants on EVERY tick!
        for d in 0..4 {
            assert!(
                out.action[d].abs() <= safety.max_abs_action + 1e-6,
                "tick {tick}: abs action {} exceeded {}",
                out.action[d],
                safety.max_abs_action
            );
            assert!(
                (out.action[d] - prev_action[d]).abs() <= safety.max_delta_per_tick + 1e-6,
                "tick {tick}: delta {} exceeded {}",
                (out.action[d] - prev_action[d]).abs(),
                safety.max_delta_per_tick
            );
        }
        prev_action = out.action;
    }

    // Publish fresh S2 plan (epoch 5 at t=500ms) and test violent unsafe jump clamping.
    current_epoch += 1;
    coord
        .publish_system2_plan(System2LatentPlan {
            epoch: current_epoch,
            issued_at_ms: 500.0,
            latent_goal: vec![1.0, -1.0, 0.5],
            subtask_tag: "unsafe_jump_probe".to_string(),
        })
        .unwrap();
    let unsafe_chunk = vec![vec![50.0, -50.0, 10.0, -10.0]; 12];
    coord
        .submit_system1_chunk(current_epoch, &unsafe_chunk, 500.0)
        .unwrap();
    for step in 0..10 {
        let now_ms = 500.0 + step as f64 * 5.0;
        let out = coord.control_tick(now_ms).unwrap();
        assert!(!out.stale_plan_fallback);
        for d in 0..4 {
            assert!(out.action[d].abs() <= safety.max_abs_action + 1e-6);
            assert!((out.action[d] - prev_action[d]).abs() <= safety.max_delta_per_tick + 1e-6);
        }
        prev_action = out.action;
    }

    // Test stale-plan watchdog damping: jump past latest plan (500ms) + max_stale_ms (150ms) = 650ms.
    let norm_before_stale: f32 = prev_action.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(norm_before_stale > 0.5);
    let mut prev_norm = norm_before_stale;
    for s in 0..5 {
        let now_ms = 660.0 + s as f64 * 5.0;
        let out = coord.control_tick(now_ms).unwrap();
        assert!(out.stale_plan_fallback);
        assert!(!out.emergency_stopped);
        let norm: f32 = out.action.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            norm < prev_norm,
            "stale-plan watchdog must strictly damp velocity: {norm} >= {prev_norm}"
        );
        for d in 0..4 {
            assert!((out.action[d] - prev_action[d]).abs() <= safety.max_delta_per_tick + 1e-6);
        }
        prev_norm = norm;
        prev_action = out.action;
    }

    // Test immediate emergency stop -> exact zero vector!
    coord.set_emergency_stop(true);
    let estop_out = coord.control_tick(690.0).unwrap();
    assert!(estop_out.emergency_stopped);
    assert_eq!(estop_out.action, vec![0.0, 0.0, 0.0, 0.0]);

    let tel = coord.telemetry();
    assert_eq!(tel.total_ticks, 116);
    assert_eq!(tel.system2_plans_published, 5);
    assert!(tel.rtc_prefix_steps_preserved > 0);
    assert!(tel.rtc_transition_steps_blended > 0);
    assert_eq!(tel.stale_plan_ticks, 5);
    assert!(tel.safety_clamp_events >= 7);
    assert_eq!(tel.emergency_stop_ticks, 1);
    assert!(tel.max_tick_jitter_ms > 0.0);
}

// ============================================================================
// 5. UnifiedAsrStreamController & AsrStreamSession Tests
// ============================================================================

#[test]
fn unified_asr_switches_modes_bounds_ergodic_window_advances_tdt_and_rolls_back_barge_in() {
    let streaming_mode = AsrExecutionMode::StreamingLowLatency {
        chunk_ms: 80,
        right_lookahead_frames: 4,
        ergodic_window_frames: 16,
    };
    let mut ctrl =
        UnifiedAsrStreamController::new(AsrExecutionMode::OfflineFullContext, 0.15).unwrap();
    let sid = 77u64;
    ctrl.open_session(sid).unwrap();

    let speech_frame = vec![0.4_f32; 8]; // RMS = 0.4 >= 0.15
    let silence_frame = vec![0.01_f32; 8]; // RMS = 0.01 < 0.15

    // 1. OfflineFullContext retains all 40 acoustic frames without eviction.
    let rep_off = ctrl
        .push_acoustic_frames(sid, &vec![speech_frame.clone(); 40])
        .unwrap();
    assert_eq!(rep_off.buffered_frames, 40);
    assert_eq!(rep_off.total_frames_ingested, 40);
    assert_eq!(rep_off.speech_frames_in_batch, 40);
    assert_eq!(rep_off.vad_state, AsrVadState::SpeechActive);

    // 2. Single-checkpoint live switch to StreamingLowLatency compacts buffer to <= 16 frames!
    ctrl.set_mode(sid, streaming_mode).unwrap();
    assert_eq!(ctrl.session(sid).unwrap().mode(), streaming_mode);
    assert_eq!(ctrl.session(sid).unwrap().buffered_frame_count(), 16);

    // Push 60 more frames -> ergodic sliding window memory stays strictly <= 16 on every batch!
    for _ in 0..6 {
        let rep = ctrl
            .push_acoustic_frames(sid, &vec![speech_frame.clone(); 10])
            .unwrap();
        assert!(rep.buffered_frames <= 16);
    }
    assert_eq!(ctrl.session(sid).unwrap().total_frames_ingested(), 100);
    assert_eq!(ctrl.session(sid).unwrap().buffered_frame_count(), 16);

    // 3. Spectral energy VAD endpointing triggers after hangover silent frames.
    let rep_vad = ctrl
        .push_acoustic_frames(sid, &vec![silence_frame.clone(); 3])
        .unwrap();
    assert!(rep_vad.endpoint_triggered);
    assert_eq!(rep_vad.vad_state, AsrVadState::EndpointDetected);
    assert_eq!(ctrl.session(sid).unwrap().endpoint_events(), 1);

    // 4. TDT duration-skip cursor advancement (multi-frame skip per decoder step).
    assert_eq!(ctrl.commit_tdt_step(sid, 1001, 4).unwrap(), 4);
    assert_eq!(ctrl.commit_tdt_step(sid, 1002, 0).unwrap(), 4);
    assert_eq!(ctrl.commit_tdt_step(sid, 1003, 6).unwrap(), 10);
    assert_eq!(
        ctrl.session_mut(sid).unwrap().commit_tdt_blank(5).unwrap(),
        15
    );
    assert_eq!(ctrl.session(sid).unwrap().frame_cursor(), 15);
    assert_eq!(ctrl.session(sid).unwrap().emitted_tokens().len(), 3);
    assert!((ctrl.session(sid).unwrap().mean_tdt_duration_skip() - 3.75).abs() < 1e-9);

    // 5. Atomic Moshi Barge-In CoW rollback: capture exact snapshot before speculative turn.
    let snap_id = ctrl.snapshot_cursor(sid).unwrap();
    let expected_mode = ctrl.session(sid).unwrap().mode();
    let expected_cursor = ctrl.session(sid).unwrap().frame_cursor();
    let expected_tokens = ctrl.session(sid).unwrap().emitted_tokens().to_vec();
    let expected_buffered = ctrl.session(sid).unwrap().buffered_frame_count();
    let expected_total_ingested = ctrl.session(sid).unwrap().total_frames_ingested();
    let expected_vad = ctrl.session(sid).unwrap().vad_state();

    // Advance speculatively: switch mode, push 24 frames (evicting older ergodic buffer!), emit tokens.
    ctrl.set_mode(sid, AsrExecutionMode::OfflineFullContext)
        .unwrap();
    ctrl.push_acoustic_frames(sid, &vec![speech_frame; 24])
        .unwrap();
    ctrl.commit_tdt_step(sid, 9001, 10).unwrap();
    ctrl.commit_tdt_step(sid, 9002, 8).unwrap();
    assert_eq!(ctrl.session(sid).unwrap().frame_cursor(), 33);
    assert_eq!(ctrl.session(sid).unwrap().emitted_tokens().len(), 5);

    // User barges in -> atomic CoW rollback losslessly restores ALL state!
    ctrl.rollback_barge_in(sid, snap_id).unwrap();
    let s = ctrl.session(sid).unwrap();
    assert_eq!(s.mode(), expected_mode);
    assert_eq!(s.frame_cursor(), expected_cursor);
    assert_eq!(s.emitted_tokens(), expected_tokens.as_slice());
    assert_eq!(s.buffered_frame_count(), expected_buffered);
    assert_eq!(s.total_frames_ingested(), expected_total_ingested);
    assert_eq!(s.vad_state(), expected_vad);
    assert_eq!(s.barge_in_rollbacks(), 1);

    // Unknown snapshot returns SnapshotNotFound.
    assert!(matches!(
        ctrl.rollback_barge_in(sid, 9999),
        Err(ServeError::SnapshotNotFound { snapshot_id: 9999 })
    ));

    // Skipping TDT cursor past ingested frames fails cleanly.
    assert!(matches!(
        ctrl.commit_tdt_step(sid, 42, 500),
        Err(ServeError::InvalidConfig { .. })
    ));

    let tel = ctrl.telemetry();
    assert_eq!(tel.active_sessions, 1);
    assert_eq!(tel.total_buffered_frames, 16);
    assert_eq!(tel.total_emitted_tokens, 3);
    assert_eq!(tel.total_barge_in_rollbacks, 1);
    assert_eq!(tel.total_endpoint_events, 1);

    // Multi-session isolation and close_session cleanup.
    let sid2 = 88u64;
    ctrl.open_session_with_mode(sid2, streaming_mode, 0.2).unwrap();
    ctrl.push_acoustic_frames(sid2, &vec![vec![0.5_f32; 8]; 5]).unwrap();
    assert_eq!(ctrl.telemetry().active_sessions, 2);
    let closed = ctrl.close_session(sid2).unwrap();
    assert_eq!(closed.session_id(), sid2);
    assert_eq!(ctrl.telemetry().active_sessions, 1);
}

#[test]
fn multimodal_runtime_rejects_invalid_configurations_without_panicking() {
    // FramePack budget too small for sink + recent 1x frames.
    assert!(matches!(
        RollingVideoKvCache::new(FramePackConfig {
            num_sink_frames: 2,
            recent_window_frames: 4,
            compression_strides: vec![2, 4],
            max_total_context_tokens: 64, // needs >= 6 * 16 = 96
            tokens_per_frame: 16,
        }),
        Err(ServeError::InvalidConfig { .. })
    ));

    // TaylorSeer order out of 1..=3 range.
    assert!(matches!(
        DiffusionStepCacheRuntime::new(DiffusionCachePolicy::TaylorSeer {
            order: 0,
            compute_interval: 2,
            max_extrapolation_steps: 2,
        }),
        Err(ServeError::InvalidConfig { .. })
    ));
    assert!(matches!(
        DiffusionStepCacheRuntime::new(DiffusionCachePolicy::TaylorSeer {
            order: 4,
            compute_interval: 2,
            max_extrapolation_steps: 2,
        }),
        Err(ServeError::InvalidConfig { .. })
    ));

    // DvD zero cache capacity rejected.
    assert!(matches!(
        DecoupledVisionPrefillPipeline::with_cache_capacity(0),
        Err(ServeError::InvalidConfig { .. })
    ));

    // Dual-system invalid RTC prefix > horizon rejected.
    assert!(matches!(
        AsyncDualSystemCoordinator::new(
            ActionSafetySpec {
                action_dim: 4,
                max_abs_action: 1.0,
                max_delta_per_tick: 0.1,
                emergency_stop: false,
            },
            RtcChunkConfig {
                chunk_horizon: 4,
                committed_prefix_len: 5,
                inference_delay_steps: 2,
                soft_mask_decay: 0.5,
            },
            5.0,
            100.0,
        ),
        Err(ServeError::InvalidConfig { .. })
    ));

    // ASR streaming lookahead > ergodic window rejected.
    assert!(matches!(
        UnifiedAsrStreamController::new(
            AsrExecutionMode::StreamingLowLatency {
                chunk_ms: 80,
                right_lookahead_frames: 20,
                ergodic_window_frames: 16,
            },
            0.1,
        ),
        Err(ServeError::InvalidConfig { .. })
    ));
}
