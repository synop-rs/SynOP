//! Comprehensive verification suite for the 4-Pillar Hardware-Aware Looped Transformer TPS
//! Acceleration Engine + Continuous Depth Batching (CDB), Parallel Loop Folding, and
//! LoopCache Cycle-Aligned Draft+Verify Batching (`synop_serve::exec::cross_loop`).

use synop_serve::{
    ContinuousDepthBatcher, CrossLoopBatchScheduler, DynamicHaltingCompactor, GpuL2HardwareProfile,
    HaltDecision, LoopCacheCycleBatcher, LoopCacheTokenRole, LoopFoldPlanner,
    LoopedExecutionStrategy, LoopedL2ResidencyPlanner, LoopedRooflineInput,
    LoopedTpsRooflineEstimator, LoopedWorkingSetSpec, PendingDepthToken, RecurrentKvCacheMode,
    ServeError,
};

const MIB: usize = 1024 * 1024;

// ============================================================================
// Proof 1: 0.98B NVFP4 vs BF16 L2 Residency
// ============================================================================

#[test]
fn l2_residency_0_98b_nvfp4_pins_whole_block_while_bf16_overflows() {
    // 0.98B core: 6 attention layers (~17.6M params) + 20 active experts (94.0M params) = 111.6M active params.
    let dense_per_layer = 17_600_004u64 / 6; // 6 * 2_933_334 = 17_600_004
    let expert_params = 4_700_000u64; // 20 * 4_700_000 = 94_000_000 -> total 111_600_004

    let ws_bf16 = LoopedWorkingSetSpec {
        core_layers: 6,
        dense_params_per_core_layer: dense_per_layer,
        active_experts_per_loop: 20,
        params_per_expert: expert_params,
        bits_per_weight: 16.0,
        supports_micro_loop: false,
        max_loops: 4,
    };

    let ws_nvfp4 = LoopedWorkingSetSpec {
        bits_per_weight: 4.5,
        ..ws_bf16
    };

    let ws_int4 = LoopedWorkingSetSpec {
        bits_per_weight: 4.0,
        ..ws_bf16
    };

    let b200 = GpuL2HardwareProfile::blackwell_b200();
    let rtx5090 = GpuL2HardwareProfile::rtx_5090();
    let a6000_ada = GpuL2HardwareProfile::rtx_a6000_ada();
    let h100 = GpuL2HardwareProfile::h100_sxm();

    // BF16 (~223.2 MB) overflows both Blackwell B200 (126 MiB) and RTX 5090 (96 MiB).
    let bf16_b200 = LoopedL2ResidencyPlanner::plan(&b200, &ws_bf16).unwrap();
    assert!(
        bf16_b200.total_core_working_set_bytes > 220_000_000
            && bf16_b200.total_core_working_set_bytes < 225_000_000
    );
    assert!(matches!(
        bf16_b200.strategy,
        LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec { .. }
    ));
    assert_eq!(bf16_b200.estimated_l2_hit_fraction, 0.0);
    assert_eq!(bf16_b200.persisting_l2_request_bytes, 0);

    let bf16_5090 = LoopedL2ResidencyPlanner::plan(&rtx5090, &ws_bf16).unwrap();
    assert!(matches!(
        bf16_5090.strategy,
        LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec { .. }
    ));

    // NVFP4 (~62.78 MB) fits cleanly inside Blackwell B200 (96 MiB persisting), RTX 5090 (72 MiB persisting),
    // and RTX A6000 Ada (72 MiB persisting) -> L2PinnedWholeBlock with 100% hit_ratio!
    for hw in [b200, rtx5090, a6000_ada] {
        let plan = LoopedL2ResidencyPlanner::plan(&hw, &ws_nvfp4).unwrap();
        assert!(
            plan.total_core_working_set_bytes > 62_000_000
                && plan.total_core_working_set_bytes < 64_000_000,
            "expected ~62.8 MB NVFP4 working set, got {}",
            plan.total_core_working_set_bytes
        );
        match plan.strategy {
            LoopedExecutionStrategy::L2PinnedWholeBlock {
                working_set_bytes,
                pin_window_bytes,
                hit_ratio,
            } => {
                assert_eq!(working_set_bytes, plan.total_core_working_set_bytes);
                assert_eq!(pin_window_bytes, working_set_bytes);
                assert!((hit_ratio - 1.0).abs() < 1e-6);
            }
            other => panic!("expected L2PinnedWholeBlock on {}, got {other:?}", hw.name),
        }
        assert!((plan.l2_fit_ratio - 1.0).abs() < 1e-12);
        // 4 loops: loop 1 loads from HBM, loops 2..4 hit L2 -> 3/4 = 0.75.
        assert!((plan.estimated_l2_hit_fraction - 0.75).abs() < 1e-6);
        assert_eq!(
            plan.persisting_l2_request_bytes,
            plan.total_core_working_set_bytes
        );
    }

    // INT4 (~55.8 MB) also fits inside RTX 4090 (72 MiB L2, 54 MiB persisting = 56.62 MB)!
    let rtx4090 = GpuL2HardwareProfile::rtx_4090();
    let int4_4090 = LoopedL2ResidencyPlanner::plan(&rtx4090, &ws_int4).unwrap();
    assert!(matches!(
        int4_4090.strategy,
        LoopedExecutionStrategy::L2PinnedWholeBlock { .. }
    ));

    // H100 SXM (50 MiB L2, 38 MiB persisting) cannot pin the 62.8 MB NVFP4 whole block.
    let nvfp4_h100 = LoopedL2ResidencyPlanner::plan(&h100, &ws_nvfp4).unwrap();
    assert!(matches!(
        nvfp4_h100.strategy,
        LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec { .. }
    ));

    // Custom GPU profile enforces 90% L2 safe headroom even if max_persisting == l2_bytes.
    let custom_hw = GpuL2HardwareProfile::custom(100 * MIB, 100 * MIB, 128 * MIB, 2000.0, 8000.0)
        .unwrap();
    assert_eq!(custom_hw.safe_persisting_l2_budget(), 90 * MIB);
}

// ============================================================================
// Proof 2: Micro-Looping L2 Pinning (1..=2 Layer Chunks)
// ============================================================================

#[test]
fn l2_residency_24_layer_micro_loop_pins_1_to_2_layer_chunks() {
    let rtx5090 = GpuL2HardwareProfile::rtx_5090(); // 72 MiB safe persisting L2 (~75.5 MB)

    // Case A: 24 layers × 40M params/layer @ NVFP4 (4.5 bpw) -> 22.5 MB/layer, 540 MB total.
    // Full block overflows L2, 2 layers (45 MB) <= 75.5 MB -> selects chunk_layers == 2.
    let ws_2layer_fit = LoopedWorkingSetSpec {
        core_layers: 24,
        dense_params_per_core_layer: 40_000_000,
        active_experts_per_loop: 0,
        params_per_expert: 0,
        bits_per_weight: 4.5,
        supports_micro_loop: true,
        max_loops: 4,
    };
    let plan2 = LoopedL2ResidencyPlanner::plan(&rtx5090, &ws_2layer_fit).unwrap();
    match plan2.strategy {
        LoopedExecutionStrategy::L2PinnedMicroLoop {
            chunk_layers,
            chunk_bytes,
            pin_window_bytes,
            hit_ratio,
        } => {
            assert_eq!(chunk_layers, 2);
            assert_eq!(chunk_bytes, 45_000_000);
            assert_eq!(pin_window_bytes, 45_000_000);
            assert!((hit_ratio - 1.0).abs() < 1e-6);
        }
        other => panic!("expected L2PinnedMicroLoop (2 layers), got {other:?}"),
    }
    assert!((plan2.estimated_l2_hit_fraction - 0.75).abs() < 1e-6);
    assert_eq!(plan2.persisting_l2_request_bytes, 45_000_000);

    // Case B: 24 layers × 80M params/layer @ NVFP4 (4.5 bpw) -> 45 MB/layer, 1.08 GB total.
    // 2 layers (90 MB) > 75.5 MB, 1 layer (45 MB) <= 75.5 MB -> selects chunk_layers == 1.
    let ws_1layer_fit = LoopedWorkingSetSpec {
        dense_params_per_core_layer: 80_000_000,
        ..ws_2layer_fit
    };
    let plan1 = LoopedL2ResidencyPlanner::plan(&rtx5090, &ws_1layer_fit).unwrap();
    match plan1.strategy {
        LoopedExecutionStrategy::L2PinnedMicroLoop {
            chunk_layers,
            chunk_bytes,
            hit_ratio,
            ..
        } => {
            assert_eq!(chunk_layers, 1);
            assert_eq!(chunk_bytes, 45_000_000);
            assert!((hit_ratio - 1.0).abs() < 1e-6);
        }
        other => panic!("expected L2PinnedMicroLoop (1 layer), got {other:?}"),
    }

    // Roofline confirms micro-looping cuts HBM traffic 4x on 4-loop decode (loops 2..4 bypass HBM).
    let roofline = LoopedTpsRooflineEstimator::estimate(&LoopedRooflineInput {
        hw: rtx5090,
        ws: ws_2layer_fit,
        batch_size: 1,
        mean_effective_loops: 4.0,
        self_spec_draft_loops: 0,
        self_spec_verify_len: 1,
        self_spec_expected_accepted: 0.0,
        latent_cot_token_reduction: 0.0,
    })
    .unwrap();
    assert!((roofline.hbm_traffic_speedup - 4.0).abs() < 1e-6);
    assert!(roofline.estimated_decode_tps.is_finite() && roofline.estimated_decode_tps > 0.0);
}

// ============================================================================
// Proof 3: Dory 2.0 4B BF16 (~4 GB) & NVFP4 (~1 GB) + Roofline Speedup
// ============================================================================

#[test]
fn dory_2_0_4b_bf16_and_nvfp4_overflow_l2_and_achieve_self_spec_and_cot_speedups() {
    // 24-layer dense core (~2.0B params in the looped block):
    // BF16 = 4.0 GB, NVFP4 (4.5 bpw) = 1.125 GB, INT4 (4.0 bpw) = 1.0 GB.
    let dory_bf16 = LoopedWorkingSetSpec {
        core_layers: 24,
        dense_params_per_core_layer: 83_333_334, // 24 * 83_333_334 = 2_000_000_016 params -> 4.0 GB BF16
        active_experts_per_loop: 0,
        params_per_expert: 0,
        bits_per_weight: 16.0,
        supports_micro_loop: false,
        max_loops: 4,
    };
    let dory_nvfp4 = LoopedWorkingSetSpec {
        bits_per_weight: 4.5,
        ..dory_bf16
    };

    let b200 = GpuL2HardwareProfile::blackwell_b200();
    let rtx5090 = GpuL2HardwareProfile::rtx_5090();

    // BF16 overflows L2 by > 30x even on Blackwell B200 (126 MiB L2)!
    for hw in [b200, rtx5090] {
        let plan_bf16 = LoopedL2ResidencyPlanner::plan(&hw, &dory_bf16).unwrap();
        match plan_bf16.strategy {
            LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec {
                working_set_bytes,
                l2_overflow_ratio,
                recommended_draft_loops,
                recommended_verify_tokens,
            } => {
                assert!(working_set_bytes >= 4_000_000_000);
                assert!(
                    l2_overflow_ratio > 30.0,
                    "expected >30x L2 overflow on {}, got {:.2}x",
                    hw.name,
                    l2_overflow_ratio
                );
                assert_eq!(recommended_draft_loops, 1);
                assert!((4..=8).contains(&recommended_verify_tokens));
            }
            other => panic!("expected HbmBoundCrossLoopAndSelfSpec, got {other:?}"),
        }

        // NVFP4 (~1.125 GB) ALSO overflows L2 (> 8x on B200, > 11x on RTX 5090).
        let plan_nvfp4 = LoopedL2ResidencyPlanner::plan(&hw, &dory_nvfp4).unwrap();
        match plan_nvfp4.strategy {
            LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec {
                working_set_bytes,
                l2_overflow_ratio,
                recommended_draft_loops,
                recommended_verify_tokens,
            } => {
                assert!(working_set_bytes > 1_000_000_000 && working_set_bytes < 1_200_000_000);
                assert!(l2_overflow_ratio > 8.0);
                assert_eq!(recommended_draft_loops, 1);
                assert!((4..=8).contains(&recommended_verify_tokens));
            }
            other => panic!("expected HbmBoundCrossLoopAndSelfSpec for NVFP4, got {other:?}"),
        }
    }

    // Roofline proof: 1-loop draft + 4-loop parallel verify (verify_len=4, expected_accepted=2.5)
    // yields 1.75x decode TPS gain (within 1.5..=1.8x) + 44% latent CoT reduction -> 3.125x (> 2.5x) Time-to-Solution!
    let report_bf16 = LoopedTpsRooflineEstimator::estimate(&LoopedRooflineInput {
        hw: b200,
        ws: dory_bf16,
        batch_size: 1,
        mean_effective_loops: 4.0,
        self_spec_draft_loops: 1,
        self_spec_verify_len: 4,
        self_spec_expected_accepted: 2.5,
        latent_cot_token_reduction: 0.44,
    })
    .unwrap();

    assert!(
        (1.5..=1.8).contains(&report_bf16.hbm_traffic_speedup),
        "expected 1.5..=1.8x self-spec decode gain, got {:.4}x",
        report_bf16.hbm_traffic_speedup
    );
    assert!((report_bf16.hbm_traffic_speedup - 1.75).abs() < 1e-6);
    assert!(
        report_bf16.time_to_solution_speedup > 2.5,
        "expected >2.5x Time-to-Solution speedup, got {:.4}x",
        report_bf16.time_to_solution_speedup
    );
    assert!((report_bf16.time_to_solution_speedup - (1.75 / 0.56)).abs() < 1e-6);

    // NVFP4 yields identical relative self-spec/CoT speedup AND ~3.55x higher absolute decode TPS!
    let report_nvfp4 = LoopedTpsRooflineEstimator::estimate(&LoopedRooflineInput {
        hw: b200,
        ws: dory_nvfp4,
        batch_size: 1,
        mean_effective_loops: 4.0,
        self_spec_draft_loops: 1,
        self_spec_verify_len: 4,
        self_spec_expected_accepted: 2.5,
        latent_cot_token_reduction: 0.44,
    })
    .unwrap();
    assert!((report_nvfp4.hbm_traffic_speedup - 1.75).abs() < 1e-6);
    assert!(report_nvfp4.time_to_solution_speedup > 2.5);
    assert!(
        report_nvfp4.estimated_decode_tps / report_bf16.estimated_decode_tps > 3.5,
        "expected NVFP4 decode TPS > 3.5x BF16"
    );
}

// ============================================================================
// Proof 4: Cross-Loop Batching + ACT Halting + Engram Early-Skip Synergy
// ============================================================================

#[test]
fn cross_loop_batching_merges_4_distinct_loops_and_compacts_engram_and_act_tokens() {
    let mut sched = CrossLoopBatchScheduler::new(0.90, 0.90).unwrap();

    // Enqueue 4 tokens at mixed loop stages (Loop 0, Loop 1, Loop 2, Loop 3):
    // - Slot 0 (Loop 0): Engram high-confidence hit -> capped to target_loops = 1, exits after 1 loop!
    // - Slot 1 (Loop 1): Easy ACT token -> exits after loop 2 once cum_halt_prob >= 0.90!
    // - Slot 2 (Loop 2): Hard token -> survives wave 1 (loop 3) and finishes at loop 4!
    // - Slot 3 (Loop 3): Hard token -> finishes at loop 4 on wave 1!
    let s0 = sched
        .enqueue_token_at_loop(101, 0, 0, 1, 4, Some(0.96))
        .unwrap();
    let s1 = sched
        .enqueue_token_at_loop(102, 0, 1, 1, 4, Some(0.20))
        .unwrap();
    let s2 = sched
        .enqueue_token_at_loop(103, 0, 2, 1, 4, None)
        .unwrap();
    let s3 = sched
        .enqueue_token_at_loop(104, 0, 3, 1, 4, None)
        .unwrap();

    // Wave 1 merges all 4 distinct loop stages [0, 1, 2, 3] into ONE shared-weight GEMM read!
    let wave1 = sched.next_cross_loop_wave().unwrap();
    assert_eq!(wave1.active_slots, vec![s0, s1, s2, s3]);
    assert_eq!(wave1.loop_indices, vec![0, 1, 2, 3]);
    assert_eq!(wave1.target_loops, vec![1, 4, 4, 4]);
    assert_eq!(wave1.distinct_loop_stages, 4);
    assert_eq!(wave1.hbm_weight_reads_without_cross_loop, 4);
    assert_eq!(wave1.hbm_weight_reads_with_cross_loop, 1);
    assert!((wave1.weight_reuse_factor - 4.0).abs() < 1e-12);

    // Step Wave 1: s0 exits via Engram (at loop 1), s1 exits via ACT (at loop 2),
    // s2 continues (at loop 3), s3 finishes budget (at loop 4).
    let r1 = sched
        .step_wave_and_compact(&wave1.active_slots, &[0.10, 0.92, 0.15, 0.20])
        .unwrap();
    assert_eq!(r1.active_before, 4);
    assert_eq!(r1.skipped_by_engram, 1);
    assert_eq!(r1.halted_by_act, 1);
    assert_eq!(r1.halted_by_budget, 1);
    assert_eq!(r1.active_after, 1);
    assert!(r1.hbm_read_reduction_fraction > 0.75);

    // Wave 2 runs ONLY the surviving hard token s2 for loop 4!
    let wave2 = sched.next_cross_loop_wave().unwrap();
    assert_eq!(wave2.active_slots, vec![s2]);
    assert_eq!(wave2.loop_indices, vec![3]);

    let r2 = sched
        .step_wave_and_compact(&wave2.active_slots, &[0.10])
        .unwrap();
    assert_eq!(r2.active_before, 1);
    assert_eq!(r2.halted_by_budget, 1);
    assert_eq!(r2.active_after, 0);
    assert!(sched.next_cross_loop_wave().is_none());

    let completed = sched.take_completed_slots();
    assert_eq!(completed.len(), 4);
    assert!(completed[0].engram_bypassed && completed[0].current_loop == 1);
    assert!(!completed[1].engram_bypassed && completed[1].current_loop == 2);
    assert_eq!(completed[2].current_loop, 4);
    assert_eq!(completed[3].current_loop, 4);

    // Second check: fresh 4-token cohort all starting at Loop 0:
    // Engram exits after loop 1, Easy ACT compacts out after loop 2, ONLY 2 Hard tokens run loops 3..4.
    let mut fresh = CrossLoopBatchScheduler::new(0.85, 0.90).unwrap();
    let e_slot = fresh.enqueue_token(201, 0, 1, 4, Some(0.95)).unwrap();
    let a_slot = fresh.enqueue_token(202, 0, 1, 4, Some(0.10)).unwrap();
    let h1_slot = fresh.enqueue_token(203, 0, 1, 4, None).unwrap();
    let h2_slot = fresh.enqueue_token(204, 0, 1, 4, None).unwrap();

    // Loop 1: all 4 active -> Engram exits!
    let w = fresh.next_cross_loop_wave().unwrap();
    assert_eq!(w.active_slots, vec![e_slot, a_slot, h1_slot, h2_slot]);
    let c1 = fresh
        .step_wave_and_compact(&w.active_slots, &[0.10, 0.45, 0.10, 0.10])
        .unwrap();
    assert_eq!(c1.skipped_by_engram, 1);
    assert_eq!(c1.active_after, 3);

    // Loop 2: 3 active -> Easy ACT reaches cum_halt = 0.90 >= 0.85 and exits!
    let w = fresh.next_cross_loop_wave().unwrap();
    assert_eq!(w.active_slots, vec![a_slot, h1_slot, h2_slot]);
    let c2 = fresh
        .step_wave_and_compact(&w.active_slots, &[0.45, 0.10, 0.10])
        .unwrap();
    assert_eq!(c2.halted_by_act, 1);
    assert_eq!(c2.active_after, 2);

    // Loops 3 & 4: ONLY the 2 hard tokens execute!
    for expected_loop in [2usize, 3usize] {
        let w = fresh.next_cross_loop_wave().unwrap();
        assert_eq!(w.active_slots, vec![h1_slot, h2_slot]);
        assert_eq!(w.loop_indices, vec![expected_loop, expected_loop]);
        fresh
            .step_wave_and_compact(&w.active_slots, &[0.10, 0.10])
            .unwrap();
    }
    assert!(fresh.next_cross_loop_wave().is_none());

    let stats = fresh.telemetry_summary();
    assert_eq!(stats.completed_slots, 4);
    assert_eq!(stats.skipped_by_engram_total, 1);
    assert_eq!(stats.halted_by_act_total, 1);
    assert_eq!(stats.halted_by_budget_total, 2);
    // (1 + 2 + 4 + 4) / 4 = 2.75 effective loops vs 4.0 naive -> 31.25% reduction.
    assert!((stats.mean_effective_loops - 2.75).abs() < 1e-12);
    assert!((stats.token_loop_reduction_fraction - 0.3125).abs() < 1e-12);
}

// ============================================================================
// Proof 5: Continuous Depth Batching (CDB) vs Static Iteration-Level Batching
// ============================================================================

#[test]
fn continuous_depth_batching_beats_static_batching_in_utilization_and_total_steps() {
    let max_active_slots = 4usize;
    let mut cdb = ContinuousDepthBatcher::new(max_active_slots, 0.90, 0.90).unwrap();

    // 12 tokens (3 static batches of 4), each cohort has:
    // - 2 Engram tokens (exit after 1 loop)
    // - 1 Easy ACT token (exits after 2 loops, halt prob 0.50/loop -> cum 1.0 at loop 2)
    // - 1 Hard token (runs all 4 loops, halt prob 0.10/loop)
    let mut expected_loops_per_seq = Vec::new();
    for cohort in 0..3u64 {
        let base_seq = cohort * 10 + 1;
        // 2 Engram tokens
        for offset in 0..2u64 {
            cdb.submit_token(PendingDepthToken {
                seq_id: base_seq + offset,
                token_pos: 0,
                min_loops: 1,
                target_loops: 4,
                engram_confidence: Some(0.95),
            })
            .unwrap();
            expected_loops_per_seq.push(1usize);
        }
        // 1 Easy ACT token (marked by seq_id % 10 == 3)
        cdb.submit_token(PendingDepthToken {
            seq_id: base_seq + 2,
            token_pos: 0,
            min_loops: 1,
            target_loops: 4,
            engram_confidence: Some(0.20),
        })
        .unwrap();
        expected_loops_per_seq.push(2usize);

        // 1 Hard token (seq_id % 10 == 4)
        cdb.submit_token(PendingDepthToken {
            seq_id: base_seq + 3,
            token_pos: 0,
            min_loops: 1,
            target_loops: 4,
            engram_confidence: None,
        })
        .unwrap();
        expected_loops_per_seq.push(4usize);
    }

    let mut saw_cross_loop_refill_wave = false;
    while !cdb.is_idle() {
        let wave = cdb.peek_next_wave().unwrap();
        if wave.distinct_loop_stages >= 2 {
            saw_cross_loop_refill_wave = true;
        }
        let halt_probs: Vec<f32> = wave
            .seq_ids
            .iter()
            .map(|&seq_id| match seq_id % 10 {
                3 => 0.50, // Easy ACT token halts at loop 2
                _ => 0.10, // Engram exits at loop 1 by target cap; Hard runs to loop 4
            })
            .collect();
        let step = cdb.step_cdb_wave(&halt_probs).unwrap();
        assert!(step.step_slot_utilization > 0.0 && step.step_slot_utilization <= 1.0);
    }

    let cdb_stats = cdb.stats();
    assert_eq!(cdb_stats.completed_tokens, 12);
    assert!(saw_cross_loop_refill_wave);
    assert!(cdb_stats.refills_performed >= 8);
    assert!(cdb_stats.bubbles_avoided > 0);
    assert!(cdb_stats.cumulative_weight_reuse_factor > 1.0);

    // Exact static iteration-level batching baseline:
    // 3 batches of 4 tokens, each batch waits for max(1, 1, 2, 4) = 4 loop steps -> 12 total loop steps.
    // Active token-steps across all 12 tokens = 3 * (1 + 1 + 2 + 4) = 24 out of 12 * 4 = 48 slot-steps -> 50% util.
    let static_total_steps: usize = expected_loops_per_seq
        .chunks(max_active_slots)
        .map(|chunk| chunk.iter().copied().max().unwrap_or(0))
        .sum();
    let total_token_loop_work: usize = expected_loops_per_seq.iter().sum();
    let static_utilization =
        (total_token_loop_work as f64) / ((static_total_steps * max_active_slots) as f64);

    assert_eq!(static_total_steps, 12);
    assert!((static_utilization - 0.50).abs() < 1e-12);
    assert!(
        cdb_stats.total_loop_steps < static_total_steps,
        "CDB steps ({}) must be strictly fewer than static batching steps ({})",
        cdb_stats.total_loop_steps,
        static_total_steps
    );
    assert!(
        cdb_stats.slot_utilization_ratio > static_utilization,
        "CDB utilization ({:.4}) must be strictly higher than static utilization ({:.4})",
        cdb_stats.slot_utilization_ratio,
        static_utilization
    );
}

// ============================================================================
// Proof 6: Parallel Loop Folding (Diagonal Wavefront Folding)
// ============================================================================

#[test]
fn parallel_loop_folding_preserves_causal_ordering_and_reduces_stages_to_t_plus_k_minus_1() {
    let t = 8usize;
    let k = 4usize;
    let schedule = LoopFoldPlanner::plan(t, k, None).unwrap();

    assert_eq!(schedule.total_tokens, t);
    assert_eq!(schedule.num_loops, k);
    assert_eq!(schedule.naive_sequential_stages, t * k);
    assert_eq!(schedule.folded_stages, t + k - 1);
    assert_eq!(schedule.waves.len(), t + k - 1);
    assert!((schedule.stage_reduction_factor - ((t * k) as f64 / (t + k - 1) as f64)).abs() < 1e-12);

    // Built-in verification + explicit exhaustive O((T*K)^2) partial-order check.
    schedule.verify_causal_ordering().unwrap();

    let mut wave_of = vec![vec![usize::MAX; k]; t];
    for wave in &schedule.waves {
        for entry in &wave.pairs {
            assert_eq!(entry.token_idx + entry.loop_idx, wave.wave_step);
            wave_of[entry.token_idx][entry.loop_idx] = wave.wave_step;
        }
    }
    for t1 in 0..t {
        for k1 in 0..k {
            for t2 in t1..t {
                for k2 in k1..k {
                    if (t1, k1) != (t2, k2) {
                        assert!(
                            wave_of[t1][k1] < wave_of[t2][k2],
                            "causal dependency violated: ({t1},{k1}) at wave {} not strictly before ({t2},{k2}) at wave {}",
                            wave_of[t1][k1],
                            wave_of[t2][k2]
                        );
                    }
                }
            }
        }
    }

    // Asymptotic speedup approaches K as T grows (T=64, K=4 -> 256/67 = 3.82x).
    let long_sched = LoopFoldPlanner::plan(64, 4, None).unwrap();
    assert_eq!(long_sched.folded_stages, 67);
    assert!(long_sched.stage_reduction_factor > 3.8);

    // Width-capped diagonal folding (`max_fold_width = Some(2)`) also preserves strict causality.
    let capped = LoopFoldPlanner::plan(6, 4, Some(2)).unwrap();
    assert!(capped.waves.iter().all(|w| w.pairs.len() <= 2));
    assert!(capped.folded_stages >= 6 + 4 - 1);
    capped.verify_causal_ordering().unwrap();
}

// ============================================================================
// Proof 7: LoopCache Cycle-Aligned Draft + Verify Batching
// ============================================================================

#[test]
fn loop_cache_cycle_batcher_aligns_draft_and_verify_into_single_hbm_read_per_cycle() {
    // Modular cycle_period = 2 (e.g., 2-slot recurrent KV ring across 6 loops):
    // - Even loops (0, 2, 4) -> cycle_slot 0
    // - Odd loops  (1, 3, 5) -> cycle_slot 1
    assert_eq!(LoopCacheCycleBatcher::nearest_matching_cycle(0, 2).unwrap(), 0);
    assert_eq!(LoopCacheCycleBatcher::nearest_matching_cycle(1, 2).unwrap(), 1);
    assert_eq!(LoopCacheCycleBatcher::nearest_matching_cycle(3, 2).unwrap(), 1);
    assert_eq!(LoopCacheCycleBatcher::nearest_matching_cycle(4, 2).unwrap(), 0);

    let mut batcher = LoopCacheCycleBatcher::new(2).unwrap();
    batcher.push_all([
        // Cycle slot 0: Draft@0 + Verify@2 + Verify@4 -> 3 distinct unmerged (role, loop) passes -> 2 saved!
        LoopCacheTokenRole::Draft {
            seq_id: 1,
            token_pos: 10,
            loop_idx: 0,
        },
        LoopCacheTokenRole::Verify {
            seq_id: 2,
            token_pos: 20,
            loop_idx: 2,
        },
        LoopCacheTokenRole::Verify {
            seq_id: 3,
            token_pos: 21,
            loop_idx: 4,
        },
        // Cycle slot 1: Draft@1 + Draft@1 (same pass) + Verify@3 -> 2 distinct passes -> 1 saved!
        LoopCacheTokenRole::Draft {
            seq_id: 4,
            token_pos: 11,
            loop_idx: 1,
        },
        LoopCacheTokenRole::Draft {
            seq_id: 5,
            token_pos: 12,
            loop_idx: 1,
        },
        LoopCacheTokenRole::Verify {
            seq_id: 6,
            token_pos: 22,
            loop_idx: 3,
        },
    ]);

    assert_eq!(batcher.pending_len(), 6);
    let peeked = batcher.build_aligned_batches();
    let drained = batcher.drain_aligned_batches();
    assert_eq!(peeked, drained);
    assert_eq!(batcher.pending_len(), 0);
    assert_eq!(drained.len(), 2);

    // Cycle slot 0 batch
    let b0 = &drained[0];
    assert_eq!(b0.cycle_slot, 0);
    assert_eq!(b0.draft_items.len(), 1);
    assert_eq!(b0.verify_items.len(), 2);
    assert_eq!(b0.total_tokens, 3);
    assert_eq!(b0.shared_hbm_reads, 1);
    assert_eq!(b0.saved_passes, 2);

    // Cycle slot 1 batch
    let b1 = &drained[1];
    assert_eq!(b1.cycle_slot, 1);
    assert_eq!(b1.draft_items.len(), 2);
    assert_eq!(b1.verify_items.len(), 1);
    assert_eq!(b1.total_tokens, 3);
    assert_eq!(b1.shared_hbm_reads, 1);
    assert_eq!(b1.saved_passes, 1);

    // Interop with Layer 5 RecurrentKvCacheMode::LastLoop (cycle_period == 1):
    // ALL draft & verify loops collapse into one cycle_slot 0 batch!
    let mut last_loop_batcher =
        LoopCacheCycleBatcher::from_recurrent_kv_mode(RecurrentKvCacheMode::LastLoop, 4).unwrap();
    assert_eq!(last_loop_batcher.cycle_period(), 1);
    last_loop_batcher.push_all([
        LoopCacheTokenRole::Draft {
            seq_id: 10,
            token_pos: 0,
            loop_idx: 0,
        },
        LoopCacheTokenRole::Verify {
            seq_id: 11,
            token_pos: 1,
            loop_idx: 3,
        },
    ]);
    let merged = last_loop_batcher.drain_aligned_batches();
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].cycle_slot, 0);
    assert_eq!(merged[0].total_tokens, 2);
    assert_eq!(merged[0].shared_hbm_reads, 1);
    assert_eq!(merged[0].saved_passes, 1);

    // Interop with RecurrentKvCacheMode::PerLoop (cycle_period == K):
    let per_loop =
        LoopCacheCycleBatcher::from_recurrent_kv_mode(RecurrentKvCacheMode::PerLoop, 4).unwrap();
    assert_eq!(per_loop.cycle_period(), 4);
}

// ============================================================================
// Validation & Edge-Case Hardening
// ============================================================================

#[test]
fn cross_loop_engine_rejects_invalid_inputs_without_panicking() {
    // Invalid hardware profiles
    assert!(matches!(
        GpuL2HardwareProfile::custom(0, 1, 1, 1000.0, 2000.0),
        Err(ServeError::InvalidConfig { .. })
    ));
    assert!(matches!(
        GpuL2HardwareProfile::custom(100, 120, 128, 1000.0, 2000.0),
        Err(ServeError::InvalidConfig { .. })
    ));
    assert!(matches!(
        GpuL2HardwareProfile::custom(100, 80, 128, 2000.0, 1000.0),
        Err(ServeError::InvalidConfig { .. })
    ));

    // Invalid compactor thresholds & halting step checks
    assert!(DynamicHaltingCompactor::new(0.0, 0.9).is_err());
    assert!(DynamicHaltingCompactor::new(0.9, f32::NAN).is_err());
    let compactor = DynamicHaltingCompactor::new(0.9, 0.9).unwrap();
    assert!(compactor.should_engram_bypass(Some(1.5)).is_err());

    let mut sched = CrossLoopBatchScheduler::new(0.9, 0.9).unwrap();
    let s0 = sched.enqueue_token(1, 0, 1, 2, None).unwrap();
    assert!(sched.step_wave_and_compact(&[s0, s0], &[0.1, 0.1]).is_err());
    assert!(sched.step_wave_and_compact(&[s0], &[f32::NAN]).is_err());
    assert!(sched.step_wave_and_compact(&[999], &[0.1]).is_err());

    // Direct compactor decision test
    let mut active = sched.active_slots();
    assert_eq!(active.len(), 1);
    assert_eq!(
        compactor.evaluate_slot_step(&mut active[0], 0.95).unwrap(),
        HaltDecision::HaltedByAct
    );
    assert!(DynamicHaltingCompactor::compact_active_slot_ids(&active).is_empty());

    // Invalid CDB, LoopFold, LoopCache inputs
    assert!(ContinuousDepthBatcher::new(0, 0.9, 0.9).is_err());
    assert!(LoopFoldPlanner::plan(0, 4, None).is_err());
    assert!(LoopFoldPlanner::plan(4, 0, None).is_err());
    assert!(LoopFoldPlanner::plan(4, 4, Some(0)).is_err());
    assert!(LoopCacheCycleBatcher::new(0).is_err());
    assert!(LoopCacheCycleBatcher::nearest_matching_cycle(3, 0).is_err());
}
