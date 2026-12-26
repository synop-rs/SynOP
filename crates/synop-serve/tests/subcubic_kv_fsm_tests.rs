//! Integration verification suite for SubCubic-LLM Pillar 4:
//! Weight Input-Sum ($I^W$) Caching, 4-State KV↔$I^W$ Dynamic Memory FSM,
//! Dyadic Eviction Order, `PagedKvPool` integration, and Roofline Cubic Cut-Off
//! (`synop_serve::exec::subcubic_kv`).

use synop_compute::ComputeContext;
use synop_serve::{
    dyadic_eviction_order, CubicFallbackReason, KvBlockQuantDesc, LayerGroupResidence, PagedKvPool,
    ServeError, SubCubicExecutionChoice, SubCubicKvControllerConfig, SubCubicKvIwState,
    SubCubicRooflineParams, SubCubicWeightKvController, DEFAULT_SW1_FLOP_FACTOR,
    DEFAULT_SW2_FLOP_FACTOR,
};

const MIB: usize = 1024 * 1024;

/// Computes the minimum pairwise index distance among elements of `indices` (requires len >= 2).
fn min_pairwise_distance(indices: &[usize]) -> usize {
    let mut sorted = indices.to_vec();
    sorted.sort_unstable();
    sorted
        .windows(2)
        .map(|w| w[1] - w[0])
        .min()
        .unwrap_or(usize::MAX)
}

// ============================================================================
// Test 1: Dyadic Eviction Order — Exact Permutation & Midpoint Spacing
// ============================================================================

#[test]
fn dyadic_eviction_order_exact_permutation_and_midpoint_spacing() {
    for &n in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 32, 64] {
        let order = dyadic_eviction_order(n);
        assert_eq!(order.len(), n, "length mismatch for n={n}");

        // Exact permutation of 0..n.
        let mut sorted = order.clone();
        sorted.sort_unstable();
        let expected: Vec<usize> = (0..n).collect();
        assert_eq!(sorted, expected, "not a permutation of 0..{n}: {order:?}");

        // Global midpoint evicted first for every non-empty range.
        if n > 0 {
            assert_eq!(order[0], n / 2, "first eviction for n={n} must be n/2");
        }
    }

    // Exact canonical BFS midpoint orders.
    assert_eq!(dyadic_eviction_order(0), Vec::<usize>::new());
    assert_eq!(dyadic_eviction_order(1), vec![0]);
    assert_eq!(dyadic_eviction_order(2), vec![1, 0]);
    assert_eq!(dyadic_eviction_order(7), vec![3, 1, 5, 0, 2, 4, 6]);
    assert_eq!(dyadic_eviction_order(8), vec![4, 2, 6, 1, 3, 5, 7, 0]);
    assert_eq!(
        dyadic_eviction_order(16),
        vec![8, 4, 12, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0]
    );

    // n = 8: starts with 4, then 2, 6; any prefix up to 3 evictions has NO adjacent evicted groups!
    let ord8 = dyadic_eviction_order(8);
    assert_eq!(&ord8[..3], &[4, 2, 6]);
    assert_eq!(min_pairwise_distance(&ord8[..2]), 2);
    assert_eq!(min_pairwise_distance(&ord8[..3]), 2);

    // n = 16: level-1 prefix (3 groups: {4, 8, 12}) has spacing 4; level-2 prefix (7 groups) has spacing 2!
    let ord16 = dyadic_eviction_order(16);
    assert_eq!(&ord16[..3], &[8, 4, 12]);
    assert_eq!(min_pairwise_distance(&ord16[..3]), 4);
    assert_eq!(min_pairwise_distance(&ord16[..7]), 2);

    // n = 32: level-1 spacing 8, level-2 spacing 4, level-3 spacing 2!
    let ord32 = dyadic_eviction_order(32);
    assert_eq!(&ord32[..7], &[16, 8, 24, 4, 12, 20, 28]);
    assert_eq!(min_pairwise_distance(&ord32[..3]), 8);
    assert_eq!(min_pairwise_distance(&ord32[..7]), 4);
    assert_eq!(min_pairwise_distance(&ord32[..15]), 2);
}

// ============================================================================
// Test 2: Full 4-State FSM Lifecycle, Byte Conservation & Reverse-Dyadic Restore
// ============================================================================

#[test]
fn full_four_state_fsm_lifecycle_byte_conservation_and_reverse_dyadic_restore() {
    // 16 layers, T_G = 2 -> 8 groups; 16 MiB/layer -> 32 MiB/group, total I^W = 256 MiB.
    // Budget = 1000 MiB, high_watermark = 850 MiB (0.85), low_restore = 650 MiB (0.65).
    // KV page = 2 MiB -> each evicted group frees exactly 16 PagedKvPool pages.
    let cfg = SubCubicKvControllerConfig {
        num_layers: 16,
        layers_per_group_tg: 2,
        iw_bytes_per_layer: 16 * MIB,
        kv_page_bytes: 2 * MIB,
        total_gpu_budget_bytes: 1000 * MIB,
        high_kv_watermark_ratio: 0.85,
        low_kv_restore_ratio: 0.65,
        roofline: SubCubicRooflineParams::default(),
    };

    let mut ctrl = SubCubicWeightKvController::new(cfg).expect("valid config");
    assert_eq!(ctrl.state(), SubCubicKvIwState::LowKtFullIw);
    assert_eq!(ctrl.eviction_order(), &[4, 2, 6, 1, 3, 5, 7, 0]);
    assert_eq!(ctrl.total_iw_bytes(), 256 * MIB);
    assert_eq!(ctrl.high_watermark_bytes(), 850 * MIB);
    assert_eq!(ctrl.low_restore_bytes(), 650 * MIB);

    // 1. Sub-threshold KV growth keeps controller in LowKtFullIw with zero evictions.
    let no_evict = ctrl.on_kv_memory_pressure(500 * MIB); // 500 + 256 = 756 <= 850
    assert!(no_evict.is_empty());
    assert_eq!(ctrl.state(), SubCubicKvIwState::LowKtFullIw);

    // 2. Cross high watermark: kv = 700 MiB -> 700 + 256 = 956 > 850.
    // Needs to free >= 106 MiB -> evicts 4 groups (4 * 32 = 128 MiB -> 700 + 128 = 828 <= 850).
    // Evicted in strict dyadic order: [4, 2, 6, 1].
    let receipts = ctrl.on_kv_memory_pressure(700 * MIB);
    assert_eq!(receipts.len(), 4);
    let evicted_groups: Vec<usize> = receipts.iter().map(|r| r.group_idx).collect();
    assert_eq!(evicted_groups, vec![4, 2, 6, 1]);

    for r in &receipts {
        assert_eq!(r.layer_start, r.group_idx * 2);
        assert_eq!(r.layer_end, r.group_idx * 2 + 2);
        assert_eq!(r.reclaimed_bytes, 32 * MIB);
        assert_eq!(r.freed_kv_pages, 16);
        assert_eq!(r.new_state, SubCubicKvIwState::LargeKtPartialIw);
    }

    let t = ctrl.telemetry();
    assert_eq!(t.state, SubCubicKvIwState::LargeKtPartialIw);
    assert_eq!(t.total_groups, 8);
    assert_eq!(t.gpu_resident_groups, 4);
    assert_eq!(t.cpu_evicted_groups, 4);
    assert_eq!(t.kv_used_bytes, 700 * MIB);
    assert_eq!(t.iw_gpu_used_bytes, 128 * MIB);
    assert_eq!(t.reclaimed_kv_pages_total, 64);
    assert!(t.kv_used_bytes + t.iw_gpu_used_bytes <= ctrl.high_watermark_bytes());
    assert!(t.kv_used_bytes + t.iw_gpu_used_bytes <= cfg.total_gpu_budget_bytes);

    // Verify exact byte conservation: GPU I^W + CPU evicted I^W == total I^W.
    assert_eq!(t.iw_gpu_used_bytes + t.cpu_evicted_groups * 32 * MIB, ctrl.total_iw_bytes());

    // 3. Hysteresis check: KV drops slightly to 560 MiB -> 560 + 128 = 688 > 650 (low_restore).
    // Must stay LargeKtPartialIw without thrashing!
    let restored_hyst = ctrl.on_kv_memory_freed(560 * MIB);
    assert_eq!(restored_hyst, 0);
    assert_eq!(ctrl.state(), SubCubicKvIwState::LargeKtPartialIw);

    // 4. Partial KV drain: kv = 450 MiB -> 450 + 128 = 578 <= 650 (low_restore).
    // Headroom to low_restore = 72 MiB -> restores exactly 2 groups (64 MiB) in REVERSE-DYADIC order:
    // stack was [4, 2, 6, 1] -> pops 1, then 6! Groups 4 and 2 remain evicted -> FreeKtPartialIw!
    let restored_partial = ctrl.on_kv_memory_freed(450 * MIB);
    assert_eq!(restored_partial, 2);
    assert_eq!(ctrl.state(), SubCubicKvIwState::FreeKtPartialIw);
    assert_eq!(ctrl.group_residence(1), Some(LayerGroupResidence::GpuCached));
    assert_eq!(ctrl.group_residence(6), Some(LayerGroupResidence::GpuCached));
    assert!(matches!(
        ctrl.group_residence(2),
        Some(LayerGroupResidence::EvictedToCpu { host_buf_id }) if host_buf_id > 0
    ));
    assert!(matches!(
        ctrl.group_residence(4),
        Some(LayerGroupResidence::EvictedToCpu { host_buf_id }) if host_buf_id > 0
    ));

    let t_free = ctrl.telemetry();
    assert_eq!(t_free.gpu_resident_groups, 6);
    assert_eq!(t_free.cpu_evicted_groups, 2);
    assert_eq!(t_free.iw_gpu_used_bytes, 192 * MIB);
    assert_eq!(t_free.restored_groups_total, 2);
    assert!(t_free.kv_used_bytes + t_free.iw_gpu_used_bytes <= cfg.total_gpu_budget_bytes);

    // 5. Full KV drain: kv = 300 MiB -> 300 + 192 + 64 = 556 <= 650.
    // Restores remaining 2 groups in reverse-dyadic order (2, then 4) and returns to LowKtFullIw!
    let restored_final = ctrl.on_kv_memory_freed(300 * MIB);
    assert_eq!(restored_final, 2);
    assert_eq!(ctrl.state(), SubCubicKvIwState::LowKtFullIw);
    assert_eq!(ctrl.group_residence(2), Some(LayerGroupResidence::GpuCached));
    assert_eq!(ctrl.group_residence(4), Some(LayerGroupResidence::GpuCached));

    let t_done = ctrl.telemetry();
    assert_eq!(t_done.gpu_resident_groups, 8);
    assert_eq!(t_done.cpu_evicted_groups, 0);
    assert_eq!(t_done.iw_gpu_used_bytes, 256 * MIB);
    assert_eq!(t_done.restored_groups_total, 4);

    // Exact 4-state transition trace proves every FSM state was visited in exact canonical order.
    let history: Vec<SubCubicKvIwState> = ctrl.recent_state_transitions().iter().copied().collect();
    assert_eq!(
        history,
        vec![
            SubCubicKvIwState::LowKtFullIw,
            SubCubicKvIwState::HighKtFullIw,
            SubCubicKvIwState::LargeKtPartialIw,
            SubCubicKvIwState::FreeKtPartialIw,
            SubCubicKvIwState::LowKtFullIw,
        ]
    );
}

#[test]
fn live_paged_kv_pool_integration_and_direct_high_kt_state_observation() {
    // Real PagedKvPool: page = 16 tokens * 8 kv_heads * 128 head_dim * 4B * 2 (K+V) = 131,072 B (128 KiB).
    let ctx = ComputeContext::cpu(1).expect("cpu compute context");
    let quant = KvBlockQuantDesc::dense_f32(16, 8, 128, 16).expect("valid kv quant desc");
    assert_eq!(quant.block_bytes, 131_072);
    let pool = PagedKvPool::new(ctx.device().handle(), quant, 256).expect("valid PagedKvPool");
    let kv_page_bytes = SubCubicKvControllerConfig::kv_page_bytes_from_pool(&pool);
    assert_eq!(kv_page_bytes, 131_072);

    // 8 layers, T_G = 2 -> 4 groups; 1 MiB/layer -> 2 MiB/group (= 16 KV pages/group), total I^W = 8 MiB.
    // Total GPU budget = 32 MiB (256 KV pages), high_watermark = 25.6 MiB (0.80), low_restore = 19.2 MiB (0.60).
    let cfg = SubCubicKvControllerConfig {
        num_layers: 8,
        layers_per_group_tg: 2,
        iw_bytes_per_layer: MIB,
        kv_page_bytes,
        total_gpu_budget_bytes: 32 * MIB,
        high_kv_watermark_ratio: 0.80,
        low_kv_restore_ratio: 0.60,
        roofline: SubCubicRooflineParams::h100_pcie_gen5(),
    };
    let mut ctrl = SubCubicWeightKvController::new(cfg).expect("valid controller");

    // Allocate 160 real KV blocks (20 MiB): 20 MiB KV + 8 MiB I^W = 28 MiB > 25.6 MiB high watermark!
    let mut leases = Vec::with_capacity(160);
    for _ in 0..160 {
        leases.push(pool.alloc_block().expect("alloc KV page"));
    }
    let pool_kv_bytes = SubCubicWeightKvController::kv_used_bytes_from_pool(&pool);
    assert_eq!(pool_kv_bytes, 20 * MIB);

    // Two-phase observation directly observes HighKtFullIw before eviction fires!
    let observed = ctrl.observe_kv_pressure(pool_kv_bytes);
    assert_eq!(observed, SubCubicKvIwState::HighKtFullIw);
    assert_eq!(ctrl.state(), SubCubicKvIwState::HighKtFullIw);

    // Reclaim I^W groups via native PagedKvPool pressure hook.
    // Needs >= 2.4 MiB -> evicts 2 groups (4 MiB = 32 KV pages) in dyadic order for n=4: [2, 1, 3, 0] -> [2, 1].
    let receipts = ctrl.on_kv_pool_pressure(&pool);
    assert_eq!(receipts.len(), 2);
    assert_eq!(receipts[0].group_idx, 2);
    assert_eq!(receipts[0].freed_kv_pages, 16);
    assert_eq!(receipts[1].group_idx, 1);
    assert_eq!(receipts[1].freed_kv_pages, 16);
    assert_eq!(ctrl.state(), SubCubicKvIwState::LargeKtPartialIw);

    // Release 48 pages -> 112 blocks = 14 MiB KV + 4 MiB I^W = 18 MiB <= 19.2 MiB -> FreeKtPartialIw,
    // headroom = 1.2 MiB < 2 MiB (group size) -> 0 groups restored yet, remains FreeKtPartialIw!
    leases.truncate(112);
    assert_eq!(ctrl.on_kv_pool_freed(&pool), 0);
    assert_eq!(ctrl.state(), SubCubicKvIwState::FreeKtPartialIw);

    // Release remaining pages -> 0 KV -> restores both groups in reverse-dyadic order (1, then 2) -> LowKtFullIw!
    leases.clear();
    assert_eq!(ctrl.on_kv_pool_freed(&pool), 2);
    assert_eq!(ctrl.state(), SubCubicKvIwState::LowKtFullIw);
    assert_eq!(ctrl.telemetry().iw_gpu_used_bytes, 8 * MIB);
}

// ============================================================================
// Test 3: Prefill vs. Decode Roofline Cubic Cut-Off & Stream Descriptor Proof
// ============================================================================

#[test]
fn prefill_vs_decode_roofline_cubic_cutoff_and_stream_descriptor_proof() {
    let default_roofline = SubCubicRooflineParams::default();
    assert_eq!(default_roofline.sw1_flop_factor, DEFAULT_SW1_FLOP_FACTOR);
    assert_eq!(default_roofline.sw2_flop_factor, DEFAULT_SW2_FLOP_FACTOR);

    // Verify on both RTX 6000 Ada (default) and H100 PCIe Gen5 profiles!
    for roofline in [
        SubCubicRooflineParams::rtx_a6000_ada(),
        SubCubicRooflineParams::h100_pcie_gen5(),
    ] {
        // 16 layers, T_G = 2 -> 8 groups; 16 MiB/layer -> 32 MiB/group, total I^W = 256 MiB.
        let cfg = SubCubicKvControllerConfig {
            num_layers: 16,
            layers_per_group_tg: 2,
            iw_bytes_per_layer: 16 * MIB,
            kv_page_bytes: 2 * MIB,
            total_gpu_budget_bytes: 1000 * MIB,
            high_kv_watermark_ratio: 0.85,
            low_kv_restore_ratio: 0.65,
            roofline,
        };
        let mut ctrl = SubCubicWeightKvController::new(cfg).expect("valid controller");

        // Trigger eviction of midpoint group 4 (layers 8..10): kv = 610 MiB -> 610 + 256 = 866 > 850.
        let receipts = ctrl.on_kv_memory_pressure(610 * MIB);
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0].group_idx, 4);
        assert_eq!(receipts[0].layer_start, 8);
        assert_eq!(receipts[0].layer_end, 10);

        // A. GPU-cached layer (layer 0 -> group 0):
        //    - Large Prefill (m=4096, n=8192, k=8192) -> SubCubicGpuCached (SW2).
        //    - Medium Prefill (m=1024, n=8192, k=8192) -> SubCubicGpuCached (SW1).
        //    - Single-token Decode (m=1, n=8192, k=8192) -> CubicFallback(BelowDimensionThreshold).
        let gpu_prefill = ctrl
            .plan_layer_execution(0, 4096, 8192, 8192, 0xDEAD_BEEF)
            .expect("plan gpu prefill");
        match gpu_prefill {
            SubCubicExecutionChoice::SubCubicGpuCached {
                recursion_level,
                estimated_compute_ms,
            } => {
                assert_eq!(recursion_level, 2);
                assert!(estimated_compute_ms > 0.0 && estimated_compute_ms.is_finite());
            }
            other => panic!("expected SubCubicGpuCached for GPU-cached prefill, got {other:?}"),
        }

        let gpu_sw1 = ctrl
            .plan_layer_execution(1, 1024, 8192, 8192, 0xDEAD_BEEF)
            .expect("plan gpu sw1");
        assert!(matches!(
            gpu_sw1,
            SubCubicExecutionChoice::SubCubicGpuCached {
                recursion_level: 1,
                ..
            }
        ));

        let gpu_decode = ctrl
            .plan_layer_execution(0, 1, 8192, 8192, 0xDEAD_BEEF)
            .expect("plan gpu decode");
        assert!(matches!(
            gpu_decode,
            SubCubicExecutionChoice::CubicFallback {
                reason: CubicFallbackReason::BelowDimensionThreshold,
                estimated_stream_ms,
                ..
            } if estimated_stream_ms == 0.0
        ));

        // B. Evicted layer (layer 8 -> group 4, layers 8..10):
        //    - Large-batch Prefill (m=4096, n=8192, k=8192) -> SubCubicCpuStreamed with valid IwStreamDescriptor!
        let staging_addr = 0x7F00_1000_0000u64;
        let evicted_prefill = ctrl
            .plan_layer_execution(8, 4096, 8192, 8192, staging_addr)
            .expect("plan evicted prefill");
        match evicted_prefill {
            SubCubicExecutionChoice::SubCubicCpuStreamed {
                recursion_level,
                stream_desc,
                estimated_compute_ms,
                estimated_stream_ms,
            } => {
                assert_eq!(recursion_level, 2);
                assert!(
                    estimated_compute_ms >= estimated_stream_ms,
                    "prefill must hide stream latency: compute={estimated_compute_ms}ms < stream={estimated_stream_ms}ms"
                );
                assert_eq!(stream_desc.group_idx, 4);
                assert_eq!(stream_desc.layer_start, 8);
                assert_eq!(stream_desc.layer_end, 10);
                assert!(stream_desc.host_buf_id >= 1);
                assert_eq!(stream_desc.device_staging_addr, staging_addr);
                assert_eq!(stream_desc.bytes, 32 * MIB);
            }
            other => panic!("expected SubCubicCpuStreamed for evicted prefill, got {other:?}"),
        }

        //    - Single-token Decode (m=1, n=8192, k=8192) -> IMMEDIATELY triggers StreamExceedsComputeDecodeCutoff!
        let evicted_decode = ctrl
            .plan_layer_execution(9, 1, 8192, 8192, staging_addr)
            .expect("plan evicted decode");
        match evicted_decode {
            SubCubicExecutionChoice::CubicFallback {
                reason,
                estimated_cubic_ms,
                estimated_stream_ms,
            } => {
                assert_eq!(reason, CubicFallbackReason::StreamExceedsComputeDecodeCutoff);
                assert!(estimated_stream_ms > estimated_cubic_ms);
            }
            other => panic!(
                "expected CubicFallback(StreamExceedsComputeDecodeCutoff) for evicted decode, got {other:?}"
            ),
        }

        // C. Host buffer invalidated on evicted group 4 -> HostBufferUnavailable even during large Prefill!
        ctrl.invalidate_host_buffer(4)
            .expect("invalidate host buffer");
        let missing_host = ctrl
            .plan_layer_execution(8, 4096, 8192, 8192, staging_addr)
            .expect("plan missing host");
        assert!(matches!(
            missing_host,
            SubCubicExecutionChoice::CubicFallback {
                reason: CubicFallbackReason::HostBufferUnavailable,
                ..
            }
        ));

        let t = ctrl.telemetry();
        assert_eq!(t.subcubic_gpu_hits, 2);
        assert_eq!(t.subcubic_cpu_stream_hits, 1);
        assert_eq!(t.cubic_cutoffs, 3);
    }
}

// ============================================================================
// Test 4: Looped-Model Amortization (24 Layers × K=4 Loops, Zero Memory Leak)
// ============================================================================

#[test]
fn looped_model_amortization_24_layers_k4_zero_leak_and_exact_telemetry() {
    // 24 shared core layers looped K = 4 times -> 96 effective depth layers per forward step.
    // T_G = 3 -> 8 contiguous groups of 3 layers each (dyadic order: [4, 2, 6, 1, 3, 5, 7, 0]).
    // 16 MiB/layer -> 48 MiB/group, total I^W = 384 MiB; KV page = 4 MiB -> 12 pages/group.
    let num_layers = 24usize;
    let k_loops = 4usize;
    let cycles = 12usize;

    let cfg = SubCubicKvControllerConfig {
        num_layers,
        layers_per_group_tg: 3,
        iw_bytes_per_layer: 16 * MIB,
        kv_page_bytes: 4 * MIB,
        total_gpu_budget_bytes: 1000 * MIB,
        high_kv_watermark_ratio: 0.85,
        low_kv_restore_ratio: 0.65,
        roofline: SubCubicRooflineParams::rtx_a6000_ada(),
    };

    let mut ctrl = SubCubicWeightKvController::new(cfg).expect("valid looped config");
    assert_eq!(ctrl.telemetry().total_groups, 8);
    assert_eq!(ctrl.total_iw_bytes(), 384 * MIB);

    let mut expected_gpu_hits = 0u64;
    let mut expected_stream_hits = 0u64;
    let mut expected_cutoffs = 0u64;
    let mut expected_reclaimed_pages = 0usize;
    let mut expected_restored_groups = 0usize;

    for cycle in 0..cycles {
        // Phase A (Prefill under high KV pressure):
        // kv = 600 MiB -> 600 + 384 = 984 > 850 -> must free >= 134 MiB -> evicts 3 groups (144 MiB = 36 KV pages).
        // Dyadic prefix of length 3: groups {4, 2, 6} (9 layers evicted, 15 layers GPU-cached).
        let receipts = ctrl.on_kv_memory_pressure(600 * MIB);
        assert_eq!(receipts.len(), 3);
        assert_eq!(
            receipts.iter().map(|r| r.group_idx).collect::<Vec<_>>(),
            vec![4, 2, 6]
        );
        expected_reclaimed_pages += 3 * 12;

        // Execute K=4 recurrent loops of Prefill (m=4096, n=8192, k=8192):
        // Per loop: 15 GPU-cached layers -> SubCubicGpuCached, 9 evicted layers -> SubCubicCpuStreamed.
        for _loop_idx in 0..k_loops {
            for layer_idx in 0..num_layers {
                let choice = ctrl
                    .plan_layer_execution(
                        layer_idx,
                        4096,
                        8192,
                        8192,
                        0x8000_0000 + ((cycle * num_layers + layer_idx) as u64) * 4096,
                    )
                    .expect("prefill plan");
                match ctrl.layer_residence(layer_idx).expect("layer residence") {
                    LayerGroupResidence::GpuCached => {
                        assert!(matches!(
                            choice,
                            SubCubicExecutionChoice::SubCubicGpuCached {
                                recursion_level: 2,
                                ..
                            }
                        ));
                        expected_gpu_hits += 1;
                    }
                    LayerGroupResidence::EvictedToCpu { .. } => {
                        assert!(matches!(
                            choice,
                            SubCubicExecutionChoice::SubCubicCpuStreamed {
                                recursion_level: 2,
                                ..
                            }
                        ));
                        expected_stream_hits += 1;
                    }
                }
            }
        }

        // Phase B (Decode across K=4 recurrent loops, m=1):
        // All 15 GPU-cached layers hit BelowDimensionThreshold; all 9 evicted layers hit StreamExceedsComputeDecodeCutoff.
        for _loop_idx in 0..k_loops {
            for layer_idx in 0..num_layers {
                let choice = ctrl
                    .plan_layer_execution(layer_idx, 1, 8192, 8192, 0x9000_0000)
                    .expect("decode plan");
                match ctrl.layer_residence(layer_idx).expect("layer residence") {
                    LayerGroupResidence::GpuCached => {
                        assert!(matches!(
                            choice,
                            SubCubicExecutionChoice::CubicFallback {
                                reason: CubicFallbackReason::BelowDimensionThreshold,
                                ..
                            }
                        ));
                    }
                    LayerGroupResidence::EvictedToCpu { .. } => {
                        assert!(matches!(
                            choice,
                            SubCubicExecutionChoice::CubicFallback {
                                reason: CubicFallbackReason::StreamExceedsComputeDecodeCutoff,
                                ..
                            }
                        ));
                    }
                }
                expected_cutoffs += 1;
            }
        }

        // Phase C (Request completion & KV drain -> full reverse-dyadic restore back to LowKtFullIw):
        let restored = ctrl.on_kv_memory_freed(0);
        assert_eq!(restored, 3);
        expected_restored_groups += 3;

        // Zero memory leak invariants after every single serving cycle!
        let snap = ctrl.telemetry();
        assert_eq!(snap.state, SubCubicKvIwState::LowKtFullIw);
        assert_eq!(snap.gpu_resident_groups, 8);
        assert_eq!(snap.cpu_evicted_groups, 0);
        assert_eq!(snap.iw_gpu_used_bytes, 384 * MIB);
        assert_eq!(snap.kv_used_bytes, 0);
        assert!(
            ctrl.recent_state_transitions().len() <= 64,
            "state transition history must stay bounded across repeated cycles"
        );
    }

    let final_t = ctrl.telemetry();
    assert_eq!(final_t.subcubic_gpu_hits, expected_gpu_hits);
    assert_eq!(final_t.subcubic_cpu_stream_hits, expected_stream_hits);
    assert_eq!(final_t.cubic_cutoffs, expected_cutoffs);
    assert_eq!(final_t.reclaimed_kv_pages_total, expected_reclaimed_pages);
    assert_eq!(final_t.restored_groups_total, expected_restored_groups);

    // Exact total layer executions across 12 cycles * 2 phases * 4 loops * 24 layers = 2,304.
    assert_eq!(
        final_t.subcubic_gpu_hits + final_t.subcubic_cpu_stream_hits + final_t.cubic_cutoffs,
        (cycles * 2 * k_loops * num_layers) as u64
    );
    assert_eq!(final_t.subcubic_gpu_hits, (cycles * k_loops * 15) as u64);
    assert_eq!(final_t.subcubic_cpu_stream_hits, (cycles * k_loops * 9) as u64);
    assert_eq!(final_t.cubic_cutoffs, (cycles * k_loops * 24) as u64);
}

// ============================================================================
// Test 5: Non-Divisible Tail Group & Strict Config / Bounds Validation
// ============================================================================

#[test]
fn non_divisible_layer_groups_and_strict_validation() {
    // 25 layers with T_G = 4 -> 7 groups: six 4-layer groups (40 MiB) + tail group 6 (1 layer = 10 MiB).
    let cfg = SubCubicKvControllerConfig {
        num_layers: 25,
        layers_per_group_tg: 4,
        iw_bytes_per_layer: 10 * MIB,
        kv_page_bytes: 2 * MIB,
        total_gpu_budget_bytes: 500 * MIB,
        high_kv_watermark_ratio: 0.80,
        low_kv_restore_ratio: 0.60,
        roofline: SubCubicRooflineParams::default(),
    };
    let mut ctrl = SubCubicWeightKvController::new(cfg).expect("valid non-divisible config");
    assert_eq!(ctrl.total_iw_bytes(), 250 * MIB);
    assert_eq!(ctrl.telemetry().total_groups, 7);

    // Evict all 7 groups under extreme KV pressure (kv = 450 MiB > 400 MiB watermark).
    let receipts = ctrl.on_kv_memory_pressure(450 * MIB);
    assert_eq!(receipts.len(), 7);
    let total_reclaimed: usize = receipts.iter().map(|r| r.reclaimed_bytes).sum();
    assert_eq!(total_reclaimed, 250 * MIB);
    assert_eq!(ctrl.telemetry().iw_gpu_used_bytes, 0);

    let tail_receipt = receipts
        .iter()
        .find(|r| r.group_idx == 6)
        .expect("tail group 6 evicted");
    assert_eq!(tail_receipt.layer_start, 24);
    assert_eq!(tail_receipt.layer_end, 25);
    assert_eq!(tail_receipt.reclaimed_bytes, 10 * MIB);
    assert_eq!(tail_receipt.freed_kv_pages, 5);

    // Out-of-bounds layer_idx and zero GEMM dims return clean ServeError (never panic).
    assert!(matches!(
        ctrl.plan_layer_execution(25, 4096, 8192, 8192, 0),
        Err(ServeError::LayerIndexOutOfBounds {
            layer_idx: 25,
            total_layers: 25
        })
    ));
    assert!(matches!(
        ctrl.plan_layer_execution(0, 0, 8192, 8192, 0),
        Err(ServeError::InvalidConfig { .. })
    ));

    // Config validation rejects bad ratios, zero sizes, and budget < total I^W.
    assert!(SubCubicWeightKvController::new(SubCubicKvControllerConfig {
        num_layers: 0,
        ..cfg
    })
    .is_err());
    assert!(SubCubicWeightKvController::new(SubCubicKvControllerConfig {
        layers_per_group_tg: 0,
        ..cfg
    })
    .is_err());
    assert!(SubCubicWeightKvController::new(SubCubicKvControllerConfig {
        low_kv_restore_ratio: 0.85, // >= high_kv_watermark_ratio (0.80)
        ..cfg
    })
    .is_err());
    assert!(SubCubicWeightKvController::new(SubCubicKvControllerConfig {
        total_gpu_budget_bytes: 200 * MIB, // < 250 MiB total I^W
        ..cfg
    })
    .is_err());
    assert!(SubCubicWeightKvController::new(SubCubicKvControllerConfig {
        roofline: SubCubicRooflineParams {
            sw2_flop_factor: 0.95, // > sw1_flop_factor (0.875)
            ..SubCubicRooflineParams::default()
        },
        ..cfg
    })
    .is_err());
}
