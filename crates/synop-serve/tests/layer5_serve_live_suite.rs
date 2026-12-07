//! Layer 5 (`synop-serve`) Live CPU + RTX 6000 Ada GPU E2E Verification Suite (Classes `161`–`169`).
//!
//! Zero stubs, zero mocks, zero external crates — verifies real tensor execution across
//! Layer 0 (`Philox4x32`, `BitPackedWord`, `HalEventToken`), Layer 1 (`ComputeContext`,
//! `DenseTensor`, `quant_matmul`), Layer 2 (`CsrMatrix::spmm`), Layer 3 (`Linear`,
//! `ProbeSessionStream`), Layer 4 (`BoundModelRuntime`, `AdapterBank`, `ModelStateSlot`,
//! `ModalityHash`), and Layer 5 (`synop-serve` `161`–`169`).

use std::sync::Arc;
use std::time::Duration;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{BitPackedWord, PhiloxKey, QuantScheme, ScalarDType};
use synop_hal::{CudaDevice, HalEventToken};
use synop_inspect::{ActiveProbeSignature, ActiveSessionRegistry, ProbeWeavePlan};
use synop_model::{
    AdapterBank, AdapterId, AdapterKind, AdapterLayerWeights, AdapterSlot, AdapterWeightSpec,
    BoundModelRuntime, ModalityHash, ModelConfig, ModelExecutor, ModelGraphBuilder,
    ModelStateContainer, ModelStateSlot, NetRole, ParamTransform, ParamTransformOp,
    SpikingStateSlot, SsmRecurrentState, StateSlotId, WeightBufferBinder, WeightSourceRegistry,
};
use synop_nn::Linear;
use synop_serve::*;
use synop_tensor::CsrMatrix;

fn pick_gpu_ctx() -> Arc<ComputeContext> {
    let idx: u32 = std::env::var("SYNOP_SAFE_GPU_ID")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if let Ok(dev) = CudaDevice::open_device(idx) {
        if let Ok(ctx) = ComputeContext::cuda(dev, 1024 * 1024) {
            return ctx;
        }
    }
    ComputeContext::cpu(2).unwrap()
}

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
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

fn make_linear(ctx: &ComputeContext, in_f: usize, out_f: usize, seed: u64) -> Arc<Linear> {
    let w = DenseTensor::from_f32_slice(
        ctx,
        &[out_f as i64, in_f as i64],
        &det_vec(in_f * out_f, seed, 0.35),
    )
    .unwrap();
    let b = DenseTensor::from_f32_slice(ctx, &[out_f as i64], &det_vec(out_f, seed + 1, 0.1))
        .unwrap();
    Arc::new(Linear {
        weight: w,
        bias: Some(b),
        in_features: in_f,
        out_features: out_f,
    })
}

fn make_base_config(vocab: u32, hidden: u32) -> ModelConfig {
    ModelConfig::simple_decoder(vocab, hidden, 2, 2)
}

#[test]
fn test_161_162_scheduler_paged_kv_lease_guard_swap_rewind_and_seq_layer_ready_gpu() {
    let ctx = pick_gpu_ctx();

    let mut planner = TokenBudgetPlanner::default();
    planner.step_token_budget = 12;
    planner.max_prefill_chunk_tokens = 8;
    planner.kv_page_size = 4;
    planner.validate().unwrap();

    let wake = Arc::new(AsyncWakeHandle::new());
    let queue = EngineCoreQueue::new(32, 8, Arc::clone(&wake)).unwrap();
    let sched = ContinuousBatchScheduler::new(planner, Arc::clone(&queue)).unwrap();

    let qdesc = KvBlockQuantDesc::dense_f32(4, 2, 8, 2).unwrap();
    let pool = PagedKvPool::new(ctx.device().handle(), qdesc, 16).unwrap();
    let kv_mgr = KvCacheManager::new(ctx.device().handle(), qdesc, Arc::clone(&pool)).unwrap();

    // Prewarm reserve pages and test OOM priority-48 reclaim.
    assert_eq!(kv_mgr.prewarm_reserve_pages(4).unwrap(), 4);
    let reclaimed = kv_mgr.try_reclaim_oom_bytes(qdesc.block_bytes * 2);
    assert_eq!(reclaimed, qdesc.block_bytes * 2);

    // Submit a local prefill request (10 prompt tokens -> chunked 8 + 2).
    let (r1, s1) = queue.alloc_request_and_seq_id();
    queue
        .submit(AdmissionRequest {
            req_id: r1,
            seq_id: s1,
            tenant_id: 1,
            priority: 10,
            prompt_tokens: Arc::from(vec![10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19]),
            max_new_tokens: 4,
            adapter_slot_id: None,
            mm_hash: ModalityHash::NONE,
            disagg_peer_id: None,
            total_kv_layers: 2,
            arrival_ns: ContinuousBatchScheduler::now_ns(),
            requires_hybrid_state: false,
            has_guided_grammar: false,
        })
        .unwrap();

    // Submit a disaggregated WaitingRemoteKv request (peer 7, 2 layers).
    let (r2, s2) = queue.alloc_request_and_seq_id();
    queue
        .submit(AdmissionRequest {
            req_id: r2,
            seq_id: s2,
            tenant_id: 2,
            priority: 20,
            prompt_tokens: Arc::from(vec![1u32, 2, 3, 4]),
            max_new_tokens: 2,
            adapter_slot_id: None,
            mm_hash: ModalityHash::NONE,
            disagg_peer_id: Some(7),
            total_kv_layers: 2,
            arrival_ns: ContinuousBatchScheduler::now_ns(),
            requires_hybrid_state: false,
            has_guided_grammar: false,
        })
        .unwrap();

    let p1 = sched.plan_next_step(kv_mgr.free_pages(), 16, 16).unwrap();
    assert_eq!(p1.prefill_chunks.len(), 1);
    assert_eq!(p1.prefill_chunks[0].chunk_len, 8);
    assert_eq!(sched.sequence_phase(s2), Some(SeqExecPhase::WaitingRemoteKv));

    // Deliver 64B SeqLayerReady for layers 0 & 1 -> s2 transitions to Decoding!
    let fence = HalEventToken {
        device: ctx.device().handle(),
        stream_id: synop_hal::StreamId(0),
        pool_slot: 1,
        timeline_value: 99,
    };
    let slr0 = SeqLayerReady::new(r2, s2, 0, 2, fence, Some(7), 1, SeqLayerReady::FLAG_REMOTE_RDMA).unwrap();
    assert!(!slr0.deliver_to(&sched).unwrap());
    let slr1 = SeqLayerReady::new(r2, s2, 1, 2, fence, Some(7), 1, SeqLayerReady::FLAG_REMOTE_RDMA).unwrap();
    assert!(slr1.is_final_layer());
    assert!(slr1.deliver_to(&sched).unwrap());
    assert_eq!(sched.sequence_phase(s2), Some(SeqExecPhase::Decoding));

    // Real GPU K/V page write + PageLeaseGuard blocking swap-out + deferred rewind!
    kv_mgr.allocate_sequence(r1, s1, 3).unwrap();
    kv_mgr.set_sequence_token_len(s1, 10).unwrap();
    let k_data = det_vec(4 * 2 * 8, 501, 1.0);
    let v_data = det_vec(4 * 2 * 8, 502, 1.0);
    let kt = DenseTensor::from_f32_slice(&ctx, &[4, 2, 8], &k_data).unwrap();
    let vt = DenseTensor::from_f32_slice(&ctx, &[4, 2, 8], &v_data).unwrap();
    kv_mgr.write_page_tensors(s1, 0, kt, vt).unwrap();

    let lease = kv_mgr
        .acquire_page_lease(s1, PageLeaseKind::DmaRead, 2..3, Some(7))
        .unwrap();
    assert_eq!(kv_mgr.pinned_pages(), 1);
    // Swap-out MUST fail while PageLeaseGuard is active!
    assert!(matches!(
        kv_mgr.swap_out_sequence(&ctx, s1),
        Err(ServeError::PagePinnedByDma { .. })
    ));
    // Rewind truncating page 2 while pinned -> deferred_pinned_pages == 1, 0 UAF!
    let rec = kv_mgr.rewind_sequence_pages(s1, 8).unwrap();
    assert_eq!(rec.deferred_pinned_pages, 1);
    assert_eq!(rec.reclaimed_immediately_pages, 0);
    let free_before_drop = pool.free_blocks();
    drop(lease); // Auto-reclaims deferred pinned page!
    assert_eq!(pool.free_blocks(), free_before_drop + 1);

    // Now swap-out and swap-in succeed bit-exactly on GPU!
    assert_eq!(kv_mgr.swap_out_sequence(&ctx, s1).unwrap(), 2);
    assert_eq!(kv_mgr.swap_in_sequence(&ctx, s1, &[4, 2, 8]).unwrap(), 2);
    let (k_back, v_back) = kv_mgr.read_page_tensors(s1, 0).unwrap().unwrap();
    assert_eq!(max_abs_diff(&k_back.to_f32_vec(&ctx).unwrap(), &k_data), 0.0);
    assert_eq!(max_abs_diff(&v_back.to_f32_vec(&ctx).unwrap(), &v_data), 0.0);

    kv_mgr.free_sequence(s1).unwrap();
    ctx.allocator().empty_cache();
    println!("[Class 161+162 Sched & PagedKV GPU] ChunkedPrefill + 64B SeqLayerReady + PageLeaseGuard + DeferredRewind + SwapIn/Out BIT-EXACT OK");
}

#[test]
fn test_163_prefix_radix_4tuple_isolation_cow_fork_and_oom_prio8_first() {
    let ctx = pick_gpu_ctx();
    let qdesc = KvBlockQuantDesc::dense_f32(4, 2, 8, 2).unwrap();
    let pool = PagedKvPool::new(ctx.device().handle(), qdesc, 16).unwrap();
    let kv_mgr = KvCacheManager::new(ctx.device().handle(), qdesc, Arc::clone(&pool)).unwrap();
    let radix = PrefixRadixCache::new(ctx.device().handle(), Arc::clone(&pool), &qdesc, 8).unwrap();

    let prompt = [100u32, 101, 102, 103, 104, 105, 106, 107];
    let r1 = RequestId::new(1).unwrap();
    let s1 = SeqId::new(1).unwrap();
    kv_mgr.allocate_sequence(r1, s1, 2).unwrap();
    let leases = kv_mgr.clone_sequence_leases(s1).unwrap();

    let img_a = ModalityHash::from_payload_bytes(
        synop_model::ModalityKind::VisionPatchVideo,
        1,
        &[1, 3, 2, 2],
        synop_dtype::StorageFormat::Dense(ScalarDType::F32),
        b"image_A_pixels",
    );
    let img_b = ModalityHash::from_payload_bytes(
        synop_model::ModalityKind::VisionPatchVideo,
        1,
        &[1, 3, 2, 2],
        synop_dtype::StorageFormat::Dense(ScalarDType::F32),
        b"image_B_pixels",
    );
    let aid_1 = AdapterId::new(1).unwrap().as_overlay_tag();
    let aid_2 = AdapterId::new(2).unwrap().as_overlay_tag();

    // Insert under (prompt, adapter=1, img_a)
    let leaf = radix
        .insert_committed_prefix(&prompt, aid_1, img_a, &leases)
        .unwrap();
    assert!(leaf > 0);
    drop(leases);
    kv_mgr.free_sequence(s1).unwrap();

    // Same tokens + SAME adapter + SAME ModalityHash -> 100% HIT (8 tokens, 2 pages CoW)!
    let hit = radix
        .match_prefix_and_fork(&prompt, aid_1, img_a, true)
        .unwrap();
    assert_eq!(hit.matched_tokens, 8);
    assert_eq!(hit.matched_pages, 2);

    // Different LoRA adapter -> 0 HIT (zero cross-LoRA poisoning!)
    let miss_lora = radix
        .match_prefix_and_fork(&prompt, aid_2, img_a, false)
        .unwrap();
    assert_eq!(miss_lora.matched_pages, 0);

    // Different 32B ModalityHash -> 0 HIT (zero cross-image poisoning!)
    let miss_mm = radix
        .match_prefix_and_fork(&prompt, aid_1, img_b, false)
        .unwrap();
    assert_eq!(miss_mm.matched_pages, 0);

    // While RadixEvictionGuard is held -> OOM prio-8 evicts 0 pages!
    assert_eq!(radix.try_reclaim_oom_bytes(qdesc.block_bytes * 4), 0);

    // Release sequence ref + eviction guard -> OOM prio-8 reclaims both pages cleanly!
    radix.release_sequence_prefix_refs(hit.matched_node_id);
    drop(hit.shared_leases);
    drop(hit.eviction_guard);
    let freed_bytes = radix.try_reclaim_oom_bytes(qdesc.block_bytes * 4);
    assert_eq!(freed_bytes, qdesc.block_bytes * 2);
    let m = radix.metrics_snapshot();
    assert_eq!(m.evicted_pages_total, 2);
    assert_eq!(m.oom_reclaimed_bytes_total, qdesc.block_bytes * 2);
    ctx.allocator().empty_cache();
    println!("[Class 163 PrefixRadixCache] 4-Tuple Isolation (LoRA + 32B ModalityHash) + EvictionGuard + OOM Prio-8 Reclaim OK");
}

#[test]
fn test_164_paged_state_pool_cow_rollback_and_online_gnn_recsys_gpu() {
    let ctx = pick_gpu_ctx();

    // 1. PagedStatePool wrapping L4 157::ModelStateSlot (SsmRecurrent & Spiking)
    let state_pool = PagedStatePool::new(ctx.device().handle(), 8).unwrap();
    let seq_table = OnlineSequenceStateTable::new(Arc::clone(&state_pool));

    let ssm_h0 = DenseTensor::from_f32_slice(&ctx, &[1, 4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let mut ssm0 = SsmRecurrentState::new(ssm_h0, None).unwrap();
    ssm0.step_index = 10;
    let ssm_slot = ModelStateSlot::SsmRecurrent(ssm0);
    let hybrid_0 =
        HybridSequenceState::from_model_state_slot(&ssm_slot, 0, StateSlotId::new(1).unwrap())
            .unwrap();

    let s1 = SeqId::new(10).unwrap();
    let r1 = RequestId::new(10).unwrap();
    let handle = state_pool.allocate_slot(s1, hybrid_0).unwrap();
    seq_table
        .register_sequence(r1, s1, Some(handle), None, None)
        .unwrap();

    // O(1) CoW snapshot -> mutate -> rollback restores exact pos=10 and tensor!
    let snap = seq_table
        .snapshot_sequence(s1, StateSnapshotToken::REASON_SPECULATIVE_PRE_VERIFY)
        .unwrap()
        .unwrap();
    let ssm_h1 = DenseTensor::from_f32_slice(&ctx, &[1, 4], &[9.0, 9.0, 9.0, 9.0]).unwrap();
    let mut ssm1 = SsmRecurrentState::new(ssm_h1, None).unwrap();
    ssm1.step_index = 14;
    let hybrid_1 = HybridSequenceState::from_model_state_slot(
        &ModelStateSlot::SsmRecurrent(ssm1),
        0,
        StateSlotId::new(1).unwrap(),
    )
    .unwrap();
    state_pool.update_slot(handle, hybrid_1).unwrap();
    assert_eq!(state_pool.get_state(handle).unwrap().seq_pos(), 14);

    seq_table.rollback_sequence(s1, snap).unwrap();
    let restored = state_pool.get_state(handle).unwrap();
    assert_eq!(restored.seq_pos(), 10);

    // Beam fork from snapshot (0B HBM copy) + Spiking slot verify
    let child_s = SeqId::new(11).unwrap();
    let child_h = state_pool.fork_slot_from_snapshot(snap, child_s).unwrap();
    assert_eq!(state_pool.get_state(child_h).unwrap().seq_pos(), 10);
    let spk_v = DenseTensor::from_f32_slice(&ctx, &[1, 4], &[0.5, 0.2, 0.8, 0.1]).unwrap();
    let spk_slot = ModelStateSlot::Spiking(SpikingStateSlot::new(spk_v, None).unwrap());
    let _spk_h = HybridSequenceState::from_model_state_slot(&spk_slot, 0, StateSlotId::new(2).unwrap()).unwrap();

    // 2. OnlineSubgraphRecSysHook: real GPU L2 CsrMatrix::spmm + L4 BoundModelRuntime (with LoRA!)
    let cfg = make_base_config(8, 4);
    let lin = make_linear(&ctx, 4, 8, 6401);
    let inst = Arc::new(
        ModelGraphBuilder::new(cfg, ctx.device().handle())
            .unwrap()
            .add_unary_subnet(NetRole::BACKBONE, lin.clone())
            .unwrap()
            .build()
            .unwrap(),
    );
    let wid = inst.unified_paths().id_of("backbone::weight").unwrap();
    let wb = Arc::new(
        WeightBufferBinder::new(Arc::clone(inst.registry()))
            .with_full_coverage(false)
            .bind_batch_tensors(&[(wid, lin.weight.clone())], Vec::new(), 1)
            .unwrap(),
    );
    let ab = Arc::new(AdapterBank::new(Arc::clone(inst.registry()), wb, None, 4).unwrap());
    let aid = AdapterId::new(3).unwrap();
    let la = DenseTensor::from_f32_slice(&ctx, &[2, 4], &det_vec(8, 6402, 0.4)).unwrap();
    let lb = DenseTensor::from_f32_slice(&ctx, &[8, 2], &det_vec(16, 6403, 0.4)).unwrap();
    ab.register_adapter(
        AdapterSlot::new(
            aid,
            "gnn-lora",
            AdapterKind::LoRa,
            NetRole::BACKBONE,
            vec![AdapterLayerWeights::new_lora(
                AdapterWeightSpec::lora(wid, 2, 4, 8, 4.0, ScalarDType::F32),
                la,
                lb,
            )
            .unwrap()],
        )
        .unwrap(),
    )
    .unwrap();
    let runtime = BoundModelRuntime::new(inst, ab).unwrap();

    let csr = CsrMatrix::from_parts(
        3,
        3,
        vec![0, 2, 3, 5],
        vec![0, 1, 1, 0, 2],
        vec![0.5, 0.5, 1.0, 0.5, 0.5],
        ctx.device().handle(),
    );
    let feats = DenseTensor::from_f32_slice(&ctx, &[3, 4], &det_vec(12, 6404, 1.0)).unwrap();
    let hook = OnlineSubgraphRecSysHook::new(ctx.device().handle());
    let y_base = hook
        .serve_online_subgraph(&ctx, &csr, &feats, &runtime, NetRole::BACKBONE, None)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let y_lora = hook
        .serve_online_subgraph(&ctx, &csr, &feats, &runtime, NetRole::BACKBONE, Some(aid))
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let gnn_delta = max_abs_diff(&y_base, &y_lora);
    assert!(gnn_delta > 0.05);

    // RecSys ragged embedding bag projection
    let emb = DenseTensor::from_f32_slice(&ctx, &[6, 4], &det_vec(24, 6405, 0.5)).unwrap();
    let rec_y = hook
        .serve_ragged_embedding_bags(&ctx, &emb, &[0, 2, 5, 1, 3], &[0, 3], &runtime, NetRole::BACKBONE, Some(aid))
        .unwrap();
    assert_eq!(&rec_y.dims()[..2], &[2, 8]);

    ctx.allocator().empty_cache();
    println!("[Class 164 PagedStatePool + OnlineGNN/RecSys GPU] CoW Rollback/Fork + L2 CsrMatrix::spmm + L4 LoRA delta={gnn_delta:.4} OK");
}

#[test]
fn test_165_stateless_philox_sampler_bitpacked_grammar_and_utf8_detokenizer() {
    let sampler = StatelessTokenSampler::new(PhiloxKey::from_u64(42, 7), LogitProcessorChain::new());
    let params = SamplingParams::stochastic(1234, 0.8, 4, 0.9, 8);
    let stop = StopCriteriaEvaluator::new(&[0], 8, 1);

    // 1. Batch-invariant Philox reproducibility
    let seq = SeqId::new(77).unwrap();
    let base_logits = vec![0.1, 1.2, 2.5, 2.3, 0.4, -1.0, 1.8, 0.9];
    let mut l1 = base_logits.clone();
    let mut l2 = base_logits.clone();
    let o1 = sampler.sample_host_step(seq, 5, 0, 0.0, &[], &params, None, &stop, &mut l1).unwrap();
    let o2 = sampler.sample_host_step(seq, 5, 0, 0.0, &[], &params, None, &stop, &mut l2).unwrap();
    assert_eq!(o1, o2);

    // 2. 1-bit BitPackedWord GrammarBitmaskFsm (only token 3 allowed in state 0 -> transitions to accept state 1!)
    let mut mask_s0 = BitPackedWord::ZERO;
    mask_s0 = mask_s0.with_bit(3, true).unwrap();
    let mut mask_s1 = BitPackedWord::ZERO;
    mask_s1 = mask_s1.with_bit(0, true).unwrap();
    let acc_bits = BitPackedWord::ZERO.with_bit(1, true).unwrap();
    let fsm = GrammarBitmaskFsm::new(
        8,
        2,
        0,
        vec![acc_bits].into_boxed_slice(),
        vec![mask_s0, mask_s1].into_boxed_slice(),
        vec![0, 1, 2].into_boxed_slice(),
        vec![(3, 1), (0, 1)].into_boxed_slice(),
    )
    .unwrap();
    let mut stop_g = StopCriteriaEvaluator::new(&[0], 8, 1);
    stop_g.stop_on_grammar_accept = true;
    let mut l3 = base_logits;
    let og = sampler
        .sample_host_step(seq, 0, 0, 0.0, &[], &params, Some((&fsm, 0)), &stop_g, &mut l3)
        .unwrap();
    assert_eq!(og.token_id, 3);
    assert_eq!(og.next_grammar_state, 1);
    assert_eq!(og.stop_reason(), StopReason::GrammarAcceptedAndClosed);

    // 3. Pure-Rust incremental multi-byte UTF-8 / emoji detokenizer (4-byte rocket emoji U+1F680 split across 2 tokens!)
    let rocket = "🚀".as_bytes(); // [0xF0, 0x9F, 0x9A, 0x80]
    let detok = ByteVocabDetokenizer::new(
        vec![
            b"<eos>".to_vec(),
            b"Hi ".to_vec(),
            rocket[0..2].to_vec(),
            rocket[2..4].to_vec(),
        ],
        vec![0],
    );
    let mut pending = Vec::new();
    let mut text = String::new();
    detok.decode_delta(&[], 1, &mut pending, &mut text).unwrap();
    assert_eq!(text, "Hi ");
    detok.decode_delta(&[1], 2, &mut pending, &mut text).unwrap();
    assert_eq!(text, "Hi "); // Incomplete UTF-8 safely buffered!
    assert_eq!(pending.len(), 2);
    detok.decode_delta(&[1, 2], 3, &mut pending, &mut text).unwrap();
    assert_eq!(text, "Hi 🚀");
    assert!(pending.is_empty());
    println!("[Class 165 Decode] Stateless Philox4x32 + 1-Bit BitPackedWord GrammarFSM + Split UTF-8 Emoji Detokenizer OK");
}

#[test]
fn test_166_168_disagg_kv_transfer_peer_abort_and_telemetry_inspect_bridge_gpu() {
    let ctx = pick_gpu_ctx();

    let qdesc = KvBlockQuantDesc::dense_f32(4, 2, 4, 2).unwrap();
    let src_pool = PagedKvPool::new(ctx.device().handle(), qdesc, 16).unwrap();
    let dst_pool = PagedKvPool::new(ctx.device().handle(), qdesc, 16).unwrap();
    let src_kv = KvCacheManager::new(ctx.device().handle(), qdesc, Arc::clone(&src_pool)).unwrap();
    let dst_kv = KvCacheManager::new(ctx.device().handle(), qdesc, Arc::clone(&dst_pool)).unwrap();

    let wake = Arc::new(AsyncWakeHandle::new());
    let queue = EngineCoreQueue::new(32, 8, Arc::clone(&wake)).unwrap();
    let sched = ContinuousBatchScheduler::new(TokenBudgetPlanner::default(), Arc::clone(&queue)).unwrap();

    // LiveTelemetrySidecar wired to Layer 3b ActiveSessionRegistry / ProbeSessionStream!
    let mut tcfg = TelemetryConfig::default_with_key(PhiloxKey::from_u64(9, 1));
    tcfg.sampling_rate_ppm = 1_000_000; // 100% sample for test determinism
    let tel = LiveTelemetrySidecar::new(tcfg).unwrap();
    let inspect_reg = ActiveSessionRegistry::new();
    let inspect_session = inspect_reg
        .attach_global(ProbeWeavePlan::new(ActiveProbeSignature::HW_TELEMETRY, vec![]), 64, 65536)
        .unwrap();
    tel.attach_inspect_stream(Arc::clone(inspect_session.stream()), 0xBEEF);

    let backend = InProcessKvTransferBackend::new(Arc::clone(&src_pool), KvTransportKind::NvlinkIpcP2p);
    backend.register_peer_pool(10, Arc::clone(&dst_pool));
    let dcfg = DisaggConfig::new(DisaggRole::Hybrid, 1, [0xA5; 32]).unwrap();
    let port = DisaggregatedKvTransferPort::new(
        dcfg,
        Arc::clone(&src_kv),
        Arc::clone(&sched),
        backend,
        Some(Arc::clone(&tel)),
    )
    .unwrap();
    port.cache_peer_grant(VerifiedRemoteSlabGrant {
        peer_id: 10,
        peer_role: DisaggRole::Decode,
        transport: KvTransportKind::NvlinkIpcP2p,
        remote_page_bytes: qdesc.block_bytes,
        remote_total_pages: 16,
        peer_device_handle: ctx.device().handle(),
        cached_at_ns: monotonic_now_ns(),
        comm_epoch: 1,
    })
    .unwrap();

    // Populate real GPU K/V tensors on Prefill side and transfer 3 contiguous pages -> 1 CoalescedPageRun!
    let (r1, s1) = queue.alloc_request_and_seq_id();
    src_kv.allocate_sequence(r1, s1, 3).unwrap();
    dst_kv.allocate_sequence(r1, s1, 3).unwrap();
    let k0 = det_vec(4 * 2 * 4, 701, 1.0);
    let v0 = det_vec(4 * 2 * 4, 702, 1.0);
    src_kv
        .write_page_tensors(
            s1,
            0,
            DenseTensor::from_f32_slice(&ctx, &[4, 2, 4], &k0).unwrap(),
            DenseTensor::from_f32_slice(&ctx, &[4, 2, 4], &v0).unwrap(),
        )
        .unwrap();

    let src_ids = src_kv.sequence_page_ids(s1).unwrap();
    let dst_ids = dst_kv.sequence_page_ids(s1).unwrap();
    let runs = DisaggregatedKvTransferPort::coalesce_page_runs(&src_ids, &dst_ids, qdesc.block_bytes).unwrap();
    assert_eq!(runs.len(), 1); // 3 contiguous pages merged into 1 single SG-WR span!

    let (_wr, _fence) = port
        .transfer_kv_layer_async(&KvLayerTransferRequest {
            req_id: r1,
            seq_id: s1,
            peer_id: 10,
            layer_start: 0,
            layer_end: 2,
            total_layers: 2,
            src_pages: src_ids,
            dst_pages: dst_ids,
            page_bytes: qdesc.block_bytes,
            deadline_ns: monotonic_now_ns() + 5_000_000_000,
        })
        .unwrap();
    assert_eq!(src_kv.pinned_pages(), 3);

    let mut ready_out = Vec::new();
    assert_eq!(
        port.poll_cq_and_notify_ready(Duration::from_millis(10), 1, &mut ready_out)
            .unwrap(),
        WaitOutcome::Signaled
    );
    assert_eq!(ready_out.len(), 2);
    assert_eq!(src_kv.pinned_pages(), 0); // Out-of-lock PageLeaseGuard dropped!

    // Verify Decode GPU pool received bit-exact K/V tensors!
    let (dk, dv) = dst_kv.read_page_tensors(s1, 0).unwrap().unwrap();
    assert_eq!(max_abs_diff(&dk.to_f32_vec(&ctx).unwrap(), &k0), 0.0);
    assert_eq!(max_abs_diff(&dv.to_f32_vec(&ctx).unwrap(), &v0), 0.0);

    // Drain telemetry ring -> verify Layer 3b synop-inspect ProbeSessionStream received records!
    let mut scratch = Vec::new();
    let drained = tel.drain_once_on_inspect_partition(&mut scratch);
    assert_eq!(drained, 2);
    assert_eq!(inspect_session.stream().published_count(), 2);
    let _ = tel.detach_inspect_stream();

    // Peer abort isolation
    let rep = port.handle_peer_abort(10).unwrap();
    assert_eq!(rep.peer_id, 10);
    assert_eq!(tel.snapshot().dkv_peer_aborts_total, 1);
    ctx.allocator().empty_cache();
    println!("[Class 166+168 DisaggKV + Telemetry->L3b Inspect GPU] 3-Page Coalesced Transfer BIT-EXACT + 0 Pin Leak + L3b Inspect Bridge OK");
}

#[test]
fn test_167_speculative_dual_rollback_and_heterogeneous_multilora_sgmv_over_q8_gpu() {
    let ctx = pick_gpu_ctx();

    // Build quantized Target (`BlockQuantized(GgufQ8_0)`, K=32 aligned) + Draft model on GPU!
    let cfg = make_base_config(8, 32);
    let target_lin_dense = make_linear(&ctx, 32, 8, 7100);
    let target_lin = Arc::new(
        target_lin_dense
            .quantize_block(&ctx, QuantScheme::GgufQ8_0)
            .unwrap(),
    );
    let q_base_w = target_lin.weight.clone();
    let draft_lin = make_linear(&ctx, 32, 8, 7105); // Deliberately different weights so rejections occur!
    let inst = Arc::new(
        ModelGraphBuilder::new(cfg, ctx.device().handle())
            .unwrap()
            .add_unary_subnet(NetRole::BACKBONE, target_lin.clone())
            .unwrap()
            .add_unary_subnet(NetRole::DRAFT, draft_lin.clone())
            .unwrap()
            .build()
            .unwrap(),
    );
    let wid = inst.unified_paths().id_of("backbone::weight").unwrap();

    let wb = Arc::new(
        WeightBufferBinder::new(Arc::clone(inst.registry()))
            .with_full_coverage(false)
            .bind_batch_tensors(&[(wid, q_base_w.clone())], Vec::new(), 1)
            .unwrap(),
    );
    let ab = Arc::new(AdapterBank::new(Arc::clone(inst.registry()), wb, None, 8).unwrap());
    let aid_r2 = AdapterId::new(1).unwrap();
    let aid_r4 = AdapterId::new(2).unwrap();
    ab.register_adapter(
        AdapterSlot::new(
            aid_r2,
            "tenant-r2",
            AdapterKind::LoRa,
            NetRole::BACKBONE,
            vec![AdapterLayerWeights::new_lora(
                AdapterWeightSpec::lora(wid, 2, 32, 8, 4.0, ScalarDType::F32),
                DenseTensor::from_f32_slice(&ctx, &[2, 32], &det_vec(64, 7110, 0.5)).unwrap(),
                DenseTensor::from_f32_slice(&ctx, &[8, 2], &det_vec(16, 7111, 0.5)).unwrap(),
            )
            .unwrap()],
        )
        .unwrap(),
    )
    .unwrap();
    ab.register_adapter(
        AdapterSlot::new(
            aid_r4,
            "tenant-r4",
            AdapterKind::LoRa,
            NetRole::BACKBONE,
            vec![AdapterLayerWeights::new_lora(
                AdapterWeightSpec::lora(wid, 4, 32, 8, 8.0, ScalarDType::F32),
                DenseTensor::from_f32_slice(&ctx, &[4, 32], &det_vec(128, 7112, 0.5)).unwrap(),
                DenseTensor::from_f32_slice(&ctx, &[8, 4], &det_vec(32, 7113, 0.5)).unwrap(),
            )
            .unwrap()],
        )
        .unwrap(),
    )
    .unwrap();

    // 1. Heterogeneous MultiLoRA SGMV (r=2 + BaseOnly + r=4) over frozen Q8_0 base weight on GPU!
    let dispatcher = MultiLoraBatchDispatcher::new(Arc::clone(&ab), ctx.device().handle(), 8, None).unwrap();
    let desc = dispatcher
        .build_batch_descriptor(&[(Some(aid_r2), 2), (None, 2), (Some(aid_r4), 2)], wid)
        .unwrap();
    assert_eq!(desc.num_segments, 3);
    assert_eq!(desc.active_adapter_segments, 2);
    assert_eq!(desc.max_rank, 4);
    assert!(desc.segments_meta[1].is_base_only_skip());

    let x_batch = DenseTensor::from_f32_slice(&ctx, &[6, 32], &det_vec(192, 7120, 1.0)).unwrap();
    let y_sgmv = dispatcher
        .dispatch_fused_base_and_sgmv(&ctx, &x_batch, &q_base_w, &desc)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let y_base_only = synop_compute::quant_matmul(&ctx, &x_batch, &q_base_w)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    // BaseOnly middle segment [2..4] MUST match base GEMM bit-for-bit, while r=2 & r=4 diverge!
    assert_eq!(max_abs_diff(&y_sgmv[16..32], &y_base_only[16..32]), 0.0);
    assert!(max_abs_diff(&y_sgmv[0..16], &y_base_only[0..16]) > 0.05);
    assert!(max_abs_diff(&y_sgmv[32..48], &y_base_only[32..48]) > 0.05);

    // 2. SpeculativeDecodeCoordinator with dual KV + SSM CoW rollback!
    let runtime = Arc::new(BoundModelRuntime::new(inst, ab).unwrap());
    let qdesc = KvBlockQuantDesc::dense_f32(4, 2, 4, 2).unwrap();
    let pool = PagedKvPool::new(ctx.device().handle(), qdesc, 16).unwrap();
    let kv_mgr = KvCacheManager::new(ctx.device().handle(), qdesc, pool).unwrap();
    let state_pool = PagedStatePool::new(ctx.device().handle(), 8).unwrap();
    let sampler = Arc::new(StatelessTokenSampler::new(
        PhiloxKey::from_u64(99, 1),
        LogitProcessorChain::new(),
    ));
    let spec = SpeculativeDecodeCoordinator::new(
        SpecDraftStrategy::DraftModel {
            draft_role: NetRole::DRAFT,
            max_draft_tokens: 3,
        },
        NetRole::BACKBONE,
        runtime,
        Arc::clone(&kv_mgr),
        Some(Arc::clone(&state_pool)),
        sampler,
        None,
        8,
    )
    .unwrap();

    let r1 = RequestId::new(1).unwrap();
    let s1 = SeqId::new(1).unwrap();
    kv_mgr.allocate_sequence(r1, s1, 3).unwrap();
    kv_mgr.set_sequence_token_len(s1, 11).unwrap();
    let h0 = state_pool
        .allocate_slot(
            s1,
            HybridSequenceState::from_model_state_slot(
                &ModelStateSlot::SsmRecurrent(
                    SsmRecurrentState::new(DenseTensor::from_f32_slice(&ctx, &[1, 4], &[1.0; 4]).unwrap(), None).unwrap(),
                ),
                0,
                StateSlotId::new(1).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    let snap = state_pool
        .create_cow_snapshot(h0, StateSnapshotToken::REASON_SPECULATIVE_PRE_VERIFY)
        .unwrap();
    let cand = spec
        .propose_draft_chain(
            &ctx,
            r1,
            s1,
            &DenseTensor::from_f32_slice(&ctx, &[1, 32], &det_vec(32, 7130, 1.0)).unwrap(),
            8,
            Some(snap),
            None,
        )
        .unwrap();
    assert_eq!(cand.token_ids.len(), 3);
    let target_in = DenseTensor::from_f32_slice(&ctx, &[4, 32], &det_vec(128, 7131, 1.0)).unwrap();
    let out = spec
        .verify_and_commit_candidate(
            &ctx,
            &cand,
            &target_in,
            0,
            0,
            &SamplingParams::stochastic(77, 1.0, 0, 1.0, 8),
            &StopCriteriaEvaluator::new(&[], 8, 1),
            None,
        )
        .unwrap();
    assert!(out.total_committed_tokens() >= 1);
    assert!(out.kv_rewind_receipt.committed_token_len <= 11);
    ctx.allocator().empty_cache();
    println!(
        "[Class 167 Speculative + MultiLoRA Q8_0 SGMV GPU] BaseOnly diff=0.0 | Spec accepted={}/{} bonus={:?} rollback={}",
        out.accepted_count, out.proposed_count, out.bonus_token, out.state_rolled_back
    );
}

#[test]
fn test_169_serving_engine_e2e_multitenant_hotswap_rollback_and_l4_spis_gpu() {
    let ctx = pick_gpu_ctx();

    // 1. Verify new Layer 4 open SPIs: ParamTransformOp + WeightSourceRegistry + BoundModelRuntime
    struct GainTransform(f32);
    impl ParamTransformOp for GainTransform {
        fn transform_name(&self) -> &'static str {
            "custom.gain"
        }
        fn apply(&self, ctx: &ComputeContext, w: &DenseTensor) -> synop_model::ModelResult<DenseTensor> {
            let s = DenseTensor::from_f32_slice(ctx, &[1, 1], &[self.0])?;
            Ok(synop_compute::binary_broadcast(ctx, w, &s, synop_compute::BinaryBroadcastOp::Mul)?)
        }
    }
    let ws_reg = WeightSourceRegistry::with_builtins();
    let fmts = ws_reg.registered_formats();
    assert!(fmts.contains(&"safetensors".to_owned()) && fmts.contains(&"gguf_v3".to_owned()));

    let cfg = make_base_config(8, 8);
    let lin = make_linear(&ctx, 8, 8, 8001);
    let inst = Arc::new(
        ModelGraphBuilder::new(cfg, ctx.device().handle())
            .unwrap()
            .add_unary_subnet(NetRole::BACKBONE, lin.clone())
            .unwrap()
            .build()
            .unwrap(),
    );
    let wid = inst.unified_paths().id_of("backbone::weight").unwrap();
    let wb_v1 = Arc::new(
        WeightBufferBinder::new(Arc::clone(inst.registry()))
            .with_full_coverage(false)
            .bind_batch_tensors(&[(wid, lin.weight.clone())], Vec::new(), 1)
            .unwrap(),
    );
    let wb_v2_w = DenseTensor::from_f32_slice(&ctx, &[8, 8], &det_vec(64, 8099, 0.9)).unwrap();
    let wb_v2 = Arc::new(
        WeightBufferBinder::new(Arc::clone(inst.registry()))
            .with_full_coverage(false)
            .bind_batch_tensors(&[(wid, wb_v2_w)], Vec::new(), 2)
            .unwrap(),
    );
    let ab = Arc::new(AdapterBank::new(Arc::clone(inst.registry()), Arc::clone(&wb_v1), None, 8).unwrap());
    ab.attach_transform(wid, ParamTransform::Custom(Arc::new(GainTransform(1.25))))
        .unwrap();

    let aid_t1 = AdapterId::new(1).unwrap();
    ab.register_adapter(
        AdapterSlot::new(
            aid_t1,
            "t1-lora",
            AdapterKind::LoRa,
            NetRole::BACKBONE,
            vec![AdapterLayerWeights::new_lora(
                AdapterWeightSpec::lora(wid, 2, 8, 8, 4.0, ScalarDType::F32),
                DenseTensor::from_f32_slice(&ctx, &[2, 8], &det_vec(16, 8010, 0.5)).unwrap(),
                DenseTensor::from_f32_slice(&ctx, &[8, 2], &det_vec(16, 8011, 0.5)).unwrap(),
            )
            .unwrap()],
        )
        .unwrap(),
    )
    .unwrap();

    let inspect_reg = ActiveSessionRegistry::new();
    let runtime = Arc::new(
        BoundModelRuntime::new(Arc::clone(&inst), Arc::clone(&ab))
            .unwrap()
            .with_inspect_registry(Arc::clone(&inspect_reg)),
    );
    let _probe = runtime
        .attach_probe_session(ProbeWeavePlan::new(ActiveProbeSignature::FORWARD_TAP, vec![]), 32, 4096)
        .unwrap();

    // 2. Wire full Layer 5 ServingEngine
    let mut planner = TokenBudgetPlanner::default();
    planner.kv_page_size = 4;
    let wake = Arc::new(AsyncWakeHandle::new());
    let queue = EngineCoreQueue::new(64, 16, wake).unwrap();
    let sched = ContinuousBatchScheduler::new(planner, Arc::clone(&queue)).unwrap();
    let qdesc = KvBlockQuantDesc::dense_f32(4, 2, 4, 2).unwrap();
    let pool = PagedKvPool::new(ctx.device().handle(), qdesc, 32).unwrap();
    let kv_mgr = KvCacheManager::new(ctx.device().handle(), qdesc, Arc::clone(&pool)).unwrap();
    let radix = PrefixRadixCache::new(ctx.device().handle(), pool, &qdesc, 16).unwrap();
    let sampler = Arc::new(StatelessTokenSampler::new(
        PhiloxKey::from_u64(55, 3),
        LogitProcessorChain::new(),
    ));
    let tel = LiveTelemetrySidecar::new(TelemetryConfig::default_with_key(PhiloxKey::from_u64(5, 6))).unwrap();
    let gov = AdmissionGovernanceController::new(TenantSlaPolicy::default_policy(0), 16, 64, 0.95).unwrap();
    let transport = InMemoryFrameTransport::new();
    let state_bank = ModelStateContainer::empty(Arc::clone(inst.registry()));

    let engine = ServingEngine::new(
        "synop-test-lm",
        DisaggRole::Hybrid,
        Arc::clone(&runtime),
        NetRole::BACKBONE,
        state_bank,
        Arc::clone(&queue),
        sched,
        kv_mgr,
        radix,
        sampler,
        tel,
        Arc::clone(&gov),
        SamplingParams::greedy(3),
        StopCriteriaEvaluator::new(&[], 3, 1),
    )
    .with_optional_components(None, None, None, None, Some(Arc::clone(&transport) as Arc<dyn ServingTransportPort>));

    // 3. WeightHotSwapCoordinator push -> verify live output change -> rollback -> bit-exact restore!
    let probe_x = DenseTensor::from_f32_slice(&ctx, &[1, 8], &det_vec(8, 8050, 1.0)).unwrap();
    let y_v1 = runtime
        .forward_role_for_adapter(&ctx, NetRole::BACKBONE, &probe_x, Some(aid_t1))
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let gen0 = engine.active_weight_generation();
    let swap_rec = engine
        .hot_swap_coordinator()
        .push_weight_cutover(Arc::clone(&wb_v2), Some(gen0))
        .unwrap();
    assert_eq!(swap_rec.stale_mix_count, 0);
    assert_eq!(swap_rec.rollback_retained, 1);
    let y_v2 = runtime
        .forward_role_for_adapter(&ctx, NetRole::BACKBONE, &probe_x, Some(aid_t1))
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert!(max_abs_diff(&y_v1, &y_v2) > 0.1);

    let rb_rec = engine
        .hot_swap_coordinator()
        .rollback_weight_cutover()
        .unwrap();
    assert_eq!(rb_rec.swap_kind, WeightSwapReceipt::KIND_ROLLBACK);
    let y_rb = runtime
        .forward_role_for_adapter(&ctx, NetRole::BACKBONE, &probe_x, Some(aid_t1))
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert_eq!(max_abs_diff(&y_v1, &y_rb), 0.0);

    // 4. End-to-end multi-tenant generate_rollout_batch (BaseOnly + Tenant LoRA) + 32B wire transport!
    let (r1, s1) = queue.alloc_request_and_seq_id();
    let (r2, s2) = queue.alloc_request_and_seq_id();
    let frames = engine
        .generate_rollout_batch(
            &ctx,
            8,
            &[
                AdmissionRequest {
                    req_id: r1,
                    seq_id: s1,
                    tenant_id: 1,
                    priority: 10,
                    prompt_tokens: Arc::from(vec![1u32, 2, 3, 4]),
                    max_new_tokens: 3,
                    adapter_slot_id: None,
                    mm_hash: ModalityHash::NONE,
                    disagg_peer_id: None,
                    total_kv_layers: 2,
                    arrival_ns: monotonic_now_ns(),
                    requires_hybrid_state: false,
                    has_guided_grammar: false,
                },
                AdmissionRequest {
                    req_id: r2,
                    seq_id: s2,
                    tenant_id: 2,
                    priority: 10,
                    prompt_tokens: Arc::from(vec![1u32, 2, 3, 4]),
                    max_new_tokens: 3,
                    adapter_slot_id: Some(aid_t1.as_overlay_tag()),
                    mm_hash: ModalityHash::NONE,
                    disagg_peer_id: None,
                    total_kv_layers: 2,
                    arrival_ns: monotonic_now_ns(),
                    requires_hybrid_state: false,
                    has_guided_grammar: false,
                },
            ],
            16,
        )
        .unwrap();
    assert_eq!(frames.len(), 6); // 3 tokens x 2 requests!
    let wire_frames = transport.drain_outbound();
    assert_eq!(wire_frames.len(), 6);
    assert_eq!(wire_frames[0], frames[0]);
    assert!(engine.graceful_drain_and_shutdown(Duration::from_millis(50)).unwrap());
    assert!(gov.is_draining());
    // Reject new requests after graceful drain!
    assert!(matches!(
        gov.check_and_reserve_admission(1, 1, 0.0, 0),
        Err(ServeError::OverloadRejected { .. })
    ));

    ctx.allocator().empty_cache();
    println!("[Class 169 ServingEngine + L4 Open SPIs GPU] Multi-Tenant Rollout(6 frames) + HotSwap/Rollback BIT-EXACT + 32B Wire + GracefulDrain OK");
}
