//! Layer 4 (`synop-model`) Live Real-Silicon Verification Suite (Classes `155`–`160`):
//! Runs on both Host CPU and Physical NVIDIA RTX 6000 Ada GPU (0 mocks, 0 stubs).

use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{QuantScheme, ScalarDType, StorageFormat};
use synop_hal::CudaDevice;
use synop_io::serialize_safetensors;
use synop_model::{
    AdapterBank, AdapterId, AdapterKind, AdapterLayerWeights, AdapterSlot, AdapterWeightSpec,
    AliasGroupVerifier, CalibrationStatsSlot, DenseF32ModalityCodec, EncoderProjectorBridge,
    KvCachePrecisionSpec, KvCacheStateRef, ModalityCodecRegistry, ModalityHash, ModalityKind,
    ModalityPayload, ModalityRouter, ModelArchFamily, ModelCard, ModelConfig, ModelError,
    ModelGraphBuilder, ModelRoleCapabilities, ModelStateContainer, ModelStateSlot,
    ModelStateSlotKind, NetRole, ParamOverlayResolver, ParamTransform, PathGlobMatcher,
    PrecisionMapManager, PrecisionRule, QatStePolicy, QuantFeedbackReport, QuantRecipePreset,
    SafetensorsWeightSource, ShardedWeightManifest, SpikingStateSlot, SsmRecurrentState,
    StateForkPolicy, StateSlotId, StateSlotKey, TopologyEdge, WeightBufferBinder,
};
use synop_nn::{Linear, Module};

fn try_cuda_ctx() -> Option<Arc<ComputeContext>> {
    let gpu_id: u32 = std::env::var("SYNOP_SAFE_GPU_ID")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let dev = CudaDevice::open_device(gpu_id).ok()?;
    ComputeContext::cuda(dev, 1024 * 1024).ok()
}

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn make_linear(ctx: &ComputeContext, in_f: usize, out_f: usize, seed: u64) -> Arc<Linear> {
    let w = DenseTensor::from_f32_slice(ctx, &[out_f as i64, in_f as i64], &det_vec(out_f * in_f, seed, 0.3))
        .unwrap();
    let b = DenseTensor::from_f32_slice(ctx, &[out_f as i64], &det_vec(out_f, seed + 1, 0.1)).unwrap();
    Arc::new(Linear {
        weight: w,
        bias: Some(b),
        in_features: in_f,
        out_features: out_f,
    })
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_155_topology_kahn_dag_cycle_rejection_tying_and_live_forward_cpu_vs_gpu() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let Some(gpu) = try_cuda_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };

    let cfg = ModelConfig::simple_decoder(1024, 16, 2, 4);
    let card = ModelCard::new(
        "synop-vlm-tiny",
        "rev-1",
        ModelArchFamily::MultimodalVlm,
        ModelRoleCapabilities::CAUSAL_LM.union(ModelRoleCapabilities::VISION_INPUT),
    );

    let build_for = |ctx: &ComputeContext| {
        let vis = make_linear(ctx, 8, 12, 11);
        let proj = make_linear(ctx, 12, 16, 22);
        let bb = make_linear(ctx, 16, 16, 33);
        let lm = make_linear(ctx, 16, 16, 33); // same shape as backbone for tying test
        ModelGraphBuilder::new(cfg, ctx.device().handle())
            .unwrap()
            .with_card(card.clone())
            .add_unary_subnet(NetRole::VISION_ENCODER, vis)
            .unwrap()
            .add_unary_subnet(NetRole::PROJECTOR, proj)
            .unwrap()
            .add_unary_subnet(NetRole::BACKBONE, bb)
            .unwrap()
            .add_unary_subnet(NetRole::LM_HEAD, lm)
            .unwrap()
            .connect(TopologyEdge::dataflow(NetRole::VISION_ENCODER, NetRole::PROJECTOR))
            .unwrap()
            .connect(TopologyEdge::dataflow(NetRole::PROJECTOR, NetRole::BACKBONE))
            .unwrap()
            .connect(TopologyEdge::dataflow(NetRole::BACKBONE, NetRole::LM_HEAD))
            .unwrap()
            .tie_param_paths("backbone::weight", "lm_head::weight")
            .unwrap()
            .build()
            .unwrap()
    };

    let m_cpu = build_for(&cpu);
    let m_gpu = build_for(&gpu);

    // Kahn topological order & deterministic BLAKE2b topology fingerprint
    assert_eq!(
        m_cpu.registry().topo_order(),
        &[
            NetRole::VISION_ENCODER,
            NetRole::PROJECTOR,
            NetRole::BACKBONE,
            NetRole::LM_HEAD
        ]
    );
    assert_eq!(
        m_cpu.registry().topology_fingerprint(),
        m_gpu.registry().topology_fingerprint()
    );
    assert!(m_cpu.card().parameter_count_tied_unique < m_cpu.card().parameter_count_total);

    // Glob matcher (zero regex)
    let glob_w = PathGlobMatcher::compile("*weight").unwrap();
    let matched = m_cpu.registry().resolve_role_glob(NetRole::BACKBONE, &glob_w);
    assert_eq!(matched.len(), 1);

    // Cycle rejection proof
    let cyc = ModelGraphBuilder::new(cfg, cpu.device().handle())
        .unwrap()
        .add_unary_subnet(NetRole::VISION_ENCODER, make_linear(&cpu, 8, 8, 1))
        .unwrap()
        .add_unary_subnet(NetRole::BACKBONE, make_linear(&cpu, 8, 8, 2))
        .unwrap()
        .connect(TopologyEdge::dataflow(NetRole::VISION_ENCODER, NetRole::BACKBONE))
        .unwrap()
        .connect(TopologyEdge::dataflow(NetRole::BACKBONE, NetRole::VISION_ENCODER))
        .unwrap()
        .build();
    assert!(matches!(cyc, Err(ModelError::TopologyCycle { .. })));

    // Live DAG forward CPU vs RTX 6000 Ada
    let x_raw = det_vec(4 * 8, 99, 1.0);
    let x_cpu = DenseTensor::from_f32_slice(&cpu, &[4, 8], &x_raw).unwrap();
    let x_gpu = DenseTensor::from_f32_slice(&gpu, &[4, 8], &x_raw).unwrap();
    let y_cpu = m_cpu
        .forward_dag_unary(&cpu, NetRole::VISION_ENCODER, &x_cpu)
        .unwrap()
        .to_f32_vec(&cpu)
        .unwrap();
    let y_gpu = m_gpu
        .forward_dag_unary(&gpu, NetRole::VISION_ENCODER, &x_gpu)
        .unwrap()
        .to_f32_vec(&gpu)
        .unwrap();
    let diff = max_abs_diff(&y_cpu, &y_gpu);
    println!("[Class 155 Topology] 4-subnet DAG forward CPU vs RTX 6000 Ada diff={diff:e}");
    assert!(diff < 1e-5);

    gpu.allocator().empty_cache();
}

#[test]
fn test_156_weight_bank_safetensors_hydration_zip_slip_firewall_and_alias_group_verifier() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let Some(gpu) = try_cuda_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let cfg = ModelConfig::simple_decoder(64, 16, 1, 4);

    let bb = make_linear(&cpu, 16, 16, 101);
    let lm = make_linear(&cpu, 16, 16, 101);
    let model = ModelGraphBuilder::new(cfg, gpu.device().handle())
        .unwrap()
        .add_unary_subnet(NetRole::BACKBONE, bb.clone())
        .unwrap()
        .add_unary_subnet(NetRole::LM_HEAD, lm.clone())
        .unwrap()
        .tie_param_paths("backbone::weight", "lm_head::weight")
        .unwrap()
        .build()
        .unwrap();

    // 1. ZIP-Slip firewall rejects traversal & absolute paths
    let bad = ShardedWeightManifest::new(
        "safetensors",
        &["../escape.safetensors"],
        vec![1024],
        vec![[0u8; 32]],
        vec![],
    );
    assert!(matches!(bad, Err(ModelError::ManifestValidationFailed(_))));

    // 2. Serialize canonical tensors to real HuggingFace Safetensors v1 bytes (skipping non-owner tie)
    let mut named_pairs: Vec<(String, &DenseTensor)> = Vec::new();
    for (k, t) in bb.named_parameters("backbone::") {
        // named_parameters adds `.` after prefix; normalize to `backbone::weight`
        let clean = k.replace("::.", "::");
        named_pairs.push((clean, t));
    }
    for (k, t) in lm.named_parameters("lm_head::") {
        let clean = k.replace("::.", "::");
        if clean != "lm_head::weight" {
            named_pairs.push((clean, t));
        }
    }
    let st_refs: Vec<(&str, &DenseTensor)> =
        named_pairs.iter().map(|(s, t)| (s.as_str(), *t)).collect();
    let st_bytes = serialize_safetensors(&st_refs, &cpu).unwrap();

    // 3. Hydrate directly onto RTX 6000 Ada via SafetensorsWeightSource + WeightBufferBinder
    let src =
        SafetensorsWeightSource::from_bytes(model.registry(), "model-00001.safetensors", &st_bytes, &cpu)
            .unwrap();
    let bank = WeightBufferBinder::new(Arc::clone(model.registry()))
        .with_freeze_readonly(true)
        .bind_from_source(&gpu, &src, 1)
        .unwrap();
    bank.verify_complete().unwrap();

    // Verify tied params share the EXACT same GPU VRAM physical pointer!
    let bb_w_id = model.unified_paths().require_id("backbone::weight").unwrap();
    let lm_w_id = model.unified_paths().require_id("lm_head::weight").unwrap();
    let bb_ptr = bank.require(bb_w_id).unwrap().buffer().raw_ptr();
    let lm_ptr = bank.require(lm_w_id).unwrap().buffer().raw_ptr();
    assert_eq!(bb_ptr, lm_ptr, "tied weights must share identical VRAM VA!");
    assert_eq!(bank.expose_unique_canonical_views().count(), 3); // 4 logical params, 3 unique physical

    // Read-only WeightBank rejects cow_replace
    let new_w = DenseTensor::zeros_f32(&gpu, &[16, 16]).unwrap();
    assert!(matches!(
        bank.cow_replace(&[(bb_w_id, new_w.clone())]),
        Err(ModelError::ReadOnlyWeightBank)
    ));

    // AliasGroupVerifier catches silent tying break when distinct buffers are passed
    let broken = WeightBufferBinder::new(Arc::clone(model.registry()))
        .with_full_coverage(false)
        .bind_batch_tensors(
            &[
                (bb_w_id, DenseTensor::zeros_f32(&gpu, &[16, 16]).unwrap()),
                (lm_w_id, DenseTensor::zeros_f32(&gpu, &[16, 16]).unwrap()),
            ],
            vec![],
            2,
        );
    assert!(matches!(broken, Err(ModelError::AliasGroupMismatch { .. })));

    // Mutable WeightBank cow_replace keeps tying intact across both members
    let mut_bank = WeightBufferBinder::new(Arc::clone(model.registry()))
        .with_freeze_readonly(false)
        .bind_from_source(&gpu, &src, 1)
        .unwrap();
    let updated = mut_bank.cow_replace(&[(bb_w_id, new_w)]).unwrap();
    assert_eq!(
        updated.require(bb_w_id).unwrap().buffer().raw_ptr(),
        updated.require(lm_w_id).unwrap().buffer().raw_ptr()
    );
    assert_eq!(updated.epoch(), 2);
    let _ = AliasGroupVerifier;
    println!("[Class 156 Weights] Safetensors -> RTX 6000 Ada WeightBank OK (tied VA=0x{bb_ptr:x}, unique_bytes={})", bank.total_physical_bytes());

    gpu.allocator().empty_cache();
}

#[test]
fn test_157_state_bank_cow_fork_beam_isolation_and_deep_detach_cpu_and_gpu() {
    let Some(gpu) = try_cuda_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let cfg = ModelConfig::simple_decoder(64, 16, 1, 4);
    let model = ModelGraphBuilder::new(cfg, gpu.device().handle())
        .unwrap()
        .add_unary_subnet(NetRole::BACKBONE, make_linear(&gpu, 16, 16, 7))
        .unwrap()
        .build()
        .unwrap();

    let mut root = ModelStateContainer::empty(Arc::clone(model.registry()));
    let kv_key = StateSlotKey::new(NetRole::BACKBONE, StateSlotId::new(1).unwrap(), ModelStateSlotKind::KvCache);
    let ssm_key = StateSlotKey::new(NetRole::BACKBONE, StateSlotId::new(2).unwrap(), ModelStateSlotKind::SsmRecurrent);
    let spk_key = StateSlotKey::new(NetRole::BACKBONE, StateSlotId::new(3).unwrap(), ModelStateSlotKind::Spiking);
    let cal_key = StateSlotKey::new(NetRole::BACKBONE, StateSlotId::new(4).unwrap(), ModelStateSlotKind::CalibrationAndStats);

    let k0 = DenseTensor::from_f32_slice(&gpu, &[4, 8], &det_vec(32, 1, 1.0)).unwrap();
    let v0 = DenseTensor::from_f32_slice(&gpu, &[4, 8], &det_vec(32, 2, 1.0)).unwrap();
    root.insert_slot(
        kv_key,
        ModelStateSlot::KvCache(KvCacheStateRef::from_contiguous(0, 2, 4, k0.clone(), v0.clone()).unwrap()),
    )
    .unwrap();
    root.insert_slot(
        ssm_key,
        ModelStateSlot::SsmRecurrent(
            SsmRecurrentState::new(DenseTensor::zeros_f32(&gpu, &[1, 16]).unwrap(), None).unwrap(),
        ),
    )
    .unwrap();
    root.insert_slot(
        spk_key,
        ModelStateSlot::Spiking(
            SpikingStateSlot::new(DenseTensor::zeros_f32(&gpu, &[1, 16]).unwrap(), None).unwrap(),
        ),
    )
    .unwrap();
    root.insert_slot(
        cal_key,
        ModelStateSlot::CalibrationAndStats(CalibrationStatsSlot::from_fp8_amax(
            DenseTensor::from_f32_slice(&gpu, &[16], &vec![1.5; 16]).unwrap(),
        )),
    )
    .unwrap();
    assert_eq!(root.len(), 4);

    // 1. O(1) ZeroCopyCowAll fork shares Arc immediately
    let branch_b = root.fork_branch(StateForkPolicy::ZeroCopyCowAll, None).unwrap();
    assert_eq!(root.slots_arc_strong_count(), 2);
    assert_eq!(branch_b.stamp().parent_branch_id_raw, root.stamp().branch_id_raw);

    // Mutating branch B via with_slot isolates root A completely!
    let k1 = DenseTensor::from_f32_slice(&gpu, &[4, 8], &vec![42.0; 32]).unwrap();
    let branch_b2 = branch_b
        .with_slot(
            kv_key,
            ModelStateSlot::KvCache(KvCacheStateRef::from_contiguous(0, 2, 4, k1, v0).unwrap()),
        )
        .unwrap();
    assert_eq!(
        root.require(kv_key).unwrap().as_kv_cache().unwrap().k_cache.as_ref().unwrap().buffer().raw_ptr(),
        k0.buffer().raw_ptr()
    );
    assert_eq!(
        branch_b2.require(kv_key).unwrap().as_kv_cache().unwrap().k_cache.as_ref().unwrap().to_f32_vec(&gpu).unwrap()[0],
        42.0
    );

    // 2. ResetSequenceKeepStats keeps ONLY CalibrationAndStats
    let reset_b = root.fork_branch(StateForkPolicy::ResetSequenceKeepStats, None).unwrap();
    assert_eq!(reset_b.len(), 1);
    assert!(reset_b.get(cal_key).is_some());
    assert!(reset_b.get(kv_key).is_none());

    // 3. DeepDetachSequence allocates independent GPU VRAM buffers with bit-exact contents
    let deep_b = root
        .fork_branch(StateForkPolicy::DeepDetachSequence, Some(&gpu))
        .unwrap();
    let orig_k = root.require(kv_key).unwrap().as_kv_cache().unwrap().k_cache.as_ref().unwrap();
    let deep_k = deep_b.require(kv_key).unwrap().as_kv_cache().unwrap().k_cache.as_ref().unwrap();
    assert_ne!(orig_k.buffer().raw_ptr(), deep_k.buffer().raw_ptr());
    assert_eq!(orig_k.to_f32_vec(&gpu).unwrap(), deep_k.to_f32_vec(&gpu).unwrap());

    // 4. advance_epoch CAS rejects stale epoch
    assert_eq!(root.advance_epoch(0).unwrap(), 1);
    assert!(matches!(root.advance_epoch(0), Err(ModelError::EpochMismatch { .. })));
    println!("[Class 157 StateBank] RTX 6000 Ada 4-slot CoW fork + DeepDetach + CAS epoch verified!");

    gpu.allocator().empty_cache();
}

#[test]
fn test_158_precision_map_4domain_r6_grad_guard_gate07_coord_pin_and_feedback() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let cfg = ModelConfig::simple_decoder(64, 16, 1, 4);
    let model = ModelGraphBuilder::new(cfg, cpu.device().handle())
        .unwrap()
        .add_unary_subnet(NetRole::BACKBONE, make_linear(&cpu, 16, 16, 1))
        .unwrap()
        .add_unary_subnet(NetRole::POINT_CLOUD_ENCODER, make_linear(&cpu, 3, 16, 2))
        .unwrap()
        .build()
        .unwrap();

    // Verify all 14 QuantRecipePresets build cleanly into 64B PathPrecisionEntry
    let all_presets = [
        QuantRecipePreset::Fp32Strict,
        QuantRecipePreset::MixedBf16,
        QuantRecipePreset::MixedFp16,
        QuantRecipePreset::Fp8DelayedE4M3,
        QuantRecipePreset::Fp8Blockwise1x128,
        QuantRecipePreset::OcpMxfp8E4M3,
        QuantRecipePreset::OcpMxfp4E2M1,
        QuantRecipePreset::Nvfp4TwoLevel,
        QuantRecipePreset::GgufQ4KWeightOnly,
        QuantRecipePreset::GgufQ8_0WeightOnly,
        QuantRecipePreset::AwqInt4Group128,
        QuantRecipePreset::GptqInt4Group128,
        QuantRecipePreset::Nf4DoubleQuant,
        QuantRecipePreset::BitNet158Ternary,
    ];
    for p in all_presets {
        let e = p
            .into_entry(
                NetRole::BACKBONE,
                None,
                Some(ScalarDType::BF16),
                Some(KvCachePrecisionSpec::FP8_E4M3_PER_HEAD),
            )
            .unwrap();
        assert_eq!(e.adapter_dtype, Some(ScalarDType::BF16));
        assert!(e.kv_cache_spec_opt().is_some());
    }

    let mut defaults = BTreeMap::new();
    defaults.insert(
        NetRole::BACKBONE,
        QuantRecipePreset::Nvfp4TwoLevel
            .into_entry(NetRole::BACKBONE, None, Some(ScalarDType::F32), None)
            .unwrap(),
    );
    // Even if user defaults POINT_CLOUD_ENCODER to NVFP4, GATE-07 MUST pin it to Dense(F32)!
    defaults.insert(
        NetRole::POINT_CLOUD_ENCODER,
        QuantRecipePreset::Nvfp4TwoLevel
            .into_entry(NetRole::POINT_CLOUD_ENCODER, None, None, None)
            .unwrap(),
    );
    let qat_rule = PrecisionRule::compile(
        NetRole::BACKBONE,
        "bias",
        QuantRecipePreset::OcpMxfp4E2M1
            .into_entry(
                NetRole::BACKBONE,
                Some(QatStePolicy::weight_only_ste(true)),
                None,
                None,
            )
            .unwrap(),
        10,
    )
    .unwrap();

    let pm = PrecisionMapManager::new(Arc::clone(model.registry()), defaults, vec![qat_rule]).unwrap();
    let bb_w = model.unified_paths().require_id("backbone::weight").unwrap();
    let bb_b = model.unified_paths().require_id("backbone::bias").unwrap();
    let pc_w = model.unified_paths().require_id("point_cloud_encoder::weight").unwrap();

    // R6 Hard Grad-Disconnect Gate: NVFP4 without QatStePolicy forbids requires_grad=true!
    assert!(matches!(
        pm.validate_grad_contract(NetRole::BACKBONE, bb_w, true),
        Err(ModelError::GradContractViolation { .. })
    ));
    // Inference (requires_grad=false) is allowed on NVFP4
    pm.validate_grad_contract(NetRole::BACKBONE, bb_w, false).unwrap();
    // MXFP4 WITH explicit QatStePolicy allows requires_grad=true!
    pm.validate_grad_contract(NetRole::BACKBONE, bb_b, true).unwrap();

    // GATE-07 FP32 Coord Pin verified on POINT_CLOUD_ENCODER
    let pc_entry = pm.resolve_4domain(NetRole::POINT_CLOUD_ENCODER, pc_w).unwrap();
    assert_eq!(pc_entry.weight_format, StorageFormat::Dense(ScalarDType::F32));
    assert!(pc_entry.fp32_coord_pinned);

    // Downward QuantFeedbackReport upgrades backbone::weight to MixedBf16 and preserves pc_w FP32 pin!
    let fb = QuantFeedbackReport {
        feedback_epoch: 1,
        fingerprint: 0xDEAD_BEEF,
        overrides: vec![
            (
                bb_w,
                QuantRecipePreset::MixedBf16
                    .into_entry(NetRole::BACKBONE, None, None, None)
                    .unwrap(),
            ),
            (
                pc_w,
                QuantRecipePreset::Nvfp4TwoLevel
                    .into_entry(NetRole::POINT_CLOUD_ENCODER, None, None, None)
                    .unwrap(),
            ),
        ],
    };
    let rcpt = pm.apply_quant_feedback(NetRole::BACKBONE, &fb).unwrap();
    assert_eq!(rcpt.updated_param_count, 1);
    assert_eq!(rcpt.new_guard_epoch, rcpt.prev_guard_epoch + 1);
    assert_eq!(
        pm.resolve_4domain(NetRole::BACKBONE, bb_w).unwrap().weight_format,
        StorageFormat::Dense(ScalarDType::BF16)
    );
    // Stale feedback epoch rejected
    assert!(matches!(
        pm.apply_quant_feedback(NetRole::BACKBONE, &fb),
        Err(ModelError::EpochMismatch { .. })
    ));
    // Also test feedback attempting to downgrade POINT_CLOUD_ENCODER -> preserved!
    let fb2 = QuantFeedbackReport {
        feedback_epoch: 2,
        fingerprint: 0xCAFE_BABE,
        overrides: vec![(
            pc_w,
            QuantRecipePreset::OcpMxfp4E2M1
                .into_entry(NetRole::POINT_CLOUD_ENCODER, None, None, None)
                .unwrap(),
        )],
    };
    let rcpt2 = pm.apply_quant_feedback(NetRole::POINT_CLOUD_ENCODER, &fb2).unwrap();
    assert_eq!(rcpt2.updated_param_count, 0);
    assert_eq!(rcpt2.pinned_coord_preserved, 1);
    assert_eq!(
        pm.resolve_4domain(NetRole::POINT_CLOUD_ENCODER, pc_w).unwrap().weight_format,
        StorageFormat::Dense(ScalarDType::F32)
    );
    assert_eq!(QuantScheme::Nvfp4E2M1 as u16, 33);
    println!("[Class 158 PrecisionMap] 14 recipes + R6 grad guard + GATE-07 FP32 coord pin + feedback OK!");
}

#[test]
fn test_159_adapter_bank_lora_dora_steering_transforms_zero_base_copy_cpu_vs_gpu() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let Some(gpu) = try_cuda_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let cfg = ModelConfig::simple_decoder(64, 16, 1, 4);

    let run_on = |ctx: &ComputeContext| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, u64, u64) {
        let lin = make_linear(ctx, 16, 12, 55);
        let model = ModelGraphBuilder::new(cfg, ctx.device().handle())
            .unwrap()
            .add_unary_subnet(NetRole::BACKBONE, lin.clone())
            .unwrap()
            .build()
            .unwrap();
        let w_id = model.unified_paths().require_id("backbone::weight").unwrap();
        let b_id = model.unified_paths().require_id("backbone::bias").unwrap();

        let bank = Arc::new(
            WeightBufferBinder::new(Arc::clone(model.registry()))
                .bind_batch_tensors(
                    &[(w_id, lin.weight.clone()), (b_id, lin.bias.as_ref().unwrap().clone())],
                    vec![],
                    1,
                )
                .unwrap(),
        );
        let base_ptr_before = bank.require(w_id).unwrap().buffer().raw_ptr() as u64;
        let base_vals_before = bank.require(w_id).unwrap().to_f32_vec(ctx).unwrap();

        let ab = AdapterBank::new(Arc::clone(model.registry()), Arc::clone(&bank), None, 16).unwrap();

        // Tenant 1: LoRA rank-4
        let t1 = AdapterId::new(1).unwrap();
        let lora_a = DenseTensor::from_f32_slice(ctx, &[4, 16], &det_vec(4 * 16, 70, 0.2)).unwrap();
        let lora_b = DenseTensor::from_f32_slice(ctx, &[12, 4], &det_vec(12 * 4, 71, 0.2)).unwrap();
        let spec1 = AdapterWeightSpec::lora(w_id, 4, 16, 12, 8.0, ScalarDType::F32);
        let slot1 = AdapterSlot::new(
            t1,
            "tenant-lora-r4",
            AdapterKind::LoRa,
            NetRole::BACKBONE,
            vec![AdapterLayerWeights::new_lora(spec1, lora_a.clone(), lora_b.clone()).unwrap()],
        )
        .unwrap();
        ab.register_adapter(slot1).unwrap();

        // Tenant 2: DoRA rank-4
        let t2 = AdapterId::new(2).unwrap();
        let mag = DenseTensor::from_f32_slice(ctx, &[12], &det_vec(12, 72, 0.5).into_iter().map(|v| v.abs() + 0.5).collect::<Vec<_>>()).unwrap();
        let spec2 = AdapterWeightSpec::dora(w_id, 4, 16, 12, 8.0, ScalarDType::F32);
        let slot2 = AdapterSlot::new(
            t2,
            "tenant-dora-r4",
            AdapterKind::DoRa,
            NetRole::BACKBONE,
            vec![AdapterLayerWeights::new_dora(spec2, lora_a, lora_b, mag).unwrap()],
        )
        .unwrap();
        ab.register_adapter(slot2).unwrap();

        // Hot-swap to Tenant 1 (LoRA)
        ab.swap_active_adapter(Some(t1)).unwrap();
        assert_eq!(ab.active_adapter_tag(), Some(1));
        let w_lora = ab.resolve_param(ctx, w_id, &lin.weight).unwrap().to_f32_vec(ctx).unwrap();

        // Hot-swap to Tenant 2 (DoRA)
        ab.swap_active_adapter(Some(t2)).unwrap();
        assert_eq!(ab.active_adapter_tag(), Some(2));
        let w_dora = ab.resolve_param(ctx, w_id, &lin.weight).unwrap().to_f32_vec(ctx).unwrap();

        // L5 SGMV zero-sync pointer handoff check
        let snap = ab.load_snapshot();
        let mut sgmv_slices = Vec::new();
        snap.collect_sgmv_layer_slices(w_id, &[t1, t2], &mut sgmv_slices).unwrap();
        assert_eq!(sgmv_slices.len(), 2);
        assert!(sgmv_slices[0].3 != 0 && sgmv_slices[0].4 != 0);

        // Hot-swap back to None + test orthogonal WeightNorm & SpectralNorm
        ab.swap_active_adapter(None).unwrap();
        assert_eq!(ab.active_adapter_tag(), None);

        let g = DenseTensor::from_f32_slice(ctx, &[12], &vec![2.0; 12]).unwrap();
        ab.attach_transform(w_id, ParamTransform::WeightNorm { dim: 0, eps: 1e-12, magnitude_g: g }).unwrap();
        let w_wn = ab.resolve_param(ctx, w_id, &lin.weight).unwrap().to_f32_vec(ctx).unwrap();
        ab.clear_transforms(w_id).unwrap();

        let u = DenseTensor::from_f32_slice(ctx, &[12], &det_vec(12, 88, 1.0)).unwrap();
        ab.attach_transform(w_id, ParamTransform::SpectralNorm { power_iterations: 8, eps: 1e-12, u_vec: u }).unwrap();
        let w_sn = ab.resolve_param(ctx, w_id, &lin.weight).unwrap().to_f32_vec(ctx).unwrap();

        // INV-5 Proof: Base weight pointer & data 100% unchanged after all swaps & transforms!
        let base_ptr_after = bank.require(w_id).unwrap().buffer().raw_ptr() as u64;
        assert_eq!(base_ptr_before, base_ptr_after);
        assert_eq!(bank.require(w_id).unwrap().to_f32_vec(ctx).unwrap(), base_vals_before);

        (w_lora, w_dora, w_wn, w_sn, sgmv_slices[0].3, sgmv_slices[1].4)
    };

    let (lora_c, dora_c, wn_c, sn_c, _, _) = run_on(&cpu);
    let (lora_g, dora_g, wn_g, sn_g, ptr_a, ptr_b) = run_on(&gpu);
    let d_lora = max_abs_diff(&lora_c, &lora_g);
    let d_dora = max_abs_diff(&dora_c, &dora_g);
    let d_wn = max_abs_diff(&wn_c, &wn_g);
    let d_sn = max_abs_diff(&sn_c, &sn_g);
    println!(
        "[Class 159 AdapterBank] CPU vs RTX 6000 Ada diffs: LoRA={d_lora:e} DoRA={d_dora:e} WeightNorm={d_wn:e} SpectralNorm={d_sn:e} | SGMV ptrs=(0x{ptr_a:x}, 0x{ptr_b:x})"
    );
    assert!(d_lora < 1e-5);
    assert!(d_dora < 1e-5);
    assert!(d_wn < 1e-5);
    assert!(d_sn < 1e-5);

    gpu.allocator().empty_cache();
}

#[test]
fn test_160_modality_router_multimodal_splice_blake2b_hash_and_gate07_3d_guard_cpu_vs_gpu() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let Some(gpu) = try_cuda_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let cfg = ModelConfig::simple_decoder(64, 16, 1, 4);

    // GATE-07 check: BF16 3D PointCloud payload MUST be rejected!
    let bad_3d = DenseTensor::allocate(&cpu, &[4, 3], ScalarDType::BF16).unwrap();
    assert!(matches!(
        ModalityPayload::new(ModalityKind::PointCloudVoxel3d, bad_3d),
        Err(ModelError::Fp32CoordPinViolation { .. })
    ));

    let f32_to_le = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    };
    let text_bytes = f32_to_le(&det_vec(3 * 16, 10, 1.0)); // 3 text tokens x 16
    let vis_bytes = f32_to_le(&det_vec(4 * 8, 20, 1.0));   // 4 vision patches x 8
    let pc_bytes = f32_to_le(&det_vec(2 * 3, 30, 1.0));    // 2 3D points x 3 (FP32)

    let run_router = |ctx: &ComputeContext| -> (Vec<f32>, ModalityHash, Vec<(u32, u32)>) {
        let model = Arc::new(
            ModelGraphBuilder::new(cfg, ctx.device().handle())
                .unwrap()
                .add_unary_subnet(NetRole::BACKBONE, make_linear(ctx, 16, 16, 100))
                .unwrap()
                .add_unary_subnet(NetRole::VISION_ENCODER, make_linear(ctx, 8, 12, 200))
                .unwrap()
                .add_unary_subnet(NetRole::PROJECTOR, make_linear(ctx, 12, 16, 201))
                .unwrap()
                .add_unary_subnet(NetRole::POINT_CLOUD_ENCODER, make_linear(ctx, 3, 16, 300))
                .unwrap()
                .build()
                .unwrap(),
        );
        let codecs = Arc::new(ModalityCodecRegistry::new());
        codecs
            .register_input(Arc::new(DenseF32ModalityCodec::new(1, ModalityKind::TextToken, 16)))
            .unwrap();
        codecs
            .register_input(Arc::new(DenseF32ModalityCodec::new(2, ModalityKind::VisionPatchVideo, 8)))
            .unwrap();
        codecs
            .register_input(Arc::new(DenseF32ModalityCodec::new(3, ModalityKind::PointCloudVoxel3d, 3)))
            .unwrap();

        let bridges = vec![
            EncoderProjectorBridge::new(
                ModalityKind::TextToken,
                NetRole::BACKBONE,
                None,
                NetRole::BACKBONE,
                16,
            )
            .unwrap(),
            EncoderProjectorBridge::new(
                ModalityKind::VisionPatchVideo,
                NetRole::VISION_ENCODER,
                Some(NetRole::PROJECTOR),
                NetRole::BACKBONE,
                16,
            )
            .unwrap(),
            EncoderProjectorBridge::new(
                ModalityKind::PointCloudVoxel3d,
                NetRole::POINT_CLOUD_ENCODER,
                None,
                NetRole::BACKBONE,
                16,
            )
            .unwrap(),
        ];

        let router = ModalityRouter::new(model, codecs, bridges, NetRole::BACKBONE).unwrap();
        let batch = router
            .encode_raw_and_project(
                ctx,
                &[
                    (ModalityKind::TextToken, &text_bytes),
                    (ModalityKind::VisionPatchVideo, &vis_bytes),
                    (ModalityKind::PointCloudVoxel3d, &pc_bytes),
                ],
                None,
            )
            .unwrap();
        assert_eq!(batch.total_tokens, 9);
        assert!(batch.has_non_text_modality());
        let span_ranges: Vec<(u32, u32)> = batch
            .spans
            .iter()
            .map(|s| (s.token_offset, s.token_offset + s.token_len))
            .collect();
        (
            batch.embeddings.to_f32_vec(ctx).unwrap(),
            batch.combined_mm_hash,
            span_ranges,
        )
    };

    let (emb_c, hash_c, spans_c) = run_router(&cpu);
    let (emb_g, hash_g, spans_g) = run_router(&gpu);
    assert_eq!(spans_c, vec![(0, 3), (3, 7), (7, 9)]);
    assert_eq!(spans_c, spans_g);
    assert_eq!(hash_c, hash_g);
    assert_ne!(hash_c, ModalityHash::NONE);
    let diff = max_abs_diff(&emb_c, &emb_g);
    println!(
        "[Class 160 ModalityRouter] Text(3)+Vision(4)+PointCloud3D(2)=9 tokens spliced CPU vs RTX 6000 Ada diff={diff:e} | BLAKE2b={:02x}{:02x}{:02x}{:02x}..",
        hash_c.digest[0], hash_c.digest[1], hash_c.digest[2], hash_c.digest[3]
    );
    assert!(diff < 1e-5);

    gpu.allocator().empty_cache();
}

#[test]
fn test_p1_p2_model_instance_live_adapter_overlay_gguf_source_and_all_6_modalities() {
    let Some(gpu) = try_cuda_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let cfg = ModelConfig::simple_decoder(64, 16, 1, 4);

    // 1. P2: Prove `ModelInstance::forward_dag_unary_with_overlay` ACTUALLY applies hot-swapped LoRA & DoRA on RTX 6000 Ada!
    let lin = make_linear(&gpu, 16, 12, 701);
    let model = Arc::new(
        ModelGraphBuilder::new(cfg, gpu.device().handle())
            .unwrap()
            .add_unary_subnet(NetRole::BACKBONE, lin.clone())
            .unwrap()
            .build()
            .unwrap(),
    );
    let w_id = model.unified_paths().require_id("backbone::weight").unwrap();
    let b_id = model.unified_paths().require_id("backbone::bias").unwrap();
    let bank = Arc::new(
        WeightBufferBinder::new(Arc::clone(model.registry()))
            .bind_batch_tensors(
                &[(w_id, lin.weight.clone()), (b_id, lin.bias.as_ref().unwrap().clone())],
                vec![],
                1,
            )
            .unwrap(),
    );
    let ab = AdapterBank::new(Arc::clone(model.registry()), Arc::clone(&bank), None, 8).unwrap();

    let t1 = AdapterId::new(1).unwrap();
    let lora_a = DenseTensor::from_f32_slice(&gpu, &[4, 16], &det_vec(64, 702, 0.3)).unwrap();
    let lora_b = DenseTensor::from_f32_slice(&gpu, &[12, 4], &det_vec(48, 703, 0.3)).unwrap();
    let slot1 = AdapterSlot::new(
        t1,
        "live-lora",
        AdapterKind::LoRa,
        NetRole::BACKBONE,
        vec![AdapterLayerWeights::new_lora(
            AdapterWeightSpec::lora(w_id, 4, 16, 12, 8.0, ScalarDType::F32),
            lora_a.clone(),
            lora_b.clone(),
        )
        .unwrap()],
    )
    .unwrap();
    ab.register_adapter(slot1).unwrap();

    let x_in = DenseTensor::from_f32_slice(&gpu, &[3, 16], &det_vec(48, 704, 1.0)).unwrap();
    let y_base = model
        .forward_dag_unary_with_overlay(&gpu, NetRole::BACKBONE, &x_in, Some(&ab))
        .unwrap()
        .to_f32_vec(&gpu)
        .unwrap();

    ab.swap_active_adapter(Some(t1)).unwrap();
    let y_lora = model
        .forward_dag_unary_with_overlay(&gpu, NetRole::BACKBONE, &x_in, Some(&ab))
        .unwrap()
        .to_f32_vec(&gpu)
        .unwrap();
    // Output MUST differ meaningfully when LoRA is hot-swapped in!
    let delta_out = max_abs_diff(&y_base, &y_lora);
    assert!(delta_out > 0.05, "AdapterBank overlay did not affect ModelInstance forward!");
    // And verify exact numerical match against manually resolved W_eff @ x^T + b
    let w_eff = ab.resolve_param(&gpu, w_id, &lin.weight).unwrap();
    let manual = synop_compute::add_bias(
        &gpu,
        &synop_compute::matmul_ex(&gpu, &x_in, &w_eff, false, true).unwrap(),
        lin.bias.as_ref().unwrap(),
        1,
    )
    .unwrap()
    .to_f32_vec(&gpu)
    .unwrap();
    assert!(max_abs_diff(&y_lora, &manual) < 1e-5);

    // 2. P1: GgufWeightSource live hydration onto RTX 6000 Ada via `synop_io::GgufWriter`!
    let mut gw = synop_io::GgufWriter::new();
    gw.add_meta_str("general.architecture", "synop_test");
    gw.add_tensor(
        "backbone::weight",
        vec![12, 16],
        synop_io::GGML_TYPE_F32,
        lin.weight.to_raw_bytes(&gpu).unwrap(),
    );
    gw.add_tensor(
        "backbone::bias",
        vec![12],
        synop_io::GGML_TYPE_F32,
        lin.bias.as_ref().unwrap().to_raw_bytes(&gpu).unwrap(),
    );
    let gguf_bytes = gw.finish_bytes();
    let gsrc = synop_model::GgufWeightSource::from_bytes(model.registry(), "model.gguf", &gguf_bytes).unwrap();
    let gbank = WeightBufferBinder::new(Arc::clone(model.registry()))
        .bind_from_source(&gpu, &gsrc, 1)
        .unwrap();
    assert_eq!(
        gbank.require(w_id).unwrap().to_f32_vec(&gpu).unwrap(),
        lin.weight.to_f32_vec(&gpu).unwrap()
    );

    // 3. P2: Remaining 3 modalities (AudioSpectral, MolecularGraphE3 + GATE-07, SpikeAerStream + StateSlot)
    let m6 = Arc::new(
        ModelGraphBuilder::new(cfg, gpu.device().handle())
            .unwrap()
            .add_unary_subnet(NetRole::BACKBONE, make_linear(&gpu, 16, 16, 801))
            .unwrap()
            .add_unary_subnet(NetRole::AUDIO_ENCODER, make_linear(&gpu, 8, 16, 802))
            .unwrap()
            .add_unary_subnet(NetRole::MOLECULAR_ENCODER, make_linear(&gpu, 3, 16, 803))
            .unwrap()
            .add_unary_subnet(NetRole::SPIKE_ENCODER, make_linear(&gpu, 4, 16, 804))
            .unwrap()
            .build()
            .unwrap(),
    );
    let spk_key = StateSlotKey::new(
        NetRole::SPIKE_ENCODER,
        StateSlotId::new(1).unwrap(),
        ModelStateSlotKind::Spiking,
    );
    let mut st = ModelStateContainer::empty(Arc::clone(m6.registry()));
    st.insert_slot(
        spk_key,
        ModelStateSlot::Spiking(
            SpikingStateSlot::new(DenseTensor::zeros_f32(&gpu, &[1, 16]).unwrap(), None).unwrap(),
        ),
    )
    .unwrap();
    let codecs = Arc::new(ModalityCodecRegistry::new());
    codecs
        .register_input(Arc::new(DenseF32ModalityCodec::new(11, ModalityKind::AudioSpectral, 8)))
        .unwrap();
    codecs
        .register_input(Arc::new(DenseF32ModalityCodec::new(12, ModalityKind::MolecularGraphE3, 3)))
        .unwrap();
    codecs
        .register_input(Arc::new(DenseF32ModalityCodec::new(13, ModalityKind::SpikeAerStream, 4)))
        .unwrap();
    let bridges = vec![
        EncoderProjectorBridge::new(ModalityKind::AudioSpectral, NetRole::AUDIO_ENCODER, None, NetRole::BACKBONE, 16).unwrap(),
        EncoderProjectorBridge::new(ModalityKind::MolecularGraphE3, NetRole::MOLECULAR_ENCODER, None, NetRole::BACKBONE, 16).unwrap(),
        EncoderProjectorBridge::new(ModalityKind::SpikeAerStream, NetRole::SPIKE_ENCODER, None, NetRole::BACKBONE, 16)
            .unwrap()
            .with_state_slot(spk_key),
    ];
    let router = ModalityRouter::new(m6, codecs, bridges, NetRole::BACKBONE).unwrap();
    let to_le = |v: Vec<f32>| -> Vec<u8> { v.into_iter().flat_map(|x| x.to_le_bytes()).collect() };
    let audio_b = to_le(det_vec(2 * 8, 901, 1.0));
    let mol_b = to_le(det_vec(3 * 3, 902, 1.0));
    let spk_b = to_le(det_vec(2 * 4, 903, 1.0));
    // Missing state for SpikeAerStream MUST be rejected!
    assert!(router
        .encode_raw_and_project(&gpu, &[(ModalityKind::SpikeAerStream, &spk_b)], None)
        .is_err());
    // Passing StateBank succeeds and splices Audio(2)+MolE3(3)+Spike(2) = 7 tokens on RTX 6000 Ada!
    let batch = router
        .encode_raw_and_project(
            &gpu,
            &[
                (ModalityKind::AudioSpectral, &audio_b),
                (ModalityKind::MolecularGraphE3, &mol_b),
                (ModalityKind::SpikeAerStream, &spk_b),
            ],
            Some(&st),
        )
        .unwrap();
    assert_eq!(batch.total_tokens, 7);
    println!("[L4 Model Audit Regressions RTX 6000 Ada] Live AdapterOverlay delta={delta_out:.4} | GGUF v3 hydration OK | Audio+MolE3+Spike(StateSlot) 7 tokens OK!");

    gpu.allocator().empty_cache();
}

#[test]
fn test_l3b_to_l4_quant_sqnr_feedback_bridge_and_gate07_pin_cpu() {
    // 100% CPU End-to-End test (0 bytes GPU VRAM):
    // Layer 3b QuantSensitivityForensics -> QuantRecommendationReport -> Layer 4 PrecisionMapManager!
    let cpu = ComputeContext::cpu(2).expect("CPU context");
    let cfg = ModelConfig::simple_decoder(64, 16, 1, 4);
    let backbone = make_linear(&cpu, 32, 16, 801);
    let pc_enc = make_linear(&cpu, 32, 16, 802);

    let model = Arc::new(
        ModelGraphBuilder::new(cfg, cpu.device().handle())
            .unwrap()
            .add_unary_subnet(NetRole::BACKBONE, backbone.clone())
            .unwrap()
            .add_unary_subnet(NetRole::POINT_CLOUD_ENCODER, pc_enc.clone())
            .unwrap()
            .build()
            .unwrap(),
    );

    let bb_w_id = model.unified_paths().require_id("backbone::weight").unwrap();
    let pc_w_id = model
        .unified_paths()
        .require_id("point_cloud_encoder::weight")
        .unwrap();

    // 1. Run Layer 3b N-Shadow SQNR forensics on BOTH BACKBONE and POINT_CLOUD_ENCODER weights!
    let qf = synop_inspect::QuantSensitivityForensics::new(
        vec![
            QuantScheme::Nvfp4E2M1,
            QuantScheme::GgufQ4_0,
            QuantScheme::GgufQ8_0,
        ],
        ScalarDType::BF16,
        20.0,
    )
    .unwrap();
    qf.observe_n_shadow_dense_tap(&cpu, bb_w_id.raw(), &backbone.weight)
        .unwrap();
    qf.observe_n_shadow_dense_tap(&cpu, pc_w_id.raw(), &pc_enc.weight)
        .unwrap();
    let inspect_report = qf.recommend_precision_map(Some(20.0), 10);
    assert_eq!(inspect_report.recommendations.len(), 2);

    // 2. Feed L3b QuantRecommendationReport directly downward into L4 PrecisionMapManager!
    let mut defaults = BTreeMap::new();
    defaults.insert(
        NetRole::BACKBONE,
        QuantRecipePreset::MixedBf16
            .into_entry(NetRole::BACKBONE, None, None, None)
            .unwrap(),
    );
    defaults.insert(
        NetRole::POINT_CLOUD_ENCODER,
        QuantRecipePreset::MixedBf16
            .into_entry(NetRole::POINT_CLOUD_ENCODER, None, None, None)
            .unwrap(),
    );
    let pm = PrecisionMapManager::new(Arc::clone(model.registry()), defaults, vec![]).unwrap();
    // First apply to BACKBONE -> updates backbone::weight to SQNR-recommended BlockQuantized scheme!
    let receipt_bb = pm
        .apply_inspect_sqnr_report(NetRole::BACKBONE, &inspect_report)
        .unwrap();
    assert!(receipt_bb.updated_param_count >= 1);
    let bb_entry = pm.resolve_4domain(NetRole::BACKBONE, bb_w_id).unwrap();
    assert!(
        matches!(bb_entry.weight_format, StorageFormat::BlockQuantized(_)),
        "expected BACKBONE weight quantized by L3b SQNR feedback, got {:?}",
        bb_entry.weight_format
    );

    // Stale/duplicate epoch MUST be rejected (monotonic feedback epoch guard)!
    assert!(matches!(
        pm.apply_inspect_sqnr_report(NetRole::POINT_CLOUD_ENCODER, &inspect_report),
        Err(ModelError::EpochMismatch { .. })
    ));

    // Next apply with monotonic report_epoch=11 to POINT_CLOUD_ENCODER -> GATE-07 MUST preserve FP32 coordinate pin!
    let inspect_report_ep11 = qf.recommend_precision_map(Some(20.0), 11);
    let receipt_pc = pm
        .apply_inspect_sqnr_report(NetRole::POINT_CLOUD_ENCODER, &inspect_report_ep11)
        .unwrap();
    assert!(
        receipt_pc.pinned_coord_preserved >= 1,
        "GATE-07 FP32 coordinate pin was NOT preserved!"
    );
    let pc_entry = pm
        .resolve_4domain(NetRole::POINT_CLOUD_ENCODER, pc_w_id)
        .unwrap();
    assert_eq!(pc_entry.weight_format, StorageFormat::Dense(ScalarDType::F32));
    assert!(pc_entry.fp32_coord_pinned);

    println!(
        "[L3b -> L4 Bridge CPU] BACKBONE={:?} | POINT_CLOUD_ENCODER={:?} (GATE-07 pinned_preserved={})",
        bb_entry.weight_format, pc_entry.weight_format, receipt_pc.pinned_coord_preserved
    );
}

#[test]
fn test_l3_param_overlay_spi_recursive_sequential_qlora_and_custom_quant_l3b_to_l4() {
    use synop_dtype::{
        CustomQuantId, CustomQuantRegistry, QuantCodecError, QuantCodecPair, RoundingMode,
        ScaleStorageMode,
    };
    use synop_nn::{RmsNorm, Sequential};

    struct ModelSym8Codec {
        id: CustomQuantId,
    }
    impl QuantCodecPair for ModelSym8Codec {
        fn storage_format(&self) -> StorageFormat {
            StorageFormat::CustomQuant(self.id)
        }
        fn block_elements(&self) -> usize { 16 }
        fn block_bytes(&self) -> usize { 16 }
        fn scale_storage_mode(&self) -> ScaleStorageMode { ScaleStorageMode::SplitScaleBuffer }
        fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> { Ok(numel) }
        fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> { Ok(numel / 16) }
        fn encode_from_f32(&self, src: &[f32], dst: &mut [u8], s_out: &mut [f32], _r: RoundingMode) -> Result<(), QuantCodecError> {
            for b in 0..(src.len() / 16) {
                let ch = &src[b * 16..(b + 1) * 16];
                let amax = ch.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
                s_out[b] = sc;
                for i in 0..16 {
                    dst[b * 16 + i] = ((ch[i] / sc).round().clamp(-127.0, 127.0) as i8) as u8;
                }
            }
            Ok(())
        }
        fn decode_to_f32(&self, src: &[u8], scale: &[f32], dst: &mut [f32]) -> Result<(), QuantCodecError> {
            for b in 0..(dst.len() / 16) {
                let sc = scale[b];
                for i in 0..16 {
                    dst[b * 16 + i] = (src[b * 16 + i] as i8 as f32) * sc;
                }
            }
            Ok(())
        }
        fn dot_f32(&self, q_lhs: &[u8], s_lhs: &[f32], rhs: &[f32]) -> Result<f32, QuantCodecError> {
            let mut dec = vec![0.0f32; rhs.len()];
            self.decode_to_f32(q_lhs, s_lhs, &mut dec)?;
            Ok(dec.iter().zip(rhs.iter()).map(|(&a, &b)| a * b).sum())
        }
    }

    let cq_id = CustomQuantId::oot(0x0071).unwrap();
    CustomQuantRegistry::register(
        cq_id,
        "l4_sym8_b16",
        QuantScheme::GgufQ8_0.block_spec(),
        Arc::new(ModelSym8Codec { id: cq_id }),
    )
    .unwrap();

    let cpu = ComputeContext::cpu(2).unwrap();
    let Some(gpu) = try_cuda_ctx() else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let cfg = ModelConfig::simple_decoder(16, 16, 2, 2);

    // =========================================================================
    // 1. Recursive Layer 3 ParamOverlay SPI inside ModelInstance:
    //    Sequential([Linear(16->16), RmsNorm(16), Linear(16->8)]) with ZERO concrete downcasting!
    // =========================================================================
    let make_seq = |c: &ComputeContext| {
        let l0 = Linear {
            weight: DenseTensor::from_f32_slice(c, &[16, 16], &det_vec(256, 8101, 0.25)).unwrap(),
            bias: Some(DenseTensor::from_f32_slice(c, &[16], &det_vec(16, 8102, 0.05)).unwrap()),
            in_features: 16,
            out_features: 16,
        };
        let rn = RmsNorm::new(c, 16, 1e-5).unwrap();
        let l2 = Linear {
            weight: DenseTensor::from_f32_slice(c, &[8, 16], &det_vec(128, 8103, 0.25)).unwrap(),
            bias: None,
            in_features: 16,
            out_features: 8,
        };
        Arc::new(Sequential::new(vec![]).push(l0).push(rn).push(l2))
    };

    let seq_gpu = make_seq(&gpu);
    let model_seq = ModelGraphBuilder::new(cfg, gpu.device().handle())
        .unwrap()
        .add_unary_subnet(NetRole::BACKBONE, seq_gpu)
        .unwrap()
        .build()
        .unwrap();

    let w0_id = model_seq.unified_paths().id_of("backbone::0.weight").unwrap();
    let w2_id = model_seq.unified_paths().id_of("backbone::2.weight").unwrap();
    let bank_seq = Arc::new(
        WeightBufferBinder::new(Arc::clone(model_seq.registry()))
            .with_full_coverage(false)
            .bind_batch_tensors(&[], Vec::new(), 1)
            .unwrap(),
    );
    let ab_seq = AdapterBank::new(Arc::clone(model_seq.registry()), bank_seq, None, 8).unwrap();

    let aid_seq = AdapterId::new(10).unwrap();
    let a0 = DenseTensor::from_f32_slice(&gpu, &[4, 16], &det_vec(64, 8104, 0.4)).unwrap();
    let b0 = DenseTensor::from_f32_slice(&gpu, &[16, 4], &det_vec(64, 8105, 0.4)).unwrap();
    let a2 = DenseTensor::from_f32_slice(&gpu, &[2, 16], &det_vec(32, 8106, 0.4)).unwrap();
    let b2 = DenseTensor::from_f32_slice(&gpu, &[8, 2], &det_vec(16, 8107, 0.4)).unwrap();
    ab_seq
        .register_adapter(
            AdapterSlot::new(
                aid_seq,
                "recursive-seq-lora",
                AdapterKind::LoRa,
                NetRole::BACKBONE,
                vec![
                    AdapterLayerWeights::new_lora(
                        AdapterWeightSpec::lora(w0_id, 4, 16, 16, 8.0, ScalarDType::F32),
                        a0,
                        b0,
                    )
                    .unwrap(),
                    AdapterLayerWeights::new_lora(
                        AdapterWeightSpec::lora(w2_id, 2, 16, 8, 4.0, ScalarDType::F32),
                        a2,
                        b2,
                    )
                    .unwrap(),
                ],
            )
            .unwrap(),
        )
        .unwrap();

    let x_seq = DenseTensor::from_f32_slice(&gpu, &[3, 16], &det_vec(48, 8108, 1.0)).unwrap();
    let y_seq_base = model_seq
        .forward_role_unary_with_overlay(&gpu, NetRole::BACKBONE, &x_seq, Some(&ab_seq))
        .unwrap()
        .to_f32_vec(&gpu)
        .unwrap();
    ab_seq.swap_active_adapter(Some(aid_seq)).unwrap();
    let y_seq_lora = model_seq
        .forward_role_unary_with_overlay(&gpu, NetRole::BACKBONE, &x_seq, Some(&ab_seq))
        .unwrap()
        .to_f32_vec(&gpu)
        .unwrap();
    let seq_delta = max_abs_diff(&y_seq_base, &y_seq_lora);
    assert!(
        seq_delta > 0.1,
        "Recursive Sequential LoRA overlay had no effect! delta={seq_delta:e}"
    );

    // =========================================================================
    // 2. Real QLoRA over frozen BlockQuantized(Q8_0) & OOT CustomQuant(0x8071) base weights!
    // =========================================================================
    let lin_f32_cpu = Linear {
        weight: DenseTensor::from_f32_slice(&cpu, &[16, 32], &det_vec(512, 8110, 0.35)).unwrap(),
        bias: Some(DenseTensor::from_f32_slice(&cpu, &[16], &det_vec(16, 8111, 0.1)).unwrap()),
        in_features: 32,
        out_features: 16,
    };
    let lin_cq_cpu = Arc::new(lin_f32_cpu.quantize_custom(&cpu, cq_id).unwrap());
    let lin_cq_gpu = Arc::new(Linear {
        weight: lin_cq_cpu.weight.to_device(&cpu, &gpu).unwrap(),
        bias: lin_cq_cpu.bias.as_ref().map(|b| b.to_device(&cpu, &gpu).unwrap()),
        in_features: 32,
        out_features: 16,
    });
    let lin_cq_gpu_mod: Arc<dyn synop_nn::UnaryModule> = lin_cq_gpu.clone();
    let model_q = ModelGraphBuilder::new(cfg, gpu.device().handle())
        .unwrap()
        .add_unary_subnet(NetRole::BACKBONE, lin_cq_gpu_mod)
        .unwrap()
        .build()
        .unwrap();
    let qw_id = model_q.unified_paths().id_of("backbone::weight").unwrap();
    let bank_q = Arc::new(
        WeightBufferBinder::new(Arc::clone(model_q.registry()))
            .bind_batch_tensors(
                &[
                    (qw_id, lin_cq_gpu.weight.clone()),
                    (
                        model_q.unified_paths().id_of("backbone::bias").unwrap(),
                        lin_cq_gpu.bias.as_ref().unwrap().clone(),
                    ),
                ],
                Vec::new(),
                1,
            )
            .unwrap(),
    );
    let ab_q = AdapterBank::new(Arc::clone(model_q.registry()), Arc::clone(&bank_q), None, 8).unwrap();
    let aid_q = AdapterId::new(11).unwrap();
    let qa = DenseTensor::from_f32_slice(&gpu, &[4, 32], &det_vec(128, 8112, 0.3)).unwrap();
    let qb = DenseTensor::from_f32_slice(&gpu, &[16, 4], &det_vec(64, 8113, 0.3)).unwrap();
    let mut qlora_spec = AdapterWeightSpec::lora(qw_id, 4, 32, 16, 8.0, ScalarDType::F32);
    qlora_spec.kind = AdapterKind::QLoRa;
    ab_q.register_adapter(
        AdapterSlot::new(
            aid_q,
            "custom-quant-qlora",
            AdapterKind::QLoRa,
            NetRole::BACKBONE,
            vec![AdapterLayerWeights::new_lora(qlora_spec, qa, qb).unwrap()],
        )
        .unwrap(),
    )
    .unwrap();

    let x_q = DenseTensor::from_f32_slice(&gpu, &[2, 32], &det_vec(64, 8114, 1.0)).unwrap();
    // Without active adapter -> runs directly through Layer 3 Linear -> Layer 1 quant_matmul(CustomQuant)!
    let y_q_base = model_q
        .forward_role_unary_with_overlay(&gpu, NetRole::BACKBONE, &x_q, Some(&ab_q))
        .unwrap()
        .to_f32_vec(&gpu)
        .unwrap();
    // Activate QLoRA -> ephemeral Layer 1 dequantize(CustomQuant) + (alpha/r) B @ A (0B base mutation!)
    ab_q.swap_active_adapter(Some(aid_q)).unwrap();
    let y_q_qlora = model_q
        .forward_role_unary_with_overlay(&gpu, NetRole::BACKBONE, &x_q, Some(&ab_q))
        .unwrap()
        .to_f32_vec(&gpu)
        .unwrap();
    let qlora_delta = max_abs_diff(&y_q_base, &y_q_qlora);
    assert!(qlora_delta > 0.05, "QLoRA over CustomQuant had no effect!");
    // Frozen base weight in WeightBank MUST remain untouched CustomQuant (INV-5)!
    assert_eq!(
        bank_q.require(qw_id).unwrap().storage_format(),
        StorageFormat::CustomQuant(cq_id)
    );

    // =========================================================================
    // 3. L3b CustomQuant SQNR -> L4 PrecisionMapManager + R6 Guard + GATE-07 Pin!
    // =========================================================================
    let m_pin = ModelGraphBuilder::new(cfg, cpu.device().handle())
        .unwrap()
        .add_unary_subnet(NetRole::BACKBONE, make_linear(&cpu, 32, 16, 8120))
        .unwrap()
        .add_unary_subnet(NetRole::POINT_CLOUD_ENCODER, make_linear(&cpu, 3, 16, 8121))
        .unwrap()
        .build()
        .unwrap();
    let bb_id = m_pin.unified_paths().id_of("backbone::weight").unwrap();
    let pc_id = m_pin.unified_paths().id_of("point_cloud_encoder::weight").unwrap();

    let qf = synop_inspect::QuantSensitivityForensics::new(
        vec![QuantScheme::GgufQ8_0],
        ScalarDType::BF16,
        35.0,
    )
    .unwrap()
    .with_custom_quants(vec![cq_id]);
    let sample = DenseTensor::from_f32_slice(&cpu, &[16, 32], &det_vec(512, 8122, 1.0)).unwrap();
    qf.observe_n_shadow_dense_tap(&cpu, bb_id.raw(), &sample).unwrap();
    qf.observe_n_shadow_dense_tap(&cpu, pc_id.raw(), &sample).unwrap();
    let rep_bb = qf.recommend_precision_map(Some(35.0), 1);

    let mut defaults = BTreeMap::new();
    defaults.insert(
        NetRole::BACKBONE,
        QuantRecipePreset::Fp32Strict
            .into_entry(NetRole::BACKBONE, None, None, None)
            .unwrap(),
    );
    defaults.insert(
        NetRole::POINT_CLOUD_ENCODER,
        QuantRecipePreset::Fp32Strict
            .into_entry(NetRole::POINT_CLOUD_ENCODER, None, None, None)
            .unwrap(),
    );
    let pm = PrecisionMapManager::new(Arc::clone(m_pin.registry()), defaults, vec![]).unwrap();
    pm.apply_inspect_sqnr_report(NetRole::BACKBONE, &rep_bb).unwrap();
    let bb_entry = pm.resolve_4domain(NetRole::BACKBONE, bb_id).unwrap();
    assert_eq!(bb_entry.weight_format, StorageFormat::CustomQuant(cq_id));

    // R6 Hard Grad-Disconnect Gate MUST reject trainable CustomQuant without QatStePolicy!
    assert!(matches!(
        bb_entry.validate_grad_contract("backbone::weight", true),
        Err(ModelError::GradContractViolation { .. })
    ));

    // GATE-07 MUST still pin POINT_CLOUD_ENCODER to Dense(F32) even against CustomQuant feedback!
    let rep_pc = qf.recommend_precision_map(Some(35.0), 2);
    let receipt_pc = pm
        .apply_inspect_sqnr_report(NetRole::POINT_CLOUD_ENCODER, &rep_pc)
        .unwrap();
    assert!(receipt_pc.pinned_coord_preserved >= 1);
    assert_eq!(
        pm.resolve_4domain(NetRole::POINT_CLOUD_ENCODER, pc_id).unwrap().weight_format,
        StorageFormat::Dense(ScalarDType::F32)
    );

    // WeightShardEntry FLAG_CUSTOM_QUANT check (48B layout preserved)
    let shard_entry = synop_model::WeightShardEntry::new(
        qw_id,
        0,
        0,
        512,
        512,
        StorageFormat::CustomQuant(cq_id),
        2,
    );
    assert_ne!(shard_entry.flags & synop_model::WeightShardEntry::FLAG_CUSTOM_QUANT, 0);

    // =========================================================================
    // 4. QuantizedMemoryWeightSource split-scale hydration (CustomQuant 0x8071 CPU -> GPU)
    // =========================================================================
    let qsrc = synop_model::QuantizedMemoryWeightSource::from_named_tensors(
        model_q.registry(),
        "weights_cq.bin",
        &cpu,
        &[
            ("backbone::weight", &lin_cq_cpu.weight),
            ("backbone::bias", lin_cq_cpu.bias.as_ref().unwrap()),
        ],
    )
    .unwrap();
    let hydrated_bank = WeightBufferBinder::new(Arc::clone(model_q.registry()))
        .bind_from_source(&gpu, &qsrc, 2)
        .unwrap();
    let hydrated_w = hydrated_bank.require(qw_id).unwrap();
    assert_eq!(hydrated_w.storage_format(), StorageFormat::CustomQuant(cq_id));
    assert_eq!(
        hydrated_w.quant_scales_to_vec(&gpu).unwrap(),
        lin_cq_cpu.weight.quant_scales_to_vec(&cpu).unwrap()
    );
    assert_eq!(
        hydrated_w.dequantize(&gpu, ScalarDType::F32).unwrap().to_f32_vec(&gpu).unwrap(),
        lin_cq_cpu.weight.dequantize(&cpu, ScalarDType::F32).unwrap().to_f32_vec(&cpu).unwrap()
    );

    // =========================================================================
    // 5. Layer 0 AccumulationPolicyTable -> PrecisionScope::from_layer0_policy & custom_quant
    // =========================================================================
    let sc_f64 = synop_model::PrecisionScope::from_layer0_policy(ScalarDType::F64);
    assert_eq!(sc_f64.accum_dtype, ScalarDType::F64);
    assert_eq!(sc_f64.norm_accum_dtype, ScalarDType::F64);
    let sc_bf16 = synop_model::PrecisionScope::from_layer0_policy(ScalarDType::BF16);
    assert_eq!(sc_bf16.accum_dtype, ScalarDType::F32);
    let cq_entry = synop_model::PathPrecisionEntry::custom_quant(
        cq_id,
        NetRole::BACKBONE,
        16,
        sc_bf16,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(cq_entry.weight_format, StorageFormat::CustomQuant(cq_id));
    assert!(cq_entry.validate_grad_contract("backbone::weight", true).is_err());

    // =========================================================================
    // 6. ModalityRouter::encode_and_project_with_overlay + Conv1d/BatchNorm1d ParamOverlay SPI
    // =========================================================================
    let vis_lin = make_linear(&gpu, 8, 16, 8130);
    let vis_mod: Arc<dyn synop_nn::UnaryModule> = vis_lin.clone();
    let m_mm = Arc::new(
        ModelGraphBuilder::new(cfg, gpu.device().handle())
            .unwrap()
            .add_unary_subnet(NetRole::BACKBONE, make_linear(&gpu, 16, 16, 8131))
            .unwrap()
            .add_unary_subnet(NetRole::VISION_ENCODER, vis_mod)
            .unwrap()
            .build()
            .unwrap(),
    );
    let vw_id = m_mm.unified_paths().id_of("vision_encoder::weight").unwrap();
    let bank_mm = Arc::new(
        WeightBufferBinder::new(Arc::clone(m_mm.registry()))
            .with_full_coverage(false)
            .bind_batch_tensors(&[(vw_id, vis_lin.weight.clone())], Vec::new(), 1)
            .unwrap(),
    );
    let ab_mm = AdapterBank::new(Arc::clone(m_mm.registry()), bank_mm, None, 4).unwrap();
    let aid_mm = AdapterId::new(12).unwrap();
    let va = DenseTensor::from_f32_slice(&gpu, &[2, 8], &det_vec(16, 8132, 0.5)).unwrap();
    let vb = DenseTensor::from_f32_slice(&gpu, &[16, 2], &det_vec(32, 8133, 0.5)).unwrap();
    ab_mm
        .register_adapter(
            AdapterSlot::new(
                aid_mm,
                "vision-lora",
                AdapterKind::LoRa,
                NetRole::VISION_ENCODER,
                vec![AdapterLayerWeights::new_lora(
                    AdapterWeightSpec::lora(vw_id, 2, 8, 16, 4.0, ScalarDType::F32),
                    va,
                    vb,
                )
                .unwrap()],
            )
            .unwrap(),
        )
        .unwrap();
    let codecs_mm = Arc::new(ModalityCodecRegistry::new());
    let router_mm = ModalityRouter::new(
        Arc::clone(&m_mm),
        codecs_mm,
        vec![EncoderProjectorBridge::new(
            ModalityKind::VisionPatchVideo,
            NetRole::VISION_ENCODER,
            None,
            NetRole::BACKBONE,
            16,
        )
        .unwrap()],
        NetRole::BACKBONE,
    )
    .unwrap();
    let vis_in = DenseTensor::from_f32_slice(&gpu, &[3, 8], &det_vec(24, 8134, 1.0)).unwrap();
    let vis_pay = ModalityPayload::new(ModalityKind::VisionPatchVideo, vis_in).unwrap();
    let vis_hash = ModalityHash::NONE;
    let mm_base = router_mm
        .encode_and_project_with_overlay(&gpu, &[(vis_pay.clone(), vis_hash)], None, Some(&ab_mm))
        .unwrap()
        .embeddings
        .to_f32_vec(&gpu)
        .unwrap();
    ab_mm.swap_active_adapter(Some(aid_mm)).unwrap();
    let mm_lora = router_mm
        .encode_and_project_with_overlay(&gpu, &[(vis_pay, vis_hash)], None, Some(&ab_mm))
        .unwrap()
        .embeddings
        .to_f32_vec(&gpu)
        .unwrap();
    let mm_delta = max_abs_diff(&mm_base, &mm_lora);
    assert!(mm_delta > 0.05, "ModalityRouter overlay had no effect! delta={mm_delta:e}");

    // Verify Conv1d + BatchNorm1d inside Sequential resolve ParamOverlay cleanly!
    let mut rng_c = synop_nn::SplitMix64::new(8140);
    let c1d = synop_nn::Conv1d::new(&cpu, 4, 4, 3, 1, 1, 1, 1, true, &mut rng_c).unwrap();
    let bn1d = synop_nn::BatchNorm1d::new(&cpu, 4, 0.1, 1e-5).unwrap();
    let seq_1d = Sequential::new(vec![]).push(c1d).push(bn1d);
    struct DoubleScaleOverlay;
    impl synop_nn::ParamOverlay for DoubleScaleOverlay {
        fn resolve(
            &self,
            ctx: &ComputeContext,
            rel_path: &str,
            base: &DenseTensor,
        ) -> synop_compute::ComputeResult<DenseTensor> {
            if rel_path == "0.weight" {
                let mut v = base.to_f32_vec(ctx)?;
                for x in &mut v { *x *= 2.0; }
                let dims: Vec<i64> = (0..base.rank()).map(|i| base.dims()[i] as i64).collect();
                DenseTensor::from_f32_slice(ctx, &dims, &v)
            } else {
                Ok(base.clone())
            }
        }
    }
    let x1d = DenseTensor::from_f32_slice(&cpu, &[1, 4, 6], &det_vec(24, 8141, 1.0)).unwrap();
    let y1d_base = synop_nn::UnaryModule::forward_infer(&seq_1d, &cpu, &x1d)
        .unwrap()
        .to_f32_vec(&cpu)
        .unwrap();
    let y1d_ov = synop_nn::UnaryModule::forward_infer_with_overlay(
        &seq_1d,
        &cpu,
        &x1d,
        "",
        &DoubleScaleOverlay,
    )
    .unwrap()
    .to_f32_vec(&cpu)
    .unwrap();
    assert!(max_abs_diff(&y1d_base, &y1d_ov) > 0.05);

    gpu.allocator().empty_cache();
    println!(
        "[L3->L4 Unified Interop CPU+GPU] Recursive Sequential LoRA delta={seq_delta:.4} | QLoRA-over-CustomQuant(0x8071) delta={qlora_delta:.4} | SplitScale Hydrate BIT-EXACT | ModalityRouter LoRA delta={mm_delta:.4} | Conv1d+BN1d Overlay + L0 AccumPolicy OK"
    );
}
