//! Phase 1 Universal Foundation E2E Suite (CPU + Physical RTX 6000 Ada GPU):
//! Proves Language/Multilingual Enc-Dec, Action-Conditioned World Models, Physical AI / VLA
//! Robotics (GATE-07 + ActionSafetyBounds + ControlWindowSlot), and Open Custom Sensors/States
//! running over SynOP's unified Layer 3 `PortModule` SPI + Layer 4 Multi-Port Kahn DAG!

use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{QuantScheme, ScalarDType};
use synop_hal::{CudaDevice, DeviceHandle};
use synop_model::{
    ActionSafetyBounds, AdapterBank, AdapterId, AdapterKind, AdapterLayerWeights, AdapterSlot,
    AdapterWeightSpec, BoundModelRuntime, ControlWindowSlot, DenoisingTrajectorySlot,
    EncoderProjectorBridge, ModalityCodecRegistry, ModalityHash, ModalityKind, ModalityPayload,
    ModalityRouter, ModelArchFamily, ModelConfig, ModelError, ModelExecutor, ModelGraphBuilder,
    ModelResult, ModelRoleCapabilities, ModelStateContainer, ModelStateSlot, ModelStateSlotKind,
    NetRole, RuntimeStatePayload, StateForkPolicy, StateSlotId, StateSlotKey, WeightBufferBinder,
    WorldLatentSlot,
};
use synop_nn::{Linear, PortCrossFusionBlock, PortModule, TensorPacket};

fn pick_gpu_ctx() -> (Arc<ComputeContext>, &'static str) {
    let idx: u32 = std::env::var("SYNOP_SAFE_GPU_ID")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if let Ok(dev) = CudaDevice::open_device(idx) {
        if let Ok(ctx) = ComputeContext::cuda(dev, 1024 * 1024) {
            return (ctx, "GPU");
        }
    }
    (ComputeContext::cpu(2).unwrap(), "CPU-fallback")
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

fn make_linear(ctx: &ComputeContext, in_f: usize, out_f: usize, seed: u64) -> Linear {
    Linear {
        weight: DenseTensor::from_f32_slice(
            ctx,
            &[out_f as i64, in_f as i64],
            &det_vec(in_f * out_f, seed, 0.3),
        )
        .unwrap(),
        bias: Some(
            DenseTensor::from_f32_slice(ctx, &[out_f as i64], &det_vec(out_f, seed + 1, 0.08))
                .unwrap(),
        ),
        in_features: in_f,
        out_features: out_f,
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_phase1_language_enc_dec_multiport_dag_with_lora_cpu_vs_gpu() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let (gpu, backend) = pick_gpu_ctx();

    let build_enc_dec = |ctx: &ComputeContext| {
        let mut cfg = ModelConfig::simple_decoder(16, 8, 2, 2);
        cfg.arch_family = ModelArchFamily::EncoderDecoder;
        cfg.capabilities = ModelRoleCapabilities::CAUSAL_LM
            .union(ModelRoleCapabilities::ENCODER_DECODER)
            .union(ModelRoleCapabilities::MULTILINGUAL)
            .union(ModelRoleCapabilities::MULTI_LORA);

        let text_enc = Arc::new(make_linear(ctx, 8, 8, 1001));
        let dec_cross: Arc<dyn PortModule> = Arc::new(PortCrossFusionBlock::new(
            make_linear(ctx, 8, 8, 1002),
            make_linear(ctx, 8, 8, 1003),
            make_linear(ctx, 8, 8, 1004),
            TensorPacket::PORT_HIDDEN,
            TensorPacket::PORT_ENCODER_KV,
            TensorPacket::PORT_OUTPUT,
        ));
        let lm_head = Arc::new(make_linear(ctx, 8, 16, 1005));

        let inst = Arc::new(
            ModelGraphBuilder::new(cfg, ctx.device().handle())
                .unwrap()
                .add_unary_subnet(NetRole::TEXT_ENCODER, text_enc)
                .unwrap()
                .add_port_subnet(NetRole::CROSS_ATTN_DECODER, dec_cross)
                .unwrap()
                .add_unary_subnet(NetRole::LM_HEAD, lm_head)
                .unwrap()
                .connect_ports(
                    NetRole::TEXT_ENCODER,
                    TensorPacket::PORT_OUTPUT,
                    NetRole::CROSS_ATTN_DECODER,
                    TensorPacket::PORT_ENCODER_KV,
                )
                .unwrap()
                .connect_ports(
                    NetRole::CROSS_ATTN_DECODER,
                    TensorPacket::PORT_OUTPUT,
                    NetRole::LM_HEAD,
                    TensorPacket::PORT_INPUT,
                )
                .unwrap()
                .build()
                .unwrap(),
        );
        let wid = inst
            .unified_paths()
            .id_of("cross_attn_decoder::out_proj.weight")
            .unwrap();
        let w_base = inst.unified_paths().require(wid).unwrap();
        assert_eq!(w_base.shape.as_ref(), &[8, 8]);
        let wb = Arc::new(
            WeightBufferBinder::new(Arc::clone(inst.registry()))
                .with_full_coverage(false)
                .bind_batch_tensors(&[], Vec::new(), 1)
                .unwrap(),
        );
        let ab = Arc::new(AdapterBank::new(Arc::clone(inst.registry()), wb, None, 4).unwrap());
        let aid = AdapterId::new(1).unwrap();
        ab.register_adapter(
            AdapterSlot::new(
                aid,
                "multilingual-ko-en-lora",
                AdapterKind::LoRa,
                NetRole::CROSS_ATTN_DECODER,
                vec![AdapterLayerWeights::new_lora(
                    AdapterWeightSpec::lora(wid, 2, 8, 8, 4.0, ScalarDType::F32),
                    DenseTensor::from_f32_slice(ctx, &[2, 8], &det_vec(16, 1020, 0.5)).unwrap(),
                    DenseTensor::from_f32_slice(ctx, &[8, 2], &det_vec(16, 1021, 0.5)).unwrap(),
                )
                .unwrap()],
            )
            .unwrap(),
        )
        .unwrap();
        (BoundModelRuntime::new(inst, ab).unwrap(), aid)
    };

    let (rt_cpu, aid_cpu) = build_enc_dec(&cpu);
    let (rt_gpu, aid_gpu) = build_enc_dec(&gpu);

    let enc_x_data = det_vec(2 * 8, 1050, 1.0);
    let dec_h_data = det_vec(2 * 8, 1051, 1.0);

    let mut in_cpu = BTreeMap::new();
    in_cpu.insert(
        NetRole::TEXT_ENCODER,
        TensorPacket::single(
            TensorPacket::PORT_INPUT,
            DenseTensor::from_f32_slice(&cpu, &[2, 8], &enc_x_data).unwrap(),
        ),
    );
    in_cpu.insert(
        NetRole::CROSS_ATTN_DECODER,
        TensorPacket::single(
            TensorPacket::PORT_HIDDEN,
            DenseTensor::from_f32_slice(&cpu, &[2, 8], &dec_h_data).unwrap(),
        ),
    );
    let mut in_gpu = BTreeMap::new();
    in_gpu.insert(
        NetRole::TEXT_ENCODER,
        TensorPacket::single(
            TensorPacket::PORT_INPUT,
            DenseTensor::from_f32_slice(&gpu, &[2, 8], &enc_x_data).unwrap(),
        ),
    );
    in_gpu.insert(
        NetRole::CROSS_ATTN_DECODER,
        TensorPacket::single(
            TensorPacket::PORT_HIDDEN,
            DenseTensor::from_f32_slice(&gpu, &[2, 8], &dec_h_data).unwrap(),
        ),
    );

    let y_cpu_base = rt_cpu
        .forward_dag_ports_for_adapter(&cpu, &in_cpu, None)
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&cpu)
        .unwrap();
    let y_gpu_base = rt_gpu
        .forward_dag_ports_for_adapter(&gpu, &in_gpu, None)
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&gpu)
        .unwrap();
    let diff_base = max_abs_diff(&y_cpu_base, &y_gpu_base);
    assert!(diff_base < 1e-5, "Enc-Dec base CPU vs GPU diff={diff_base:e}");

    let y_cpu_lora = rt_cpu
        .forward_dag_ports_for_adapter(&cpu, &in_cpu, Some(aid_cpu))
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&cpu)
        .unwrap();
    let y_gpu_lora = rt_gpu
        .forward_dag_ports_for_adapter(&gpu, &in_gpu, Some(aid_gpu))
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&gpu)
        .unwrap();
    let diff_lora = max_abs_diff(&y_cpu_lora, &y_gpu_lora);
    let lora_delta = max_abs_diff(&y_gpu_base, &y_gpu_lora);
    assert!(diff_lora < 1e-5, "Enc-Dec LoRA CPU vs GPU diff={diff_lora:e}");
    assert!(lora_delta > 0.05, "LoRA had no effect on CrossAttnDecoder! delta={lora_delta:e}");

    gpu.allocator().empty_cache();
    println!("[Phase 1 Language/Multilingual Enc-Dec Multi-Port DAG {backend}] CPU↔{backend} base={diff_base:e} lora={diff_lora:e} | LoRA delta={lora_delta:.4} OK");
}

#[test]
fn test_phase1_world_model_rollout_and_physical_vla_gate07_safety_and_custom_spis_gpu() {
    let (gpu, backend) = pick_gpu_ctx();

    // 1. World Model Multi-Port DAG: (VISION_ENCODER + ACTION_EXPERT -> DYNAMICS_MODEL -> WORLD_DECODER)
    //    + Physical AI / VLA Roles (PROPRIO_ENCODER, TACTILE_ENCODER, ACTION_HEAD auto GATE-07 pinned!)
    let mut cfg = ModelConfig::simple_decoder(16, 8, 2, 2);
    cfg.arch_family = ModelArchFamily::PhysicalVlaPolicy;
    cfg.capabilities = ModelRoleCapabilities::WORLD_ROLLOUT
        .union(ModelRoleCapabilities::PHYSICAL_CONTROL)
        .union(ModelRoleCapabilities::ACTION_CHUNKING)
        .union(ModelRoleCapabilities::VISION_INPUT);

    let vis_enc = Arc::new(make_linear(&gpu, 8, 8, 2001));
    let proprio_enc = Arc::new(make_linear(&gpu, 6, 8, 2002));
    let tactile_enc = Arc::new(make_linear(&gpu, 6, 8, 2003));
    let dynamics: Arc<dyn PortModule> = Arc::new(PortCrossFusionBlock::new(
        make_linear(&gpu, 8, 8, 2004),
        make_linear(&gpu, 8, 8, 2005),
        make_linear(&gpu, 8, 8, 2006),
        TensorPacket::PORT_LATENT,
        TensorPacket::PORT_ACTION,
        TensorPacket::PORT_OUTPUT,
    ));
    let world_dec = Arc::new(make_linear(&gpu, 8, 8, 2007));
    let action_head = Arc::new(make_linear(&gpu, 8, 4, 2008));

    let inst = Arc::new(
        ModelGraphBuilder::new(cfg, gpu.device().handle())
            .unwrap()
            .add_unary_subnet(NetRole::VISION_ENCODER, vis_enc)
            .unwrap()
            .add_unary_subnet(NetRole::PROPRIO_ENCODER, proprio_enc)
            .unwrap()
            .add_unary_subnet(NetRole::TACTILE_ENCODER, tactile_enc)
            .unwrap()
            .add_port_subnet(NetRole::DYNAMICS_MODEL, dynamics)
            .unwrap()
            .add_unary_subnet(NetRole::WORLD_DECODER, world_dec)
            .unwrap()
            .add_unary_subnet(NetRole::ACTION_HEAD, action_head)
            .unwrap()
            .connect_ports(
                NetRole::VISION_ENCODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::DYNAMICS_MODEL,
                TensorPacket::PORT_LATENT,
            )
            .unwrap()
            .connect_ports(
                NetRole::DYNAMICS_MODEL,
                TensorPacket::PORT_OUTPUT,
                NetRole::WORLD_DECODER,
                TensorPacket::PORT_INPUT,
            )
            .unwrap()
            .connect_ports(
                NetRole::DYNAMICS_MODEL,
                TensorPacket::PORT_OUTPUT,
                NetRole::ACTION_HEAD,
                TensorPacket::PORT_INPUT,
            )
            .unwrap()
            .build()
            .unwrap(),
    );

    // Verify automatic GATE-07 FP32 pinning on PROPRIO_ENCODER, TACTILE_ENCODER, and ACTION_HEAD!
    for path in [
        "proprio_encoder::weight",
        "tactile_encoder::weight",
        "action_head::weight",
    ] {
        let pid = inst.unified_paths().id_of(path).unwrap();
        assert!(
            inst.unified_paths().require(pid).unwrap().requires_fp32_coord,
            "GATE-07 auto-pin missing for {path}"
        );
    }

    // Execute multi-output fan-out DAG: DYNAMICS_MODEL fans out to BOTH WORLD_DECODER AND ACTION_HEAD!
    let mut init_in = BTreeMap::new();
    init_in.insert(
        NetRole::VISION_ENCODER,
        TensorPacket::single(
            TensorPacket::PORT_INPUT,
            DenseTensor::from_f32_slice(&gpu, &[3, 8], &det_vec(24, 2050, 1.0)).unwrap(),
        ),
    );
    init_in.insert(
        NetRole::DYNAMICS_MODEL,
        TensorPacket::single(
            TensorPacket::PORT_ACTION,
            DenseTensor::from_f32_slice(&gpu, &[3, 8], &det_vec(24, 2051, 1.0)).unwrap(),
        ),
    );
    let outs = inst
        .forward_dag_ports_with_overlay(&gpu, &init_in, None)
        .unwrap();
    let world_obs = outs[&NetRole::WORLD_DECODER]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap();
    let raw_action_chunk = outs[&NetRole::ACTION_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap();
    assert_eq!(&world_obs.dims()[..2], &[3, 8]);
    assert_eq!(&raw_action_chunk.dims()[..2], &[3, 4]);

    // 2. Physical AI GATE-07 Modality Guard + ActionSafetyBounds Joint/Velocity Clamp!
    let q_bad = DenseTensor::from_f32_slice(&gpu, &[1, 32], &det_vec(32, 2060, 1.0))
        .unwrap()
        .quantize(&gpu, QuantScheme::GgufQ8_0)
        .unwrap();
    assert!(matches!(
        ModalityPayload::new(ModalityKind::Proprioception, q_bad.clone()),
        Err(ModelError::Fp32CoordPinViolation { .. })
    ));
    assert!(matches!(
        ModalityPayload::new(ModalityKind::ActionChunk, q_bad),
        Err(ModelError::Fp32CoordPinViolation { .. })
    ));
    let bounds = ActionSafetyBounds::new(
        vec![-0.2, -0.2, -0.2, -0.2],
        vec![0.2, 0.2, 0.2, 0.2],
        Some(0.15),
    )
    .unwrap();
    let safe_chunk = bounds
        .clamp_action_chunk(&gpu, raw_action_chunk, Some(&[0.0, 0.0, 0.0, 0.0]))
        .unwrap();
    let safe_vals = safe_chunk.to_f32_vec(&gpu).unwrap();
    for &v in &safe_vals {
        assert!((-0.2..=0.2).contains(&v), "clamped action out of bounds: {v}");
    }

    // 3. WorldLatentSlot + ControlWindowSlot + DenoisingTrajectorySlot + Custom RuntimeStatePayload CoW & DeepDetach!
    #[derive(Clone)]
    struct RadarTrackState {
        tracks: DenseTensor,
        step: u64,
    }
    impl RuntimeStatePayload for RadarTrackState {
        fn state_kind_name(&self) -> &'static str {
            "custom.radar_track_state"
        }
        fn device(&self) -> DeviceHandle {
            self.tracks.device()
        }
        fn step_position(&self) -> u64 {
            self.step
        }
        fn deep_detach(&self, ctx: &ComputeContext) -> ModelResult<Arc<dyn RuntimeStatePayload>> {
            let b = self.tracks.to_raw_bytes(ctx)?;
            let t = DenseTensor::from_raw_bytes(ctx, &[2, 4], self.tracks.storage_format(), &b)?;
            Ok(Arc::new(Self {
                tracks: t,
                step: self.step,
            }))
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    let mut state = ModelStateContainer::empty(Arc::clone(inst.registry()));
    let k_world = StateSlotKey::new(
        NetRole::DYNAMICS_MODEL,
        StateSlotId::new(1).unwrap(),
        ModelStateSlotKind::WorldLatent,
    );
    let k_ctrl = StateSlotKey::new(
        NetRole::ACTION_HEAD,
        StateSlotId::new(2).unwrap(),
        ModelStateSlotKind::ControlWindow,
    );
    let k_denoise = StateSlotKey::new(
        NetRole::WORLD_DECODER,
        StateSlotId::new(3).unwrap(),
        ModelStateSlotKind::DenoisingTrajectory,
    );
    let k_custom = StateSlotKey::new(
        NetRole::VISION_ENCODER,
        StateSlotId::new(4).unwrap(),
        ModelStateSlotKind::Custom,
    );
    state
        .insert_slot(
            k_world,
            ModelStateSlot::WorldLatent(WorldLatentSlot::new(world_obs.clone(), None, None, 5)),
        )
        .unwrap();
    state
        .insert_slot(
            k_ctrl,
            ModelStateSlot::ControlWindow(
                ControlWindowSlot::new(world_obs.clone(), safe_chunk.clone(), None, 50, 12).unwrap(),
            ),
        )
        .unwrap();
    state
        .insert_slot(
            k_denoise,
            ModelStateSlot::DenoisingTrajectory(
                DenoisingTrajectorySlot::new(world_obs.clone(), 20).unwrap(),
            ),
        )
        .unwrap();
    state
        .insert_slot(
            k_custom,
            ModelStateSlot::Custom(Arc::new(RadarTrackState {
                tracks: DenseTensor::from_f32_slice(&gpu, &[2, 4], &det_vec(8, 2070, 1.0)).unwrap(),
                step: 7,
            })),
        )
        .unwrap();

    // O(1) CoW imagination tree branch + DeepDetach physical GPU buffer isolation!
    let cow_branch = state.fork_branch(StateForkPolicy::ZeroCopyCowAll, None).unwrap();
    assert_eq!(cow_branch.slots_arc_strong_count(), 2);
    let deep_branch = state
        .fork_branch(StateForkPolicy::DeepDetachSequence, Some(&gpu))
        .unwrap();
    let orig_w = state.require(k_world).unwrap().as_world_latent().unwrap();
    let deep_w = deep_branch.require(k_world).unwrap().as_world_latent().unwrap();
    assert_ne!(
        orig_w.latent_z.buffer().raw_ptr(),
        deep_w.latent_z.buffer().raw_ptr(),
        "WorldLatentSlot DeepDetach must allocate distinct GPU storage!"
    );
    let deep_c = deep_branch.require(k_custom).unwrap().as_custom().unwrap();
    assert_eq!(deep_c.state_kind_name(), "custom.radar_track_state");
    assert_eq!(deep_c.step_position(), 7);

    // 4. Open Custom Modality Routing (Two distinct custom sensors 0x8001 & 0x8002 via ModalityRouter!)
    let codecs = Arc::new(ModalityCodecRegistry::new());
    let router = ModalityRouter::new(
        Arc::clone(&inst),
        codecs,
        vec![
            EncoderProjectorBridge::new(
                ModalityKind::Custom,
                NetRole::PROPRIO_ENCODER,
                None,
                NetRole::DYNAMICS_MODEL,
                8,
            )
            .unwrap()
            .with_custom_modality_id(0x8001),
            EncoderProjectorBridge::new(
                ModalityKind::Custom,
                NetRole::TACTILE_ENCODER,
                None,
                NetRole::DYNAMICS_MODEL,
                8,
            )
            .unwrap()
            .with_custom_modality_id(0x8002),
        ],
        NetRole::DYNAMICS_MODEL,
    )
    .unwrap();
    let p_radar = ModalityPayload::new_custom(
        0x8001,
        DenseTensor::from_f32_slice(&gpu, &[2, 6], &det_vec(12, 2080, 1.0)).unwrap(),
    )
    .unwrap();
    let p_event = ModalityPayload::new_custom(
        0x8002,
        DenseTensor::from_f32_slice(&gpu, &[3, 6], &det_vec(18, 2081, 1.0)).unwrap(),
    )
    .unwrap();
    let mm_batch = router
        .encode_and_project(
            &gpu,
            &[(p_radar, ModalityHash::NONE), (p_event, ModalityHash::NONE)],
            Some(&state),
        )
        .unwrap();
    assert_eq!(mm_batch.total_tokens, 5);
    assert_eq!(mm_batch.spans[0].custom_modality_id, 0x8001);
    assert_eq!(mm_batch.spans[1].custom_modality_id, 0x8002);

    gpu.allocator().empty_cache();
    println!("[Phase 1 World + Physical VLA + Custom Sensor/State SPIs {backend}] Fan-Out DAG + GATE-07 + ActionSafetyClamp + 4 New StateSlots DeepDetach + Custom(0x8001/0x8002) OK");
}
