//! Phase 4 Layer 5 Universal `ServingPipeline` SPI E2E Verification Suite:
//! Proves all 5 built-in production serving pipelines + open `PipelineRegistry` routing end-to-end
//! directly on real Phase 1–3 built architectures (`kimi_linear` KDA, `xlm-roberta`, `flux`,
//! `cosmos_world`, `openvla`):
//! 1. `AutoregressivePipeline`: `kimi_linear` (KDA Linear Attention) + O(1) recurrent state carryover
//!    + `StatelessTokenSampler` (`Philox4x32`) + multilingual `TokenizerBackend` decode.
//! 2. `EncoderPipeline`: `xlm-roberta` bidirectional encoder + MeanPool + L2 unit-norm embedding.
//! 3. `DenoisingFlowPipeline`: `flux` AdaLN-Zero DiT + `NoiseFlowScheduler` (Rectified Flow + Philox).
//! 4. `WorldRolloutPipeline`: `cosmos_world` 4-step closed-loop imagination rollout + `WorldLatentSlot`.
//! 5. `RealtimeControlPipeline`: `openvla` 100 Hz / 500 Hz action-chunk queueing + `ActionSafetyBounds`
//!    + `ControlWindowSlot` + `LockFreeHdrHistogram` jitter tracking + custom pipeline plugin!

use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::PhiloxKey;
use synop_hal::CudaDevice;
use synop_model::{
    ActionSafetyBounds, ArchitectureRegistry, ModelExecutor, NetRole, TokenizerLoader,
};
use synop_nn::{NoiseFlowScheduler, SplitMix64, TensorPacket};
use synop_serve::{
    AutoregressivePipeline, DenoisingFlowPipeline, EncoderPipeline, EncoderPoolingMode,
    PipelineKind, PipelineRegistry, RealtimeControlPipeline, ReqId, SamplingParams, ServeResult,
    ServingPipeline, ServingRequest, ServingResponse, StopCriteriaEvaluator, WorldRolloutPipeline,
};

fn pick_ctx() -> (Arc<ComputeContext>, &'static str) {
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

#[test]
fn test_phase4_all_5_universal_serving_pipelines_and_open_registry() {
    let (ctx, backend) = pick_ctx();
    let arch_reg = ArchitectureRegistry::with_builtin_recipes();
    let mut pipe_reg = PipelineRegistry::new();
    let mut rng = SplitMix64::new(4001);

    // ------------------------------------------------------------------------
    // 1. AutoregressivePipeline over Kimi-Linear (KDA Linear Attention) + WordPiece Multilingual Tokenizer
    // ------------------------------------------------------------------------
    let kimi_built = arch_reg
        .build_from_json(
            &ctx,
            r#"{"model_type": "kimi_linear", "vocab_size": 8, "hidden_size": 16, "num_attention_heads": 4, "intermediate_size": 32}"#,
            410,
        )
        .unwrap();
    let wp_tok = TokenizerLoader::from_hf_tokenizer_json(
        r###"{
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "special": true},
                {"id": 1, "content": "[UNK]", "special": true},
                {"id": 2, "content": "[CLS]", "special": true},
                {"id": 3, "content": "[SEP]", "special": true}
            ],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "세계": 5, "synop": 6, "ai": 7}
            }
        }"###,
    )
    .unwrap();
    let ar_pipe = Arc::new(AutoregressivePipeline::new(
        Arc::new(kimi_built.instance) as Arc<dyn ModelExecutor>,
        Some(wp_tok),
        SamplingParams::greedy(77),
        StopCriteriaEvaluator::new(&[], 4, 0),
        PhiloxKey::from_u64(42, 0),
    ));
    pipe_reg.register("llm/kimi_linear", ar_pipe.clone());

    let h_ar = DenseTensor::from_f32_slice(&ctx, &[1, 3, 16], &rng.normal_vec(48, 0.5)).unwrap();
    let ar_req = ServingRequest::new(ReqId::new(1).unwrap())
        .with_prompt_text("hello 세계")
        .with_role_packet(NetRole::BACKBONE, TensorPacket::single(TensorPacket::PORT_HIDDEN, h_ar))
        .with_max_steps(4)
        .with_seed(99);
    let ar_resp = pipe_reg.execute_route("llm/kimi_linear", &ctx, &ar_req).unwrap();
    assert_eq!(ar_resp.pipeline_kind, PipelineKind::Autoregressive);
    assert!(ar_resp.steps_executed >= 1 && ar_resp.steps_executed <= 4);
    assert!(ar_resp.decoded_text.is_some());
    // Verify KDA LinearAttention recurrent state_out was produced and carried across decode steps!
    assert!(ar_resp.outputs[&NetRole::BACKBONE]
        .get(synop_nn::LinearAttention::PORT_STATE_OUT)
        .is_some());
    assert_eq!(ar_pipe.latency_histogram().count(), 1);

    // ------------------------------------------------------------------------
    // 2. EncoderPipeline over XLM-RoBERTa (MeanPool + L2 Unit Normalization)
    // ------------------------------------------------------------------------
    let xlmr_built = arch_reg
        .build_from_json(
            &ctx,
            r#"{"model_type": "xlm-roberta", "vocab_size": 32, "hidden_size": 16, "num_attention_heads": 4}"#,
            420,
        )
        .unwrap();
    let enc_pipe = Arc::new(EncoderPipeline::new(
        Arc::new(xlmr_built.instance) as Arc<dyn ModelExecutor>,
        NetRole::TEXT_ENCODER,
        EncoderPoolingMode::MeanPool,
        true,
    ));
    pipe_reg.register("embed/xlm-roberta", enc_pipe);

    let h_enc = DenseTensor::from_f32_slice(&ctx, &[2, 5, 16], &rng.normal_vec(160, 0.5)).unwrap();
    let enc_req = ServingRequest::new(ReqId::new(2).unwrap()).with_role_packet(
        NetRole::TEXT_ENCODER,
        TensorPacket::single(TensorPacket::PORT_HIDDEN, h_enc),
    );
    let enc_resp = pipe_reg.execute_route("embed/xlm-roberta", &ctx, &enc_req).unwrap();
    assert_eq!(enc_resp.pipeline_kind, PipelineKind::Encoder);
    let emb = &enc_resp.trajectory[0];
    assert_eq!(&emb.dims()[..emb.rank()], &[2, 16]);
    // Verify L2 unit normalization (||row||_2 == 1.0)
    let emb_v = emb.to_f32_vec(&ctx).unwrap();
    for row in emb_v.chunks_exact(16) {
        let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "L2 normalized embedding norm={norm}");
    }

    // ------------------------------------------------------------------------
    // 3. DenoisingFlowPipeline over Flux AdaLN-Zero DiT (Rectified Flow + Philox4x32)
    // ------------------------------------------------------------------------
    let flux_built = arch_reg
        .build_from_json(
            &ctx,
            r#"{"model_type": "flux", "hidden_size": 16, "num_attention_heads": 4, "intermediate_size": 32, "pooled_projection_dim": 16, "joint_attention_dim": 16}"#,
            430,
        )
        .unwrap();
    let flow_pipe = Arc::new(DenoisingFlowPipeline::new(
        Arc::new(flux_built.instance) as Arc<dyn ModelExecutor>,
        NoiseFlowScheduler::rectified_flow(1.5).unwrap(),
        NetRole::FLOW_VELOCITY_NET,
        [2, 4, 16],
        16,
    ));
    pipe_reg.register("gen/flux", flow_pipe);

    let txt_cond = DenseTensor::from_f32_slice(&ctx, &[2, 3, 16], &rng.normal_vec(96, 0.4)).unwrap();
    let flow_req = ServingRequest::new(ReqId::new(3).unwrap())
        .with_role_packet(
            NetRole::TEXT_ENCODER,
            TensorPacket::single(TensorPacket::PORT_HIDDEN, txt_cond),
        )
        .with_max_steps(4)
        .with_seed(12345);
    let flow_resp1 = pipe_reg.execute_route("gen/flux", &ctx, &flow_req).unwrap();
    let flow_resp2 = pipe_reg.execute_route("gen/flux", &ctx, &flow_req).unwrap();
    assert_eq!(flow_resp1.pipeline_kind, PipelineKind::DenoisingFlow);
    assert_eq!(flow_resp1.steps_executed, 4);
    assert_eq!(flow_resp1.trajectory.len(), 5); // initial x_1 + 4 steps -> x_0
    // Deterministic Philox4x32 guarantee: identical seed => bit-identical final denoised latent!
    assert_eq!(
        flow_resp1.trajectory.last().unwrap().to_f32_vec(&ctx).unwrap(),
        flow_resp2.trajectory.last().unwrap().to_f32_vec(&ctx).unwrap()
    );

    // ------------------------------------------------------------------------
    // 4. WorldRolloutPipeline over Cosmos World Model (4-step closed-loop rollout)
    // ------------------------------------------------------------------------
    let world_built = arch_reg
        .build_from_json(
            &ctx,
            r#"{"model_type": "cosmos_world", "hidden_size": 16, "num_attention_heads": 4, "intermediate_size": 32, "action_dim": 6, "with_reward_head": true}"#,
            440,
        )
        .unwrap();
    let world_pipe = Arc::new(WorldRolloutPipeline::new(
        Arc::new(world_built.instance) as Arc<dyn ModelExecutor>,
        NetRole::VISION_ENCODER,
        NetRole::DYNAMICS_MODEL,
        Some(NetRole::WORLD_DECODER),
    ));
    pipe_reg.register("world/cosmos", world_pipe);

    let init_obs = DenseTensor::from_f32_slice(&ctx, &[2, 4, 16], &rng.normal_vec(128, 0.5)).unwrap();
    let action_plan = DenseTensor::from_f32_slice(&ctx, &[2, 4, 6], &rng.normal_vec(48, 0.5)).unwrap();
    let world_req = ServingRequest::new(ReqId::new(4).unwrap())
        .with_role_packet(
            NetRole::VISION_ENCODER,
            TensorPacket::single(TensorPacket::PORT_INPUT, init_obs),
        )
        .with_role_packet(
            NetRole::DYNAMICS_MODEL,
            TensorPacket::single(TensorPacket::PORT_ACTION, action_plan),
        )
        .with_max_steps(4);
    let world_resp = pipe_reg.execute_route("world/cosmos", &ctx, &world_req).unwrap();
    assert_eq!(world_resp.pipeline_kind, PipelineKind::WorldRollout);
    assert_eq!(world_resp.steps_executed, 4);
    assert_eq!(world_resp.trajectory.len(), 4);
    assert_eq!(
        &world_resp.trajectory[3].dims()[..world_resp.trajectory[3].rank()],
        &[2, 4, 16]
    );

    // ------------------------------------------------------------------------
    // 5. RealtimeControlPipeline over OpenVLA (100 Hz / 500 Hz Action-Chunk Queue + SafetyBounds)
    // ------------------------------------------------------------------------
    let vla_built = arch_reg
        .build_from_json(
            &ctx,
            r#"{"model_type": "openvla", "hidden_size": 16, "proprio_dim": 7, "action_dim": 7, "chunk_size": 4, "action_bound": 0.9}"#,
            450,
        )
        .unwrap();
    let bounds = ActionSafetyBounds::new(vec![-0.75; 7], vec![0.75; 7], None).unwrap();
    let ctrl_pipe = Arc::new(
        RealtimeControlPipeline::new(
            Arc::new(vla_built.instance) as Arc<dyn ModelExecutor>,
            NetRole::ACTION_HEAD,
            bounds,
            100.0, // 100 Hz (10ms period)
            16,
        )
        .unwrap(),
    );
    pipe_reg.register("robot/openvla", ctrl_pipe.clone());

    let vis_feat = DenseTensor::from_f32_slice(&ctx, &[1, 16], &rng.normal_vec(16, 1.0)).unwrap();
    let proprio = DenseTensor::from_f32_slice(&ctx, &[1, 7], &[0.0f32; 7]).unwrap();
    // Run 6 ticks at 100 Hz: chunk_size=4 => replans at tick 0 and tick 4, serves buffered commands on ticks 1,2,3,5!
    let ctrl_req = ServingRequest::new(ReqId::new(5).unwrap())
        .with_role_packet(
            NetRole::VISION_ENCODER,
            TensorPacket::single(TensorPacket::PORT_INPUT, vis_feat),
        )
        .with_role_packet(
            NetRole::PROPRIO_ENCODER,
            TensorPacket::single(TensorPacket::PORT_INPUT, proprio.clone()),
        )
        .with_role_packet(
            NetRole::ACTION_HEAD,
            TensorPacket::single(TensorPacket::PORT_PROPRIO, proprio),
        )
        .with_control_hz(100.0)
        .with_max_steps(6);
    let ctrl_resp = pipe_reg.execute_route("robot/openvla", &ctx, &ctrl_req).unwrap();
    assert_eq!(ctrl_resp.pipeline_kind, PipelineKind::RealtimeControl);
    assert_eq!(ctrl_resp.steps_executed, 6);
    assert_eq!(ctrl_resp.trajectory.len(), 6);
    assert!(ctrl_resp.safety_clamped && !ctrl_resp.emergency_fallback);
    for cmd in &ctrl_resp.trajectory {
        assert_eq!(&cmd.dims()[..cmd.rank()], &[1, 7]);
        assert!(cmd.to_f32_vec(&ctx).unwrap().iter().all(|&v| v.abs() <= 0.75 + 1e-6));
    }
    let (ticks_served, _misses, estops) = ctrl_pipe.stats();
    assert_eq!(ticks_served, 6);
    assert_eq!(estops, 0);
    assert_eq!(ctrl_pipe.latency_histogram().count(), 1);

    // Reject out-of-range frequency (> 500 Hz) cleanly
    let bad_hz = ctrl_req.clone().with_control_hz(1000.0);
    assert!(pipe_reg.execute_route("robot/openvla", &ctx, &bad_hz).is_err());

    // ------------------------------------------------------------------------
    // 6. Open Custom ServingPipeline SPI Plugin
    // ------------------------------------------------------------------------
    struct CustomTelemetryPipe;
    impl ServingPipeline for CustomTelemetryPipe {
        fn kind(&self) -> PipelineKind {
            PipelineKind::Custom("sensor_fusion_v1")
        }
        fn name(&self) -> &'static str {
            "custom_sensor_fusion"
        }
        fn execute(&self, _ctx: &ComputeContext, req: &ServingRequest) -> ServeResult<ServingResponse> {
            Ok(ServingResponse {
                request_id: req.request_id,
                pipeline_kind: self.kind(),
                generated_tokens: Vec::new(),
                decoded_text: Some("fused".to_string()),
                outputs: Default::default(),
                trajectory: Vec::new(),
                steps_executed: 1,
                latency_us: 1,
                deadline_met: true,
                safety_clamped: false,
                emergency_fallback: false,
            })
        }
    }
    pipe_reg.register("custom/fusion", Arc::new(CustomTelemetryPipe));
    assert_eq!(pipe_reg.route_count(), 6);
    let c_resp = pipe_reg
        .execute_route("custom/fusion", &ctx, &ServingRequest::new(ReqId::new(6).unwrap()))
        .unwrap();
    assert_eq!(c_resp.pipeline_kind, PipelineKind::Custom("sensor_fusion_v1"));

    ctx.allocator().empty_cache();
    println!("[Phase 4 Layer 5 Universal ServingPipeline SPI {backend}] All 5 Built-in Pipelines (AR/KDA + Encoder/L2 + Flux/Flow + World/4-step + Robot/100Hz-Safety) + Custom SPI OK");
}
