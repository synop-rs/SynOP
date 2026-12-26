//! Layer 4 (`synop-model`) x Layer 5 (`synop-serve`) Unified Runtime Binding Verification Suite.
//!
//! Verifies open plugin-extensible capabilities (`ServingCapabilityProvider` + `CapabilityKind`),
//! multi-agent/multi-policy `PolicySlotCoordinator` (`AdapterBank` x `WeightHotSwapCoordinator` x
//! `MultiLoraBatchDispatcher`), O(1) CoW `CoWBranchCoordinator` (`StateBank`), L4
//! `ActionSafetyBounds` enforcement, and `UnifiedRuntimeHub` end-to-end with real tensors.

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_model::{
    ActionSafetyBounds, AdapterBank, AdapterKind, AdapterLayerWeights, AdapterSlot, AdapterSlotId,
    AdapterWeightSpec, DenseF32ModalityCodec, EncoderProjectorBridge, ModalityCodecRegistry,
    ModalityKind, ModalityRouter, ModelConfig, ModelGraphBuilder, ModelStateSlot, NetRole,
    ParamPathId, SsmRecurrentState, StateBank, StateBranchId, StateSlotId, StateSlotKey,
    WeightBufferBinder,
};
use synop_nn::Linear;
use synop_serve::{
    CapabilityInvokeOutput, CapabilityInvokeRequest, CapabilityKind, CapabilityMetadata,
    CoWBranchCoordinator, PipelineKind, PolicySlotCoordinator, ReqId, ServeResult,
    ServingCapabilityProvider, ServingPipeline, ServingRequest, ServingResponse, UnifiedRuntimeHub,
    WeightSwapReceipt,
};

// ============================================================================
// Deterministic Test Fixtures (Real L4 WeightBank / AdapterBank / StateBank)
// ============================================================================

fn cpu_ctx() -> Arc<ComputeContext> {
    ComputeContext::cpu(2).expect("CPU ComputeContext should initialize")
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

struct TestL4Fixture {
    ctx: Arc<ComputeContext>,
    adapter_bank: Arc<AdapterBank>,
    state_bank: StateBank,
    modality_router: Arc<ModalityRouter>,
    weight_path_id: ParamPathId,
    frozen_base_weight: DenseTensor,
}

fn build_l4_fixture() -> TestL4Fixture {
    let ctx = cpu_ctx();
    let cfg = ModelConfig::simple_decoder(16, 16, 2, 2);
    let backbone_lin = make_linear(&ctx, 16, 8, 1001);
    let encoder_lin = make_linear(&ctx, 8, 16, 1011);
    let frozen_base_weight = backbone_lin.weight.clone();

    let inst = Arc::new(
        ModelGraphBuilder::new(cfg, ctx.device().handle())
            .unwrap()
            .add_unary_subnet(NetRole::BACKBONE, backbone_lin)
            .unwrap()
            .add_unary_subnet(NetRole::TEXT_ENCODER, encoder_lin)
            .unwrap()
            .build()
            .unwrap(),
    );
    let weight_path_id = inst.unified_paths().id_of("backbone::weight").unwrap();

    let wb = Arc::new(
        WeightBufferBinder::new(Arc::clone(inst.registry()))
            .with_full_coverage(false)
            .bind_batch_tensors(&[(weight_path_id, frozen_base_weight.clone())], Vec::new(), 1)
            .unwrap(),
    );
    let adapter_bank =
        Arc::new(AdapterBank::new(Arc::clone(inst.registry()), wb, None, 16).unwrap());
    let state_bank = StateBank::empty(Arc::clone(inst.registry()));

    let codecs = Arc::new(ModalityCodecRegistry::new());
    codecs
        .register_input(Arc::new(DenseF32ModalityCodec::new(
            1,
            ModalityKind::TextToken,
            8,
        )))
        .unwrap();
    let bridge = EncoderProjectorBridge::new(
        ModalityKind::TextToken,
        NetRole::TEXT_ENCODER,
        None,
        NetRole::BACKBONE,
        16,
    )
    .unwrap();
    let modality_router = Arc::new(
        ModalityRouter::new(Arc::clone(&inst), codecs, vec![bridge], NetRole::BACKBONE).unwrap(),
    );

    TestL4Fixture {
        ctx,
        adapter_bank,
        state_bank,
        modality_router,
        weight_path_id,
        frozen_base_weight,
    }
}

fn make_lora_slot(
    ctx: &ComputeContext,
    slot_id_raw: u32,
    name: &str,
    path_id: ParamPathId,
    rank: u16,
    alpha: f32,
    seed: u64,
) -> AdapterSlot {
    let id = AdapterSlotId::new(slot_id_raw).unwrap();
    let a = DenseTensor::from_f32_slice(
        ctx,
        &[rank as i64, 16],
        &det_vec(rank as usize * 16, seed, 0.5),
    )
    .unwrap();
    let b = DenseTensor::from_f32_slice(
        ctx,
        &[8, rank as i64],
        &det_vec(8 * rank as usize, seed + 17, 0.5),
    )
    .unwrap();
    let lw = AdapterLayerWeights::new_lora(
        AdapterWeightSpec::lora(path_id, rank, 16, 8, alpha, ScalarDType::F32),
        a,
        b,
    )
    .unwrap();
    AdapterSlot::new(id, name, AdapterKind::LoRa, NetRole::BACKBONE, vec![lw]).unwrap()
}

// ============================================================================
// Pluggable Test Capability Providers (Zero Hardcoded Model Types)
// ============================================================================

struct RecordingCapabilityProvider {
    meta: CapabilityMetadata,
    last_epoch: AtomicU64,
    slot_updates: Mutex<Vec<(AdapterSlotId, u64)>>,
    branch_forks: Mutex<Vec<(StateBranchId, StateBranchId)>>,
    branch_discards: Mutex<Vec<StateBranchId>>,
    seen_policy_slots: Mutex<Vec<Option<AdapterSlotId>>>,
    fixed_continuous: Mutex<Vec<f32>>,
}

impl RecordingCapabilityProvider {
    fn new(meta: CapabilityMetadata) -> Arc<Self> {
        Arc::new(Self {
            meta,
            last_epoch: AtomicU64::new(0),
            slot_updates: Mutex::new(Vec::new()),
            branch_forks: Mutex::new(Vec::new()),
            branch_discards: Mutex::new(Vec::new()),
            seen_policy_slots: Mutex::new(Vec::new()),
            fixed_continuous: Mutex::new(Vec::new()),
        })
    }

    fn set_continuous_output(&self, vals: Vec<f32>) {
        *self.fixed_continuous.lock().unwrap() = vals;
    }

    fn slot_updates(&self) -> Vec<(AdapterSlotId, u64)> {
        self.slot_updates.lock().unwrap().clone()
    }

    fn branch_forks(&self) -> Vec<(StateBranchId, StateBranchId)> {
        self.branch_forks.lock().unwrap().clone()
    }

    fn branch_discards(&self) -> Vec<StateBranchId> {
        self.branch_discards.lock().unwrap().clone()
    }

    fn seen_policy_slots(&self) -> Vec<Option<AdapterSlotId>> {
        self.seen_policy_slots.lock().unwrap().clone()
    }
}

impl ServingCapabilityProvider for RecordingCapabilityProvider {
    fn metadata(&self) -> &CapabilityMetadata {
        &self.meta
    }

    fn invoke(
        &self,
        _ctx: &ComputeContext,
        req: &CapabilityInvokeRequest,
    ) -> ServeResult<CapabilityInvokeOutput> {
        self.seen_policy_slots.lock().unwrap().push(req.policy_slot);
        let cont = {
            let guard = self.fixed_continuous.lock().unwrap();
            if guard.is_empty() {
                req.continuous_input.clone()
            } else {
                guard.clone()
            }
        };
        let mut metrics = BTreeMap::new();
        metrics.insert(
            "slot_tag".to_owned(),
            req.policy_slot.map(|s| s.as_overlay_tag() as f64).unwrap_or(0.0),
        );
        Ok(CapabilityInvokeOutput {
            token_ids: req.token_ids.clone(),
            token_log_probs: vec![-0.25; req.token_ids.len()],
            token_loss_mask: vec![1u8; req.token_ids.len()],
            continuous_output: cont,
            value_estimate: Some(0.75),
            policy_epoch: self.last_epoch.load(Ordering::Acquire),
            safety_clamped: false,
            metrics,
        })
    }

    fn on_policy_slot_updated(&self, slot_id: AdapterSlotId, new_epoch: u64) -> ServeResult<()> {
        self.last_epoch.store(new_epoch, Ordering::Release);
        self.slot_updates.lock().unwrap().push((slot_id, new_epoch));
        Ok(())
    }

    fn on_branch_fork(&self, src: StateBranchId, dst: StateBranchId) -> ServeResult<()> {
        self.branch_forks.lock().unwrap().push((src, dst));
        Ok(())
    }

    fn on_branch_discard(&self, branch: StateBranchId) -> ServeResult<()> {
        self.branch_discards.lock().unwrap().push(branch);
        Ok(())
    }
}

struct EchoPipeline;

impl ServingPipeline for EchoPipeline {
    fn kind(&self) -> PipelineKind {
        PipelineKind::Custom("echo_test")
    }

    fn name(&self) -> &'static str {
        "echo_test_pipeline"
    }

    fn execute(&self, _ctx: &ComputeContext, req: &ServingRequest) -> ServeResult<ServingResponse> {
        Ok(ServingResponse {
            request_id: req.request_id,
            pipeline_kind: self.kind(),
            generated_tokens: req.prompt_tokens.clone(),
            decoded_text: req.prompt_text.clone(),
            outputs: BTreeMap::new(),
            trajectory: Vec::new(),
            steps_executed: req.max_steps,
            latency_us: 1,
            deadline_met: true,
            safety_clamped: false,
            emergency_fallback: false,
        })
    }
}

// ============================================================================
// Tests
// ============================================================================

#[test]
fn test_heterogeneous_capability_registry_and_open_custom_plugin() {
    let fix = build_l4_fixture();
    let policy_coord = Arc::new(
        PolicySlotCoordinator::new(
            fix.ctx.device().handle(),
            Arc::clone(&fix.adapter_bank),
            None,
        )
        .unwrap(),
    );
    let cow_coord = Arc::new(CoWBranchCoordinator::new(fix.state_bank));
    let hub = UnifiedRuntimeHub::new(policy_coord, cow_coord)
        .with_modality_router(Arc::clone(&fix.modality_router));

    let ar = RecordingCapabilityProvider::new(
        CapabilityMetadata::new("text_ar", CapabilityKind::Autoregressive)
            .with_modalities(vec![ModalityKind::TextToken])
            .with_policy_adapters(true)
            .with_cow_branching(true),
    );
    let tool = RecordingCapabilityProvider::new(
        CapabilityMetadata::new("tool_exec", CapabilityKind::ToolAgent)
            .with_modalities(vec![ModalityKind::TextToken])
            .with_policy_adapters(true)
            .with_cow_branching(true),
    );
    let robotics = RecordingCapabilityProvider::new(
        CapabilityMetadata::new("arm_ctrl", CapabilityKind::RoboticsControl)
            .with_modalities(vec![ModalityKind::Proprioception, ModalityKind::ActionChunk])
            .with_policy_adapters(true)
            .with_safety_bounds(
                ActionSafetyBounds::new(vec![-1.0, -1.0], vec![1.0, 1.0], None).unwrap(),
            ),
    );
    let world = RecordingCapabilityProvider::new(
        CapabilityMetadata::new("latent_world", CapabilityKind::WorldModel)
            .with_modalities(vec![ModalityKind::VisionPatchVideo, ModalityKind::ActionChunk])
            .with_policy_adapters(false)
            .with_cow_branching(true),
    );
    let custom_planner = RecordingCapabilityProvider::new(
        CapabilityMetadata::new(
            "custom_planner",
            CapabilityKind::Custom("custom_planner".to_owned()),
        )
        .with_modalities(vec![ModalityKind::TextToken, ModalityKind::Custom])
        .with_policy_adapters(true)
        .with_cow_branching(true),
    );

    hub.register_capability("text_ar", ar).unwrap();
    hub.register_capability("tool_exec", tool).unwrap();
    hub.register_capability("arm_ctrl", robotics).unwrap();
    hub.register_capability("latent_world", world).unwrap();
    hub.register_capability("custom_planner", custom_planner)
        .unwrap();

    assert_eq!(hub.capability_count(), 5);
    assert_eq!(hub.list_capabilities().len(), 5);
    assert_eq!(
        hub.capabilities_by_kind(&CapabilityKind::Autoregressive),
        vec!["text_ar".to_owned()]
    );
    assert_eq!(
        hub.capabilities_by_kind(&CapabilityKind::ToolAgent),
        vec!["tool_exec".to_owned()]
    );
    assert_eq!(
        hub.capabilities_by_kind(&CapabilityKind::RoboticsControl),
        vec!["arm_ctrl".to_owned()]
    );
    assert_eq!(
        hub.capabilities_by_kind(&CapabilityKind::WorldModel),
        vec!["latent_world".to_owned()]
    );
    assert_eq!(
        hub.capabilities_by_kind(&CapabilityKind::Custom("custom_planner".to_owned())),
        vec!["custom_planner".to_owned()]
    );

    // Verify open Custom capability invocation works identically to built-in capabilities.
    let req = CapabilityInvokeRequest::new(10, 1)
        .with_token_ids(vec![1, 2, 3])
        .with_max_steps(3);
    let out = hub.invoke("custom_planner", &fix.ctx, &req).unwrap();
    assert_eq!(out.token_ids, vec![1, 2, 3]);
    assert_eq!(out.token_loss_mask, vec![1, 1, 1]);

    // Verify L4 ModalityRouter, WeightBank, and L5 PipelineRegistry are unified in the same hub.
    assert!(hub.modality_router().is_some());
    assert_eq!(hub.base_weights().bound_count(), 1);
    hub.register_pipeline("custom/echo", Arc::new(EchoPipeline));
    assert_eq!(hub.pipeline_count(), 1);
    let p_resp = hub
        .execute_pipeline(
            "custom/echo",
            &fix.ctx,
            &ServingRequest::new(ReqId::new(7).unwrap())
                .with_prompt_text("unified_ok")
                .with_max_steps(2),
        )
        .unwrap();
    assert_eq!(p_resp.decoded_text.as_deref(), Some("unified_ok"));
    assert_eq!(p_resp.steps_executed, 2);

    // Unregistering removes cleanly and rejects subsequent invocations.
    assert!(hub.unregister_capability("custom_planner"));
    assert!(!hub.unregister_capability("custom_planner"));
    assert_eq!(hub.capability_count(), 4);
    assert!(hub.invoke("custom_planner", &fix.ctx, &req).is_err());
}

#[test]
fn test_multi_agent_policy_slots_sgmv_grouping_and_atomic_hot_swap_broadcast() {
    let fix = build_l4_fixture();
    let policy_coord = Arc::new(
        PolicySlotCoordinator::new(
            fix.ctx.device().handle(),
            Arc::clone(&fix.adapter_bank),
            None,
        )
        .unwrap(),
    );
    let cow_coord = Arc::new(CoWBranchCoordinator::new(fix.state_bank));
    let hub = UnifiedRuntimeHub::new(Arc::clone(&policy_coord), cow_coord);

    // Register multi-agent heterogeneous policies ("planner" r=2, "worker" r=4) + frozen "pi_ref".
    let planner_slot = make_lora_slot(&fix.ctx, 1, "planner-v0", fix.weight_path_id, 2, 4.0, 2001);
    let worker_slot = make_lora_slot(&fix.ctx, 2, "worker-v0", fix.weight_path_id, 4, 8.0, 2051);
    let planner_id = policy_coord
        .register_role_slot("planner", planner_slot)
        .unwrap();
    let worker_id = policy_coord
        .register_role_slot("worker", worker_slot)
        .unwrap();
    policy_coord.register_frozen_reference_role("pi_ref");

    assert_eq!(policy_coord.resolve_role_slot("planner"), Some(planner_id));
    assert_eq!(policy_coord.resolve_role_slot("worker"), Some(worker_id));
    assert_eq!(policy_coord.resolve_role_slot("pi_ref"), None);
    assert_eq!(policy_coord.list_role_bindings().len(), 2);

    // Group heterogeneous multi-agent batch: [planner, planner, pi_ref(None), worker, worker, worker]
    let batch = [
        Some(planner_id),
        Some(planner_id),
        None,
        Some(worker_id),
        Some(worker_id),
        Some(worker_id),
    ];
    let segs = policy_coord.build_sgmv_segments(&batch);
    assert_eq!(segs.len(), 3);
    assert_eq!((segs[0].token_start, segs[0].token_end), (0, 2));
    assert_eq!(segs[0].adapter_slot_id, planner_id.as_overlay_tag());
    assert_eq!(segs[0].rank, 2);
    assert!(!segs[0].is_base_only_skip());
    assert_ne!(segs[0].a_dev_ptr, 0);
    assert_ne!(segs[0].b_dev_ptr, 0);

    assert_eq!((segs[1].token_start, segs[1].token_end), (2, 3));
    assert!(segs[1].is_base_only_skip());
    assert_eq!(segs[1].adapter_slot_id, 0);

    assert_eq!((segs[2].token_start, segs[2].token_end), (3, 6));
    assert_eq!(segs[2].adapter_slot_id, worker_id.as_overlay_tag());
    assert_eq!(segs[2].rank, 4);
    assert!(!segs[2].is_base_only_skip());

    // Execute real L5 MultiLoraBatchDispatcher GEMM over ONE frozen base weight!
    let desc_v0 = policy_coord
        .build_sgmv_batch_descriptor(&batch, fix.weight_path_id)
        .unwrap();
    let x_batch =
        DenseTensor::from_f32_slice(&fix.ctx, &[6, 16], &det_vec(6 * 16, 3001, 1.0)).unwrap();
    let y_v0 = policy_coord
        .dispatcher()
        .dispatch_fused_base_and_sgmv(&fix.ctx, &x_batch, &fix.frozen_base_weight, &desc_v0)
        .unwrap()
        .to_f32_vec(&fix.ctx)
        .unwrap();
    let y_base = synop_compute::matmul_ex(&fix.ctx, &x_batch, &fix.frozen_base_weight, false, true)
        .unwrap()
        .to_f32_vec(&fix.ctx)
        .unwrap();
    // Row 2 (pi_ref = None) MUST match frozen base GEMM bit-for-bit!
    assert_eq!(&y_v0[16..24], &y_base[16..24]);

    // Register 2 adapter-aware providers and 1 non-adapter provider.
    let agent_prov = RecordingCapabilityProvider::new(
        CapabilityMetadata::new("agent", CapabilityKind::ToolAgent).with_policy_adapters(true),
    );
    let ar_prov = RecordingCapabilityProvider::new(
        CapabilityMetadata::new("ar", CapabilityKind::Autoregressive).with_policy_adapters(true),
    );
    let world_prov = RecordingCapabilityProvider::new(
        CapabilityMetadata::new("world", CapabilityKind::WorldModel).with_policy_adapters(false),
    );
    hub.register_capability("agent", Arc::clone(&agent_prov) as Arc<dyn ServingCapabilityProvider>)
        .unwrap();
    hub.register_capability("ar", Arc::clone(&ar_prov) as Arc<dyn ServingCapabilityProvider>)
        .unwrap();
    hub.register_capability("world", Arc::clone(&world_prov) as Arc<dyn ServingCapabilityProvider>)
        .unwrap();

    // Verify automatic role_tag -> policy_slot resolution on invoke!
    let out_planner = hub
        .invoke(
            "agent",
            &fix.ctx,
            &CapabilityInvokeRequest::new(1, 1).with_role_tag("planner"),
        )
        .unwrap();
    let out_ref = hub
        .invoke(
            "agent",
            &fix.ctx,
            &CapabilityInvokeRequest::new(2, 2).with_role_tag("pi_ref"),
        )
        .unwrap();
    let out_explicit = hub
        .invoke(
            "agent",
            &fix.ctx,
            &CapabilityInvokeRequest::new(3, 3)
                .with_role_tag("planner")
                .with_policy_slot(worker_id),
        )
        .unwrap();
    assert_eq!(out_planner.policy_epoch, 0);
    assert_eq!(out_ref.policy_epoch, 0);
    assert_eq!(out_explicit.metrics["slot_tag"], worker_id.as_overlay_tag() as f64);
    assert_eq!(
        agent_prov.seen_policy_slots(),
        vec![Some(planner_id), None, Some(worker_id)]
    );

    // Atomic L4+L5 hot-swap of "planner" to epoch 1 -> commits receipt + broadcasts to adapter-aware providers!
    let planner_v1 = make_lora_slot(&fix.ctx, 1, "planner-v1", fix.weight_path_id, 2, 4.0, 9999);
    let receipt = hub
        .hot_swap_role_policy("planner", planner_v1, 1)
        .unwrap();
    assert_eq!(receipt.swap_kind, WeightSwapReceipt::KIND_ADAPTER_SLOT);
    assert!(receipt.active_gen > receipt.prev_gen);
    assert_eq!(receipt.stale_mix_count, 0);
    assert!(receipt.drain_fence.timeline_value >= 1);
    assert_eq!(policy_coord.current_epoch(), 1);
    assert_eq!(policy_coord.role_epoch("planner"), Some(1));
    assert_eq!(policy_coord.role_epoch("worker"), Some(0));

    // Adapter-aware providers received (planner_id, 1); world_prov did NOT!
    assert_eq!(agent_prov.slot_updates(), vec![(planner_id, 1)]);
    assert_eq!(ar_prov.slot_updates(), vec![(planner_id, 1)]);
    assert!(world_prov.slot_updates().is_empty());

    let out_after = hub
        .invoke(
            "agent",
            &fix.ctx,
            &CapabilityInvokeRequest::new(4, 4).with_role_tag("planner"),
        )
        .unwrap();
    assert_eq!(out_after.policy_epoch, 1);

    // Verify real L4 AdapterBank weights changed for planner rows [0..2), while pi_ref [2..3) & worker [3..6) stayed exact!
    let desc_v1 = policy_coord
        .build_sgmv_batch_descriptor(&batch, fix.weight_path_id)
        .unwrap();
    let y_v1 = policy_coord
        .dispatcher()
        .dispatch_fused_base_and_sgmv(&fix.ctx, &x_batch, &fix.frozen_base_weight, &desc_v1)
        .unwrap()
        .to_f32_vec(&fix.ctx)
        .unwrap();
    let planner_diff: f32 = y_v0[0..16]
        .iter()
        .zip(y_v1[0..16].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(planner_diff > 1e-2, "hot-swapped planner weights must alter output");
    assert_eq!(&y_v1[16..24], &y_base[16..24], "frozen pi_ref must stay bit-exact");
    assert_eq!(&y_v1[24..48], &y_v0[24..48], "untouched worker policy must stay bit-exact");

    // Non-monotonic epoch, mismatched slot ID, and frozen role swaps MUST be rejected!
    let stale_slot = make_lora_slot(&fix.ctx, 1, "planner-stale", fix.weight_path_id, 2, 4.0, 5555);
    assert!(hub.hot_swap_role_policy("planner", stale_slot, 1).is_err());
    let wrong_id_slot = make_lora_slot(&fix.ctx, 2, "wrong-id", fix.weight_path_id, 2, 4.0, 5556);
    assert!(hub.hot_swap_role_policy("planner", wrong_id_slot, 2).is_err());
    let ref_slot = make_lora_slot(&fix.ctx, 1, "ref-swap", fix.weight_path_id, 2, 4.0, 5557);
    assert!(hub.hot_swap_role_policy("pi_ref", ref_slot, 2).is_err());
}

#[test]
fn test_robotics_action_safety_bounds_automatic_clamping_and_non_finite_rejection() {
    let fix = build_l4_fixture();
    let policy_coord = Arc::new(
        PolicySlotCoordinator::new(
            fix.ctx.device().handle(),
            Arc::clone(&fix.adapter_bank),
            None,
        )
        .unwrap(),
    );
    let cow_coord = Arc::new(CoWBranchCoordinator::new(fix.state_bank));
    let hub = UnifiedRuntimeHub::new(policy_coord, cow_coord);

    let bounds =
        ActionSafetyBounds::new(vec![-1.0, -0.5, -2.0], vec![1.0, 0.5, 2.0], Some(0.4)).unwrap();
    let robo_prov = RecordingCapabilityProvider::new(
        CapabilityMetadata::new("arm_policy", CapabilityKind::RoboticsControl)
            .with_modalities(vec![ModalityKind::Proprioception, ModalityKind::ActionChunk])
            .with_safety_bounds(bounds),
    );
    hub.register_capability(
        "arm_policy",
        Arc::clone(&robo_prov) as Arc<dyn ServingCapabilityProvider>,
    )
    .unwrap();

    // 1. Out-of-bounds 2-step action chunk [horizon=2, act_dim=3] -> clamped by box AND max_abs_delta!
    robo_prov.set_continuous_output(vec![2.5, -0.9, 5.0, 3.0, 0.9, -5.0]);
    let out_clamped = hub
        .invoke("arm_policy", &fix.ctx, &CapabilityInvokeRequest::new(100, 1))
        .unwrap();
    assert!(out_clamped.safety_clamped);
    let expected = [1.0f32, -0.5, 2.0, 1.0, -0.1, 1.6];
    assert_eq!(out_clamped.continuous_output.len(), expected.len());
    for (got, exp) in out_clamped.continuous_output.iter().zip(expected.iter()) {
        assert!((got - exp).abs() < 1e-5, "got={got}, expected={exp}");
    }

    // 2. Already-safe 1-step action -> untouched and safety_clamped == false.
    robo_prov.set_continuous_output(vec![0.2, -0.1, 0.5]);
    let out_safe = hub
        .invoke("arm_policy", &fix.ctx, &CapabilityInvokeRequest::new(101, 1))
        .unwrap();
    assert!(!out_safe.safety_clamped);
    assert_eq!(out_safe.continuous_output, vec![0.2, -0.1, 0.5]);

    // 3. Non-finite NaN/Inf actuator command MUST be rejected!
    robo_prov.set_continuous_output(vec![0.0, f32::NAN, 0.0]);
    assert!(hub
        .invoke("arm_policy", &fix.ctx, &CapabilityInvokeRequest::new(102, 1))
        .is_err());

    // 4. Dimension mismatch MUST be rejected!
    robo_prov.set_continuous_output(vec![0.1, 0.2]);
    assert!(hub
        .invoke("arm_policy", &fix.ctx, &CapabilityInvokeRequest::new(103, 1))
        .is_err());
}

#[test]
fn test_cow_branch_lifecycle_o1_isolation_and_provider_propagation() {
    let fix = build_l4_fixture();
    let policy_coord = Arc::new(
        PolicySlotCoordinator::new(
            fix.ctx.device().handle(),
            Arc::clone(&fix.adapter_bank),
            None,
        )
        .unwrap(),
    );
    let cow_coord = Arc::new(CoWBranchCoordinator::new(fix.state_bank));
    let hub = UnifiedRuntimeHub::new(policy_coord, Arc::clone(&cow_coord));

    let cow_prov = RecordingCapabilityProvider::new(
        CapabilityMetadata::new("world_mpc", CapabilityKind::WorldModel)
            .with_cow_branching(true),
    );
    let stateless_prov = RecordingCapabilityProvider::new(
        CapabilityMetadata::new("reranker", CapabilityKind::EncoderReranker)
            .with_cow_branching(false),
    );
    hub.register_capability(
        "world_mpc",
        Arc::clone(&cow_prov) as Arc<dyn ServingCapabilityProvider>,
    )
    .unwrap();
    hub.register_capability(
        "reranker",
        Arc::clone(&stateless_prov) as Arc<dyn ServingCapabilityProvider>,
    )
    .unwrap();

    assert_eq!(cow_coord.active_branches(), 0);
    let root = hub.create_root_branch("prompt_root").unwrap();
    assert_eq!(cow_coord.active_branches(), 1);
    assert_eq!(cow_coord.branch_tag(root).as_deref(), Some("prompt_root"));
    assert_eq!(cow_coord.branch_parent(root), None);

    // Populate a real Layer 4 SSM state slot in root branch before forking.
    let key = StateSlotKey::new(
        NetRole::BACKBONE,
        StateSlotId::new(1).unwrap(),
        synop_model::ModelStateSlotKind::SsmRecurrent,
    );
    let root_h = DenseTensor::from_f32_slice(&fix.ctx, &[1, 4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let root_gen = cow_coord
        .update_branch_slot(
            root,
            key,
            ModelStateSlot::SsmRecurrent(SsmRecurrentState::new(root_h, None).unwrap()),
        )
        .unwrap();
    assert_eq!(root_gen, 1);

    // Fork 4 O(1) CoW branches for parallel group / multi-agent / MPC rollouts!
    let c0 = hub.fork_branch(root, "group_0").unwrap();
    let c1 = hub.fork_branch(root, "group_1").unwrap();
    let c2 = hub.fork_branch(root, "worker_agent").unwrap();
    let c3 = hub.fork_branch(root, "mpc_rollout").unwrap();
    assert_eq!(cow_coord.active_branches(), 5);
    assert_eq!(cow_coord.branch_parent(c0), Some(root));
    assert_eq!(cow_coord.branch_tag(c3).as_deref(), Some("mpc_rollout"));

    // Verify true O(1) CoW sharing in Layer 4 StateBank (shared Arc before mutation).
    let snap_root_before = cow_coord.snapshot_branch_state(root).unwrap();
    let snap_c0_before = cow_coord.snapshot_branch_state(c0).unwrap();
    assert!(snap_root_before.slots_arc_strong_count() >= 5);
    assert_eq!(
        snap_c0_before
            .require(key)
            .unwrap()
            .as_ssm()
            .unwrap()
            .hidden_state
            .to_f32_vec(&fix.ctx)
            .unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    drop(snap_root_before);
    drop(snap_c0_before);

    // CoW-mutate ONLY c0 -> root and c1 remain completely isolated!
    let c0_h = DenseTensor::from_f32_slice(&fix.ctx, &[1, 4], &[9.0, 8.0, 7.0, 6.0]).unwrap();
    let c0_gen = cow_coord
        .update_branch_slot(
            c0,
            key,
            ModelStateSlot::SsmRecurrent(SsmRecurrentState::new(c0_h, None).unwrap()),
        )
        .unwrap();
    assert_eq!(c0_gen, 2);
    assert_eq!(
        cow_coord
            .snapshot_branch_state(c0)
            .unwrap()
            .require(key)
            .unwrap()
            .as_ssm()
            .unwrap()
            .hidden_state
            .to_f32_vec(&fix.ctx)
            .unwrap(),
        vec![9.0, 8.0, 7.0, 6.0]
    );
    assert_eq!(
        cow_coord
            .snapshot_branch_state(root)
            .unwrap()
            .require(key)
            .unwrap()
            .as_ssm()
            .unwrap()
            .hidden_state
            .to_f32_vec(&fix.ctx)
            .unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        cow_coord
            .snapshot_branch_state(c1)
            .unwrap()
            .require(key)
            .unwrap()
            .as_ssm()
            .unwrap()
            .hidden_state
            .to_f32_vec(&fix.ctx)
            .unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );

    // Verify fork notifications reached ONLY CoW-enabled providers!
    assert_eq!(
        cow_prov.branch_forks(),
        vec![(root, c0), (root, c1), (root, c2), (root, c3)]
    );
    assert!(stateless_prov.branch_forks().is_empty());

    // Discard 2 branches -> verify count, notifications, and error on reuse!
    hub.discard_branch(c1).unwrap();
    hub.discard_branch(c2).unwrap();
    assert_eq!(cow_coord.active_branches(), 3);
    assert!(!cow_coord.contains_branch(c1));
    assert_eq!(cow_prov.branch_discards(), vec![c1, c2]);
    assert!(stateless_prov.branch_discards().is_empty());

    assert!(hub.discard_branch(c1).is_err());
    assert!(hub.fork_branch(c1, "illegal_child").is_err());
}

#[test]
fn test_concurrent_invoke_hotswap_and_cow_branching() {
    let fix = build_l4_fixture();
    let policy_coord = Arc::new(
        PolicySlotCoordinator::new(
            fix.ctx.device().handle(),
            Arc::clone(&fix.adapter_bank),
            None,
        )
        .unwrap(),
    );
    let cow_coord = Arc::new(CoWBranchCoordinator::new(fix.state_bank));
    let hub = Arc::new(UnifiedRuntimeHub::new(
        Arc::clone(&policy_coord),
        Arc::clone(&cow_coord),
    ));

    let slot0 = make_lora_slot(&fix.ctx, 1, "agent-v0", fix.weight_path_id, 2, 4.0, 4001);
    policy_coord.register_role_slot("agent", slot0).unwrap();

    let prov = RecordingCapabilityProvider::new(
        CapabilityMetadata::new("agent_cap", CapabilityKind::MultiAgentCoordinator)
            .with_policy_adapters(true)
            .with_cow_branching(true),
    );
    hub.register_capability("agent_cap", Arc::clone(&prov) as Arc<dyn ServingCapabilityProvider>)
        .unwrap();

    let root = hub.create_root_branch("concurrent_root").unwrap();
    let mut handles = Vec::new();

    // 4 worker threads concurrently invoking + forking/discarding branches
    for tid in 0..4u64 {
        let hub_c = Arc::clone(&hub);
        let ctx_c = Arc::clone(&fix.ctx);
        handles.push(std::thread::spawn(move || {
            for iter in 0..8u64 {
                let b = hub_c.fork_branch(root, "worker_branch").unwrap();
                let req = CapabilityInvokeRequest::new(tid * 100 + iter, iter)
                    .with_branch(b)
                    .with_role_tag("agent");
                let out = hub_c.invoke("agent_cap", &ctx_c, &req).unwrap();
                assert_eq!(out.metrics["slot_tag"], 1.0);
                hub_c.discard_branch(b).unwrap();
            }
        }));
    }

    // 1 updater thread performing monotonic hot-swaps concurrently
    {
        let hub_c = Arc::clone(&hub);
        let ctx_c = Arc::clone(&fix.ctx);
        let wid = fix.weight_path_id;
        handles.push(std::thread::spawn(move || {
            for ep in 1..=5u64 {
                let updated = make_lora_slot(&ctx_c, 1, "agent-upd", wid, 2, 4.0, 5000 + ep);
                hub_c.hot_swap_role_policy("agent", updated, ep).unwrap();
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(policy_coord.current_epoch(), 5);
    assert_eq!(cow_coord.active_branches(), 1); // Only root remains after all discards!
    assert_eq!(prov.slot_updates().len(), 5);
    assert_eq!(prov.branch_forks().len(), 32);
    assert_eq!(prov.branch_discards().len(), 32);
}
