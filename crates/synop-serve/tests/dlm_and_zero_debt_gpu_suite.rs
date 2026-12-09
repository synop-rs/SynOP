//! Zero-Debt Architectural Contract & Discrete Diffusion LLM (`LLaDA`, `TiDAR`, `DiffusionGemma`)
//! Physical GPU Verification Suite (strictly INV-5 pure serving — ZERO `synop-autograd` deps!):
//! 1. CPU <-> GPU (`< 1e-5`) parity for all 12 new device-resident L1 CUDA NVRTC kernels
//! 2. Zero-debt contract audit:
//!    - Engram output is genuinely folded into `FrontierCompositeStack` residual stream
//!    - `ParamOverlayResolver` (L4) & `ParamOverlay` (L3) propagate live through `UniversalMoeBlock`,
//!      `EngramMemoryBlock`, `GatedResidualConnection`, `FrontierCompositeStack`, and `FrontierSpeculativeBridge`
//!    - `PathRegistry` exposes canonical `backbone::layers.0.conn_attn.gate_proj.weight`
//! 3. End-to-end `LLaDA`, `TiDAR` (causality + 1-pass dual AR-verify/Diffusion-draft + joint loss),
//!    and `DiffusionGemma` (block-diffusion causality + Softcap + QK-Norm + Semi-AR Block) across
//!    L3 `DiscreteDiffusionScheduler`, L4 `ArchitectureRegistry` (21 families) & `DiscreteDiffusionStateSlot`
//!    CoW fork, and L5 `DiscreteDiffusionPipeline` + unified `SpecDraftStrategy`!

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use synop_compute::{
    add, attn_res_depth_mix_fwd, avg_pool_keys_fwd, block_diffusion_attn_fwd,
    concat_last_dim_2d_fwd, dlm_token_confidence_fwd, engram_context_gate_fwd,
    gated_residual_mix_fwd, i32_tensor_from_slice, magisparse_fragment_attn_fwd,
    multi_branch_init_fwd, multi_branch_reduce_fwd, partial_rope_fwd, row_sigmoid_scale_fwd,
    BlockDiffMaskTag, ComputeContext, ComputeResult, DenseTensor,
};
use synop_hal::CudaDevice;
use synop_model::{
    ArchitectureRegistry, DiscreteDiffusionStateSlot, ModelResult, ModelStateContainer,
    ModelStateSlot, ModelStateSlotKind, NetRole, ParamOverlayResolver, ParamPathId,
    StateForkPolicy, StateSlotId, StateSlotKey,
};
use synop_nn::{
    DFlashBlockDiffusionDrafter, DiscreteDiffusionScheduler, DraftContext, Embedding, ParamOverlay,
    RemaskPolicy, SplitMix64, StaticVerificationScheduler, TensorPacket,
};
use synop_serve::{
    DiscreteDiffusionMode, DiscreteDiffusionPipeline, FrontierSpeculativeBridge, PipelineKind,
    RequestId, SeqId, ServingPipeline, ServingRequest, SpecDraftStrategy,
};

fn gpu_or_cpu() -> (Arc<ComputeContext>, bool) {
    if let Ok(dev) = CudaDevice::open_device(0) {
        if let Ok(ctx) = ComputeContext::cuda(dev, 1024 * 1024) {
            return (ctx, true);
        }
    }
    (ComputeContext::cpu(2).unwrap(), false)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// L4 `ParamOverlayResolver` injecting a deterministic additive delta for a single `ParamPathId`.
struct IdDeltaResolver {
    target_id: ParamPathId,
    delta_val: f32,
}

impl ParamOverlayResolver for IdDeltaResolver {
    fn resolve_param(
        &self,
        ctx: &ComputeContext,
        id: ParamPathId,
        base: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        if id == self.target_id {
            let dims: Vec<i64> = base.dims()[..base.rank()].iter().map(|&d| d as i64).collect();
            let d_t = DenseTensor::from_f32_slice(ctx, &dims, &vec![self.delta_val; base.numel()])?;
            Ok(add(ctx, base, &d_t)?)
        } else {
            Ok(base.clone())
        }
    }

    fn has_overlay(&self, id: ParamPathId) -> bool {
        id == self.target_id
    }

    fn overlay_epoch(&self) -> u64 {
        1
    }

    fn active_adapter_tag(&self) -> Option<u64> {
        Some(1)
    }
}

/// L3 `ParamOverlay` injecting a deterministic additive delta by substring path match.
struct SubstringDeltaOverlay {
    match_substr: &'static str,
    delta_val: f32,
}

impl ParamOverlay for SubstringDeltaOverlay {
    fn resolve(
        &self,
        ctx: &ComputeContext,
        rel_path: &str,
        base: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        if rel_path.contains(self.match_substr) {
            let dims: Vec<i64> = base.dims()[..base.rank()].iter().map(|&d| d as i64).collect();
            let d_t = DenseTensor::from_f32_slice(ctx, &dims, &vec![self.delta_val; base.numel()])?;
            add(ctx, base, &d_t)
        } else {
            Ok(base.clone())
        }
    }
}

#[test]
fn test_l1_dlm_and_device_kernels_cpu_vs_gpu_parity() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let (gpu, is_gpu) = gpu_or_cpu();
    if !is_gpu {
        return;
    }
    let mut rng = SplitMix64::new(2026);

    // 1. partial_rope_fwd
    let x_v = rng.normal_vec(2 * 4 * 12 * 16, 0.5);
    let xc = DenseTensor::from_f32_slice(&cpu, &[2, 4, 12, 16], &x_v).unwrap();
    let xg = DenseTensor::from_f32_slice(&gpu, &[2, 4, 12, 16], &x_v).unwrap();
    let rc = partial_rope_fwd(&cpu, &xc, 8, 10_000.0).unwrap().to_f32_vec(&cpu).unwrap();
    let rg = partial_rope_fwd(&gpu, &xg, 8, 10_000.0).unwrap().to_f32_vec(&gpu).unwrap();
    assert!(max_abs_diff(&rc, &rg) < 1e-5, "partial_rope_fwd diff");

    // 2. engram_context_gate_fwd
    let h_v = rng.normal_vec(16 * 32, 0.5);
    let hn_v = rng.normal_vec(16 * 32, 0.5);
    let kn_v = rng.normal_vec(16 * 32, 0.5);
    let vp_v = rng.normal_vec(16 * 32, 0.5);
    let (ec, gc) = engram_context_gate_fwd(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[16, 32], &h_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[16, 32], &hn_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[16, 32], &kn_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[16, 32], &vp_v).unwrap(),
    )
    .unwrap();
    let (eg, gg) = engram_context_gate_fwd(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[16, 32], &h_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[16, 32], &hn_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[16, 32], &kn_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[16, 32], &vp_v).unwrap(),
    )
    .unwrap();
    assert!(max_abs_diff(&ec.to_f32_vec(&cpu).unwrap(), &eg.to_f32_vec(&gpu).unwrap()) < 1e-5);
    assert!(max_abs_diff(&gc.to_f32_vec(&cpu).unwrap(), &gg.to_f32_vec(&gpu).unwrap()) < 1e-5);

    // 3. multi_branch_init_fwd, multi_branch_reduce_fwd, gated_residual_mix_fwd, attn_res_depth_mix_fwd
    let hc = DenseTensor::from_f32_slice(&cpu, &[16, 32], &h_v).unwrap();
    let hg = DenseTensor::from_f32_slice(&gpu, &[16, 32], &h_v).unwrap();
    let mb_c = multi_branch_init_fwd(&cpu, &hc, 4).unwrap();
    let mb_g = multi_branch_init_fwd(&gpu, &hg, 4).unwrap();
    let bw = [0.25f32, 0.25, 0.25, 0.25];
    let red_c = multi_branch_reduce_fwd(&cpu, &mb_c, &DenseTensor::from_f32_slice(&cpu, &[4], &bw).unwrap()).unwrap();
    let red_g = multi_branch_reduce_fwd(&gpu, &mb_g, &DenseTensor::from_f32_slice(&gpu, &[4], &bw).unwrap()).unwrap();
    assert!(max_abs_diff(&red_c.to_f32_vec(&cpu).unwrap(), &red_g.to_f32_vec(&gpu).unwrap()) < 1e-5);

    let gl_v = rng.normal_vec(16 * 4, 0.5);
    let bh_v = vec![0.25f32; 16];
    let gr_c = gated_residual_mix_fwd(
        &cpu,
        &mb_c,
        &hc,
        &DenseTensor::from_f32_slice(&cpu, &[16, 4], &gl_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[4, 4], &bh_v).unwrap(),
    )
    .unwrap();
    let gr_g = gated_residual_mix_fwd(
        &gpu,
        &mb_g,
        &hg,
        &DenseTensor::from_f32_slice(&gpu, &[16, 4], &gl_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[4, 4], &bh_v).unwrap(),
    )
    .unwrap();
    assert!(max_abs_diff(&gr_c.to_f32_vec(&cpu).unwrap(), &gr_g.to_f32_vec(&gpu).unwrap()) < 1e-5);

    let cands_v = rng.normal_vec(3 * 16 * 32, 0.5);
    let qw_v = rng.normal_vec(32, 0.5);
    let ar_c = attn_res_depth_mix_fwd(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[3, 16, 32], &cands_v).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[32], &qw_v).unwrap(),
        1e-6,
    )
    .unwrap();
    let ar_g = attn_res_depth_mix_fwd(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[3, 16, 32], &cands_v).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[32], &qw_v).unwrap(),
        1e-6,
    )
    .unwrap();
    assert!(max_abs_diff(&ar_c.to_f32_vec(&cpu).unwrap(), &ar_g.to_f32_vec(&gpu).unwrap()) < 1e-5);

    // 4. block_diffusion_attn_fwd across ALL 5 mask modes + Gemma softcap!
    let qv = rng.normal_vec(1 * 4 * 12 * 16, 0.5);
    let kv = rng.normal_vec(1 * 2 * 12 * 16, 0.5);
    let vv = rng.normal_vec(1 * 2 * 12 * 16, 0.5);
    let qc = DenseTensor::from_f32_slice(&cpu, &[1, 4, 12, 16], &qv).unwrap();
    let kc = DenseTensor::from_f32_slice(&cpu, &[1, 2, 12, 16], &kv).unwrap();
    let vc = DenseTensor::from_f32_slice(&cpu, &[1, 2, 12, 16], &vv).unwrap();
    let qg = DenseTensor::from_f32_slice(&gpu, &[1, 4, 12, 16], &qv).unwrap();
    let kg = DenseTensor::from_f32_slice(&gpu, &[1, 2, 12, 16], &kv).unwrap();
    let vg = DenseTensor::from_f32_slice(&gpu, &[1, 2, 12, 16], &vv).unwrap();
    for (tag, p0, p1, cap) in [
        (BlockDiffMaskTag::Causal, 0, 0, 0.0),
        (BlockDiffMaskTag::Bidirectional, 0, 0, 0.0),
        (BlockDiffMaskTag::SlidingWindow, 4, 0, 30.0),
        (BlockDiffMaskTag::BlockDiffusion, 4, 0, 30.0),
        (BlockDiffMaskTag::HybridPrefixBidirectional, 6, 3, 0.0),
    ] {
        let (oc, _) = block_diffusion_attn_fwd(&cpu, &qc, &kc, &vc, tag, p0, p1, cap).unwrap();
        let (og, _) = block_diffusion_attn_fwd(&gpu, &qg, &kg, &vg, tag, p0, p1, cap).unwrap();
        let diff = max_abs_diff(&oc.to_f32_vec(&cpu).unwrap(), &og.to_f32_vec(&gpu).unwrap());
        assert!(diff < 1e-5, "block_diffusion_attn_fwd {tag:?} diff = {diff}");
    }

    // 5. dlm_token_confidence_fwd, magisparse_fragment_attn_fwd, avg_pool_keys_fwd, concat_last_dim_2d_fwd, row_sigmoid_scale_fwd
    let log_v = rng.normal_vec(2 * 8 * 64, 1.0);
    let (_, cc, mc, ec2) =
        dlm_token_confidence_fwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 8, 64], &log_v).unwrap(), 1.0)
            .unwrap();
    let (_, cg, mg, eg2) =
        dlm_token_confidence_fwd(&gpu, &DenseTensor::from_f32_slice(&gpu, &[2, 8, 64], &log_v).unwrap(), 1.0)
            .unwrap();
    assert!(max_abs_diff(&cc.to_f32_vec(&cpu).unwrap(), &cg.to_f32_vec(&gpu).unwrap()) < 1e-5);
    assert!(max_abs_diff(&mc.to_f32_vec(&cpu).unwrap(), &mg.to_f32_vec(&gpu).unwrap()) < 1e-5);
    assert!(max_abs_diff(&ec2.to_f32_vec(&cpu).unwrap(), &eg2.to_f32_vec(&gpu).unwrap()) < 1e-5);

    let frag_tbl = vec![0i32, 8, 0, 8, 0];
    let mqv = rng.normal_vec(4 * 8 * 16, 0.4);
    let mkv = rng.normal_vec(8 * 16, 0.4);
    let fc = magisparse_fragment_attn_fwd(
        &cpu,
        &DenseTensor::from_f32_slice(&cpu, &[4, 8, 16], &mqv).unwrap(),
        &DenseTensor::from_f32_slice(&cpu, &[8, 16], &mkv).unwrap(),
        &frag_tbl,
        8,
        4,
    )
    .unwrap();
    let fg = magisparse_fragment_attn_fwd(
        &gpu,
        &DenseTensor::from_f32_slice(&gpu, &[4, 8, 16], &mqv).unwrap(),
        &DenseTensor::from_f32_slice(&gpu, &[8, 16], &mkv).unwrap(),
        &frag_tbl,
        8,
        4,
    )
    .unwrap();
    assert!(max_abs_diff(&fc.to_f32_vec(&cpu).unwrap(), &fg.to_f32_vec(&gpu).unwrap()) < 1e-5);

    let ap_c = avg_pool_keys_fwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[1, 16, 32], &h_v).unwrap(), 4).unwrap();
    let ap_g = avg_pool_keys_fwd(&gpu, &DenseTensor::from_f32_slice(&gpu, &[1, 16, 32], &h_v).unwrap(), 4).unwrap();
    assert!(max_abs_diff(&ap_c.to_f32_vec(&cpu).unwrap(), &ap_g.to_f32_vec(&gpu).unwrap()) < 1e-5);

    let cc_c = concat_last_dim_2d_fwd(&cpu, &hc, &hc).unwrap();
    let cc_g = concat_last_dim_2d_fwd(&gpu, &hg, &hg).unwrap();
    assert!(max_abs_diff(&cc_c.to_f32_vec(&cpu).unwrap(), &cc_g.to_f32_vec(&gpu).unwrap()) < 1e-5);

    let g16 = rng.normal_vec(16, 0.5);
    let rs_c = row_sigmoid_scale_fwd(&cpu, &hc, &DenseTensor::from_f32_slice(&cpu, &[16], &g16).unwrap()).unwrap();
    let rs_g = row_sigmoid_scale_fwd(&gpu, &hg, &DenseTensor::from_f32_slice(&gpu, &[16], &g16).unwrap()).unwrap();
    assert!(max_abs_diff(&rs_c.to_f32_vec(&cpu).unwrap(), &rs_g.to_f32_vec(&gpu).unwrap()) < 1e-5);
    println!("[L1 12x Device-Resident CUDA Kernels OK] All CPU <-> GPU diffs < 1e-5");
}

#[test]
fn test_zero_debt_param_overlay_and_engram_residual_live_gpu() {
    let (ctx, is_gpu) = gpu_or_cpu();
    let reg = ArchitectureRegistry::with_builtin_recipes();
    let mut rng = SplitMix64::new(4040);
    let x = DenseTensor::from_f32_slice(&ctx, &[1, 6, 32], &rng.normal_vec(6 * 32, 0.4)).unwrap();

    // 1. Verify Engram output is ACTUALLY folded into DeepSeekV4 residual stream AND responds to L4 ParamOverlayResolver!
    let ds_json = r#"{"model_type":"deepseek_v4","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"num_routed_experts":4,"num_experts_per_tok":2}"#;
    let built_ds = reg.build_from_json(&ctx, ds_json, 41).unwrap();
    let mut in_map = BTreeMap::new();
    in_map.insert(NetRole::BACKBONE, TensorPacket::single(TensorPacket::PORT_INPUT, x.clone()));
    let base_out = built_ds
        .instance
        .forward_dag_ports_with_overlay(&ctx, &in_map, None)
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();

    // Perturb Engram `w_v` via L4 ParamPathId -> MUST change final logits (proving Engram is NOT discarded!).
    let eng_id = built_ds
        .instance
        .unified_paths()
        .id_of("backbone::layers.0.engram.w_v.weight")
        .expect("engram.w_v.weight missing from PathRegistry!");
    let eng_ov = IdDeltaResolver {
        target_id: eng_id,
        delta_val: 0.25,
    };
    let eng_out = built_ds
        .instance
        .forward_dag_ports_with_overlay(&ctx, &in_map, Some(&eng_ov))
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let eng_diff = max_abs_diff(&base_out, &eng_out);
    assert!(
        eng_diff > 1e-3,
        "Engram ParamOverlay MUST affect DeepSeekV4 logits (was discarded before!): diff={eng_diff}"
    );

    // Perturb MoE shared expert weights via L4 ParamPathId -> MUST change final logits!
    let moe_id = built_ds
        .instance
        .unified_paths()
        .id_of("backbone::layers.0.moe.shared_experts.0.w_down.weight")
        .expect("moe.shared_experts.0.w_down.weight missing from PathRegistry!");
    let moe_ov = IdDeltaResolver {
        target_id: moe_id,
        delta_val: 0.25,
    };
    let moe_out = built_ds
        .instance
        .forward_dag_ports_with_overlay(&ctx, &in_map, Some(&moe_ov))
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let moe_diff = max_abs_diff(&base_out, &moe_out);
    assert!(moe_diff > 1e-3, "MoE ParamOverlay MUST affect logits: diff={moe_diff}");

    // 2. Verify Qwen4 `GatedResidualConnection` exposes `backbone::layers.0.conn_attn.gate_proj.weight`
    //    in `PathRegistry` AND responds live to `ParamOverlayResolver`!
    let qwen_json = r#"{"model_type":"qwen4","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2}"#;
    let built_q4 = reg.build_from_json(&ctx, qwen_json, 42).unwrap();
    let conn_id = built_q4
        .instance
        .unified_paths()
        .id_of("backbone::layers.0.conn_attn.gate_proj.weight")
        .expect("FrontierCompositeStack must expose GatedResidualConnection gate_proj in PathRegistry!");
    let q4_base = built_q4
        .instance
        .forward_dag_ports_with_overlay(&ctx, &in_map, None)
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let conn_ov = IdDeltaResolver {
        target_id: conn_id,
        delta_val: 0.5,
    };
    let q4_mod = built_q4
        .instance
        .forward_dag_ports_with_overlay(&ctx, &in_map, Some(&conn_ov))
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let conn_diff = max_abs_diff(&q4_base, &q4_mod);
    assert!(
        conn_diff > 1e-3,
        "GatedResidualConnection ParamOverlay MUST affect logits: diff={conn_diff}"
    );

    // 3. Verify FrontierSpeculativeBridge propagates `ParamOverlay` and validates `SpecDraftStrategy`!
    let dflash = Arc::new(DFlashBlockDiffusionDrafter::new(&ctx, 64, 32, 4, 1, 55).unwrap());
    let bridge = FrontierSpeculativeBridge::new(
        dflash,
        Arc::new(StaticVerificationScheduler { draft_len: 4 }),
    );
    assert!(matches!(
        bridge.strategy_descriptor(),
        SpecDraftStrategy::DFlashBlockDiffusion { block_len: 4, .. }
    ));
    let dctx = DraftContext {
        last_hidden: DenseTensor::from_f32_slice(&ctx, &[1, 32], &rng.normal_vec(32, 0.5)).unwrap(),
        anchor_tokens: vec![3],
        target_layer_contexts: vec![],
    };
    let reqs = [RequestId::from_nonzero(NonZeroU64::new(1).unwrap())];
    let seqs = [SeqId::from_nonzero(NonZeroU64::new(1).unwrap())];
    let (_, p0, _) = bridge
        .draft_candidates(&ctx, &dctx, &reqs, &seqs, &[4], &[None])
        .unwrap();
    let lm_ov = SubstringDeltaOverlay {
        match_substr: "drafter.lm_head.weight",
        delta_val: 0.4,
    };
    let (_, p1, _) = bridge
        .draft_candidates_with_overlay(&ctx, &dctx, &reqs, &seqs, &[4], &[None], "drafter", &lm_ov)
        .unwrap();
    let draft_diff = max_abs_diff(
        &p0.draft_logits.unwrap().to_f32_vec(&ctx).unwrap(),
        &p1.draft_logits.unwrap().to_f32_vec(&ctx).unwrap(),
    );
    assert!(
        draft_diff > 1e-2,
        "Speculative bridge ParamOverlay must affect draft logits: {draft_diff}"
    );
    println!(
        "[Zero-Debt Contract Audit GPU={is_gpu} OK] engram_delta={eng_diff:.4}, moe_delta={moe_diff:.4}, conn_delta={conn_diff:.4}, draft_ov_delta={draft_diff:.4}"
    );
}

#[test]
fn test_dlm_llada_tidar_diffusion_gemma_training_and_l5_serving_gpu() {
    let (ctx, is_gpu) = gpu_or_cpu();
    let reg = ArchitectureRegistry::with_builtin_recipes();
    assert_eq!(reg.recipe_count(), 31);
    let mut rng = SplitMix64::new(5050);

    let vocab = 64usize;
    let d_model = 32usize;
    let mask_id = 63u32;

    // 1. LLaDA: Bidirectional Masked Diffusion ELBO + L5 DiscreteDiffusionPipeline
    let llada_json = r#"{"model_type":"llada","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2}"#;
    let built_llada = reg.build_from_json(&ctx, llada_json, 601).unwrap();
    let inst_llada = Arc::new(built_llada.instance);
    let emb_llada = Embedding::new(&ctx, vocab, d_model, &mut rng).unwrap();
    let sched_llada = DiscreteDiffusionScheduler::llada_default(vocab, mask_id);

    let clean = vec![1u32, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17];
    let (noisy, mflags) = sched_llada.forward_corrupt_tokens(&clean, 4, 0.5, 77);
    assert!(mflags[..4].iter().all(|&m| !m), "Prompt tokens must never be masked!");
    assert!(mflags[4..].iter().any(|&m| m), "Suffix must contain masked tokens!");
    let ids_i32: Vec<i32> = noisy.iter().map(|&u| u as i32).collect();
    let emb_t = emb_llada
        .forward_infer(&ctx, &i32_tensor_from_slice(&ctx, &[1, 12], &ids_i32).unwrap())
        .unwrap();
    let mut in_map = BTreeMap::new();
    in_map.insert(NetRole::BACKBONE, TensorPacket::single(TensorPacket::PORT_INPUT, emb_t));
    let llada_logits = inst_llada
        .forward_dag_ports_with_overlay(&ctx, &in_map, None)
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .clone();
    let (elbo_loss, n_masked) = sched_llada
        .compute_masked_diffusion_elbo_loss(&ctx, &llada_logits, &[clean], &[mflags], 0.5)
        .unwrap();
    assert!(elbo_loss.is_finite() && elbo_loss > 0.0 && n_masked > 0);

    let pipe_llada = DiscreteDiffusionPipeline::new(
        inst_llada,
        emb_llada,
        sched_llada,
        DiscreteDiffusionMode::MaskedRemasking,
        8,
        None,
    );
    let mut req = ServingRequest::new(RequestId::from_nonzero(NonZeroU64::new(1).unwrap()));
    req.prompt_tokens = vec![1, 2, 3, 4];
    req.max_steps = 4;
    let resp_llada = pipe_llada.execute(&ctx, &req).unwrap();
    assert_eq!(resp_llada.pipeline_kind, PipelineKind::DiscreteDiffusion);
    assert_eq!(resp_llada.generated_tokens.len(), 8);
    assert!(resp_llada.generated_tokens.iter().all(|&t| t != mask_id));
    assert_eq!(pipe_llada.last_state().unwrap().remaining_masks(), 0);

    // 2. TiDAR: HybridPrefixBidirectional Causality + Joint Loss + 1-Pass Dual Serving
    let tidar_json = r#"{"model_type":"tidar","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"tidar_prefix_len":4,"tidar_block_len":4}"#;
    let built_tidar = reg.build_from_json(&ctx, tidar_json, 602).unwrap();
    let x_a_v = rng.normal_vec(8 * d_model, 0.4);
    let mut x_b_v = x_a_v.clone();
    for v in &mut x_b_v[4 * d_model..] {
        *v += 1.5;
    }
    let mut map_a = BTreeMap::new();
    map_a.insert(
        NetRole::BACKBONE,
        TensorPacket::single(
            TensorPacket::PORT_INPUT,
            DenseTensor::from_f32_slice(&ctx, &[1, 8, d_model as i64], &x_a_v).unwrap(),
        ),
    );
    let mut map_b = BTreeMap::new();
    map_b.insert(
        NetRole::BACKBONE,
        TensorPacket::single(
            TensorPacket::PORT_INPUT,
            DenseTensor::from_f32_slice(&ctx, &[1, 8, d_model as i64], &x_b_v).unwrap(),
        ),
    );
    let la = built_tidar
        .instance
        .forward_dag_ports_with_overlay(&ctx, &map_a, None)
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .clone();
    let lb = built_tidar
        .instance
        .forward_dag_ports_with_overlay(&ctx, &map_b, None)
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .clone();
    let lav = la.to_f32_vec(&ctx).unwrap();
    let lbv = lb.to_f32_vec(&ctx).unwrap();
    let prefix_leak = max_abs_diff(&lav[..4 * vocab], &lbv[..4 * vocab]);
    let suffix_delta = max_abs_diff(&lav[4 * vocab..], &lbv[4 * vocab..]);
    assert!(
        prefix_leak < 1e-6 && suffix_delta > 1e-3,
        "TiDAR HybridPrefixBidirectional mask violated: prefix_leak={prefix_leak}, suffix_delta={suffix_delta}"
    );

    let sched_tidar = DiscreteDiffusionScheduler::tidar_default(vocab, mask_id);
    let tidar_clean = vec![1u32, 2, 3, 4, 20, 21, 22, 23];
    let tidar_masks = vec![false, false, false, false, true, true, true, true];
    let joint = sched_tidar
        .compute_tidar_joint_loss(&ctx, &la, &[tidar_clean], &[tidar_masks], 4, 0.5, 1.0, 1.0)
        .unwrap();
    assert!(joint.ar_prefix_ce > 0.0 && joint.diffusion_block_ce > 0.0 && joint.masked_tokens_evaluated == 4);

    SpecDraftStrategy::TiDarSelfDraft { draft_block_len: 4 }.validate().unwrap();
    let pipe_tidar = DiscreteDiffusionPipeline::new(
        Arc::new(built_tidar.instance),
        Embedding::new(&ctx, vocab, d_model, &mut rng).unwrap(),
        sched_tidar,
        DiscreteDiffusionMode::TiDarHybridDual { draft_block_len: 4 },
        6,
        None,
    );
    let mut req_t = ServingRequest::new(RequestId::from_nonzero(NonZeroU64::new(2).unwrap()));
    req_t.prompt_tokens = vec![1, 2, 3, 4];
    req_t.max_steps = 4;
    let resp_tidar = pipe_tidar.execute(&ctx, &req_t).unwrap();
    assert!(!resp_tidar.generated_tokens.is_empty());

    // 3. DiffusionGemma: BlockDiffusion Causality + QK-Norm + Softcap + CoW State Fork
    let dg_json = r#"{"model_type":"diffusion_gemma","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"diffusion_block_size":4,"attn_logit_softcapping":30.0}"#;
    let built_dg = reg.build_from_json(&ctx, dg_json, 603).unwrap();
    let dga = built_dg
        .instance
        .forward_dag_ports_with_overlay(&ctx, &map_a, None)
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let dgb = built_dg
        .instance
        .forward_dag_ports_with_overlay(&ctx, &map_b, None)
        .unwrap()[&NetRole::LM_HEAD]
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let blk0_leak = max_abs_diff(&dga[..4 * vocab], &dgb[..4 * vocab]);
    assert!(
        blk0_leak < 1e-6,
        "DiffusionGemma BlockDiffusion leaked future block into Block 0: {blk0_leak}"
    );

    let slot = DiscreteDiffusionStateSlot::new(&[1, 2, 3, 4], 8, mask_id, 4, ctx.device().handle()).unwrap();
    let key = StateSlotKey::new(
        NetRole::BACKBONE,
        StateSlotId::new(1).unwrap(),
        ModelStateSlotKind::DiscreteDiffusion,
    );
    let container = ModelStateContainer::empty(Arc::clone(built_dg.instance.registry()))
        .with_slot(key, ModelStateSlot::DiscreteDiffusion(slot))
        .unwrap();
    let forked = container
        .fork_branch(StateForkPolicy::DeepDetachSequence, Some(&ctx))
        .unwrap();
    assert_eq!(
        forked
            .require(key)
            .unwrap()
            .as_discrete_diffusion()
            .unwrap()
            .remaining_masks(),
        8
    );

    let inst_dg = Arc::new(built_dg.instance);
    let mut sched_dg = DiscreteDiffusionScheduler::diffusion_gemma_default(vocab, mask_id, 4);
    let pipe_dg = DiscreteDiffusionPipeline::new(
        inst_dg.clone(),
        Embedding::new(&ctx, vocab, d_model, &mut rng).unwrap(),
        sched_dg.clone(),
        DiscreteDiffusionMode::MaskedRemasking,
        8,
        None,
    );
    let resp_dg = pipe_dg.execute(&ctx, &req).unwrap();
    assert_eq!(resp_dg.generated_tokens.len(), 8);
    assert!(resp_dg.generated_tokens.iter().all(|&t| t != mask_id));

    sched_dg.remask_policy = RemaskPolicy::EntropyThreshold {
        max_entropy: 4.5,
        min_unmask_per_step: 2,
    };
    let pipe_ent = DiscreteDiffusionPipeline::new(
        inst_dg,
        Embedding::new(&ctx, vocab, d_model, &mut rng).unwrap(),
        sched_dg,
        DiscreteDiffusionMode::MaskedRemasking,
        8,
        None,
    );
    let resp_ent = pipe_ent.execute(&ctx, &req).unwrap();
    assert!(resp_ent.generated_tokens.iter().all(|&t| t != mask_id));

    println!(
        "[DLM Suite GPU={is_gpu} OK] LLaDA ELBO={elbo_loss:.4} (unmasked=8), TiDAR prefix_leak={prefix_leak:.1e} joint=({:.3},{:.3}) gen={}, DiffusionGemma blk0_leak={blk0_leak:.1e}",
        joint.ar_prefix_ce,
        joint.diffusion_block_ce,
        resp_tidar.generated_tokens.len()
    );
}
