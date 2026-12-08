//! Unified Linear Attention (StandardLinear / RetNet / GLA / Mamba-2 SSD / DeltaNet / GDN / GDN-2 / KDA)
//! + Class-Equivalence `SequenceMixer` SPI (`UniversalAttention` === `LinearAttention` === `SsmBlock`)
//! E2E Verification Suite.

use std::sync::Arc;

use synop_compute::{
    linear_attention_recurrence, slice_dim, ComputeContext, ComputeResult, DenseTensor,
    LinearAttnRecurrenceMode,
};
use synop_hal::CudaDevice;
use synop_nn::{
    HybridSequenceBlock, LinearAttention, LinearAttentionConfig, LinearAttentionVariant,
    NoopParamOverlay, ParamOverlay, PortModule, SequenceMixer, SequenceMixerKind, SplitMix64,
    SsmBlock, TensorPacket, UniversalAttention, UniversalAttentionConfig,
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

struct ScaleOverlay {
    needle: &'static str,
    scale: f32,
}

impl ParamOverlay for ScaleOverlay {
    fn resolve(
        &self,
        ctx: &ComputeContext,
        path: &str,
        base: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        if !path.contains(self.needle) {
            return Ok(base.clone());
        }
        let s = DenseTensor::from_f32_slice(ctx, &[1], &[self.scale])?;
        synop_compute::binary_broadcast(ctx, base, &s, synop_compute::BinaryBroadcastOp::Mul)
    }
}

#[test]
fn test_linear_attention_exact_householder_delta_overwrite_and_all_8_variants() {
    let (ctx, backend) = pick_ctx();

    // 1. Exact Householder Delta-Rule Erasure Proof at Layer 1 Kernel Level:
    //    Write (k, v1=[1, 2, 3, 4]) at t=0, then overwrite same unit key (k, v2=[10, -5, 2, 7]) at t=1
    //    with alpha=1, beta=1. GatedDelta MUST erase v1 and return exact v2!
    let k_unit = [0.5f32, 0.5, 0.5, 0.5]; // ||k||_2 = 1.0
    let mut q_vec = Vec::new();
    let mut k_vec = Vec::new();
    q_vec.extend_from_slice(&k_unit);
    q_vec.extend_from_slice(&k_unit);
    k_vec.extend_from_slice(&k_unit);
    k_vec.extend_from_slice(&k_unit);
    let v_vec = [1.0f32, 2.0, 3.0, 4.0, 10.0, -5.0, 2.0, 7.0];

    let q = DenseTensor::from_f32_slice(&ctx, &[1, 1, 2, 4], &q_vec).unwrap();
    let k = DenseTensor::from_f32_slice(&ctx, &[1, 1, 2, 4], &k_vec).unwrap();
    let v = DenseTensor::from_f32_slice(&ctx, &[1, 1, 2, 4], &v_vec).unwrap();
    let alpha = DenseTensor::from_f32_slice(&ctx, &[1, 1, 2, 1], &[1.0, 1.0]).unwrap();
    let beta = DenseTensor::from_f32_slice(&ctx, &[1, 1, 2], &[1.0, 1.0]).unwrap();

    let (y_delta, _) = linear_attention_recurrence(
        &ctx,
        &q,
        &k,
        None,
        &v,
        &alpha,
        &beta,
        None,
        LinearAttnRecurrenceMode::GatedDelta,
    )
    .unwrap();
    let yd = y_delta.to_f32_vec(&ctx).unwrap();
    let delta_err = max_abs_diff(&yd[4..8], &[10.0, -5.0, 2.0, 7.0]);
    assert!(delta_err < 1e-5, "Householder delta rule failed exact overwrite! err={delta_err:e}");

    // Compare against Additive mode which accumulates v1 + v2 = [11, -3, 5, 11]
    let (y_add, _) = linear_attention_recurrence(
        &ctx,
        &q,
        &k,
        None,
        &v,
        &alpha,
        &beta,
        None,
        LinearAttnRecurrenceMode::Additive,
    )
    .unwrap();
    let ya = y_add.to_f32_vec(&ctx).unwrap();
    let add_err = max_abs_diff(&ya[4..8], &[11.0, -3.0, 5.0, 11.0]);
    assert!(add_err < 1e-5, "Additive linear attention mismatch! err={add_err:e}");

    // 2. Run ALL 8 LinearAttention variants + verify EXACT chunked O(1) state continuity!
    let mut rng = SplitMix64::new(2026_0901);
    let x_full =
        DenseTensor::from_f32_slice(&ctx, &[2, 6, 16], &rng.normal_vec(2 * 6 * 16, 0.5)).unwrap();
    let x_part1 = slice_dim(&ctx, &x_full, 1, 0, 3).unwrap();
    let x_part2 = slice_dim(&ctx, &x_full, 1, 3, 6).unwrap();

    let all_variants = [
        LinearAttentionVariant::StandardLinear,
        LinearAttentionVariant::RetNet,
        LinearAttentionVariant::Gla,
        LinearAttentionVariant::Mamba2Ssd,
        LinearAttentionVariant::DeltaNet,
        LinearAttentionVariant::Gdn,
        LinearAttentionVariant::Gdn2,
        LinearAttentionVariant::Kda,
    ];
    for &variant in &all_variants {
        let cfg = LinearAttentionConfig::for_variant(variant, 16, 4);
        let la = LinearAttention::new(&ctx, &cfg, &mut rng).unwrap();
        assert_eq!(la.mixer_kind(), SequenceMixerKind::LinearAttention(variant));
        assert!(la.is_recurrent_o1());
        assert_eq!(la.recurrent_state_shape(), Some([4, 4, 4]));

        let (y_full, st_full) = la
            .forward_linear_attn_with_state(&ctx, &x_full, None, "la", &NoopParamOverlay)
            .unwrap();
        let (_y1, st1) = la
            .forward_linear_attn_with_state(&ctx, &x_part1, None, "la", &NoopParamOverlay)
            .unwrap();
        let (y2, st2) = la
            .forward_linear_attn_with_state(&ctx, &x_part2, Some(&st1), "la", &NoopParamOverlay)
            .unwrap();

        let y_full_tail = slice_dim(&ctx, &y_full, 1, 3, 6).unwrap().to_f32_vec(&ctx).unwrap();
        let y2_vec = y2.to_f32_vec(&ctx).unwrap();
        let y_err = max_abs_diff(&y_full_tail, &y2_vec);
        let st_err = max_abs_diff(&st_full.to_f32_vec(&ctx).unwrap(), &st2.to_f32_vec(&ctx).unwrap());
        assert!(
            y_err < 1e-5 && st_err < 1e-5,
            "Variant {variant:?} chunked O(1) state continuity failed: y_err={y_err:e}, st_err={st_err:e}"
        );
    }

    ctx.allocator().empty_cache();
    println!("[LinearAttention {backend}] Householder Delta(err={delta_err:e}) + All 8 Variants (Standard/RetNet/GLA/Mamba2SSD/DeltaNet/GDN/GDN-2/KDA) Chunked O(1) Continuity OK");
}

#[test]
fn test_sequence_mixer_class_equivalence_hybrid_stack_softmax_linear_ssm() {
    let (ctx, backend) = pick_ctx();
    let mut rng = SplitMix64::new(2026_0902);

    // Build a 5-layer heterogeneous Hybrid Stack where Softmax Attention, Linear Attention
    // (GDN, GDN-2, KDA), and SSM (SsmBlock) are 100% class-equivalent `Arc<dyn SequenceMixer>` peers!
    let mixers: Vec<Arc<dyn SequenceMixer>> = vec![
        Arc::new(
            LinearAttention::new(
                &ctx,
                &LinearAttentionConfig::for_variant(LinearAttentionVariant::Gdn, 16, 4),
                &mut rng,
            )
            .unwrap(),
        ),
        Arc::new(
            LinearAttention::new(
                &ctx,
                &LinearAttentionConfig::for_variant(LinearAttentionVariant::Gdn2, 16, 4),
                &mut rng,
            )
            .unwrap(),
        ),
        Arc::new(
            LinearAttention::new(
                &ctx,
                &LinearAttentionConfig::for_variant(LinearAttentionVariant::Kda, 16, 4),
                &mut rng,
            )
            .unwrap(),
        ),
        Arc::new(
            UniversalAttention::new_gqa(
                &ctx,
                &UniversalAttentionConfig::causal_gqa(16, 4, 2, 10_000.0),
                &mut rng,
            )
            .unwrap(),
        ),
        Arc::new(SsmBlock::new(&ctx, 16, 8, &mut rng).unwrap()),
    ];

    let expected_kinds = [
        SequenceMixerKind::LinearAttention(LinearAttentionVariant::Gdn),
        SequenceMixerKind::LinearAttention(LinearAttentionVariant::Gdn2),
        SequenceMixerKind::LinearAttention(LinearAttentionVariant::Kda),
        SequenceMixerKind::SoftmaxAttention,
        SequenceMixerKind::StateSpaceModel,
    ];
    let blocks: Vec<HybridSequenceBlock> = mixers
        .into_iter()
        .map(|m| HybridSequenceBlock::new(&ctx, m, 32, 1e-6, &mut rng).unwrap())
        .collect();
    for (blk, &exp) in blocks.iter().zip(expected_kinds.iter()) {
        assert_eq!(blk.mixer_kind(), exp);
    }

    let x = DenseTensor::from_f32_slice(&ctx, &[2, 5, 16], &rng.normal_vec(2 * 5 * 16, 0.4)).unwrap();

    // Forward through all 5 class-equivalent blocks (base vs ParamOverlay on mixer o_proj)
    let mut h_base = x.clone();
    let mut recurrent_states = 0usize;
    for (i, blk) in blocks.iter().enumerate() {
        let pkt = blk
            .forward_ports_with_overlay(
                &ctx,
                &TensorPacket::single(TensorPacket::PORT_HIDDEN, h_base),
                &format!("layers.{i}"),
                &NoopParamOverlay,
            )
            .unwrap();
        if pkt.get(LinearAttention::PORT_STATE_OUT).is_some() {
            recurrent_states += 1;
        }
        h_base = pkt.require(TensorPacket::PORT_OUTPUT).unwrap().clone();
    }
    assert_eq!(recurrent_states, 3, "3 LinearAttention layers must emit recurrent state_out");
    let v_base = h_base.to_f32_vec(&ctx).unwrap();
    assert!(v_base.iter().all(|v| v.is_finite()));

    let ov = ScaleOverlay {
        needle: "mixer.o_proj",
        scale: 2.0,
    };
    let mut h_ov = x;
    for (i, blk) in blocks.iter().enumerate() {
        let pkt = blk
            .forward_ports_with_overlay(
                &ctx,
                &TensorPacket::single(TensorPacket::PORT_HIDDEN, h_ov),
                &format!("layers.{i}"),
                &ov,
            )
            .unwrap();
        h_ov = pkt.require(TensorPacket::PORT_OUTPUT).unwrap().clone();
    }
    let v_ov = h_ov.to_f32_vec(&ctx).unwrap();
    assert!(
        max_abs_diff(&v_base, &v_ov) > 1e-3,
        "ParamOverlay must propagate through HybridSequenceBlock -> SequenceMixer"
    );

    ctx.allocator().empty_cache();
    println!("[SequenceMixer Class Equivalence {backend}] 5-Layer Hybrid Stack [GDN -> GDN-2 -> KDA -> SoftmaxGQA -> SSM] + ParamOverlay OK");
}
