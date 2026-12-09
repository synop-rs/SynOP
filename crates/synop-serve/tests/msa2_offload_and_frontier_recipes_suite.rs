//! Layer 4 & Layer 5 Physical GPU E2E Verification Suite:
//! 1. L5 `OffloadedSparseKvPrefetcher`: exact 4,096 B (4 KB) FP8 Shared-KV page blocks + 2-layer
//!    lookahead prefetch hit/miss/PCIe telemetry on GPU.
//! 2. L5 `FrontierSpeculativeBridge`: end-to-end `MTP`, `DFlash` (1-pass), and `DSpark` (dynamic
//!    verification length) bridging into validated L5 `SpecTreeCandidate`s on GPU.
//! 3. L4 Frontier Recipes (all 6 new 2026 frontier families): `deepseek_v4`, `deepseek_v4_pro`,
//!    `minimax_m4` (2-Layer Lookahead), `qwen4`, `kimi_k3`, `raon_mhc`, `nemotron_latent_moe`
//!    built via `ArchitectureRegistry::with_builtin_recipes()` and executed live on GPU!

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_hal::CudaDevice;
use synop_model::{ArchitectureRegistry, NetRole};
use synop_nn::{
    DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter, DraftContext,
    HardwareAwareConfidenceScheduler, MtpModuleChain, SplitMix64, StaticVerificationScheduler,
    TensorPacket,
};
use synop_serve::{
    FrontierSpeculativeBridge, OffloadedSparseKvPrefetcher, RequestId, SeqId,
    MSA2_OFFLOAD_PAGE_BYTES,
};

fn active_ctx() -> (Arc<ComputeContext>, bool) {
    if let Ok(dev) = CudaDevice::open_device(0) {
        if let Ok(ctx) = ComputeContext::cuda(dev, 1024 * 1024) {
            return (ctx, true);
        }
    }
    (ComputeContext::cpu(2).unwrap(), false)
}

fn shape_slice(t: &DenseTensor) -> Vec<usize> {
    t.dims()[..t.rank()].to_vec()
}

#[test]
fn msa2_4kb_fp8_host_offload_kv_prefetcher_gpu() {
    let (ctx, is_gpu) = active_ctx();
    let mut prefetcher = OffloadedSparseKvPrefetcher::msa2_4kb(4);
    assert_eq!(MSA2_OFFLOAD_PAGE_BYTES, 4096);

    let mut rng = SplitMix64::new(606);
    let blk0 = rng.normal_vec(16 * 256, 0.5);
    let blk1 = rng.normal_vec(16 * 256, 0.5);

    let sz0 = prefetcher.offload_block_from_f32(2, 0, &blk0).unwrap();
    let sz1 = prefetcher.offload_block_from_f32(2, 1, &blk1).unwrap();
    assert_eq!(sz0, 4096);
    assert_eq!(sz1, 4096);

    let transferred = prefetcher.schedule_lookahead_prefetch(&ctx, 2, &[0, 1]).unwrap();
    assert_eq!(transferred, 2);
    assert_eq!(prefetcher.stats().pcie_h2d_bytes, 8192);

    let transferred_again = prefetcher.schedule_lookahead_prefetch(&ctx, 2, &[0]).unwrap();
    assert_eq!(transferred_again, 0);
    assert_eq!(prefetcher.stats().hbm_cache_hits, 1);

    let kv_dev = prefetcher.consume_prefetched_blocks(&ctx, 2, &[0, 1]).unwrap();
    assert_eq!(shape_slice(&kv_dev), &[32, 256]);
    let deq = kv_dev.to_f32_vec(&ctx).unwrap();
    let max_q_err = blk0
        .iter()
        .chain(blk1.iter())
        .zip(deq.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_q_err < 0.12, "FP8 E4M3 4KB page max quant error = {max_q_err}");
    println!(
        "[MSA2 4KB Host-Offload Prefetcher | gpu={is_gpu}] page={}B, pcie_h2d={}B, hits={}, max_fp8_err={max_q_err:.4}",
        sz0,
        prefetcher.stats().pcie_h2d_bytes,
        prefetcher.stats().hbm_cache_hits
    );
}

#[test]
fn l5_frontier_speculative_bridge_mtp_dflash_dspark_gpu() {
    let (ctx, is_gpu) = active_ctx();
    let mut rng = SplitMix64::new(707);
    let (b, d, v) = (2usize, 32usize, 64usize);

    let dctx = DraftContext {
        last_hidden: DenseTensor::from_f32_slice(
            &ctx,
            &[b as i64, d as i64],
            &rng.normal_vec(b * d, 0.5),
        )
        .unwrap(),
        anchor_tokens: vec![3, 9],
        target_layer_contexts: vec![
            DenseTensor::from_f32_slice(
                &ctx,
                &[b as i64, 4, d as i64],
                &rng.normal_vec(b * 4 * d, 0.4),
            )
            .unwrap(),
            DenseTensor::from_f32_slice(
                &ctx,
                &[b as i64, 4, d as i64],
                &rng.normal_vec(b * 4 * d, 0.4),
            )
            .unwrap(),
        ],
    };
    let reqs = [
        RequestId::from_nonzero(NonZeroU64::new(1).unwrap()),
        RequestId::from_nonzero(NonZeroU64::new(2).unwrap()),
    ];
    let seqs = [
        SeqId::from_nonzero(NonZeroU64::new(10).unwrap()),
        SeqId::from_nonzero(NonZeroU64::new(20).unwrap()),
    ];
    let kv_lens = [16u32, 24u32];
    let snaps = [None, None];

    let mtp_bridge = FrontierSpeculativeBridge::new(
        Arc::new(MtpModuleChain::new(&ctx, v, d, 3, 0.3, 11).unwrap()),
        Arc::new(StaticVerificationScheduler { draft_len: 3 }),
    );
    let (c_mtp, p_mtp, vlen_mtp) = mtp_bridge
        .draft_candidates(&ctx, &dctx, &reqs, &seqs, &kv_lens, &snaps)
        .unwrap();
    assert_eq!(c_mtp.len(), 2);
    assert_eq!(vlen_mtp, 3);
    assert_eq!(p_mtp.drafter_forward_passes, 3);
    assert!(c_mtp[0].is_linear_chain());

    let df_bridge = FrontierSpeculativeBridge::new(
        Arc::new(DFlashBlockDiffusionDrafter::new(&ctx, v, d, 6, 2, 22).unwrap()),
        Arc::new(StaticVerificationScheduler { draft_len: 6 }),
    );
    let (c_df, p_df, vlen_df) = df_bridge
        .draft_candidates(&ctx, &dctx, &reqs, &seqs, &kv_lens, &snaps)
        .unwrap();
    assert_eq!(vlen_df, 6);
    assert_eq!(p_df.drafter_forward_passes, 1);
    assert_eq!(c_df[1].token_ids.len(), 6);

    let ds_bridge = FrontierSpeculativeBridge::new(
        Arc::new(
            DSparkConfidenceDrafter::new(&ctx, v, d, 12, 8, 33)
                .unwrap()
                .with_confidence_bias(2.0),
        ),
        Arc::new(HardwareAwareConfidenceScheduler::default()),
    );
    let (c_ds, _, vlen_ds) = ds_bridge
        .draft_candidates(&ctx, &dctx, &reqs, &seqs, &kv_lens, &snaps)
        .unwrap();
    assert!((1..=8).contains(&vlen_ds));
    assert_eq!(c_ds[0].token_ids.len(), vlen_ds);
    println!(
        "[L5 Speculative Bridge | gpu={is_gpu}] MTP(passes=3,K={vlen_mtp}) DFlash(passes=1,K={vlen_df}) DSpark(dynamic_K={vlen_ds})"
    );
}

#[test]
fn l4_all_6_frontier_recipes_live_execution_gpu() {
    let (ctx, is_gpu) = active_ctx();
    let reg = ArchitectureRegistry::with_builtin_recipes();
    assert_eq!(reg.recipe_count(), 31);

    let mut rng = SplitMix64::new(808);
    let x_data = rng.normal_vec(1 * 8 * 32, 0.4);

    let frontier_types = [
        "deepseek_v4",
        "deepseek_v4_pro",
        "minimax_m4",
        "qwen4",
        "kimi_k3",
        "raon_mhc",
        "nemotron_latent_moe",
    ];

    for (idx, mtype) in frontier_types.iter().enumerate() {
        let cfg_json = format!(
            r#"{{
                "model_type": "{mtype}",
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_routed_experts": 4,
                "num_experts_per_tok": 2,
                "moe_latent_size": 8
            }}"#
        );
        let built = reg.build_from_json(&ctx, &cfg_json, 1000 + idx as u64).unwrap();
        let x = DenseTensor::from_f32_slice(&ctx, &[1, 8, 32], &x_data).unwrap();
        let mut in_map = BTreeMap::new();
        in_map.insert(NetRole::BACKBONE, TensorPacket::single(TensorPacket::PORT_INPUT, x));
        let outputs = built
            .instance
            .forward_dag_ports_with_overlay(&ctx, &in_map, None)
            .unwrap();
        let lm_out = outputs[&NetRole::LM_HEAD]
            .require(TensorPacket::PORT_OUTPUT)
            .unwrap();
        assert_eq!(
            shape_slice(lm_out),
            &[1, 8, 128],
            "Frontier recipe '{mtype}' returned wrong logits shape"
        );
        let vals = lm_out.to_f32_vec(&ctx).unwrap();
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "Frontier recipe '{mtype}' produced non-finite logits!"
        );
        println!(
            "[L4 Frontier Recipe OK | gpu={is_gpu}] model_type={mtype} family={} logits_shape={:?}",
            built.family_name,
            shape_slice(lm_out)
        );
    }
}
