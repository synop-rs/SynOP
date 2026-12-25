//! Layer 5 End-to-End Integration Tests for Qwen3.5 Hybrid Serving Engine (`TurboQuant × PagedAttention`).

use synop_compute::{i32_tensor_from_slice, ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_nn::qwen35::Qwen35Config;
use synop_serve::{
    HybridKvMode, Qwen35EngineConfig, Qwen35SamplingConfig, Qwen35ServingEngine,
};

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

#[test]
fn qwen35_f32_paged_incremental_matches_full_recompute() {
    let ctx = ComputeContext::cpu(4).expect("cpu ctx");
    let cfg = Qwen35Config::tiny_test();
    let ecfg = Qwen35EngineConfig {
        kv_mode: HybridKvMode::F32Paged,
        num_blocks: 32,
        block_size: 4,
        num_splits: 2,
        enable_mtp: false,
    };
    let mut engine = Qwen35ServingEngine::new_random(ctx.clone(), cfg, ScalarDType::F32, 777, ecfg)
        .expect("build engine");

    let tokens = [5u32, 12, 33, 7, 19, 42, 88, 3, 21, 9];
    // 1. Full one-shot prefill of all 10 tokens
    let full_logits = engine.prefill(1, &tokens).expect("full prefill").to_f32_vec(&ctx).unwrap();
    engine.free_sequence(1);

    // 2. Prefill first 5 tokens, then step-by-step paged decode for tokens 5..10
    let _ = engine.prefill(2, &tokens[..5]).expect("prefix prefill");
    let mut last_step = Vec::new();
    for &tok in &tokens[5..] {
        last_step = engine
            .decode_step_batch(&[2], &[tok])
            .expect("decode step")
            .to_f32_vec(&ctx)
            .unwrap();
    }
    assert_eq!(full_logits.len(), last_step.len());
    let max_err = full_logits
        .iter()
        .zip(last_step.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let cos = cosine_sim(&full_logits, &last_step);
    println!(
        "[Qwen3.5 F32 Paged Incremental vs Full Recompute] max_err={:.3e}, cos={:.7}",
        max_err, cos
    );
    assert!(max_err < 1e-4, "incremental decode diverged: max_err={max_err}");
    assert!(cos > 0.999999);
}

#[test]
fn qwen35_continuous_batch_decode_matches_single_seq() {
    let ctx = ComputeContext::cpu(4).expect("cpu ctx");
    let cfg = Qwen35Config::tiny_test();
    let ecfg = Qwen35EngineConfig {
        kv_mode: HybridKvMode::TurboQuant3BitQjl,
        num_blocks: 64,
        block_size: 4,
        num_splits: 2,
        enable_mtp: false,
    };
    let mut eng_single =
        Qwen35ServingEngine::new_random(ctx.clone(), cfg.clone(), ScalarDType::F32, 999, ecfg.clone())
            .unwrap();
    let mut eng_batch =
        Qwen35ServingEngine::new_random(ctx.clone(), cfg, ScalarDType::F32, 999, ecfg).unwrap();

    let p0 = [1u32, 2, 3, 4, 5];
    let p1 = [10u32, 11, 12, 13, 14, 15, 16, 17, 18];
    let p2 = [20u32, 21, 22, 23, 24, 25, 26];

    let _ = eng_single.prefill(10, &p0).unwrap();
    let _ = eng_single.prefill(20, &p1).unwrap();
    let _ = eng_single.prefill(30, &p2).unwrap();

    let _ = eng_batch.prefill(10, &p0).unwrap();
    let _ = eng_batch.prefill(20, &p1).unwrap();
    let _ = eng_batch.prefill(30, &p2).unwrap();

    let step_toks = [6u32, 19, 27];
    let s0 = eng_single.decode_step_batch(&[10], &[step_toks[0]]).unwrap().to_f32_vec(&ctx).unwrap();
    let s1 = eng_single.decode_step_batch(&[20], &[step_toks[1]]).unwrap().to_f32_vec(&ctx).unwrap();
    let s2 = eng_single.decode_step_batch(&[30], &[step_toks[2]]).unwrap().to_f32_vec(&ctx).unwrap();

    let batched = eng_batch
        .decode_step_batch(&[10, 20, 30], &step_toks)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let v = s0.len();
    for (bi, ref_vec) in [s0, s1, s2].iter().enumerate() {
        let got = &batched[bi * v..(bi + 1) * v];
        let err = ref_vec
            .iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-5, "batch item {bi} mismatch: err={err}");
    }
    println!("[Qwen3.5 Continuous Batching B=3 TurboQuant3BitQjl] exact match (<1e-5)!");
}

#[test]
fn qwen35_all_hybrid_kv_modes_and_compression() {
    let ctx = ComputeContext::cpu(4).expect("cpu ctx");
    let cfg = Qwen35Config::tiny_test();
    let prompt: Vec<u32> = (1..=16).collect();
    let next_toks = [17u32, 18, 19, 20];

    let run_mode = |mode: HybridKvMode| -> (Vec<f32>, f64, usize) {
        let ecfg = Qwen35EngineConfig {
            kv_mode: mode,
            num_blocks: 32,
            block_size: 4,
            num_splits: 2,
            enable_mtp: false,
        };
        let mut eng = Qwen35ServingEngine::new_random(
            ctx.clone(),
            cfg.clone(),
            ScalarDType::F32,
            2026,
            ecfg,
        )
        .unwrap();
        let _ = eng.prefill(1, &prompt).unwrap();
        let mut last = Vec::new();
        for &t in &next_toks {
            last = eng.decode_step_batch(&[1], &[t]).unwrap().to_f32_vec(&ctx).unwrap();
        }
        let stats = eng.memory_stats();
        (last, stats.kv_compression_ratio, stats.kv_active_used_bytes)
    };

    let (ref_f32, _, f32_bytes) = run_mode(HybridKvMode::F32Paged);
    for mode in [
        HybridKvMode::Int8Paged,
        HybridKvMode::Fp8Paged,
        HybridKvMode::TurboQuant2BitQjl,
        HybridKvMode::TurboQuant3BitFast,
        HybridKvMode::TurboQuant3BitQjl,
        HybridKvMode::TurboQuant4BitFast,
        HybridKvMode::TurboQuant4BitQjl,
    ] {
        let (logits, ratio, used_bytes) = run_mode(mode);
        let cos = cosine_sim(&ref_f32, &logits);
        println!(
            "[Qwen3.5 Mode {:20}] cos_vs_f32={:.5}, ratio_vs_bf16={:.2}x, active_kv={}B (f32={}B)",
            mode.as_str(),
            cos,
            ratio,
            used_bytes,
            f32_bytes
        );
        assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits for {:?}", mode);
        assert!(cos > 0.99, "unexpectedly low cosine sim for {:?}: {cos}", mode);
        assert!(used_bytes < f32_bytes);
    }
}

#[test]
fn qwen35_mtp_speculative_decoding_is_lossless_and_vision_runs() {
    let ctx = ComputeContext::cpu(4).expect("cpu ctx");
    let cfg = Qwen35Config::tiny_test();
    let prompt = [4u32, 9, 15, 22, 31, 7];

    let ecfg_base = Qwen35EngineConfig {
        kv_mode: HybridKvMode::TurboQuant3BitQjl,
        num_blocks: 32,
        block_size: 4,
        num_splits: 2,
        enable_mtp: false,
    };
    let ecfg_mtp = Qwen35EngineConfig {
        enable_mtp: true,
        ..ecfg_base.clone()
    };

    let mut eng_base = Qwen35ServingEngine::new_random(
        ctx.clone(),
        cfg.clone(),
        ScalarDType::F32,
        12345,
        ecfg_base,
    )
    .unwrap();
    let mut eng_mtp = Qwen35ServingEngine::new_random(
        ctx.clone(),
        cfg.clone(),
        ScalarDType::F32,
        12345,
        ecfg_mtp,
    )
    .unwrap();

    let samp_base = Qwen35SamplingConfig {
        max_new_tokens: 10,
        temperature: 0.0,
        eos_token_ids: vec![],
        use_mtp: false,
        ..Default::default()
    };
    let samp_mtp = Qwen35SamplingConfig {
        use_mtp: true,
        ..samp_base.clone()
    };

    let (toks_base, tel_base) = eng_base.generate(1, &prompt, &samp_base).unwrap();
    let (toks_mtp, tel_mtp) = eng_mtp.generate(1, &prompt, &samp_mtp).unwrap();
    println!(
        "[Qwen3.5 MTP Lossless Check] base={:?} | mtp={:?} | drafted={} accepted={}",
        toks_base, toks_mtp, tel_mtp.mtp_drafted, tel_mtp.mtp_accepted
    );
    assert_eq!(
        toks_base, toks_mtp,
        "MTP speculative decode MUST match exact greedy target tokens (lossless rollback)!"
    );
    assert!(tel_base.kv_compression_ratio > 3.0);
    assert!(tel_mtp.mtp_drafted > 0);

    // Vision encoder + multimodal prefill test
    let vc = cfg.vision_config.as_ref().unwrap();
    let grid_thw = [[1usize, 4, 4]]; // 16 patches -> merge 2x2 -> 4 visual tokens
    let pv_data: Vec<f32> = (0..(16 * vc.patch_input_dim()))
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    let pv = DenseTensor::from_f32_slice(
        &ctx,
        &[16, vc.patch_input_dim() as i64],
        &pv_data,
    )
    .unwrap();
    let vis_emb = eng_base.encode_vision(&pv, &grid_thw).unwrap();
    assert_eq!(&vis_emb.dims()[..2], &[4, cfg.text_config.hidden_size]);

    let mm_ids = [1u32, 99, 99, 99, 99, 5, 6]; // 4 image placeholder tokens (id=99)
    let pos_t = [0i32, 1, 1, 1, 1, 3, 4];
    let pos_h = [0i32, 1, 1, 2, 2, 3, 4];
    let pos_w = [0i32, 1, 2, 1, 2, 3, 4];
    let mut pos3 = Vec::new();
    pos3.extend_from_slice(&pos_t);
    pos3.extend_from_slice(&pos_h);
    pos3.extend_from_slice(&pos_w);
    let pos_thw = i32_tensor_from_slice(&ctx, &[3, 1, 7], &pos3).unwrap();
    let mm_logits = eng_base
        .prefill_multimodal(99, &mm_ids, &vis_emb, 99, &pos_thw, 5)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert!(mm_logits.iter().all(|v| v.is_finite()));
    let dec_logits = eng_base
        .decode_step_batch(&[99], &[7])
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert!(dec_logits.iter().all(|v| v.is_finite()));
    println!("[Qwen3.5 Vision + Multimodal 3D MRoPE Prefill + Decode] OK!");
}
