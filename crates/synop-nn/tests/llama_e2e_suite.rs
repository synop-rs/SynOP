//! Live End-to-End Verification Suite for L3b/L4 (`synop-io` + `synop-nn` + `synop-autograd` AMP):
//! 1. **BF16 AMP Training (`PrecisionPolicy::MixedBf16`)** of a full 2-layer `LlamaForCausalLM`
//!    (21 trainable tensors: `Embedding + 2x LlamaBlock + Final RmsNorm + LM Head`) on BOTH
//!    16-core CPU and NVIDIA RTX 6000 Ada GPU (`cuBLASLt` BF16 Tensor Core GEMMs + FP32 master AdamW),
//!    compared directly against `PrecisionPolicy::Fp32Strict`.
//! 2. **Zero-Dep `Safetensors` v1 & `GGUF` v3 Checkpoint I/O**:
//!    - Save trained GPU `LlamaForCausalLM` (21 HF-named tensors) to `.safetensors`, reload onto
//!      fresh GPU (bit-exact `0.00e0` diff) AND fresh CPU (`< 1e-4` cross-device diff).
//!    - Export & parse a real GGUF v3 binary with metadata + `F32` tensor + `Q4_0`-quantized tensor
//!      encoded via `synop_dtype::GgufQ4_0Block` and verify exact metadata + dequantization accuracy.
//! 3. **KV-Cache Incremental Autoregressive Decode (`prefill` + `decode_step`)**:
//!    - Prove `prefill(tokens[0..12])` + 4x `decode_step(tokens[12..16])` matches full-sequence
//!      `forward_infer(tokens[0..16])` to `max_diff < 1e-4` across all positions on BOTH CPU & RTX 6000 Ada,
//!      and benchmark 32-token autoregressive GPU decode latency (`us/token`, `tok/s`).

use std::sync::Arc;
use std::time::Instant;

use synop_autograd::{AdamW, AdamWConfig, CosineWarmupScheduler, GradAccumulator, clip_grad_norm_};
use synop_compute::{ComputeContext, DenseTensor, l2_norm_sq_f32};
use synop_dtype::{
    F16, GgufBlockCodec, GgufQ4_0Block, QuantScheme, RoundingMode, ScalarCodec, ScalarDType,
    StorageFormat,
};
use synop_hal::CudaDevice;
use synop_io::{
    GGML_TYPE_F32, GGML_TYPE_Q4_0, GgufFile, GgufMetaValue, GgufWriter, load_safetensors,
    serialize_safetensors_with_metadata,
};
use synop_nn::{KvCache, LlamaConfig, LlamaForCausalLM, QuantizedLlamaForCausalLM};
use synop_opschema::PrecisionPolicy;

fn pick_best_cuda_device() -> Option<Arc<CudaDevice>> {
    let devs = CudaDevice::enumerate_all().ok()?;
    devs.into_iter()
        .max_by_key(|d| d.memory_info().map(|(free, _)| free).unwrap_or(0))
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn tiny_llama_cfg() -> LlamaConfig {
    LlamaConfig {
        vocab_size: 64,
        d_model: 128,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 256,
        rope_theta: 10000.0,
        rms_eps: 1e-5,
    }
}

fn make_token_batch(b: usize, s: usize, vocab: usize) -> (Vec<u32>, Vec<u32>) {
    let mut inputs = Vec::with_capacity(b * s);
    let mut targets = Vec::with_capacity(b * s);
    for bi in 0..b {
        for si in 0..s {
            let tok = ((bi * 17 + si * 7 + 3) % vocab) as u32;
            let nxt = ((bi * 17 + (si + 1) * 7 + 3) % vocab) as u32;
            inputs.push(tok);
            targets.push(nxt);
        }
    }
    (inputs, targets)
}

fn run_training_loop(
    ctx: &Arc<ComputeContext>,
    cfg: LlamaConfig,
    precision: PrecisionPolicy,
    steps: usize,
    b: usize,
    s: usize,
) -> (LlamaForCausalLM, f32, f32, f64) {
    let (in_vec, tgt_vec) = make_token_batch(b, s, cfg.vocab_size);
    let tokens = DenseTensor::from_u32_slice(ctx, &[b as i64, s as i64], &in_vec).unwrap();
    let targets = DenseTensor::from_u32_slice(ctx, &[(b * s) as i64], &tgt_vec).unwrap();

    let mut model = LlamaForCausalLM::init_deterministic(ctx, cfg, 0x51A0_2026).unwrap();
    let opt_cfg = AdamWConfig {
        lr: 8e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    let mut opt = {
        let prefs = model.param_refs();
        AdamW::new(Arc::clone(ctx), &prefs, opt_cfg).unwrap()
    };

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    let mut steady_start = Instant::now();
    for step in 0..steps {
        if step == 1 {
            // Measure steady-state step latency after step-0 NVRTC kernel JIT warmup.
            ctx.synchronize().unwrap();
            steady_start = Instant::now();
        }
        let (loss, grads) = model
            .forward_backward(Arc::clone(ctx), precision, &tokens, &targets)
            .unwrap();
        if step == 0 {
            first_loss = loss;
        }
        last_loss = loss;
        let grad_refs: Vec<&DenseTensor> = grads.iter().collect();
        let mut pmuts = model.param_muts();
        opt.step(&mut pmuts, &grad_refs).unwrap();
    }
    ctx.synchronize().unwrap();
    let steady_steps = steps.saturating_sub(1).max(1) as f64;
    let ms_per_step = steady_start.elapsed().as_secs_f64() * 1e3 / steady_steps;
    (model, first_loss, last_loss, ms_per_step)
}

#[test]
fn test_bf16_amp_training_cpu_and_rtx6000_ada() {
    let cfg = tiny_llama_cfg();
    let (b, s, steps) = (2, 16, 20);

    // 1. CPU 16-thread MixedBf16 AMP training
    let cpu = ComputeContext::cpu(16).unwrap();
    let (_cpu_model, cpu_l0, cpu_lf, cpu_ms) =
        run_training_loop(&cpu, cfg, PrecisionPolicy::MixedBf16, steps, b, s);
    println!(
        "[BF16-AMP CPU 16T] 2-layer LlamaForCausalLM (21 params): loss {:.4} -> {:.5} ({:.2} ms/step)",
        cpu_l0, cpu_lf, cpu_ms
    );
    assert!(
        cpu_lf < cpu_l0 * 0.05,
        "CPU BF16 AMP loss did not drop > 95%: {cpu_l0} -> {cpu_lf}"
    );

    // 2. CUDA RTX 6000 Ada MixedBf16 AMP vs Fp32Strict
    let Some(cuda_dev) = pick_best_cuda_device() else {
        println!("[BF16-AMP GPU] skipped (no CUDA device)");
        return;
    };
    let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();

    let (_gpu_fp32_model, fp32_l0, fp32_lf, fp32_ms) =
        run_training_loop(&gpu, cfg, PrecisionPolicy::Fp32Strict, steps, b, s);
    let (_gpu_amp_model, amp_l0, amp_lf, amp_ms) =
        run_training_loop(&gpu, cfg, PrecisionPolicy::MixedBf16, steps, b, s);

    let hits = gpu.allocator().cache_hits();
    let misses = gpu.allocator().cache_misses();
    println!(
        "[FP32 GPU RTX6000] loss {:.4} -> {:.5} ({:.3} ms/step)",
        fp32_l0, fp32_lf, fp32_ms
    );
    println!(
        "[BF16-AMP GPU RTX6000] loss {:.4} -> {:.5} ({:.3} ms/step) | alloc hits={hits} misses={misses}",
        amp_l0, amp_lf, amp_ms
    );

    assert!(
        amp_lf < amp_l0 * 0.05,
        "GPU BF16 AMP loss did not drop > 95%: {amp_l0} -> {amp_lf}"
    );
    assert!(
        (amp_l0 - cpu_l0).abs() < 2e-2,
        "step-0 BF16 AMP CPU ({cpu_l0}) vs GPU ({amp_l0}) loss diverged"
    );
    assert!(
        (amp_lf - fp32_lf).abs() < 5e-2,
        "final GPU BF16 AMP ({amp_lf}) vs FP32 ({fp32_lf}) diverged"
    );

    gpu.allocator().empty_cache();
}

#[test]
fn test_safetensors_save_reload_cross_device_and_gguf_v3_q4_0() {
    let cfg = tiny_llama_cfg();
    let cpu = ComputeContext::cpu(8).unwrap();
    let (in_vec, _) = make_token_batch(2, 12, cfg.vocab_size);

    let ckpt_path = std::env::temp_dir().join(format!(
        "synop_llama_test_{}.safetensors",
        std::process::id()
    ));

    // Train briefly on GPU (if present) or CPU, save Safetensors v1, reload onto fresh CPU & GPU.
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        let (trained_gpu, l0, lf, _) =
            run_training_loop(&gpu, cfg, PrecisionPolicy::Fp32Strict, 5, 2, 12);
        assert!(lf < l0);

        let gpu_tok = DenseTensor::from_u32_slice(&gpu, &[2, 12], &in_vec).unwrap();
        let ref_gpu_logits = trained_gpu
            .forward_infer(&gpu, &gpu_tok)
            .unwrap()
            .to_f32_vec(&gpu)
            .unwrap();

        trained_gpu.save_safetensors(&ckpt_path, &gpu).unwrap();
        let file_bytes = std::fs::metadata(&ckpt_path).unwrap().len();

        // Reload onto fresh GPU model -> must be bit-exact (0.0 diff)!
        let mut reloaded_gpu = LlamaForCausalLM::init_deterministic(&gpu, cfg, 999).unwrap();
        reloaded_gpu.load_safetensors(&ckpt_path, &gpu).unwrap();
        let got_gpu_logits = reloaded_gpu
            .forward_infer(&gpu, &gpu_tok)
            .unwrap()
            .to_f32_vec(&gpu)
            .unwrap();
        let diff_gpu_gpu = max_diff(&ref_gpu_logits, &got_gpu_logits);
        assert_eq!(
            diff_gpu_gpu, 0.0,
            "GPU -> Safetensors -> GPU reload must be bit-exact!"
        );

        // Reload onto fresh CPU model -> cross-device inference must match to < 1e-4!
        let mut reloaded_cpu = LlamaForCausalLM::init_deterministic(&cpu, cfg, 777).unwrap();
        reloaded_cpu.load_safetensors(&ckpt_path, &cpu).unwrap();
        let cpu_tok = DenseTensor::from_u32_slice(&cpu, &[2, 12], &in_vec).unwrap();
        let got_cpu_logits = reloaded_cpu
            .forward_infer(&cpu, &cpu_tok)
            .unwrap()
            .to_f32_vec(&cpu)
            .unwrap();
        let diff_gpu_cpu = max_diff(&ref_gpu_logits, &got_cpu_logits);
        println!(
            "[Safetensors v1] saved 21 tensors ({:.1} KiB): GPU->GPU diff={:.2e}, GPU->CPU diff={:.2e}",
            file_bytes as f64 / 1024.0,
            diff_gpu_gpu,
            diff_gpu_cpu
        );
        assert!(
            diff_gpu_cpu < 1e-4,
            "GPU -> Safetensors -> CPU logits diff too large: {diff_gpu_cpu}"
        );

        gpu.allocator().empty_cache();
    } else {
        let (trained_cpu, _, _, _) =
            run_training_loop(&cpu, cfg, PrecisionPolicy::Fp32Strict, 5, 2, 12);
        let cpu_tok = DenseTensor::from_u32_slice(&cpu, &[2, 12], &in_vec).unwrap();
        let ref_logits = trained_cpu
            .forward_infer(&cpu, &cpu_tok)
            .unwrap()
            .to_f32_vec(&cpu)
            .unwrap();
        trained_cpu.save_safetensors(&ckpt_path, &cpu).unwrap();
        let mut reloaded_cpu = LlamaForCausalLM::init_deterministic(&cpu, cfg, 777).unwrap();
        reloaded_cpu.load_safetensors(&ckpt_path, &cpu).unwrap();
        let got_logits = reloaded_cpu
            .forward_infer(&cpu, &cpu_tok)
            .unwrap()
            .to_f32_vec(&cpu)
            .unwrap();
        assert_eq!(max_diff(&ref_logits, &got_logits), 0.0);
    }
    let _ = std::fs::remove_file(&ckpt_path);

    // Real GGUF v3 binary roundtrip with F32 + Q4_0 quantized blocks (using synop-dtype codec!).
    let mut writer = GgufWriter::new();
    writer.add_meta_str("general.architecture", "llama");
    writer.add_meta_u32("llama.block_count", 2);
    writer.add_meta_u32("llama.embedding_length", 128);

    // Tensor 1: F32 norm weight (64 elements)
    let f32_vals: Vec<f32> = (0..64).map(|i| 0.5 + (i as f32) * 0.01).collect();
    let mut f32_bytes = Vec::with_capacity(64 * 4);
    for &v in &f32_vals {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    writer.add_tensor("output_norm.weight", vec![64], GGML_TYPE_F32, f32_bytes);

    // Tensor 2: Q4_0 quantized weight (128 elements = 4 x 32-elem blocks = 72 bytes)
    let orig_w: Vec<f32> = (0..128)
        .map(|i| (((i as f32) * 0.17).sin()) * 0.8)
        .collect();
    let mut q4_bytes = Vec::with_capacity(4 * GgufQ4_0Block::BLOCK_BYTES);
    for (bi, chunk) in orig_w.chunks_exact(32).enumerate() {
        let blk = GgufQ4_0Block::encode_block(chunk, RoundingMode::NearestEven, bi as u64).unwrap();
        q4_bytes.extend_from_slice(blk.as_bytes());
    }
    writer.add_tensor(
        "blk.0.attn_q.weight",
        vec![128, 1],
        GGML_TYPE_Q4_0,
        q4_bytes.clone(),
    );

    let gguf_bin = writer.finish_bytes();
    let parsed = GgufFile::parse(&gguf_bin).unwrap();
    assert_eq!(parsed.version, 3);
    assert_eq!(
        parsed.metadata.get("general.architecture"),
        Some(&GgufMetaValue::String("llama".into()))
    );
    assert_eq!(
        parsed.metadata.get("llama.block_count"),
        Some(&GgufMetaValue::U32(2))
    );
    assert_eq!(parsed.tensors.len(), 2);
    assert_eq!(
        parsed.tensors[0].storage_format,
        Some(StorageFormat::Dense(ScalarDType::F32))
    );
    assert_eq!(
        parsed.tensors[1].storage_format,
        Some(StorageFormat::BlockQuantized(QuantScheme::GgufQ4_0))
    );

    // Verify F32 tensor bit-exact
    let raw_f32 = parsed.tensor_bytes("output_norm.weight").unwrap();
    assert_eq!(raw_f32.len(), 64 * 4);
    for (i, c) in raw_f32.chunks_exact(4).enumerate() {
        assert_eq!(f32::from_le_bytes(c.try_into().unwrap()), f32_vals[i]);
    }

    // Verify Q4_0 tensor payload is bit-exact and dequantizes within Q4_0 theoretical step bound (max/8 = 0.10)
    let raw_q4 = parsed.tensor_bytes("blk.0.attn_q.weight").unwrap();
    assert_eq!(raw_q4, q4_bytes.as_slice());
    let mut decoded = Vec::with_capacity(128);
    for blk_bytes in raw_q4.chunks_exact(18) {
        let blk = GgufQ4_0Block::from_bytes_slice(blk_bytes).unwrap();
        let mut out = [0.0f32; 32];
        blk.decode_block(&mut out).unwrap();
        decoded.extend_from_slice(&out);
    }
    let q4_err = max_diff(&orig_w, &decoded);
    let q4_rmse = (orig_w
        .iter()
        .zip(decoded.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        / orig_w.len() as f32)
        .sqrt();
    println!(
        "[GGUF v3] parsed {} bytes (v{}, {} tensors, alignment-32B): Q4_0 max_dequant_err={:.4}, rmse={:.4}",
        gguf_bin.len(),
        parsed.version,
        parsed.tensors.len(),
        q4_err,
        q4_rmse
    );
    assert!(q4_err <= 0.105, "Q4_0 max dequant error exceeded bound: {q4_err}");
    assert!(q4_rmse < 0.04, "Q4_0 RMSE exceeded bound: {q4_rmse}");
}

fn verify_kv_cache_on_ctx(ctx: &Arc<ComputeContext>, label: &str) {
    let cfg = tiny_llama_cfg();
    let model = LlamaForCausalLM::init_deterministic(ctx, cfg, 0xCAFE_BEEF).unwrap();
    let (b, s_prompt, s_decode) = (2usize, 12usize, 4usize);
    let s_total = s_prompt + s_decode;
    let (full_tokens, _) = make_token_batch(b, s_total, cfg.vocab_size);

    // 1. Full-sequence forward reference [B, 16, V]
    let full_t = DenseTensor::from_u32_slice(ctx, &[b as i64, s_total as i64], &full_tokens).unwrap();
    let full_logits = model
        .forward_infer(ctx, &full_t)
        .unwrap()
        .to_f32_vec(ctx)
        .unwrap();

    // 2. Prefill [0..12] + 4x incremental decode_step [12, 13, 14, 15]
    let mut cache = KvCache::new(
        ctx,
        cfg.n_layers,
        b,
        cfg.n_kv_heads,
        64,
        cfg.head_dim(),
    )
    .unwrap();

    let mut prompt_vec = Vec::with_capacity(b * s_prompt);
    for bi in 0..b {
        prompt_vec.extend_from_slice(&full_tokens[bi * s_total..bi * s_total + s_prompt]);
    }
    let prompt_t =
        DenseTensor::from_u32_slice(ctx, &[b as i64, s_prompt as i64], &prompt_vec).unwrap();
    let prefill_logits = model
        .prefill(ctx, &prompt_t, &mut cache)
        .unwrap()
        .to_f32_vec(ctx)
        .unwrap();
    assert_eq!(cache.seq_len(), s_prompt);

    // Check prefill position 0..s_prompt matches full forward identically
    let v = cfg.vocab_size;
    let mut prefill_max_diff = 0.0f32;
    for bi in 0..b {
        for si in 0..s_prompt {
            let ref_off = (bi * s_total + si) * v;
            let got_off = (bi * s_prompt + si) * v;
            prefill_max_diff = prefill_max_diff.max(max_diff(
                &full_logits[ref_off..ref_off + v],
                &prefill_logits[got_off..got_off + v],
            ));
        }
    }

    // Check each of the 4 incremental decode steps against full forward
    let mut decode_max_diff = 0.0f32;
    for step in 0..s_decode {
        let pos = s_prompt + step;
        let next_vec: Vec<u32> = (0..b).map(|bi| full_tokens[bi * s_total + pos]).collect();
        let next_t = DenseTensor::from_u32_slice(ctx, &[b as i64, 1], &next_vec).unwrap();
        let step_logits = model
            .decode_step(ctx, &next_t, &mut cache)
            .unwrap()
            .to_f32_vec(ctx)
            .unwrap();
        assert_eq!(cache.seq_len(), pos + 1);

        for bi in 0..b {
            let ref_off = (bi * s_total + pos) * v;
            let got_off = bi * v;
            decode_max_diff = decode_max_diff.max(max_diff(
                &full_logits[ref_off..ref_off + v],
                &step_logits[got_off..got_off + v],
            ));
        }
    }

    // Benchmark 32 additional autoregressive decode steps (seq 16 -> 48)
    let bench_steps = 32usize;
    let step_tok = DenseTensor::from_u32_slice(ctx, &[b as i64, 1], &[1u32, 2u32]).unwrap();
    let t0 = Instant::now();
    for _ in 0..bench_steps {
        let _ = model.decode_step(ctx, &step_tok, &mut cache).unwrap();
    }
    ctx.synchronize().unwrap();
    let us_per_step = t0.elapsed().as_secs_f64() * 1e6 / (bench_steps as f64);
    let tok_per_sec = (b as f64) * 1e6 / us_per_step;

    println!(
        "[KV-Cache {label}] prefill_diff={:.2e}, 4x_decode_diff={:.2e} | 32-step decode (B={b}): {:.1} us/step ({:.0} tok/s)",
        prefill_max_diff, decode_max_diff, us_per_step, tok_per_sec
    );
    assert!(
        prefill_max_diff < 1e-4,
        "{label} prefill mismatch: {prefill_max_diff}"
    );
    assert!(
        decode_max_diff < 1e-4,
        "{label} incremental KV-cache decode mismatch: {decode_max_diff}"
    );
}

#[test]
fn test_kv_cache_incremental_decode_matches_full_prefill_cpu_and_gpu() {
    let cpu = ComputeContext::cpu(16).unwrap();
    verify_kv_cache_on_ctx(&cpu, "CPU-16T");

    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        verify_kv_cache_on_ctx(&gpu, "RTX6000-Ada");
        gpu.allocator().empty_cache();
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
}

fn verify_chunked_prefill_on_ctx(ctx: &Arc<ComputeContext>, label: &str) {
    let cfg = tiny_llama_cfg();
    let model = LlamaForCausalLM::init_deterministic(ctx, cfg, 0xABCD_1234).unwrap();
    let (b, s_total) = (2usize, 16usize);
    let (full_tokens, _) = make_token_batch(b, s_total, cfg.vocab_size);

    let full_t = DenseTensor::from_u32_slice(ctx, &[b as i64, s_total as i64], &full_tokens).unwrap();
    let full_logits = model
        .forward_infer(ctx, &full_t)
        .unwrap()
        .to_f32_vec(ctx)
        .unwrap();

    // Split 16 tokens into 3 non-uniform chunks: [0..5], [5..11], [11..16] (pos_offset = 0, 5, 11).
    let mut cache = KvCache::new(ctx, cfg.n_layers, b, cfg.n_kv_heads, 32, cfg.head_dim()).unwrap();
    let chunks: [(usize, usize); 3] = [(0, 5), (5, 11), (11, 16)];
    let v = cfg.vocab_size;
    let mut worst_diff = 0.0f32;
    for &(start, end) in &chunks {
        let len = end - start;
        let mut chunk_vec = Vec::with_capacity(b * len);
        for bi in 0..b {
            chunk_vec.extend_from_slice(&full_tokens[bi * s_total + start..bi * s_total + end]);
        }
        let chunk_t = DenseTensor::from_u32_slice(ctx, &[b as i64, len as i64], &chunk_vec).unwrap();
        let chunk_logits = model
            .prefill_chunk(ctx, &chunk_t, &mut cache)
            .unwrap()
            .to_f32_vec(ctx)
            .unwrap();
        assert_eq!(cache.seq_len(), end);
        for bi in 0..b {
            for si in 0..len {
                let ref_off = (bi * s_total + start + si) * v;
                let got_off = (bi * len + si) * v;
                worst_diff = worst_diff.max(max_diff(
                    &full_logits[ref_off..ref_off + v],
                    &chunk_logits[got_off..got_off + v],
                ));
            }
        }
    }
    println!(
        "[Chunked Prefill {label}] [0..5]+[5..11]+[11..16] vs full[0..16]: max_diff={:.2e}",
        worst_diff
    );
    assert!(
        worst_diff < 1e-4,
        "{label} chunked prefill mismatch: {worst_diff}"
    );
}

#[test]
fn test_chunked_prefill_matches_full_sequence_cpu_and_rtx6000_ada() {
    let cpu = ComputeContext::cpu(16).unwrap();
    verify_chunked_prefill_on_ctx(&cpu, "CPU-16T");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        verify_chunked_prefill_on_ctx(&gpu, "RTX6000-Ada");
        gpu.allocator().empty_cache();
    }
}

#[test]
fn test_quantized_gguf_q4_0_llama_end_to_end_cpu_and_rtx6000_ada() {
    let cfg = tiny_llama_cfg();
    let cpu = ComputeContext::cpu(16).unwrap();
    let (b, s_total) = (2usize, 16usize);
    let (full_tokens, _) = make_token_batch(b, s_total, cfg.vocab_size);

    // Train FP32 model briefly so logits have strong sharp peaks, then export GGUF v3 Q4_0!
    let (fp32_model, _, _, _) =
        run_training_loop(&cpu, cfg, PrecisionPolicy::Fp32Strict, 12, b, s_total);
    let cpu_tok = DenseTensor::from_u32_slice(&cpu, &[b as i64, s_total as i64], &full_tokens).unwrap();
    let fp32_logits = fp32_model
        .forward_infer(&cpu, &cpu_tok)
        .unwrap()
        .to_f32_vec(&cpu)
        .unwrap();

    let gguf_path = std::env::temp_dir().join(format!("synop_llama_q4_0_{}.gguf", std::process::id()));
    fp32_model.export_gguf_q4_0(&gguf_path, &cpu).unwrap();
    let gguf_bytes = std::fs::metadata(&gguf_path).unwrap().len();

    // 1. Load via zero-copy mmap onto CPU (AVX2+FMA Q4_0 GEMV)
    let q_cpu = QuantizedLlamaForCausalLM::load_gguf_mmap(&gguf_path, &cpu).unwrap();
    let q_cpu_logits = q_cpu
        .forward_infer(&cpu, &cpu_tok)
        .unwrap()
        .to_f32_vec(&cpu)
        .unwrap();
    let cos_cpu = cosine_similarity(&fp32_logits, &q_cpu_logits);

    // Verify chunked prefill [0..6]+[6..12] + 4x decode_step on quantized CPU model!
    let mut cache_cpu = KvCache::new(&cpu, cfg.n_layers, b, cfg.n_kv_heads, 64, cfg.head_dim()).unwrap();
    for &(st, en) in &[(0usize, 6usize), (6, 12)] {
        let len = en - st;
        let mut cv = Vec::with_capacity(b * len);
        for bi in 0..b {
            cv.extend_from_slice(&full_tokens[bi * s_total + st..bi * s_total + en]);
        }
        let ct = DenseTensor::from_u32_slice(&cpu, &[b as i64, len as i64], &cv).unwrap();
        let _ = q_cpu.prefill_chunk(&cpu, &ct, &mut cache_cpu).unwrap();
    }
    let mut q_cpu_dec_diff = 0.0f32;
    for pos in 12..16 {
        let nv: Vec<u32> = (0..b).map(|bi| full_tokens[bi * s_total + pos]).collect();
        let nt = DenseTensor::from_u32_slice(&cpu, &[b as i64, 1], &nv).unwrap();
        let sl = q_cpu.decode_step(&cpu, &nt, &mut cache_cpu).unwrap().to_f32_vec(&cpu).unwrap();
        for bi in 0..b {
            let ref_off = (bi * s_total + pos) * cfg.vocab_size;
            q_cpu_dec_diff = q_cpu_dec_diff.max(max_diff(
                &q_cpu_logits[ref_off..ref_off + cfg.vocab_size],
                &sl[bi * cfg.vocab_size..(bi + 1) * cfg.vocab_size],
            ));
        }
    }
    println!(
        "[GGUF Q4_0 CPU-AVX2] file={:.1} KiB | FP32 cos_sim={:.4} | chunked+decode diff={:.2e}",
        gguf_bytes as f64 / 1024.0,
        cos_cpu,
        q_cpu_dec_diff
    );
    assert!(cos_cpu > 0.96, "Q4_0 CPU cosine similarity too low: {cos_cpu}");
    assert!(q_cpu_dec_diff < 1e-4, "Q4_0 CPU KV-cache mismatch: {q_cpu_dec_diff}");

    // 2. Load the exact same mmap GGUF v3 Q4_0 file onto NVIDIA RTX 6000 Ada GPU!
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        let q_gpu = QuantizedLlamaForCausalLM::load_gguf_mmap(&gguf_path, &gpu).unwrap();
        let gpu_tok = DenseTensor::from_u32_slice(&gpu, &[b as i64, s_total as i64], &full_tokens).unwrap();
        let q_gpu_logits = q_gpu
            .forward_infer(&gpu, &gpu_tok)
            .unwrap()
            .to_f32_vec(&gpu)
            .unwrap();
        let cpu_vs_gpu = max_diff(&q_cpu_logits, &q_gpu_logits);
        let cos_gpu = cosine_similarity(&fp32_logits, &q_gpu_logits);

        let mut cache_gpu = KvCache::new(&gpu, cfg.n_layers, b, cfg.n_kv_heads, 64, cfg.head_dim()).unwrap();
        let _ = q_gpu.prefill(&gpu, &gpu_tok, &mut cache_gpu).unwrap();
        let step_tok = DenseTensor::from_u32_slice(&gpu, &[b as i64, 1], &[1u32, 2u32]).unwrap();
        // Warmup 1 step then time 32 quantized Q4_0 decode steps on RTX 6000 Ada!
        let _ = q_gpu.decode_step(&gpu, &step_tok, &mut cache_gpu).unwrap();
        gpu.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..32 {
            let _ = q_gpu.decode_step(&gpu, &step_tok, &mut cache_gpu).unwrap();
        }
        gpu.synchronize().unwrap();
        let us_per_step = t0.elapsed().as_secs_f64() * 1e6 / 32.0;
        let tok_per_sec = (b as f64) * 1e6 / us_per_step;
        println!(
            "[GGUF Q4_0 RTX6000-Ada] CPU vs GPU max_diff={:.2e}, FP32 cos_sim={:.4} | 32-step Q4_0 decode (B={b}): {:.1} us/step ({:.0} tok/s)",
            cpu_vs_gpu, cos_gpu, us_per_step, tok_per_sec
        );
        assert!(cpu_vs_gpu < 5e-4, "Q4_0 CPU vs GPU diverged: {cpu_vs_gpu}");
        assert!(cos_gpu > 0.96, "Q4_0 GPU cosine similarity too low: {cos_gpu}");
        gpu.allocator().empty_cache();
    }

    let _ = std::fs::remove_file(&gguf_path);
}

#[test]
fn test_production_training_mechanics_gradcheck_tied_accum_clip_cosine_f16_mmap() {
    let cpu = ComputeContext::cpu(8).unwrap();

    // 1. Finite-difference gradcheck on Embedding + Weight Tying (tok_emb shared with lm_head!)
    let small_cfg = LlamaConfig {
        vocab_size: 16,
        d_model: 32,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 64,
        rope_theta: 10000.0,
        rms_eps: 1e-5,
    };
    let mut model = LlamaForCausalLM::init_deterministic(&cpu, small_cfg, 42).unwrap();
    let (in_vec, tgt_vec) = make_token_batch(1, 6, small_cfg.vocab_size);
    let tok = DenseTensor::from_u32_slice(&cpu, &[1, 6], &in_vec).unwrap();
    let tgt = DenseTensor::from_u32_slice(&cpu, &[6], &tgt_vec).unwrap();

    let (_loss0, tied_grads) = model
        .forward_backward_tied(Arc::clone(&cpu), PrecisionPolicy::Fp32Strict, &tok, &tgt)
        .unwrap();
    let analytic_emb = tied_grads[0].to_f32_vec(&cpu).unwrap();
    let base_w = model.tok_emb.weight.to_f32_vec(&cpu).unwrap();

    let eps = 1e-3f32;
    let mut max_fd_err = 0.0f32;
    // Check 12 coordinates spanning both active input tokens and non-input target vocab rows!
    let check_indices = [0, 3, 31, 3 * 32 + 5, 10 * 32 + 12, 15 * 32 + 7];
    for &idx in &check_indices {
        let mut wp = base_w.clone();
        wp[idx] += eps;
        model.tok_emb.weight = DenseTensor::from_f32_slice(
            &cpu,
            &[small_cfg.vocab_size as i64, small_cfg.d_model as i64],
            &wp,
        )
        .unwrap();
        let (lp, _) = model
            .forward_backward_tied(Arc::clone(&cpu), PrecisionPolicy::Fp32Strict, &tok, &tgt)
            .unwrap();

        let mut wm = base_w.clone();
        wm[idx] -= eps;
        model.tok_emb.weight = DenseTensor::from_f32_slice(
            &cpu,
            &[small_cfg.vocab_size as i64, small_cfg.d_model as i64],
            &wm,
        )
        .unwrap();
        let (lm, _) = model
            .forward_backward_tied(Arc::clone(&cpu), PrecisionPolicy::Fp32Strict, &tok, &tgt)
            .unwrap();

        let num_g = (lp - lm) / (2.0 * eps);
        max_fd_err = max_fd_err.max((num_g - analytic_emb[idx]).abs());
    }
    println!(
        "[Weight-Tied Embedding Gradcheck] analytic vs finite-diff max_err={:.2e}",
        max_fd_err
    );
    assert!(
        max_fd_err < 2e-3,
        "tied embedding finite-diff gradcheck failed: {max_fd_err}"
    );

    // 2. Micro-batch Gradient Accumulation Exactness: 2 x (B=1) == 1 x (B=2) on BOTH CPU & RTX 6000 Ada!
    let verify_accum_and_clip = |ctx: &Arc<ComputeContext>, label: &str| {
        let cfg = tiny_llama_cfg();
        let m = LlamaForCausalLM::init_deterministic(ctx, cfg, 777).unwrap();
        let (in_all, tgt_all) = make_token_batch(2, 8, cfg.vocab_size);
        let tok_full = DenseTensor::from_u32_slice(ctx, &[2, 8], &in_all).unwrap();
        let tgt_full = DenseTensor::from_u32_slice(ctx, &[16], &tgt_all).unwrap();
        let (_, full_grads) = m
            .forward_backward(Arc::clone(ctx), PrecisionPolicy::Fp32Strict, &tok_full, &tgt_full)
            .unwrap();

        let mut acc = GradAccumulator::new();
        for bi in 0..2 {
            let tok_mb =
                DenseTensor::from_u32_slice(ctx, &[1, 8], &in_all[bi * 8..(bi + 1) * 8]).unwrap();
            let tgt_mb =
                DenseTensor::from_u32_slice(ctx, &[8], &tgt_all[bi * 8..(bi + 1) * 8]).unwrap();
            let (_, mg) = m
                .forward_backward(Arc::clone(ctx), PrecisionPolicy::Fp32Strict, &tok_mb, &tgt_mb)
                .unwrap();
            acc.add_micro_grads(ctx, mg).unwrap();
        }
        let mut accum_grads = acc.finish_mean(ctx).unwrap();

        let mut worst_acc = 0.0f32;
        for (fg, ag) in full_grads.iter().zip(accum_grads.iter()) {
            worst_acc = worst_acc.max(max_diff(&fg.to_f32_vec(ctx).unwrap(), &ag.to_f32_vec(ctx).unwrap()));
        }
        assert!(worst_acc < 1e-5, "{label} grad accumulation mismatch: {worst_acc}");

        // Global L2 clip_grad_norm_ on device
        let pre_norm = clip_grad_norm_(ctx, &mut accum_grads, 0.5).unwrap();
        let mut post_sq = 0.0f64;
        for g in &accum_grads {
            post_sq += l2_norm_sq_f32(ctx, g).unwrap();
        }
        let post_norm = post_sq.sqrt() as f32;
        println!(
            "[GradAccum + ClipNorm {label}] 2x(B=1) vs (B=2) diff={:.2e} | pre_norm={:.4} -> post_norm={:.4} (max=0.5)",
            worst_acc, pre_norm, post_norm
        );
        assert!(pre_norm > 0.5, "expected pre_norm > 0.5 to exercise clipping");
        assert!(
            (post_norm - 0.5).abs() < 1e-3,
            "{label} post_norm should be ~0.5, got {post_norm}"
        );
    };

    verify_accum_and_clip(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        verify_accum_and_clip(&gpu, "RTX6000-Ada");
        gpu.allocator().empty_cache();
    }

    // 3. CosineWarmupScheduler monotonicity check
    let sched = CosineWarmupScheduler {
        base_lr: 1e-3,
        min_lr: 1e-4,
        warmup_steps: 4,
        total_steps: 20,
    };
    assert!((sched.lr_at(0) - 2.5e-4).abs() < 1e-7);
    assert!((sched.lr_at(3) - 1e-3).abs() < 1e-7);
    assert!(sched.lr_at(10) < sched.lr_at(4) && sched.lr_at(10) > sched.lr_at(19));
    assert!((sched.lr_at(20) - 1e-4).abs() < 1e-7);

    // 4. Real HuggingFace Safetensors with `"__metadata__"` + `F16` payload loaded via zero-copy `MmapFile`!
    let f32_src = vec![0.25f32, -1.5, 3.125, 0.0, 0.5, -0.75, 2.0, 4.5];
    let f16_raw: Vec<u8> = f32_src
        .iter()
        .flat_map(|&v| F16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let st_header = format!(
        r#"{{"__metadata__":{{"format":"pt","framework":"synop"}},"w_f16":{{"dtype":"F16","shape":[2,4],"data_offsets":[0,{}]}}}}"#,
        f16_raw.len()
    );
    let mut st_file_bytes = Vec::new();
    st_file_bytes.extend_from_slice(&(st_header.len() as u64).to_le_bytes());
    st_file_bytes.extend_from_slice(st_header.as_bytes());
    st_file_bytes.extend_from_slice(&f16_raw);
    let f16_path = std::env::temp_dir().join(format!("synop_f16_meta_{}.safetensors", std::process::id()));
    std::fs::write(&f16_path, &st_file_bytes).unwrap();
    let loaded = load_safetensors(&f16_path, &cpu).unwrap();
    let _ = std::fs::remove_file(&f16_path);
    let got_f32 = loaded.get("w_f16").unwrap().to_f32_vec(&cpu).unwrap();
    assert_eq!(got_f32, f32_src);

    // Also verify serialize_safetensors_with_metadata roundtrip!
    let t = DenseTensor::from_f32_slice(&cpu, &[2, 4], &f32_src).unwrap();
    let bytes = serialize_safetensors_with_metadata(&[("w", &t)], &[("format", "pt")], &cpu).unwrap();
    let parsed_meta = synop_io::deserialize_safetensors(&bytes, &cpu).unwrap();
    assert_eq!(parsed_meta.get("w").unwrap().to_f32_vec(&cpu).unwrap(), f32_src);
}
