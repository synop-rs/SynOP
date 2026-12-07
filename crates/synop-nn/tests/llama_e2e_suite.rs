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

use synop_autograd::{AdamW, AdamWConfig};
use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{GgufBlockCodec, GgufQ4_0Block, QuantScheme, RoundingMode, ScalarDType, StorageFormat};
use synop_hal::CudaDevice;
use synop_io::{GGML_TYPE_F32, GGML_TYPE_Q4_0, GgufFile, GgufMetaValue, GgufWriter};
use synop_nn::{KvCache, LlamaConfig, LlamaForCausalLM};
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
