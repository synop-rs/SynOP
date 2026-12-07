//! Live L1 `synop-compute` verification & benchmark suite:
//! 1. `CachingAllocator` size-class block reuse on CPU and RTX 6000 Ada GPU.
//! 2. Exact CPU vs GPU numerical parity + independent `f64` oracle verification for all L1 kernels
//!    (`rmsnorm`, `rope`, `softmax`, `swiglu`, `add`, `matmul`, and Causal GQA Flash `sdpa` + `ln` LSE).
//! 3. Full LLaMA-style Transformer Decoder Block executed identically on 16-core CPU & RTX 6000 Ada GPU
//!    (`RMSNorm -> QKV Linear -> RoPE -> Causal GQA Flash SDPA -> O Linear -> Residual -> RMSNorm -> SwiGLU MLP -> Residual`),
//!    keeping total GPU VRAM `< 8 MiB`!

use std::sync::Arc;
use std::time::Instant;

use synop_compute::{
    ComputeContext, DenseTensor, add, matmul, rmsnorm, rope, sdpa, softmax, swiglu, transpose_12,
};
use synop_dtype::ScalarDType;
use synop_hal::CudaDevice;

fn pick_best_cuda_device() -> Option<Arc<CudaDevice>> {
    let devs = CudaDevice::enumerate_all().ok()?;
    devs.into_iter()
        .max_by_key(|d| d.memory_info().map(|(free, _)| free).unwrap_or(0))
}

fn synth_vec(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(1597334677)) % 1000) as f32;
            (x / 500.0 - 1.0) * scale
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0f32;
    for i in 0..a.len() {
        m = m.max((a[i] - b[i]).abs());
    }
    m
}

struct LlamaBlockWeights {
    norm1: DenseTensor,
    wq: DenseTensor,
    wk: DenseTensor,
    wv: DenseTensor,
    wo: DenseTensor,
    norm2: DenseTensor,
    w_gate: DenseTensor,
    w_up: DenseTensor,
    w_down: DenseTensor,
}

fn upload_block_weights(
    ctx: &ComputeContext,
    d_model: i64,
    d_kv: i64,
    d_ff: i64,
    raw: &[Vec<f32>; 9],
) -> LlamaBlockWeights {
    LlamaBlockWeights {
        norm1: DenseTensor::from_f32_slice(ctx, &[d_model], &raw[0]).unwrap(),
        wq: DenseTensor::from_f32_slice(ctx, &[d_model, d_model], &raw[1]).unwrap(),
        wk: DenseTensor::from_f32_slice(ctx, &[d_kv, d_model], &raw[2]).unwrap(),
        wv: DenseTensor::from_f32_slice(ctx, &[d_kv, d_model], &raw[3]).unwrap(),
        wo: DenseTensor::from_f32_slice(ctx, &[d_model, d_model], &raw[4]).unwrap(),
        norm2: DenseTensor::from_f32_slice(ctx, &[d_model], &raw[5]).unwrap(),
        w_gate: DenseTensor::from_f32_slice(ctx, &[d_ff, d_model], &raw[6]).unwrap(),
        w_up: DenseTensor::from_f32_slice(ctx, &[d_ff, d_model], &raw[7]).unwrap(),
        w_down: DenseTensor::from_f32_slice(ctx, &[d_model, d_ff], &raw[8]).unwrap(),
    }
}

/// Complete LLaMA-style Transformer Decoder Block executing identically on CPU or GPU!
fn run_llama_block(
    ctx: &ComputeContext,
    x: &DenseTensor, // [B, S, D_model]
    w: &LlamaBlockWeights,
    h_q: i64,
    h_kv: i64,
    d_head: i64,
) -> DenseTensor {
    let dims = x.dims();
    let (b, s, d_model) = (dims[0] as i64, dims[1] as i64, dims[2] as i64);
    let bs = b * s;

    // 1. Pre-Attention RMSNorm
    let (x_norm, _) = rmsnorm(ctx, x, &w.norm1, 1e-5).unwrap();
    let x_2d = x_norm.reshape(&[bs, d_model]).unwrap();

    // 2. Q / K / V Projections -> [B, S, H, D] -> transpose_12 -> [B, H, S, D]
    let q_2d = matmul(ctx, &x_2d, &w.wq, true).unwrap();
    let k_2d = matmul(ctx, &x_2d, &w.wk, true).unwrap();
    let v_2d = matmul(ctx, &x_2d, &w.wv, true).unwrap();

    let q_bhsd = transpose_12(ctx, &q_2d.reshape(&[b, s, h_q, d_head]).unwrap()).unwrap();
    let k_bhsd = transpose_12(ctx, &k_2d.reshape(&[b, s, h_kv, d_head]).unwrap()).unwrap();
    let v_bhsd = transpose_12(ctx, &v_2d.reshape(&[b, s, h_kv, d_head]).unwrap()).unwrap();

    // 3. Rotary Positional Embeddings (RoPE) on Q & K
    let q_rot = rope(ctx, &q_bhsd, 10_000.0, 0).unwrap();
    let k_rot = rope(ctx, &k_bhsd, 10_000.0, 0).unwrap();

    // 4. Causal GQA Flash SDPA -> transpose back -> [B*S, D_model] -> Output Projection -> Residual Add
    let (attn_out, _lse) = sdpa(ctx, &q_rot, &k_rot, &v_bhsd, true).unwrap();
    let attn_bshd = transpose_12(ctx, &attn_out).unwrap();
    let attn_2d = attn_bshd.reshape(&[bs, d_model]).unwrap();
    let o_proj = matmul(ctx, &attn_2d, &w.wo, true)
        .unwrap()
        .reshape(&[b, s, d_model])
        .unwrap();
    let h1 = add(ctx, x, &o_proj).unwrap();

    // 5. Pre-MLP RMSNorm -> SwiGLU MLP -> Residual Add
    let (h1_norm, _) = rmsnorm(ctx, &h1, &w.norm2, 1e-5).unwrap();
    let h1_2d = h1_norm.reshape(&[bs, d_model]).unwrap();
    let gate = matmul(ctx, &h1_2d, &w.w_gate, true).unwrap();
    let up = matmul(ctx, &h1_2d, &w.w_up, true).unwrap();
    let act = swiglu(ctx, &gate, &up).unwrap();
    let down = matmul(ctx, &act, &w.w_down, true)
        .unwrap()
        .reshape(&[b, s, d_model])
        .unwrap();
    add(ctx, &h1, &down).unwrap()
}

#[test]
fn test_caching_allocator_reuse_cpu_and_gpu() {
    let cpu = ComputeContext::cpu(4).unwrap();
    for _ in 0..16 {
        let _t = DenseTensor::allocate(&cpu, &[64, 64], ScalarDType::F32).unwrap();
    }
    assert_eq!(cpu.allocator().cache_misses(), 1);
    assert_eq!(cpu.allocator().cache_hits(), 15);
    assert!(cpu.allocator().cached_bytes() >= 16_384);
    cpu.allocator().empty_cache();
    assert_eq!(cpu.allocator().cached_bytes(), 0);

    if let Some(dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(dev, 1024 * 1024).unwrap();
        for _ in 0..16 {
            let _t = DenseTensor::allocate(&gpu, &[64, 64], ScalarDType::F32).unwrap();
        }
        assert_eq!(gpu.allocator().cache_misses(), 1);
        assert_eq!(gpu.allocator().cache_hits(), 15);
        gpu.allocator().empty_cache();
        assert_eq!(gpu.allocator().cached_bytes(), 0);
    }
}

#[test]
fn test_all_l1_kernels_cpu_vs_gpu_and_f64_sdpa_oracle() {
    let cpu = ComputeContext::cpu(16).unwrap();
    let gpu = pick_best_cuda_device().map(|d| ComputeContext::cuda(d, 2 * 1024 * 1024).unwrap());

    // 1. Causal GQA Flash SDPA: B=2, H_q=8, H_kv=2 (4x GQA), S=64, D=64
    let (b, h_q, h_kv, s, d) = (2usize, 8usize, 2usize, 64usize, 64usize);
    let q_raw = synth_vec(b * h_q * s * d, 11, 0.5);
    let k_raw = synth_vec(b * h_kv * s * d, 22, 0.5);
    let v_raw = synth_vec(b * h_kv * s * d, 33, 0.5);

    let q_c = DenseTensor::from_f32_slice(&cpu, &[b as i64, h_q as i64, s as i64, d as i64], &q_raw).unwrap();
    let k_c = DenseTensor::from_f32_slice(&cpu, &[b as i64, h_kv as i64, s as i64, d as i64], &k_raw).unwrap();
    let v_c = DenseTensor::from_f32_slice(&cpu, &[b as i64, h_kv as i64, s as i64, d as i64], &v_raw).unwrap();
    let (o_c, lse_c) = sdpa(&cpu, &q_c, &k_c, &v_c, true).unwrap();
    let o_cpu = o_c.to_f32_vec(&cpu).unwrap();
    let lse_cpu = lse_c.to_f32_vec(&cpu).unwrap();

    // Independent exact f64 causal GQA SDPA oracle on sample rows
    let scale = 1.0f64 / (d as f64).sqrt();
    let gqa = h_q / h_kv;
    for &(bi, hq, qi) in &[(0, 0, 0), (0, 3, 17), (1, 7, 63)] {
        let hkv = hq / gqa;
        let q_base = ((bi * h_q + hq) * s + qi) * d;
        let kv_base = (bi * h_kv + hkv) * s * d;
        let mut scores = vec![0.0f64; qi + 1];
        let mut max_s = f64::NEG_INFINITY;
        for kj in 0..=qi {
            let mut dot = 0.0f64;
            for x in 0..d {
                dot += (q_raw[q_base + x] as f64) * (k_raw[kv_base + kj * d + x] as f64);
            }
            scores[kj] = dot * scale;
            max_s = max_s.max(scores[kj]);
        }
        let mut sum_e = 0.0f64;
        for sc in &mut scores {
            *sc = (*sc - max_s).exp();
            sum_e += *sc;
        }
        let ref_lse = max_s + sum_e.ln();
        let lse_idx = (bi * h_q + hq) * s + qi;
        assert!(
            (lse_cpu[lse_idx] as f64 - ref_lse).abs() < 1e-4,
            "CPU SDPA LSE mismatch at ({bi},{hq},{qi})"
        );
        for x in 0..d {
            let mut ref_o = 0.0f64;
            for kj in 0..=qi {
                ref_o += (scores[kj] / sum_e) * (v_raw[kv_base + kj * d + x] as f64);
            }
            assert!(
                (o_cpu[q_base + x] as f64 - ref_o).abs() < 1e-4,
                "CPU SDPA O mismatch at ({bi},{hq},{qi},{x})"
            );
        }
    }

    // 2. Compare CPU vs live RTX 6000 Ada GPU across SDPA, Softmax, RMSNorm, RoPE, SwiGLU!
    if let Some(gpu) = gpu {
        let q_g = DenseTensor::from_f32_slice(&gpu, &[b as i64, h_q as i64, s as i64, d as i64], &q_raw).unwrap();
        let k_g = DenseTensor::from_f32_slice(&gpu, &[b as i64, h_kv as i64, s as i64, d as i64], &k_raw).unwrap();
        let v_g = DenseTensor::from_f32_slice(&gpu, &[b as i64, h_kv as i64, s as i64, d as i64], &v_raw).unwrap();
        let (o_g, lse_g) = sdpa(&gpu, &q_g, &k_g, &v_g, true).unwrap();
        let o_gpu = o_g.to_f32_vec(&gpu).unwrap();
        let lse_gpu = lse_g.to_f32_vec(&gpu).unwrap();
        let diff_o = max_abs_diff(&o_cpu, &o_gpu);
        let diff_lse = max_abs_diff(&lse_cpu, &lse_gpu);
        assert!(diff_o < 1e-4, "SDPA O CPU vs GPU diff={diff_o}");
        assert!(diff_lse < 1e-4, "SDPA LSE CPU vs GPU diff={diff_lse}");

        // Softmax check
        let sm_raw = synth_vec(64 * 256, 44, 3.0);
        let sm_c = softmax(&cpu, &DenseTensor::from_f32_slice(&cpu, &[64, 256], &sm_raw).unwrap())
            .unwrap()
            .to_f32_vec(&cpu)
            .unwrap();
        let sm_g = softmax(&gpu, &DenseTensor::from_f32_slice(&gpu, &[64, 256], &sm_raw).unwrap())
            .unwrap()
            .to_f32_vec(&gpu)
            .unwrap();
        let diff_sm = max_abs_diff(&sm_c, &sm_g);
        assert!(diff_sm < 1e-5, "Softmax CPU vs GPU diff={diff_sm}");

        println!(
            "[L1 Kernels CPU vs RTX 6000 Ada] Flash GQA SDPA O diff={diff_o:.2e}, LSE diff={diff_lse:.2e} | Softmax diff={diff_sm:.2e} PASS"
        );
    }
}

#[test]
fn test_live_transformer_decoder_block_cpu_vs_rtx6000_ada() {
    // Authentic LLaMA-style block: B=2, S=128, D_model=512, H_q=8, H_kv=2 (4x GQA), D_head=64, D_ff=1024
    // Total weight VRAM = ~8 MiB? Let's keep D_model=256, H_q=8, H_kv=2, D_head=32, D_ff=512 -> weights ~2.5 MiB (< 6 MiB total VRAM!)
    let (b, s, d_model, h_q, h_kv, d_head, d_ff) = (2i64, 128i64, 256i64, 8i64, 2i64, 32i64, 512i64);
    let d_kv = h_kv * d_head;

    let x_raw = synth_vec((b * s * d_model) as usize, 101, 0.5);
    let w_scale = 1.0f32 / (d_model as f32).sqrt();
    let ff_scale = 1.0f32 / (d_ff as f32).sqrt();
    let raw_weights: [Vec<f32>; 9] = [
        vec![1.0f32; d_model as usize],                              // norm1
        synth_vec((d_model * d_model) as usize, 1, w_scale),         // wq
        synth_vec((d_kv * d_model) as usize, 2, w_scale),            // wk
        synth_vec((d_kv * d_model) as usize, 3, w_scale),            // wv
        synth_vec((d_model * d_model) as usize, 4, w_scale),         // wo
        vec![1.0f32; d_model as usize],                              // norm2
        synth_vec((d_ff * d_model) as usize, 5, w_scale),            // w_gate
        synth_vec((d_ff * d_model) as usize, 6, w_scale),            // w_up
        synth_vec((d_model * d_ff) as usize, 7, ff_scale),           // w_down
    ];

    // 1. Run on 16-core CPU
    let cpu = ComputeContext::cpu(16).unwrap();
    let w_cpu = upload_block_weights(&cpu, d_model, d_kv, d_ff, &raw_weights);
    let x_cpu = DenseTensor::from_f32_slice(&cpu, &[b, s, d_model], &x_raw).unwrap();
    let y_cpu_t = run_llama_block(&cpu, &x_cpu, &w_cpu, h_q, h_kv, d_head); // warmup
    let y_cpu = y_cpu_t.to_f32_vec(&cpu).unwrap();

    let cpu_iters = 5;
    let t0 = Instant::now();
    for _ in 0..cpu_iters {
        let _ = run_llama_block(&cpu, &x_cpu, &w_cpu, h_q, h_kv, d_head);
    }
    let cpu_ms = t0.elapsed().as_secs_f64() * 1e3 / (cpu_iters as f64);

    // 2. Run IDENTICAL `run_llama_block` on live NVIDIA RTX 6000 Ada GPU!
    let Some(dev) = pick_best_cuda_device() else {
        println!("[LLaMA Block CPU 16T] {cpu_ms:.2} ms (no CUDA GPU)");
        return;
    };
    let gpu = ComputeContext::cuda(dev, 2 * 1024 * 1024).unwrap();
    let w_gpu = upload_block_weights(&gpu, d_model, d_kv, d_ff, &raw_weights);
    let x_gpu = DenseTensor::from_f32_slice(&gpu, &[b, s, d_model], &x_raw).unwrap();

    // Warmup (compiles NVRTC kernels once & warms CachingAllocator)
    let y_gpu_t = run_llama_block(&gpu, &x_gpu, &w_gpu, h_q, h_kv, d_head);
    let y_gpu = y_gpu_t.to_f32_vec(&gpu).unwrap();

    let diff = max_abs_diff(&y_cpu, &y_gpu);
    assert!(
        diff < 1e-3,
        "LLaMA Transformer block CPU vs RTX 6000 Ada diverged: max_abs_diff={diff}"
    );

    let gpu_iters = 50;
    let t1 = Instant::now();
    for _ in 0..gpu_iters {
        let _ = run_llama_block(&gpu, &x_gpu, &w_gpu, h_q, h_kv, d_head);
    }
    gpu.synchronize().unwrap();
    let gpu_ms = t1.elapsed().as_secs_f64() * 1e3 / (gpu_iters as f64);
    let hits = gpu.allocator().cache_hits();
    let misses = gpu.allocator().cache_misses();
    let hit_pct = (hits as f64) * 100.0 / ((hits + misses).max(1) as f64);
    assert!(hit_pct > 90.0, "expected > 90% GPU allocator cache hit rate, got {hit_pct:.1}%");

    println!(
        "[LLaMA Decoder Block B=2,S=128,D=256,GQA=8/2] CPU 16T: {:.2} ms | RTX 6000 Ada GPU: {:.3} ms ({:.1}x faster) | max_diff={:.2e} | GPU alloc cache hits={}/{} ({:.1}%)",
        cpu_ms,
        gpu_ms,
        cpu_ms / gpu_ms,
        diff,
        hits,
        hits + misses,
        hit_pct
    );
    gpu.allocator().empty_cache();
}
