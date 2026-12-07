//! Live End-to-End LLaMA Transformer Training Proof on BOTH 16-Core CPU & NVIDIA RTX 6000 Ada GPU:
//! `Input -> RMSNorm -> QKV Linear -> RoPE -> Causal GQA Flash SDPA -> O Linear -> Residual
//!        -> RMSNorm -> SwiGLU MLP -> Residual -> Final RMSNorm -> LM Head -> CrossEntropy
//!        -> Reverse-Mode Tape Backward (11 params) -> Fused AdamW Step`
//!
//! Keeps total GPU VRAM strictly `< 8 MiB` and proves:
//! 1. Step-1 gradients across all 11 parameters match between CPU & RTX 6000 Ada (`max_diff < 5e-4`).
//! 2. 25 steps of AdamW reduce Cross-Entropy loss dramatically (> 95% drop) identically on CPU & GPU!

use std::sync::Arc;
use std::time::Instant;

use synop_autograd::{AdamW, AdamWConfig, Tape};
use synop_compute::{ComputeContext, DenseTensor};
use synop_hal::CudaDevice;

fn pick_best_cuda_device() -> Option<Arc<CudaDevice>> {
    let devs = CudaDevice::enumerate_all().ok()?;
    devs.into_iter()
        .max_by_key(|d| d.memory_info().map(|(free, _)| free).unwrap_or(0))
}

fn synth(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(1597334677)) % 1000) as f32;
            (x / 500.0 - 1.0) * scale
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

struct MiniLlama {
    norm1: DenseTensor,
    wq: DenseTensor,
    wk: DenseTensor,
    wv: DenseTensor,
    wo: DenseTensor,
    norm2: DenseTensor,
    w_gate: DenseTensor,
    w_up: DenseTensor,
    w_down: DenseTensor,
    norm_f: DenseTensor,
    lm_head: DenseTensor,
}

impl MiniLlama {
    fn from_raw(
        ctx: &ComputeContext,
        d_model: i64,
        d_kv: i64,
        d_ff: i64,
        vocab: i64,
        raw: &[Vec<f32>; 11],
    ) -> Self {
        Self {
            norm1: DenseTensor::from_f32_slice(ctx, &[d_model], &raw[0]).unwrap(),
            wq: DenseTensor::from_f32_slice(ctx, &[d_model, d_model], &raw[1]).unwrap(),
            wk: DenseTensor::from_f32_slice(ctx, &[d_kv, d_model], &raw[2]).unwrap(),
            wv: DenseTensor::from_f32_slice(ctx, &[d_kv, d_model], &raw[3]).unwrap(),
            wo: DenseTensor::from_f32_slice(ctx, &[d_model, d_model], &raw[4]).unwrap(),
            norm2: DenseTensor::from_f32_slice(ctx, &[d_model], &raw[5]).unwrap(),
            w_gate: DenseTensor::from_f32_slice(ctx, &[d_ff, d_model], &raw[6]).unwrap(),
            w_up: DenseTensor::from_f32_slice(ctx, &[d_ff, d_model], &raw[7]).unwrap(),
            w_down: DenseTensor::from_f32_slice(ctx, &[d_model, d_ff], &raw[8]).unwrap(),
            norm_f: DenseTensor::from_f32_slice(ctx, &[d_model], &raw[9]).unwrap(),
            lm_head: DenseTensor::from_f32_slice(ctx, &[vocab, d_model], &raw[10]).unwrap(),
        }
    }

    fn param_refs(&self) -> [&DenseTensor; 11] {
        [
            &self.norm1,
            &self.wq,
            &self.wk,
            &self.wv,
            &self.wo,
            &self.norm2,
            &self.w_gate,
            &self.w_up,
            &self.w_down,
            &self.norm_f,
            &self.lm_head,
        ]
    }

    fn param_muts(&mut self) -> [&mut DenseTensor; 11] {
        [
            &mut self.norm1,
            &mut self.wq,
            &mut self.wk,
            &mut self.wv,
            &mut self.wo,
            &mut self.norm2,
            &mut self.w_gate,
            &mut self.w_up,
            &mut self.w_down,
            &mut self.norm_f,
            &mut self.lm_head,
        ]
    }

    /// Runs 1 full forward + backward pass on `Tape` and returns `(loss, 11 parameter gradients)`.
    fn forward_backward(
        &self,
        ctx: &Arc<ComputeContext>,
        x_in: &DenseTensor,
        targets: &DenseTensor,
        h_q: i64,
        h_kv: i64,
        d_head: i64,
    ) -> (f32, [DenseTensor; 11]) {
        let dims = x_in.dims();
        let (b, s, d_model) = (dims[0] as i64, dims[1] as i64, dims[2] as i64);
        let bs = b * s;

        let mut tape = Tape::new(Arc::clone(ctx));
        let x = tape.leaf(x_in.clone(), false);
        let norm1 = tape.leaf(self.norm1.clone(), true);
        let wq = tape.leaf(self.wq.clone(), true);
        let wk = tape.leaf(self.wk.clone(), true);
        let wv = tape.leaf(self.wv.clone(), true);
        let wo = tape.leaf(self.wo.clone(), true);
        let norm2 = tape.leaf(self.norm2.clone(), true);
        let w_gate = tape.leaf(self.w_gate.clone(), true);
        let w_up = tape.leaf(self.w_up.clone(), true);
        let w_down = tape.leaf(self.w_down.clone(), true);
        let norm_f = tape.leaf(self.norm_f.clone(), true);
        let lm_head = tape.leaf(self.lm_head.clone(), true);

        // Attention sub-block
        let xn = tape.rmsnorm(&x, &norm1, 1e-5).unwrap();
        let x2d = tape.reshape(&xn, &[bs, d_model]).unwrap();
        let q = tape.matmul(&x2d, &wq, true).unwrap();
        let k = tape.matmul(&x2d, &wk, true).unwrap();
        let v = tape.matmul(&x2d, &wv, true).unwrap();

        let q4 = tape.reshape(&q, &[b, s, h_q, d_head]).unwrap();
        let k4 = tape.reshape(&k, &[b, s, h_kv, d_head]).unwrap();
        let v4 = tape.reshape(&v, &[b, s, h_kv, d_head]).unwrap();
        let qt = tape.transpose_12(&q4).unwrap();
        let kt = tape.transpose_12(&k4).unwrap();
        let vt = tape.transpose_12(&v4).unwrap();

        let q_rot = tape.rope(&qt, 10_000.0, 0).unwrap();
        let k_rot = tape.rope(&kt, 10_000.0, 0).unwrap();

        let attn = tape.sdpa(&q_rot, &k_rot, &vt, true).unwrap();
        let attn_t = tape.transpose_12(&attn).unwrap();
        let attn_2d = tape.reshape(&attn_t, &[bs, d_model]).unwrap();
        let o2d = tape.matmul(&attn_2d, &wo, true).unwrap();
        let o3d = tape.reshape(&o2d, &[b, s, d_model]).unwrap();
        let h1 = tape.add(&x, &o3d).unwrap();

        // SwiGLU MLP sub-block
        let h1n = tape.rmsnorm(&h1, &norm2, 1e-5).unwrap();
        let h1_2d = tape.reshape(&h1n, &[bs, d_model]).unwrap();
        let gate = tape.matmul(&h1_2d, &w_gate, true).unwrap();
        let up = tape.matmul(&h1_2d, &w_up, true).unwrap();
        let act = tape.swiglu(&gate, &up).unwrap();
        let down2d = tape.matmul(&act, &w_down, true).unwrap();
        let down3d = tape.reshape(&down2d, &[b, s, d_model]).unwrap();
        let h2 = tape.add(&h1, &down3d).unwrap();

        // Final RMSNorm + LM Head + Cross-Entropy Loss
        let hn = tape.rmsnorm(&h2, &norm_f, 1e-5).unwrap();
        let hn_2d = tape.reshape(&hn, &[bs, d_model]).unwrap();
        let logits = tape.matmul(&hn_2d, &lm_head, true).unwrap();
        let (loss, loss_id) = tape.cross_entropy_loss(&logits, targets).unwrap();

        let grads = tape.backward_from_loss(loss_id).unwrap();
        let out_grads = [
            grads.get(&norm1).unwrap().clone(),
            grads.get(&wq).unwrap().clone(),
            grads.get(&wk).unwrap().clone(),
            grads.get(&wv).unwrap().clone(),
            grads.get(&wo).unwrap().clone(),
            grads.get(&norm2).unwrap().clone(),
            grads.get(&w_gate).unwrap().clone(),
            grads.get(&w_up).unwrap().clone(),
            grads.get(&w_down).unwrap().clone(),
            grads.get(&norm_f).unwrap().clone(),
            grads.get(&lm_head).unwrap().clone(),
        ];
        (loss, out_grads)
    }
}

#[test]
fn test_live_llama_transformer_training_cpu_vs_rtx6000_ada() {
    let (b, s, d_model, h_q, h_kv, d_head, d_ff, vocab) =
        (2i64, 32i64, 128i64, 4i64, 2i64, 32i64, 256i64, 64i64);
    let d_kv = h_kv * d_head;
    let bs = (b * s) as usize;

    let x_raw = synth((b * s * d_model) as usize, 1001, 0.5);
    let targets_raw: Vec<u32> = (0..bs).map(|i| ((i * 13 + 5) % (vocab as usize)) as u32).collect();
    let w_sc = 1.0f32 / (d_model as f32).sqrt();
    let ff_sc = 1.0f32 / (d_ff as f32).sqrt();
    let raw_weights: [Vec<f32>; 11] = [
        vec![1.0f32; d_model as usize],
        synth((d_model * d_model) as usize, 1, w_sc),
        synth((d_kv * d_model) as usize, 2, w_sc),
        synth((d_kv * d_model) as usize, 3, w_sc),
        synth((d_model * d_model) as usize, 4, w_sc),
        vec![1.0f32; d_model as usize],
        synth((d_ff * d_model) as usize, 5, w_sc),
        synth((d_ff * d_model) as usize, 6, w_sc),
        synth((d_model * d_ff) as usize, 7, ff_sc),
        vec![1.0f32; d_model as usize],
        synth((vocab * d_model) as usize, 8, w_sc),
    ];

    let cfg = AdamWConfig {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    let steps = 25usize;

    // 1. Train 25 steps on 16-core CPU
    let cpu = ComputeContext::cpu(16).unwrap();
    let mut model_cpu = MiniLlama::from_raw(&cpu, d_model, d_kv, d_ff, vocab, &raw_weights);
    let x_cpu = DenseTensor::from_f32_slice(&cpu, &[b, s, d_model], &x_raw).unwrap();
    let t_cpu = DenseTensor::from_u32_slice(&cpu, &[b * s], &targets_raw).unwrap();
    let mut opt_cpu = AdamW::new(Arc::clone(&cpu), &model_cpu.param_refs(), cfg).unwrap();

    let mut cpu_losses = Vec::with_capacity(steps);
    let mut cpu_step1_grads: Vec<Vec<f32>> = Vec::new();
    let t0 = Instant::now();
    for st in 0..steps {
        let (loss, grads) = model_cpu.forward_backward(&cpu, &x_cpu, &t_cpu, h_q, h_kv, d_head);
        cpu_losses.push(loss);
        if st == 0 {
            for g in &grads {
                cpu_step1_grads.push(g.to_f32_vec(&cpu).unwrap());
            }
        }
        let grefs: [&DenseTensor; 11] = std::array::from_fn(|i| &grads[i]);
        let mut pmuts = model_cpu.param_muts();
        opt_cpu.step(&mut pmuts, &grefs).unwrap();
    }
    let cpu_ms_per_step = t0.elapsed().as_secs_f64() * 1e3 / (steps as f64);
    assert!(
        cpu_losses[steps - 1] < cpu_losses[0] * 0.05,
        "CPU loss did not converge: start={} end={}",
        cpu_losses[0],
        cpu_losses[steps - 1]
    );

    // 2. Train IDENTICAL 25 steps on live NVIDIA RTX 6000 Ada GPU!
    let Some(dev) = pick_best_cuda_device() else {
        println!(
            "[LLaMA Train CPU 16T] loss {:.4} -> {:.4} ({cpu_ms_per_step:.2} ms/step)",
            cpu_losses[0],
            cpu_losses[steps - 1]
        );
        return;
    };
    let gpu = ComputeContext::cuda(dev, 2 * 1024 * 1024).unwrap();
    let mut model_gpu = MiniLlama::from_raw(&gpu, d_model, d_kv, d_ff, vocab, &raw_weights);
    let x_gpu = DenseTensor::from_f32_slice(&gpu, &[b, s, d_model], &x_raw).unwrap();
    let t_gpu = DenseTensor::from_u32_slice(&gpu, &[b * s], &targets_raw).unwrap();
    let mut opt_gpu = AdamW::new(Arc::clone(&gpu), &model_gpu.param_refs(), cfg).unwrap();

    // Warmup NVRTC kernel compilation cleanly outside timing by running Step 0 first,
    // verifying Step-1 gradients CPU vs GPU, then timing Steps 1..25!
    let (loss0_g, grads0_g) = model_gpu.forward_backward(&gpu, &x_gpu, &t_gpu, h_q, h_kv, d_head);
    assert!((loss0_g - cpu_losses[0]).abs() < 1e-4, "step-0 loss mismatch: cpu={} gpu={}", cpu_losses[0], loss0_g);

    let mut max_grad_diff = 0.0f32;
    for (p_idx, g) in grads0_g.iter().enumerate() {
        let gv = g.to_f32_vec(&gpu).unwrap();
        let d = max_diff(&cpu_step1_grads[p_idx], &gv);
        max_grad_diff = max_grad_diff.max(d);
        assert!(d < 5e-4, "step-1 grad mismatch on param[{p_idx}]: max_diff={d}");
    }
    {
        let grefs: [&DenseTensor; 11] = std::array::from_fn(|i| &grads0_g[i]);
        let mut pmuts = model_gpu.param_muts();
        opt_gpu.step(&mut pmuts, &grefs).unwrap();
    }
    gpu.synchronize().unwrap();

    let mut gpu_losses = Vec::with_capacity(steps);
    gpu_losses.push(loss0_g);
    let t1 = Instant::now();
    for _ in 1..steps {
        let (loss, grads) = model_gpu.forward_backward(&gpu, &x_gpu, &t_gpu, h_q, h_kv, d_head);
        gpu_losses.push(loss);
        let grefs: [&DenseTensor; 11] = std::array::from_fn(|i| &grads[i]);
        let mut pmuts = model_gpu.param_muts();
        opt_gpu.step(&mut pmuts, &grefs).unwrap();
    }
    gpu.synchronize().unwrap();
    let gpu_ms_per_step = t1.elapsed().as_secs_f64() * 1e3 / ((steps - 1) as f64);

    assert!(
        gpu_losses[steps - 1] < gpu_losses[0] * 0.05,
        "GPU loss did not converge: start={} end={}",
        gpu_losses[0],
        gpu_losses[steps - 1]
    );
    assert!(
        (gpu_losses[steps - 1] - cpu_losses[steps - 1]).abs() < 5e-3,
        "25-step final loss diverged CPU={} vs GPU={}",
        cpu_losses[steps - 1],
        gpu_losses[steps - 1]
    );

    let hits = gpu.allocator().cache_hits();
    let misses = gpu.allocator().cache_misses();
    let hit_pct = (hits as f64) * 100.0 / ((hits + misses).max(1) as f64);
    println!(
        "[LLaMA End-to-End 25-Step Training] loss: {:.4} -> {:.5} (CPU) / {:.5} (RTX 6000 Ada) | step-1 11-param grad max_diff={:.2e} | CPU: {:.2} ms/step vs GPU: {:.3} ms/step ({:.1}x) | GPU alloc cache: {:.1}%",
        cpu_losses[0],
        cpu_losses[steps - 1],
        gpu_losses[steps - 1],
        max_grad_diff,
        cpu_ms_per_step,
        gpu_ms_per_step,
        cpu_ms_per_step / gpu_ms_per_step,
        hit_pct
    );
    gpu.allocator().empty_cache();
}
