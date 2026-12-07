//! `synop-graph` L2 Real-Silicon Verification Suite (`AMD EPYC 7763` + `NVIDIA RTX 6000 Ada`):
//! 1. Static SSA Graph Passes: DCE, commutative CSE, multi-output `FusedAddRmsNorm` (preserving
//!    residual skip connections!), `FusedBiasAct`, and linear-scan best-fit `MemoryPlanner`.
//! 2. Numerical parity: Unfused vs Fused (`< 1e-5`) and CPU vs RTX 6000 Ada (`< 1e-5`).
//! 3. Real CUDA Graph Stream Capture (`CudaGraphService`) + `cuGraphLaunch` replay:
//!    - Bit-exact (`0.00e0`) match across multiple distinct input batches (in-place input update)
//!    - 100-iteration wall-clock latency benchmark: Unfused vs Fused vs Captured CUDA Graph!

use std::sync::Arc;
use std::time::Instant;

use synop_compute::{ActivationOp, ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_graph::{GraphBuilder, GraphExecutor, IrGraph};
use synop_hal::CudaDevice;

fn pick_best_cuda_device() -> Option<Arc<CudaDevice>> {
    let devs = CudaDevice::enumerate_all().ok()?;
    devs.into_iter()
        .max_by_key(|d| d.memory_info().map(|(free, _)| free).unwrap_or(0))
}

fn synth(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            (((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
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

/// Builds a 4-layer Residual Transformer-FFN Graph (`[B*S, D]`) with:
/// - Dead unused sub-branch (for DCE)
/// - Commutative duplicate expressions `add(x, delta)` & `add(delta, x)` + duplicate `rmsnorm` (for CSE)
/// - 4× `Add(residual, delta) -> RmsNorm` with live residual skip connections (for `FusedAddRmsNorm`)
/// - 4× `MatMul -> AddBias -> GELU/SiLU` blocks (for `FusedBiasAct`)
fn build_4layer_residual_ffn_graph(
    ctx: &ComputeContext,
    rows: usize,
    d: usize,
    h: usize,
) -> IrGraph {
    let mut gb = GraphBuilder::new();
    let x_in = gb.input(&[rows as i64, d as i64], ScalarDType::F32).unwrap();
    let delta0 = gb.input(&[rows as i64, d as i64], ScalarDType::F32).unwrap();

    // Dead branch (3 unreachable compute ops) -> must be stripped by DCE!
    let dead_a = gb.add(x_in, delta0).unwrap();
    let dead_b = gb.activation(dead_a, ActivationOp::Relu).unwrap();
    let _dead_c = gb.mul(dead_b, x_in).unwrap();

    // Commutative CSE probe: `add(delta0, x_in)` equals `add(x_in, delta0)` AND duplicate `rmsnorm`!
    let w_cse = gb
        .param(
            "w_cse",
            DenseTensor::from_f32_slice(ctx, &[d as i64], &synth(d, 10, 0.9)).unwrap(),
        )
        .unwrap();
    let sum_a = gb.add(x_in, delta0).unwrap();
    let sum_b = gb.add(delta0, x_in).unwrap(); // commutative duplicate of sum_a!
    let n_a = gb.rmsnorm(sum_a, w_cse, 1e-5).unwrap();
    let n_b = gb.rmsnorm(sum_b, w_cse, 1e-5).unwrap(); // duplicate of n_a after CSE!
    let mut residual = gb.add(n_a, n_b).unwrap();

    // 4 Residual Transformer-FFN blocks:
    //   res_k = Add(residual, prev_delta)
    //   norm_k = RmsNorm(res_k, w_norm_k)        --> FusedAddRmsNorm (outputs BOTH res_k & norm_k!)
    //   h1 = Act(AddBias(MatMul(norm_k, W1), b1)) --> MatMul + FusedBiasAct
    //   gate_up = SwiGlu(h1, h2)
    //   delta_k = AddBias(MatMul(gate_up, W2), b2)
    //   next residual skips from `res_k`!
    let mut delta = delta0;
    for layer in 0..4usize {
        let s = (layer as u64 + 1) * 100;
        let wn = gb
            .param(
                format!("l{layer}.norm_w"),
                DenseTensor::from_f32_slice(ctx, &[d as i64], &synth(d, s + 1, 1.0)).unwrap(),
            )
            .unwrap();
        let w1 = gb
            .param(
                format!("l{layer}.w1"),
                DenseTensor::from_f32_slice(ctx, &[h as i64, d as i64], &synth(h * d, s + 2, 0.12))
                    .unwrap(),
            )
            .unwrap();
        let b1 = gb
            .param(
                format!("l{layer}.b1"),
                DenseTensor::from_f32_slice(ctx, &[h as i64], &synth(h, s + 3, 0.1)).unwrap(),
            )
            .unwrap();
        let w_up = gb
            .param(
                format!("l{layer}.w_up"),
                DenseTensor::from_f32_slice(ctx, &[h as i64, d as i64], &synth(h * d, s + 4, 0.12))
                    .unwrap(),
            )
            .unwrap();
        let b_up = gb
            .param(
                format!("l{layer}.b_up"),
                DenseTensor::from_f32_slice(ctx, &[h as i64], &synth(h, s + 5, 0.1)).unwrap(),
            )
            .unwrap();
        let w2 = gb
            .param(
                format!("l{layer}.w2"),
                DenseTensor::from_f32_slice(ctx, &[d as i64, h as i64], &synth(d * h, s + 6, 0.12))
                    .unwrap(),
            )
            .unwrap();
        let b2 = gb
            .param(
                format!("l{layer}.b2"),
                DenseTensor::from_f32_slice(ctx, &[d as i64], &synth(d, s + 7, 0.05)).unwrap(),
            )
            .unwrap();

        let res_k = gb.add(residual, delta).unwrap();
        let norm_k = gb.rmsnorm(res_k, wn, 1e-5).unwrap();

        let mm1 = gb.matmul(norm_k, w1, true).unwrap();
        let ba1 = gb.add_bias(mm1, b1, 1).unwrap();
        let act_op = if layer % 2 == 0 {
            ActivationOp::Gelu
        } else {
            ActivationOp::Silu
        };
        let gate = gb.activation(ba1, act_op).unwrap();

        let mm_up = gb.matmul(norm_k, w_up, true).unwrap();
        let up = gb.add_bias(mm_up, b_up, 1).unwrap();
        let swi = gb.swiglu(gate, up).unwrap();

        let mm2 = gb.matmul(swi, w2, true).unwrap();
        delta = gb.add_bias(mm2, b2, 1).unwrap();
        residual = res_k;
    }

    let final_out = gb.add(residual, delta).unwrap();
    gb.set_outputs(&[final_out, residual]);
    gb.build().unwrap()
}

#[test]
fn test_dce_cse_fusion_memory_planner_and_cpu_vs_gpu_parity() {
    let (rows, d, h) = (64usize, 64usize, 128usize);
    let x_a = synth(rows * d, 1001, 0.7);
    let d_a = synth(rows * d, 1002, 0.5);

    let run_backend = |ctx: &Arc<ComputeContext>, label: &str| -> (Vec<f32>, Vec<f32>) {
        let g = build_4layer_residual_ffn_graph(ctx, rows, d, h);
        let unfused = GraphExecutor::compile(Arc::clone(ctx), g.clone(), false).unwrap();
        let fused = GraphExecutor::compile(Arc::clone(ctx), g, true).unwrap();

        let rep = fused.pass_report();
        let mp = fused.memory_plan();
        let savings_pct = (1.0 - (mp.planned_intermediate_bytes as f64 / mp.naive_intermediate_bytes as f64)) * 100.0;
        println!(
            "[synop-graph {label}] ops: {} -> {} (DCE=-{}, CSE=-{}, FusedAddRmsNorm={}, FusedBiasAct={}) | static slots={} ({} KiB -> {} KiB, -{:.1}% VRAM)",
            rep.orig_live_ops,
            rep.opt_live_ops,
            rep.dce_removed,
            rep.cse_deduped,
            rep.fused_add_rmsnorm,
            rep.fused_bias_act,
            mp.slots.len(),
            mp.naive_intermediate_bytes / 1024,
            mp.planned_intermediate_bytes / 1024,
            savings_pct
        );

        assert!(rep.dce_removed >= 2, "{label} expected DCE >= 2, got {}", rep.dce_removed);
        assert!(rep.cse_deduped >= 2, "{label} expected CSE >= 2, got {}", rep.cse_deduped);
        assert_eq!(rep.fused_add_rmsnorm, 5, "{label} expected 5 FusedAddRmsNorm (1 CSE + 4 layers)");
        assert_eq!(rep.fused_bias_act, 4, "{label} expected 4 FusedBiasAct");
        assert!(rep.opt_live_ops < rep.orig_live_ops);
        assert!(mp.planned_intermediate_bytes < mp.naive_intermediate_bytes / 2, "{label} expected >50% intermediate memory savings");

        unfused.set_input_f32(0, &x_a).unwrap();
        unfused.set_input_f32(1, &d_a).unwrap();
        unfused.execute().unwrap();
        let u0 = unfused.read_output_f32(0).unwrap();
        let u1 = unfused.read_output_f32(1).unwrap();

        fused.set_input_f32(0, &x_a).unwrap();
        fused.set_input_f32(1, &d_a).unwrap();
        fused.execute().unwrap();
        let f0 = fused.read_output_f32(0).unwrap();
        let f1 = fused.read_output_f32(1).unwrap();

        let err0 = max_diff(&u0, &f0);
        let err1 = max_diff(&u1, &f1);
        println!("[synop-graph {label}] Unfused vs Fused diff: out0={err0:.2e} residual_out1={err1:.2e}");
        assert!(err0 < 1e-5 && err1 < 1e-5, "{label} fused parity failed: {err0}, {err1}");
        (f0, f1)
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    let (c0, c1) = run_backend(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        let (g0, g1) = run_backend(&gpu, "RTX6000-Ada");
        let p0 = max_diff(&c0, &g0);
        let p1 = max_diff(&c1, &g1);
        println!("[synop-graph CPU vs RTX6000-Ada] out0={p0:.2e} residual_out1={p1:.2e}");
        assert!(p0 < 1e-5 && p1 < 1e-5, "CPU vs GPU graph parity failed: {p0}, {p1}");
        gpu.allocator().empty_cache();
    }
}

#[test]
fn test_cuda_graph_capture_and_single_launch_replay_on_rtx6000_ada() {
    let Some(cuda_dev) = pick_best_cuda_device() else {
        eprintln!("skipping CUDA Graph test: no CUDA device");
        return;
    };
    let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();

    let (rows, d, h) = (64usize, 64usize, 128usize);
    let g = build_4layer_residual_ffn_graph(&gpu, rows, d, h);
    let unfused = GraphExecutor::compile(Arc::clone(&gpu), g.clone(), false).unwrap();
    let mut fused = GraphExecutor::compile(Arc::clone(&gpu), g, true).unwrap();

    let x_a = synth(rows * d, 2001, 0.7);
    let d_a = synth(rows * d, 2002, 0.5);
    let x_b = synth(rows * d, 3001, 0.9);
    let d_b = synth(rows * d, 3002, 0.6);

    // 1. Capture the entire 4-layer fused graph into a single CUgraphExec!
    fused.set_input_f32(0, &x_a).unwrap();
    fused.set_input_f32(1, &d_a).unwrap();
    fused.capture_cuda_graph().unwrap();

    // 2. Verify BIT-EXACT (0.00e0) match on Batch A between eager fused `execute()` and `replay_cuda_graph()`!
    fused.execute().unwrap();
    let eager_a0 = fused.read_output_f32(0).unwrap();
    let eager_a1 = fused.read_output_f32(1).unwrap();

    fused.replay_cuda_graph().unwrap();
    let cg_a0 = fused.read_output_f32(0).unwrap();
    let cg_a1 = fused.read_output_f32(1).unwrap();
    let diff_a0 = max_diff(&eager_a0, &cg_a0);
    let diff_a1 = max_diff(&eager_a1, &cg_a1);
    assert_eq!(diff_a0, 0.0, "CUDA Graph Batch A out0 not bit-exact: {diff_a0}");
    assert_eq!(diff_a1, 0.0, "CUDA Graph Batch A out1 not bit-exact: {diff_a1}");

    // 3. Overwrite static input buffers IN-PLACE with completely different Batch B and replay!
    fused.set_input_f32(0, &x_b).unwrap();
    fused.set_input_f32(1, &d_b).unwrap();
    fused.replay_cuda_graph().unwrap();
    let cg_b0 = fused.read_output_f32(0).unwrap();
    let cg_b1 = fused.read_output_f32(1).unwrap();

    unfused.set_input_f32(0, &x_b).unwrap();
    unfused.set_input_f32(1, &d_b).unwrap();
    unfused.execute().unwrap();
    let ref_b0 = unfused.read_output_f32(0).unwrap();
    let ref_b1 = unfused.read_output_f32(1).unwrap();

    // Ensure Batch B actually produced different values from Batch A!
    assert!(max_diff(&cg_a0, &cg_b0) > 0.1, "Batch B output must differ from Batch A");
    let diff_b0 = max_diff(&ref_b0, &cg_b0);
    let diff_b1 = max_diff(&ref_b1, &cg_b1);
    assert!(diff_b0 < 1e-5 && diff_b1 < 1e-5, "CUDA Graph Batch B vs unfused failed: {diff_b0}, {diff_b1}");

    // 4. 100-iteration wall-clock latency benchmark on RTX 6000 Ada:
    //    Unfused Graph vs Fused Graph vs Single-Launch CUDA Graph Replay!
    let iters = 100usize;
    unfused.execute().unwrap();
    gpu.synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        unfused.execute().unwrap();
    }
    gpu.synchronize().unwrap();
    let unfused_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    fused.execute().unwrap();
    gpu.synchronize().unwrap();
    let t1 = Instant::now();
    for _ in 0..iters {
        fused.execute().unwrap();
    }
    gpu.synchronize().unwrap();
    let fused_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t2 = Instant::now();
    for _ in 0..iters {
        fused.replay_cuda_graph().unwrap();
    }
    gpu.synchronize().unwrap();
    let cgraph_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

    assert!(fused.cuda_graph_replays() >= 102);
    println!(
        "[CUDA Graph RTX6000-Ada] BatchA bit-exact=({diff_a0:.2e}, {diff_a1:.2e}) | BatchB vs Unfused=({diff_b0:.2e}, {diff_b1:.2e}) | replays={}",
        fused.cuda_graph_replays()
    );
    println!(
        "[CUDA Graph Latency ({iters} iters)] Unfused ({} kernels)={unfused_us:.1}us | Fused ({} kernels)={fused_us:.1}us | CUgraphExec (1 launch)={cgraph_us:.1}us ({:.2}x vs Unfused, {:.2}x vs Fused)",
        unfused.live_kernel_count(),
        fused.live_kernel_count(),
        unfused_us / cgraph_us,
        fused_us / cgraph_us
    );
    gpu.allocator().empty_cache();
}
