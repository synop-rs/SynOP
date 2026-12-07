//! `synop-graph` L2 Real-Silicon Verification Suite (`AMD EPYC 7763` + `NVIDIA RTX 6000 Ada`):
//! 1. Static SSA Graph Passes: DCE, commutative CSE, multi-output `FusedAddRmsNorm` (preserving
//!    residual skip connections!), `FusedBiasAct`, and linear-scan best-fit `MemoryPlanner`.
//! 2. Numerical parity: Unfused vs Fused (`< 1e-5`) and CPU vs RTX 6000 Ada (`< 1e-5`).
//! 3. Real CUDA Graph Stream Capture (`CudaGraphService`) + `cuGraphLaunch` replay:
//!    - Bit-exact (`0.00e0`) match across multiple distinct input batches (in-place input update)
//!    - 100-iteration wall-clock latency benchmark: Unfused vs Fused vs Captured CUDA Graph!

use std::sync::Arc;
use std::time::Instant;

use synop_autograd::{AdamW, AdamWConfig, Tape};
use synop_compute::{ActivationOp, ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_graph::{
    GraphBuilder, GraphExecutor, GraphTracer, IrGraph, build_ce_backward_graph,
    build_mse_backward_graph,
};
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

// ============================================================================
// 3. Dynamic GraphTracer + Static Graph Autodiff vs Dynamic Tape + Checkpointing
// ============================================================================

struct LayerWeights {
    norm_w: DenseTensor,
    w1: DenseTensor,
    b1: DenseTensor,
    w_up: DenseTensor,
    b_up: DenseTensor,
    w2: DenseTensor,
    b2: DenseTensor,
}

fn make_layer_weights(ctx: &ComputeContext, n_layers: usize, d: usize, h: usize) -> Vec<LayerWeights> {
    (0..n_layers)
        .map(|l| {
            let s = (l as u64 + 1) * 777;
            LayerWeights {
                norm_w: DenseTensor::from_f32_slice(ctx, &[d as i64], &synth(d, s + 1, 1.0)).unwrap(),
                w1: DenseTensor::from_f32_slice(ctx, &[h as i64, d as i64], &synth(h * d, s + 2, 0.12)).unwrap(),
                b1: DenseTensor::from_f32_slice(ctx, &[h as i64], &synth(h, s + 3, 0.08)).unwrap(),
                w_up: DenseTensor::from_f32_slice(ctx, &[h as i64, d as i64], &synth(h * d, s + 4, 0.12)).unwrap(),
                b_up: DenseTensor::from_f32_slice(ctx, &[h as i64], &synth(h, s + 5, 0.08)).unwrap(),
                w2: DenseTensor::from_f32_slice(ctx, &[d as i64, h as i64], &synth(d * h, s + 6, 0.12)).unwrap(),
                b2: DenseTensor::from_f32_slice(ctx, &[d as i64], &synth(d, s + 7, 0.05)).unwrap(),
            }
        })
        .collect()
}

/// Traces an N-layer Residual SwiGLU Transformer-FFN model with per-block `checkpoint` scopes!
fn trace_deep_residual_ffn(
    layers: &[LayerWeights],
    rows: usize,
    d: usize,
) -> (IrGraph, synop_graph::ValueId, synop_graph::ValueId) {
    let mut t = GraphTracer::new();
    let x_in = t.input(&[rows as i64, d as i64], ScalarDType::F32).unwrap();
    let target = t.input(&[rows as i64, d as i64], ScalarDType::F32).unwrap();

    // Register parameters outside checkpoint scopes so weights stay pinned.
    let mut traced_layers = Vec::with_capacity(layers.len());
    for (i, lw) in layers.iter().enumerate() {
        traced_layers.push((
            t.param(format!("l{i}.norm_w"), lw.norm_w.clone()).unwrap(),
            t.param(format!("l{i}.w1"), lw.w1.clone()).unwrap(),
            t.param(format!("l{i}.b1"), lw.b1.clone()).unwrap(),
            t.param(format!("l{i}.w_up"), lw.w_up.clone()).unwrap(),
            t.param(format!("l{i}.b_up"), lw.b_up.clone()).unwrap(),
            t.param(format!("l{i}.w2"), lw.w2.clone()).unwrap(),
            t.param(format!("l{i}.b2"), lw.b2.clone()).unwrap(),
        ));
    }

    let mut h = x_in;
    for (i, (wn, w1, b1, w_up, b_up, w2, b2)) in traced_layers.iter().enumerate() {
        let h_in = h.clone();
        h = t
            .checkpoint(|tr| {
                let norm = tr.rmsnorm(&h_in, wn, 1e-5)?;
                let g_pre = tr.linear(&norm, w1, Some(b1))?;
                let gate = if i % 2 == 0 {
                    tr.gelu(&g_pre)?
                } else {
                    tr.silu(&g_pre)?
                };
                let up = tr.linear(&norm, w_up, Some(b_up))?;
                let swi = tr.swiglu(&gate, &up)?;
                let delta = tr.linear(&swi, w2, Some(b2))?;
                tr.add(&h_in, &delta)
            })
            .unwrap();
    }

    let pred_id = h.id();
    let target_id = target.id();
    let graph = t.finish(&[&h]).unwrap();
    (graph, pred_id, target_id)
}

#[test]
fn test_graph_tracer_autodiff_matches_dynamic_tape_and_checkpoint_vram_savings() {
    let (n_layers, rows, d, h) = (8usize, 64usize, 64usize, 256usize);
    let x_v = synth(rows * d, 4001, 0.6);
    let y_v = synth(rows * d, 4002, 0.5);

    let run_autodiff_verify = |ctx: &Arc<ComputeContext>, label: &str| -> (f32, Vec<Vec<f32>>) {
        let layers = make_layer_weights(ctx, n_layers, d, h);

        // 1. Dynamic eager `synop-autograd::Tape` reference pass
        let mut tape = Tape::new(Arc::clone(ctx));
        let x_leaf = tape.leaf(DenseTensor::from_f32_slice(ctx, &[rows as i64, d as i64], &x_v).unwrap(), true);
        let y_ref = DenseTensor::from_f32_slice(ctx, &[rows as i64, d as i64], &y_v).unwrap();
        let mut param_leaves = Vec::new();
        let mut cur = x_leaf.clone();
        for (i, lw) in layers.iter().enumerate() {
            let wn = tape.leaf(lw.norm_w.clone(), true);
            let w1 = tape.leaf(lw.w1.clone(), true);
            let b1 = tape.leaf(lw.b1.clone(), true);
            let w_up = tape.leaf(lw.w_up.clone(), true);
            let b_up = tape.leaf(lw.b_up.clone(), true);
            let w2 = tape.leaf(lw.w2.clone(), true);
            let b2 = tape.leaf(lw.b2.clone(), true);
            param_leaves.extend([wn.clone(), w1.clone(), b1.clone(), w_up.clone(), b_up.clone(), w2.clone(), b2.clone()]);

            let norm = tape.rmsnorm(&cur, &wn, 1e-5).unwrap();
            let mm1 = tape.matmul(&norm, &w1, true).unwrap();
            let ba1 = tape.add_bias(&mm1, &b1, 1).unwrap();
            let gate = if i % 2 == 0 { tape.gelu(&ba1).unwrap() } else { tape.silu(&ba1).unwrap() };
            let mm_up = tape.matmul(&norm, &w_up, true).unwrap();
            let up = tape.add_bias(&mm_up, &b_up, 1).unwrap();
            let swi = tape.swiglu(&gate, &up).unwrap();
            let mm2 = tape.matmul(&swi, &w2, true).unwrap();
            let delta = tape.add_bias(&mm2, &b2, 1).unwrap();
            cur = tape.add(&cur, &delta).unwrap();
        }
        let (tape_loss, lid) = tape.mse_loss(&cur, &y_ref).unwrap();
        let tape_gs = tape.backward_from_loss(lid).unwrap();
        let tape_dx = tape_gs.get(&x_leaf).unwrap().to_f32_vec(ctx).unwrap();
        let tape_pgrads: Vec<Vec<f32>> = param_leaves
            .iter()
            .map(|l| tape_gs.get(l).unwrap().to_f32_vec(ctx).unwrap())
            .collect();

        // 2. Dynamic `GraphTracer` -> Static Standard Autodiff vs Checkpointed Autodiff
        let (fwd_graph, pred_id, target_id) = trace_deep_residual_ffn(&layers, rows, d);
        let grad_std = build_mse_backward_graph(&fwd_graph, pred_id, target_id, false).unwrap();
        let grad_ckpt = build_mse_backward_graph(&fwd_graph, pred_id, target_id, true).unwrap();
        assert_eq!(grad_std.rematerialized_nodes, 0);
        assert!(grad_ckpt.rematerialized_nodes >= n_layers * 8);

        let exec_std = GraphExecutor::compile(Arc::clone(ctx), grad_std.graph, true).unwrap();
        let exec_ckpt = GraphExecutor::compile(Arc::clone(ctx), grad_ckpt.graph, true).unwrap();

        let std_bytes = exec_std.memory_plan().planned_intermediate_bytes;
        let ckpt_bytes = exec_ckpt.memory_plan().planned_intermediate_bytes;
        let vram_saved_pct = (1.0 - (ckpt_bytes as f64 / std_bytes as f64)) * 100.0;
        assert!(
            ckpt_bytes < std_bytes / 2,
            "{label} expected >50% activation VRAM reduction from gradient checkpointing: std={std_bytes} ckpt={ckpt_bytes}"
        );

        exec_std.set_input_f32(0, &x_v).unwrap();
        exec_std.set_input_f32(1, &y_v).unwrap();
        exec_std.execute().unwrap();

        exec_ckpt.set_input_f32(0, &x_v).unwrap();
        exec_ckpt.set_input_f32(1, &y_v).unwrap();
        exec_ckpt.execute().unwrap();

        let std_loss = exec_std.read_output_f32(grad_std.loss_output_idx).unwrap()[0];
        let ckpt_loss = exec_ckpt.read_output_f32(grad_ckpt.loss_output_idx).unwrap()[0];
        assert!((tape_loss - std_loss).abs() < 1e-5, "{label} loss mismatch: tape={tape_loss} std={std_loss}");
        assert!((std_loss - ckpt_loss).abs() < 1e-6, "{label} ckpt loss mismatch: std={std_loss} ckpt={ckpt_loss}");

        // Compare ALL 56 parameter gradients + dX across Tape, Graph(Std), and Graph(Ckpt)!
        let mut max_tape_vs_std = 0.0f32;
        let mut max_std_vs_ckpt = 0.0f32;
        let mut ckpt_grads_out = Vec::with_capacity(grad_ckpt.param_grad_outputs.len());
        for (idx, (_, _, out_std)) in grad_std.param_grad_outputs.iter().enumerate() {
            let out_ckpt = grad_ckpt.param_grad_outputs[idx].2;
            let gs_v = exec_std.read_output_f32(*out_std).unwrap();
            let gc_v = exec_ckpt.read_output_f32(out_ckpt).unwrap();
            max_tape_vs_std = max_tape_vs_std.max(max_diff(&tape_pgrads[idx], &gs_v));
            max_std_vs_ckpt = max_std_vs_ckpt.max(max_diff(&gs_v, &gc_v));
            ckpt_grads_out.push(gc_v);
        }
        let dx_std = exec_std.read_output_f32(grad_std.input_grad_outputs[0].1).unwrap();
        let dx_ckpt = exec_ckpt.read_output_f32(grad_ckpt.input_grad_outputs[0].1).unwrap();
        let dx_tape_err = max_diff(&tape_dx, &dx_std);
        let dx_ckpt_err = max_diff(&dx_std, &dx_ckpt);

        println!(
            "[GraphAutodiff+Ckpt {label}] 8-layer ({} params) | Intermediate VRAM: Std={} KiB -> Ckpt={} KiB (-{vram_saved_pct:.1}%, remat_nodes={}) | Tape vs Graph={max_tape_vs_std:.2e} (dX={dx_tape_err:.2e}) | Std vs Ckpt={max_std_vs_ckpt:.2e} (dX={dx_ckpt_err:.2e})",
            grad_std.param_grad_outputs.len(),
            std_bytes / 1024,
            ckpt_bytes / 1024,
            grad_ckpt.rematerialized_nodes,
        );
        assert!(max_tape_vs_std < 1e-4 && dx_tape_err < 1e-4, "{label} Tape vs Graph grad mismatch");
        assert!(max_std_vs_ckpt < 1e-6 && dx_ckpt_err < 1e-6, "{label} Std vs Ckpt grad mismatch");
        (ckpt_loss, ckpt_grads_out)
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    let (c_loss, c_grads) = run_autodiff_verify(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        let (g_loss, g_grads) = run_autodiff_verify(&gpu, "RTX6000-Ada");
        let max_cg = c_grads
            .iter()
            .zip(g_grads.iter())
            .map(|(a, b)| max_diff(a, b))
            .fold(0.0f32, f32::max);
        println!(
            "[GraphAutodiff CPU vs RTX6000-Ada] loss_diff={:.2e} | max_param_grad_diff={max_cg:.2e}",
            (c_loss - g_loss).abs()
        );
        assert!((c_loss - g_loss).abs() < 1e-5 && max_cg < 1e-5);
        gpu.allocator().empty_cache();
    }
}

// ============================================================================
// 4. Live 30-Step Full Training Loop Captured in a Single `CUgraphExec`!
// ============================================================================

#[test]
fn test_live_30step_cuda_graph_checkpointed_training_convergence_rtx6000_ada() {
    let (n_layers, rows, d, h) = (6usize, 32usize, 32usize, 128usize);
    let x_v = synth(rows * d, 5001, 0.6);
    let y_v = synth(rows * d, 5002, 0.4);

    let run_train = |ctx: &Arc<ComputeContext>, use_cuda_graph: bool, label: &str| -> (f32, f32) {
        let layers = make_layer_weights(ctx, n_layers, d, h);
        let (fwd, pred_id, target_id) = trace_deep_residual_ffn(&layers, rows, d);
        let grad_res = build_mse_backward_graph(&fwd, pred_id, target_id, true).unwrap();
        let mut exec = GraphExecutor::compile(Arc::clone(ctx), grad_res.graph, true).unwrap();

        exec.set_input_f32(0, &x_v).unwrap();
        exec.set_input_f32(1, &y_v).unwrap();

        let mut opt = AdamW::new(
            Arc::clone(ctx),
            &exec.param_refs(),
            AdamWConfig {
                lr: 1e-2,
                weight_decay: 0.0,
                ..Default::default()
            },
        )
        .unwrap();

        if use_cuda_graph {
            exec.capture_cuda_graph().unwrap();
        } else {
            // Fair warmup (NVRTC compile & cuBLASLt LRU) before timing; pure functional, does not mutate weights.
            exec.execute().unwrap();
            ctx.synchronize().unwrap();
        }

        // Pre-clone output gradient handles (point directly to static GPU/CPU output buffers!).
        let grad_tensors: Vec<DenseTensor> = grad_res
            .param_grad_outputs
            .iter()
            .map(|&(_, _, out_idx)| exec.output_tensor(out_idx).unwrap())
            .collect();

        let (mut l0, mut lf) = (0.0f32, 0.0f32);
        let t_start = Instant::now();
        for step in 0..30 {
            if use_cuda_graph {
                exec.replay_cuda_graph().unwrap();
            } else {
                exec.execute().unwrap();
            }
            let loss = exec.read_output_f32(grad_res.loss_output_idx).unwrap()[0];
            if step == 0 {
                l0 = loss;
            }
            lf = loss;
            let grefs: Vec<&DenseTensor> = grad_tensors.iter().collect();
            let mut pmuts = exec.param_muts();
            opt.step(&mut pmuts, &grefs).unwrap();
        }
        ctx.synchronize().unwrap();
        let us_per_step = t_start.elapsed().as_secs_f64() * 1e6 / 30.0;
        println!(
            "[30-Step Checkpointed Training {label}] MSE: {l0:.5} -> {lf:.6} | {us_per_step:.1}us/step (kernels={}, cuda_graph_replays={})",
            exec.live_kernel_count(),
            exec.cuda_graph_replays()
        );
        assert!(lf < l0 * 0.05, "{label} training failed to converge: {l0} -> {lf}");
        (l0, lf)
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    let (c0, cf) = run_train(&cpu, false, "CPU Graph");

    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        let (ge0, gef) = run_train(&gpu, false, "RTX6000 Eager-Graph");
        let (gc0, gcf) = run_train(&gpu, true, "RTX6000 CUgraphExec");
        assert!((c0 - gc0).abs() < 1e-5 && (cf - gcf).abs() < 1e-4, "CPU vs CUDA Graph training diverged: cpu=({c0},{cf}) gpu=({gc0},{gcf})");
        assert!((ge0 - gc0).abs() < 1e-6 && (gef - gcf).abs() < 1e-5, "GPU Eager vs CUgraphExec training diverged");
        gpu.allocator().empty_cache();
    }
}

// ============================================================================
// 5. Priority 3C: Full 2-Layer Causal LLaMA LM (Embed+RoPE+SDPA+SwiGLU+CE+Ckpt+AdamW)
//    Captured & Trained Inside ONE SINGLE `CUgraphExec`!
// ============================================================================

#[test]
fn test_full_llm_transformer_fwd_bwd_ckpt_and_adamw_in_single_cugraphexec() {
    let (vocab, seq, d, n_heads, head_dim, ffn, n_layers) = (64usize, 16usize, 32usize, 4usize, 8usize, 64usize, 2usize);
    let token_ids: Vec<u32> = (0..seq).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
    let target_ids: Vec<u32> = (0..seq).map(|i| (((i + 1) * 7 + 3) % vocab) as u32).collect();

    let run_llm = |ctx: &Arc<ComputeContext>, use_cuda_graph: bool, label: &str| -> (f32, f32) {
        let mut t = GraphTracer::new();
        let ids_in = t.input(&[seq as i64], ScalarDType::U32).unwrap();
        let tgts_in = t.input(&[seq as i64], ScalarDType::U32).unwrap();

        let tok_emb = t.param("tok_emb", DenseTensor::from_f32_slice(ctx, &[vocab as i64, d as i64], &synth(vocab * d, 6001, 0.2)).unwrap()).unwrap();
        let mut block_params = Vec::new();
        for l in 0..n_layers {
            let s = (l as u64 + 1) * 1000;
            block_params.push((
                t.param(format!("l{l}.n1"), DenseTensor::from_f32_slice(ctx, &[d as i64], &vec![1.0; d]).unwrap()).unwrap(),
                t.param(format!("l{l}.wq"), DenseTensor::from_f32_slice(ctx, &[d as i64, d as i64], &synth(d * d, s + 1, 0.15)).unwrap()).unwrap(),
                t.param(format!("l{l}.wk"), DenseTensor::from_f32_slice(ctx, &[d as i64, d as i64], &synth(d * d, s + 2, 0.15)).unwrap()).unwrap(),
                t.param(format!("l{l}.wv"), DenseTensor::from_f32_slice(ctx, &[d as i64, d as i64], &synth(d * d, s + 3, 0.15)).unwrap()).unwrap(),
                t.param(format!("l{l}.wo"), DenseTensor::from_f32_slice(ctx, &[d as i64, d as i64], &synth(d * d, s + 4, 0.15)).unwrap()).unwrap(),
                t.param(format!("l{l}.n2"), DenseTensor::from_f32_slice(ctx, &[d as i64], &vec![1.0; d]).unwrap()).unwrap(),
                t.param(format!("l{l}.wg"), DenseTensor::from_f32_slice(ctx, &[ffn as i64, d as i64], &synth(ffn * d, s + 5, 0.15)).unwrap()).unwrap(),
                t.param(format!("l{l}.wu"), DenseTensor::from_f32_slice(ctx, &[ffn as i64, d as i64], &synth(ffn * d, s + 6, 0.15)).unwrap()).unwrap(),
                t.param(format!("l{l}.wd"), DenseTensor::from_f32_slice(ctx, &[d as i64, ffn as i64], &synth(d * ffn, s + 7, 0.15)).unwrap()).unwrap(),
            ));
        }
        let norm_f = t.param("norm_f", DenseTensor::from_f32_slice(ctx, &[d as i64], &vec![1.0; d]).unwrap()).unwrap();
        let lm_head = t.param("lm_head", DenseTensor::from_f32_slice(ctx, &[vocab as i64, d as i64], &synth(vocab * d, 6099, 0.15)).unwrap()).unwrap();

        let mut h = t.embedding(&tok_emb, &ids_in).unwrap();
        for (n1, wq, wk, wv, wo, n2, wg, wu, wd) in &block_params {
            let h_in = h.clone();
            h = t
                .checkpoint(|tr| {
                    let hn = tr.rmsnorm(&h_in, n1, 1e-5)?;
                    let q_lin = tr.matmul(&hn, wq, true)?;
                    let q = tr.rope(&q_lin, n_heads, head_dim, 10000.0)?;
                    let k_lin = tr.matmul(&hn, wk, true)?;
                    let k = tr.rope(&k_lin, n_heads, head_dim, 10000.0)?;
                    let v = tr.matmul(&hn, wv, true)?;
                    let attn = tr.causal_sdpa(&q, &k, &v, n_heads, head_dim)?;
                    let o_proj = tr.matmul(&attn, wo, true)?;
                    let h_mid = tr.add(&h_in, &o_proj)?;
                    let hn2 = tr.rmsnorm(&h_mid, n2, 1e-5)?;
                    let gate = tr.matmul(&hn2, wg, true)?;
                    let up = tr.matmul(&hn2, wu, true)?;
                    let act = tr.swiglu(&gate, &up)?;
                    let ffn_out = tr.matmul(&act, wd, true)?;
                    tr.add(&h_mid, &ffn_out)
                })
                .unwrap();
        }
        let h_final = t.rmsnorm(&h, &norm_f, 1e-5).unwrap();
        let logits = t.matmul(&h_final, &lm_head, true).unwrap();
        let logits_id = logits.id();
        let tgts_id = tgts_in.id();
        let fwd_graph = t.finish(&[&logits]).unwrap();

        let grad_res = build_ce_backward_graph(&fwd_graph, logits_id, tgts_id, true).unwrap();
        let mut exec = GraphExecutor::compile(Arc::clone(ctx), grad_res.graph, true).unwrap();
        exec.enable_in_graph_adamw(&grad_res.param_grad_outputs, 3e-2, 0.9, 0.999, 1e-8, 0.01).unwrap();
        exec.set_input_u32(0, &token_ids).unwrap();
        exec.set_input_u32(1, &target_ids).unwrap();

        if use_cuda_graph {
            exec.capture_cuda_graph().unwrap();
        }

        let (mut l0, mut lf) = (0.0f32, 0.0f32);
        let t0 = Instant::now();
        for step in 0..40 {
            if use_cuda_graph {
                // ONE single `cuGraphLaunch` runs: Embed + 2L Causal Transformer + Checkpointing + Backward + In-Graph AdamW!
                exec.replay_cuda_graph().unwrap();
            } else {
                exec.execute().unwrap();
            }
            let loss = exec.read_output_f32(grad_res.loss_output_idx).unwrap()[0];
            if step == 0 { l0 = loss; }
            lf = loss;
        }
        ctx.synchronize().unwrap();
        let us_step = t0.elapsed().as_secs_f64() * 1e6 / 40.0;
        println!(
            "[Priority 3C Full LLM + Ckpt + In-Graph AdamW {label}] CE: {l0:.4} -> {lf:.5} | {us_step:.1}us/step (kernels={}, replays={})",
            exec.live_kernel_count(),
            exec.cuda_graph_replays()
        );
        assert!(lf < 0.05 && l0 > 3.5, "{label} Full LLM in-graph training did not converge: {l0} -> {lf}");
        (l0, lf)
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    let (c0, cf) = run_llm(&cpu, false, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        let (g0, gf) = run_llm(&gpu, true, "RTX6000 Single-CUgraphExec");
        assert!((c0 - g0).abs() < 1e-4 && (cf - gf).abs() < 1e-3, "CPU vs Single-CUgraphExec LLM diverged: cpu=({c0},{cf}) gpu=({g0},{gf})");
        gpu.allocator().empty_cache();
    }
}
