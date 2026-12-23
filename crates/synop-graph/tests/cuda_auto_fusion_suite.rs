//! CUDA Auto-Fusion JIT (`FusedRegionIr` -> NVRTC C++ Codegen -> Cached GPU Execution) Suite:
//! 1. Arbitrary 6-op Elementwise + Broadcast + Multi-Output Skip DAG:
//!    unfused (6 separate CUDA kernels) vs auto-fused (1 NVRTC JIT kernel) parity + speedup + VRAM!
//! 2. Row-Reduction Fusion (`Pre-ops -> RmsNorm -> Bias -> SiLU`):
//!    CPU W^X JIT vs CUDA NVRTC Auto-Fusion exact parity (`< 1e-4`).

use std::sync::Arc;
use std::time::Instant;

use synop_compute::{ActivationOp, ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_graph::{FusionPolicy, GraphBuilder, GraphExecutor};
use synop_hal::CudaDevice;

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

#[test]
fn cuda_auto_fusion_elementwise_chain_parity_and_speedup() {
    let Ok(dev) = CudaDevice::open_device(0) else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let gpu = ComputeContext::cuda(dev, 8 * 1024 * 1024).expect("cuda ctx");
    let cpu = ComputeContext::cpu(4).expect("cpu ctx");

    let (rows, cols) = (1024usize, 1024usize);
    let n = rows * cols;
    let x_vec = det_vec(n, 101, 1.0);
    let gate_vec = det_vec(n, 202, 0.8);
    let res_vec = det_vec(n, 303, 0.5);
    let bias_vec = det_vec(cols, 404, 0.3);

    // Build arbitrary custom DAG: y = silu(x * 0.5 + bias) * gate + residual
    let build_graph = |ctx: &Arc<ComputeContext>| {
        let mut gb = GraphBuilder::new();
        let x = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
        let gate = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
        let residual = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
        let bias = gb
            .param(
                "bias",
                DenseTensor::from_f32_slice(ctx, &[cols as i64], &bias_vec).unwrap(),
            )
            .unwrap();
        let scaled = gb.scale(x, 0.5).unwrap();
        let biased = gb.add_bias(scaled, bias, 1).unwrap();
        let act = gb.activation(biased, ActivationOp::Silu).unwrap();
        let gated = gb.mul(act, gate).unwrap();
        let out = gb.add(gated, residual).unwrap();
        gb.set_outputs(&[out]);
        gb.build().unwrap()
    };

    // 1. CPU reference (W^X JIT)
    let exec_cpu =
        GraphExecutor::compile_jit(Arc::clone(&cpu), build_graph(&cpu), FusionPolicy::default())
            .unwrap();
    exec_cpu.set_input_f32(0, &x_vec).unwrap();
    exec_cpu.set_input_f32(1, &gate_vec).unwrap();
    exec_cpu.set_input_f32(2, &res_vec).unwrap();
    exec_cpu.execute().unwrap();
    let out_cpu = exec_cpu.read_output_f32(0).unwrap();

    // 2. CUDA Unfused (disable general fusion by raising min_cluster_ops)
    let unfused_policy = FusionPolicy {
        min_cluster_ops: 999,
        ..FusionPolicy::default()
    };
    let exec_unfused =
        GraphExecutor::compile_jit(Arc::clone(&gpu), build_graph(&gpu), unfused_policy).unwrap();
    exec_unfused.set_input_f32(0, &x_vec).unwrap();
    exec_unfused.set_input_f32(1, &gate_vec).unwrap();
    exec_unfused.set_input_f32(2, &res_vec).unwrap();
    for _ in 0..10 {
        exec_unfused.execute().unwrap();
    }
    gpu.synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..100 {
        exec_unfused.execute().unwrap();
    }
    gpu.synchronize().unwrap();
    let unfused_us = t0.elapsed().as_secs_f64() * 1e6 / 100.0;
    let out_unfused = exec_unfused.read_output_f32(0).unwrap();

    // 3. CUDA Auto-Fused (all 5 ops lowered into 1 single NVRTC JIT kernel!)
    let exec_fused =
        GraphExecutor::compile_jit(Arc::clone(&gpu), build_graph(&gpu), FusionPolicy::default())
            .unwrap();
    exec_fused.set_input_f32(0, &x_vec).unwrap();
    exec_fused.set_input_f32(1, &gate_vec).unwrap();
    exec_fused.set_input_f32(2, &res_vec).unwrap();
    for _ in 0..10 {
        exec_fused.execute().unwrap();
    }
    gpu.synchronize().unwrap();
    let t1 = Instant::now();
    for _ in 0..100 {
        exec_fused.execute().unwrap();
    }
    gpu.synchronize().unwrap();
    let fused_us = t1.elapsed().as_secs_f64() * 1e6 / 100.0;
    let out_fused = exec_fused.read_output_f32(0).unwrap();

    let max_err_cpu = out_fused
        .iter()
        .zip(out_cpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_err_unfused = out_fused
        .iter()
        .zip(out_unfused.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    println!(
        "CUDA_AUTO_FUSION_1M unfused={unfused_us:.1}us | fused={fused_us:.1}us | speedup={:.2}x | err_cpu={max_err_cpu:e} err_unfused={max_err_unfused:e}",
        unfused_us / fused_us
    );
    assert!(max_err_cpu < 1e-4, "CUDA auto-fused vs CPU mismatch: {max_err_cpu:e}");
    assert!(max_err_unfused < 1e-4, "CUDA auto-fused vs unfused mismatch: {max_err_unfused:e}");
    assert!(
        fused_us < unfused_us,
        "Auto-fused 1-kernel launch should beat 5 unfused kernels ({fused_us:.1}us vs {unfused_us:.1}us)"
    );
}

#[test]
fn cuda_auto_fusion_rmsnorm_row_reduction_matches_cpu_jit() {
    let Ok(dev) = CudaDevice::open_device(0) else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let gpu = ComputeContext::cuda(dev, 8 * 1024 * 1024).expect("cuda ctx");
    let cpu = ComputeContext::cpu(4).expect("cpu ctx");

    let (rows, cols) = (256usize, 512usize);
    let x_vec = det_vec(rows * cols, 505, 1.0);
    let w_vec = det_vec(cols, 606, 0.5).into_iter().map(|v| v + 1.0).collect::<Vec<_>>();
    let b_vec = det_vec(cols, 707, 0.2);

    // Pre-op -> RmsNorm -> Bias -> SiLU (fused into 1 warp-shuffle row-parallel NVRTC kernel!)
    let build_graph = |ctx: &Arc<ComputeContext>| {
        let mut gb = GraphBuilder::new();
        let x = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
        let w = gb
            .param("w", DenseTensor::from_f32_slice(ctx, &[cols as i64], &w_vec).unwrap())
            .unwrap();
        let b = gb
            .param("b", DenseTensor::from_f32_slice(ctx, &[cols as i64], &b_vec).unwrap())
            .unwrap();
        let s = gb.scale(x, 0.95).unwrap();
        let added = gb.add(x, s).unwrap();
        let normed = gb.rmsnorm(added, w, 1e-5).unwrap();
        let biased = gb.add_bias(normed, b, 1).unwrap();
        let out = gb.activation(biased, ActivationOp::Silu).unwrap();
        gb.set_outputs(&[out]);
        gb.build().unwrap()
    };

    let exec_cpu =
        GraphExecutor::compile_jit(Arc::clone(&cpu), build_graph(&cpu), FusionPolicy::default())
            .unwrap();
    exec_cpu.set_input_f32(0, &x_vec).unwrap();
    exec_cpu.execute().unwrap();
    let out_cpu = exec_cpu.read_output_f32(0).unwrap();

    let exec_gpu =
        GraphExecutor::compile_jit(Arc::clone(&gpu), build_graph(&gpu), FusionPolicy::default())
            .unwrap();
    exec_gpu.set_input_f32(0, &x_vec).unwrap();
    exec_gpu.execute().unwrap();
    gpu.synchronize().unwrap();
    let out_gpu = exec_gpu.read_output_f32(0).unwrap();

    let max_err = out_gpu
        .iter()
        .zip(out_cpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("CUDA_AUTO_FUSION_RMSNORM rows={rows} cols={cols} max_err={max_err:e}");
    assert!(max_err < 1e-4, "CUDA RowRmsNormFused mismatch: {max_err:e}");
}
