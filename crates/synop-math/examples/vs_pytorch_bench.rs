//! Baseline CPU benchmark (4 threads, --release) comparing SynOP `synop-math` against PyTorch 2.10
//! on 4 workloads:
//!   1. Small MLP forward + backward ([32, 64] -> Linear(64, 128) -> ReLU -> Linear(128, 32) -> CE)
//!   2. Attention einsum contraction + VJP ("bhid,bhjd->bhij", [2, 4, 32, 32])
//!   3. 16-branch fan-out residual sum + backward (stresses `GradStore::accumulate`)
//!   4. RK4 ODE integration 20 steps (dy/dt = -y, [64])

use std::sync::Arc;
use std::time::Instant;

use synop_compute::{ActivationOp, ComputeContext, DenseTensor};
use synop_hal::CudaDevice;
use synop_math::{AnalysisEngine, Tape};

fn bench_us<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)
}

fn main() {
    let use_cuda = std::env::var("SYNOP_BENCH_CUDA").as_deref() == Ok("1");
    let ctx = if use_cuda {
        let dev = CudaDevice::open_device(0).expect("cuda device 0");
        ComputeContext::cuda(dev, 8 * 1024 * 1024).expect("ComputeContext::cuda")
    } else {
        ComputeContext::cpu(4).expect("cpu(4)")
    };

    let (b_mlp, d_in, d_hid, d_out) = if use_cuda { (128, 256, 512, 128) } else { (32, 64, 128, 32) };
    let (eb, eh, es, ed) = if use_cuda { (4, 8, 64, 64) } else { (2, 4, 32, 32) };
    let (fb, fd) = if use_cuda { (128, 256) } else { (64, 128) };

    // 1. MLP forward + backward
    let x_data: Vec<f32> = (0..(b_mlp * d_in)).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let w1_data: Vec<f32> = (0..(d_hid * d_in)).map(|i| ((i % 31) as f32 - 15.0) * 0.02).collect();
    let w2_data: Vec<f32> = (0..(d_out * d_hid)).map(|i| ((i % 37) as f32 - 18.0) * 0.02).collect();
    let y_data: Vec<u32> = (0..b_mlp).map(|i| (i % d_out) as u32).collect();

    let x = DenseTensor::from_f32_slice(&ctx, &[b_mlp as i64, d_in as i64], &x_data).unwrap();
    let w1 = DenseTensor::from_f32_slice(&ctx, &[d_hid as i64, d_in as i64], &w1_data).unwrap();
    let w2 = DenseTensor::from_f32_slice(&ctx, &[d_out as i64, d_hid as i64], &w2_data).unwrap();
    let targets = DenseTensor::from_u32_slice(&ctx, &[b_mlp as i64], &y_data).unwrap();

    let mut bench_with_mem = |warmup: usize, iters: usize, f: &mut dyn FnMut()| -> (f64, f64, f64) {
        ctx.allocator().empty_cache();
        ctx.allocator().reset_peak_stats();
        let us = bench_us(warmup, iters, || f());
        let peak_live_mib = ctx.allocator().peak_live_bytes() as f64 / (1024.0 * 1024.0);
        let peak_res_mib = ctx.allocator().peak_reserved_bytes() as f64 / (1024.0 * 1024.0);
        (us, peak_live_mib, peak_res_mib)
    };

    let (mlp_us, mlp_live, mlp_res) = bench_with_mem(20, 200, &mut || {
        let mut tape = Tape::new(Arc::clone(&ctx));
        let tx = tape.leaf(x.clone(), false);
        let tw1 = tape.leaf(w1.clone(), true);
        let tw2 = tape.leaf(w2.clone(), true);
        let h = tape.matmul(&tx, &tw1, true).unwrap();
        let h = tape.activation(&h, ActivationOp::Relu).unwrap();
        let logits = tape.matmul(&h, &tw2, true).unwrap();
        let (_loss, loss_id) = tape.cross_entropy_loss(&logits, &targets).unwrap();
        let grads = tape.into_backward_from_loss(loss_id).unwrap();
        if use_cuda {
            ctx.synchronize().unwrap();
        }
        std::hint::black_box(grads.get(&tw1).is_some());
    });

    // 2. Attention einsum contraction + VJP: "bhid,bhjd->bhij"
    let q_data: Vec<f32> = (0..(eb * eh * es * ed)).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
    let k_data: Vec<f32> = (0..(eb * eh * es * ed)).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let q = DenseTensor::from_f32_slice(&ctx, &[eb as i64, eh as i64, es as i64, ed as i64], &q_data).unwrap();
    let k = DenseTensor::from_f32_slice(&ctx, &[eb as i64, eh as i64, es as i64, ed as i64], &k_data).unwrap();
    let go_attn = DenseTensor::from_f32_slice(
        &ctx,
        &[eb as i64, eh as i64, es as i64, es as i64],
        &vec![1.0f32; eb * eh * es * es],
    )
    .unwrap();

    let (einsum_us, einsum_live, einsum_res) = bench_with_mem(10, 100, &mut || {
        let mut tape = Tape::new(Arc::clone(&ctx));
        let tq = tape.leaf(q.clone(), true);
        let tk = tape.leaf(k.clone(), true);
        let out = tape.einsum("bhid,bhjd->bhij", &[&tq, &tk]).unwrap();
        let grads = tape.into_backward(&out, go_attn.clone()).unwrap();
        if use_cuda {
            ctx.synchronize().unwrap();
        }
        std::hint::black_box(grads.get(&tq).is_some());
    });

    // 3. 16-branch fan-out residual sum + backward (stresses GradStore::accumulate)
    let f_data: Vec<f32> = (0..(fb * fd)).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let f_in = DenseTensor::from_f32_slice(&ctx, &[fb as i64, fd as i64], &f_data).unwrap();
    let go_fan = DenseTensor::from_f32_slice(&ctx, &[fb as i64, fd as i64], &vec![1.0f32; fb * fd]).unwrap();

    let (fanout_us, fanout_live, fanout_res) = bench_with_mem(20, 200, &mut || {
        let mut tape = Tape::new(Arc::clone(&ctx));
        let root = tape.leaf(f_in.clone(), true);
        let mut acc = tape.scale(&root, 1.01).unwrap();
        for k in 1..16 {
            let branch = tape.scale(&root, 1.0 + 0.01 * (k as f32)).unwrap();
            acc = tape.add(&acc, &branch).unwrap();
        }
        let grads = tape.into_backward(&acc, go_fan.clone()).unwrap();
        if use_cuda {
            ctx.synchronize().unwrap();
        }
        std::hint::black_box(grads.get(&root).is_some());
    });

    // 4. RK4 ODE integration 20 steps: dy/dt = -y, [64] (CPU/CUDA)
    let eng = AnalysisEngine::new(Arc::clone(&ctx));
    let y0 = DenseTensor::from_f32_slice(&ctx, &[64], &vec![1.0f32; 64]).unwrap();

    let (ode_us, ode_live, ode_res) = bench_with_mem(20, 200, &mut || {
        let y1 = eng
            .ode_solve_rk4(
                |_t, s| synop_compute::scale_f32(&ctx, s, -1.0),
                &y0,
                0.0,
                1.0,
                20,
            )
            .unwrap();
        if use_cuda {
            ctx.synchronize().unwrap();
        }
        std::hint::black_box(y1.numel());
    });

    // 5. Large 2048x2048 GEMM fwd+bwd (CUDA only)
    let (gemm2048_us, gemm_live, gemm_res) = if use_cuda {
        let n = 2048usize;
        let a_d: Vec<f32> = (0..(n * n)).map(|i| ((i % 23) as f32 - 11.0) * 0.01).collect();
        let b_d: Vec<f32> = (0..(n * n)).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();
        let a = DenseTensor::from_f32_slice(&ctx, &[n as i64, n as i64], &a_d).unwrap();
        let b = DenseTensor::from_f32_slice(&ctx, &[n as i64, n as i64], &b_d).unwrap();
        let go = DenseTensor::from_f32_slice(&ctx, &[n as i64, n as i64], &vec![1.0f32; n * n]).unwrap();
        bench_with_mem(10, 50, &mut || {
            let mut tape = Tape::new(Arc::clone(&ctx));
            let ta = tape.leaf(a.clone(), true);
            let tb = tape.leaf(b.clone(), true);
            let out = tape.matmul(&ta, &tb, false).unwrap();
            let grads = tape.into_backward(&out, go.clone()).unwrap();
            ctx.synchronize().unwrap();
            std::hint::black_box(grads.get(&ta).is_some());
        })
    } else {
        (0.0, 0.0, 0.0)
    };

    let tag = if use_cuda { "SYNOP_CUDA_BENCH" } else { "SYNOP_CPU_BENCH" };
    println!("{tag} mlp_us={mlp_us:.1} einsum_us={einsum_us:.1} fanout16_us={fanout_us:.1} ode_rk4_us={ode_us:.1} gemm2048_us={gemm2048_us:.1}");
    let mtag = if use_cuda { "SYNOP_CUDA_MEM" } else { "SYNOP_CPU_MEM" };
    println!("{mtag} mlp={mlp_live:.2}/{mlp_res:.2}MiB einsum={einsum_live:.2}/{einsum_res:.2}MiB fanout16={fanout_live:.2}/{fanout_res:.2}MiB ode_rk4={ode_live:.2}/{ode_res:.2}MiB gemm2048={gemm_live:.2}/{gemm_res:.2}MiB");
}
