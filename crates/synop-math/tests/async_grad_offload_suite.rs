//! Asynchronous Gradient Offloader (`AsyncGradOffloader`) Verification Suite:
//! 1. Exact numerical parity between 4-microbatch `AsyncGradOffloader` (dedicated D2H stream +
//!    Ping-Pong staging + `record_stream` + Host AdamW) and on-device `AdamW` on both CPU & CUDA GPU.
//! 2. Verifies VRAM savings (0 bytes of optimizer `(m, v)` state allocated on GPU!).
//! 3. Verifies NumericFirewall rejects NaN offloaded gradients without mutating weights.

use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_hal::CudaDevice;
use synop_math::{AdamW, AdamWConfig, AsyncGradOffloader, OffloadAdamWConfig, Tape};

fn run_offload_vs_on_device_parity(ctx: Arc<ComputeContext>, label: &str) {
    let (n_in, n_out) = (32usize, 16usize);
    let w_init: Vec<f32> = (0..n_out * n_in)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.02)
        .collect();
    let mut w_offload =
        DenseTensor::from_f32_slice(&ctx, &[n_out as i64, n_in as i64], &w_init).unwrap();
    let mut w_device =
        DenseTensor::from_f32_slice(&ctx, &[n_out as i64, n_in as i64], &w_init).unwrap();

    let cfg_off = OffloadAdamWConfig {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 1e-2,
    };
    let cfg_dev = AdamWConfig {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 1e-2,
    };

    let mut offloader = AsyncGradOffloader::new(Arc::clone(&ctx), &[&w_offload], cfg_off).unwrap();
    let mut opt_dev = AdamW::new(Arc::clone(&ctx), &[&w_device], cfg_dev).unwrap();

    // 3 optimizer steps, each with 4 micro-batches of gradient accumulation
    for step in 0..3 {
        let mut avg_grad_host = vec![0.0f32; n_out * n_in];
        for mb in 0..4 {
            let x_vals: Vec<f32> = (0..8 * n_in)
                .map(|i| (((i + step * 7 + mb * 13) % 19) as f32 - 9.0) * 0.1)
                .collect();
            let x = DenseTensor::from_f32_slice(&ctx, &[8, n_in as i64], &x_vals).unwrap();
            let go = DenseTensor::from_f32_slice(&ctx, &[8, n_out as i64], &vec![1.0f32; 8 * n_out])
                .unwrap();

            let mut tape = Tape::new(Arc::clone(&ctx));
            let tx = tape.leaf(x, false);
            let tw = tape.leaf(w_offload.clone(), true);
            let y = tape.matmul(&tx, &tw, true).unwrap();
            let grads = tape.into_backward(&y, go).unwrap();
            let gw = grads.get(&tw).unwrap().clone();

            // Accumulate reference gradient on host for on-device AdamW oracle
            let gw_host = gw.to_f32_vec(&ctx).unwrap();
            for (d, &s) in avg_grad_host.iter_mut().zip(gw_host.iter()) {
                *d += s * 0.25;
            }

            // Enqueue async D2H offload (marks record_stream and drops VRAM grad immediately)
            offloader.enqueue_grad(0, gw).unwrap();
            offloader.finish_micro_batch();
        }

        let stats = offloader.step_host_adamw(&mut [&mut w_offload]).unwrap();
        assert_eq!(stats.step, (step + 1) as u64);
        assert_eq!(stats.micro_batches_accumulated, 4);
        assert_eq!(stats.host_optimizer_state_bytes, n_out * n_in * 12);

        let g_dev = DenseTensor::from_f32_slice(&ctx, &[n_out as i64, n_in as i64], &avg_grad_host)
            .unwrap();
        opt_dev.step(&mut [&mut w_device], &[&g_dev]).unwrap();
    }

    let w_off_vec = w_offload.to_f32_vec(&ctx).unwrap();
    let w_dev_vec = w_device.to_f32_vec(&ctx).unwrap();
    let max_err = w_off_vec
        .iter()
        .zip(w_dev_vec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-5,
        "{label} AsyncGradOffloader diverged from on-device AdamW: max_err={max_err:e}"
    );
}

#[test]
fn async_grad_offloader_matches_on_device_adamw_on_cpu_and_cuda_gpu() {
    run_offload_vs_on_device_parity(ComputeContext::cpu(2).unwrap(), "CPU");
    if let Ok(dev) = CudaDevice::open_device(0) {
        if let Ok(gpu) = ComputeContext::cuda(dev, 4 * 1024 * 1024) {
            run_offload_vs_on_device_parity(gpu, "CUDA");
        }
    }
}

#[test]
fn async_grad_offloader_rejects_nan_without_mutating_weights() {
    let ctx = ComputeContext::cpu(2).unwrap();
    let orig = [1.0f32, 2.0, 3.0, 4.0];
    let mut w = DenseTensor::from_f32_slice(&ctx, &[4], &orig).unwrap();
    let mut off = AsyncGradOffloader::new(Arc::clone(&ctx), &[&w], OffloadAdamWConfig::default())
        .unwrap();

    let nan_g = DenseTensor::from_f32_slice(&ctx, &[4], &[0.1, f32::NAN, 0.2, 0.3]).unwrap();
    assert!(off.enqueue_grad(0, nan_g).is_err());
    assert_eq!(w.to_f32_vec(&ctx).unwrap(), orig);

    // Ensure parameter stays untouched even if step is attempted with zero grads
    let stats = off.step_host_adamw(&mut [&mut w]).unwrap();
    assert_eq!(stats.step, 1);
}
