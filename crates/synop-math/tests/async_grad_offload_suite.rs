//! Asynchronous Gradient Offloader (`AsyncGradOffloader`) Multi-Optimizer & VRAM Comparison Suite:
//! 1. Verifies ALL 7 host-offloaded optimizers (`Sgd`, `Adam`, `AdamW`, `Lion`, `Rmsprop`,
//!    `Adagrad`, `Muon`) with real page-locked (`cuMemHostAlloc`) Ping-Pong D2H staging on CPU & CUDA!
//! 2. Compares on-device `AdamW` vs `AsyncGradOffloader` peak VRAM on CUDA GPU, proving massive
//!    VRAM savings (0 optimizer state bytes in VRAM) and exact `< 1e-5` numerical parity.
//! 3. Verifies NumericFirewall rejects NaN offloaded gradients without mutating weights.

use std::sync::Arc;
use std::time::Instant;

use synop_compute::{ComputeContext, DenseTensor};
use synop_hal::CudaDevice;
use synop_math::{
    AdamW, AdamWConfig, AsyncGradOffloader, Lion, LionConfig, OffloadAdamWConfig,
    OffloadOptimizerKind, Optimizer, Sam, SamConfig, Sgd, SgdConfig, Tape,
};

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

            let gw_host = gw.to_f32_vec(&ctx).unwrap();
            for (d, &s) in avg_grad_host.iter_mut().zip(gw_host.iter()) {
                *d += s * 0.25;
            }

            offloader.enqueue_grad(0, gw).unwrap();
            offloader.finish_micro_batch();
        }

        let stats = offloader.step_host(&mut [&mut w_offload]).unwrap();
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
        "{label} AsyncGradOffloader(AdamW) diverged from on-device AdamW: max_err={max_err:e}"
    );
}

#[test]
fn async_grad_offloader_all_7_optimizers_cpu_and_cuda_parity() {
    let run_all = |ctx: Arc<ComputeContext>, label: &str| {
        let shape = [16i64, 16i64];
        let n = 256usize;
        let w0: Vec<f32> = (0..n).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
        let g0: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();

        // 1. Lion exact parity vs on-device Lion + verify 33% less host state than AdamW!
        let mut w_lion_off = DenseTensor::from_f32_slice(&ctx, &shape, &w0).unwrap();
        let mut w_lion_dev = DenseTensor::from_f32_slice(&ctx, &shape, &w0).unwrap();
        let mut off_lion = AsyncGradOffloader::with_optimizer(
            Arc::clone(&ctx),
            &[&w_lion_off],
            OffloadOptimizerKind::Lion {
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.99,
                weight_decay: 0.01,
            },
        )
        .unwrap();
        assert_eq!(off_lion.host_optimizer_state_bytes(), n * 8); // 8B/param vs 12B/param for AdamW!
        let mut dev_lion = Lion::new(
            Arc::clone(&ctx),
            &[&w_lion_dev],
            LionConfig {
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.99,
                weight_decay: 0.01,
            },
        )
        .unwrap();
        for _ in 0..3 {
            let g = DenseTensor::from_f32_slice(&ctx, &shape, &g0).unwrap();
            off_lion.enqueue_grad(0, g.clone()).unwrap();
            off_lion.finish_micro_batch();
            off_lion.step_host(&mut [&mut w_lion_off]).unwrap();
            dev_lion.step(&mut [&mut w_lion_dev], &[&g]).unwrap();
        }
        let err_lion = w_lion_off
            .to_f32_vec(&ctx)
            .unwrap()
            .iter()
            .zip(w_lion_dev.to_f32_vec(&ctx).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_lion < 1e-5, "{label} Lion offload parity err={err_lion:e}");

        // 2. SGD exact parity vs on-device SGD
        let mut w_sgd_off = DenseTensor::from_f32_slice(&ctx, &shape, &w0).unwrap();
        let mut w_sgd_dev = DenseTensor::from_f32_slice(&ctx, &shape, &w0).unwrap();
        let mut off_sgd = AsyncGradOffloader::with_optimizer(
            Arc::clone(&ctx),
            &[&w_sgd_off],
            OffloadOptimizerKind::Sgd {
                lr: 1e-2,
                momentum: 0.9,
                weight_decay: 1e-3,
            },
        )
        .unwrap();
        let mut dev_sgd = Sgd::new(
            Arc::clone(&ctx),
            &[&w_sgd_dev],
            SgdConfig {
                lr: 1e-2,
                momentum: 0.9,
                weight_decay: 1e-3,
                nesterov: false,
            },
        )
        .unwrap();
        for _ in 0..3 {
            let g = DenseTensor::from_f32_slice(&ctx, &shape, &g0).unwrap();
            off_sgd.enqueue_grad(0, g.clone()).unwrap();
            off_sgd.finish_micro_batch();
            off_sgd.step_host(&mut [&mut w_sgd_off]).unwrap();
            dev_sgd.step(&mut [&mut w_sgd_dev], &[&g]).unwrap();
        }
        let err_sgd = w_sgd_off
            .to_f32_vec(&ctx)
            .unwrap()
            .iter()
            .zip(w_sgd_dev.to_f32_vec(&ctx).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_sgd < 1e-5, "{label} SGD offload parity err={err_sgd:e}");

        // 3. Remaining families (Adam, Rmsprop, Adagrad, Muon): finite descent & weight update
        for kind in [
            OffloadOptimizerKind::Adam {
                lr: 1e-2,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 1e-3,
            },
            OffloadOptimizerKind::Rmsprop {
                lr: 1e-2,
                alpha: 0.99,
                eps: 1e-8,
                momentum: 0.5,
                weight_decay: 1e-3,
            },
            OffloadOptimizerKind::Adagrad {
                lr: 1e-2,
                eps: 1e-8,
                weight_decay: 1e-3,
            },
            OffloadOptimizerKind::Muon {
                lr: 1e-2,
                momentum: 0.95,
                weight_decay: 1e-2,
                ns_steps: 5,
            },
        ] {
            let mut w = DenseTensor::from_f32_slice(&ctx, &shape, &w0).unwrap();
            let mut off =
                AsyncGradOffloader::with_optimizer(Arc::clone(&ctx), &[&w], kind).unwrap();
            let g = DenseTensor::from_f32_slice(&ctx, &shape, &g0).unwrap();
            off.enqueue_grad(0, g).unwrap();
            off.finish_micro_batch();
            let stats = off.step_host(&mut [&mut w]).unwrap();
            assert_eq!(stats.step, 1);
            let updated = w.to_f32_vec(&ctx).unwrap();
            assert!(updated.iter().all(|v| v.is_finite()), "{label} {} non-finite", kind.name());
            let delta: f32 = updated
                .iter()
                .zip(w0.iter())
                .map(|(a, b)| (a - b).abs())
                .sum();
            assert!(delta > 1e-3, "{label} {} did not update weights", kind.name());
        }
    };

    run_offload_vs_on_device_parity(ComputeContext::cpu(2).unwrap(), "CPU");
    run_all(ComputeContext::cpu(2).unwrap(), "CPU");
    if let Ok(dev) = CudaDevice::open_device(0) {
        if let Ok(gpu) = ComputeContext::cuda(dev, 4 * 1024 * 1024) {
            run_offload_vs_on_device_parity(Arc::clone(&gpu), "CUDA");
            run_all(gpu, "CUDA");
        }
    }
}

#[test]
fn cuda_vram_comparison_on_device_adamw_vs_pinned_offload() {
    let Ok(dev) = CudaDevice::open_device(0) else {
        eprintln!("[skip] CUDA GPU unavailable on this host");
        return;
    };
    let gpu = ComputeContext::cuda(dev, 4 * 1024 * 1024).expect("cuda ctx");
    // 4 layers of 1024x1024 FP32 weights = 16 MiB weights (on-device AdamW adds +32 MiB m,v = 48 MiB!)
    let n = 1024usize;
    let w_data: Vec<f32> = (0..n * n).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();
    let g_data: Vec<f32> = (0..n * n).map(|i| ((i % 13) as f32 - 6.0) * 0.005).collect();

    // A. On-Device AdamW VRAM
    gpu.allocator().empty_cache();
    gpu.allocator().reset_peak_stats();
    let t_dev = Instant::now();
    let dev_peak_mib = {
        let mut ws: Vec<DenseTensor> = (0..4)
            .map(|_| DenseTensor::from_f32_slice(&gpu, &[n as i64, n as i64], &w_data).unwrap())
            .collect();
        let wrefs: Vec<&DenseTensor> = ws.iter().collect();
        let mut opt = AdamW::new(Arc::clone(&gpu), &wrefs, AdamWConfig::default()).unwrap();
        let gs: Vec<DenseTensor> = (0..4)
            .map(|_| DenseTensor::from_f32_slice(&gpu, &[n as i64, n as i64], &g_data).unwrap())
            .collect();
        let grefs: Vec<&DenseTensor> = gs.iter().collect();
        let mut wmuts: Vec<&mut DenseTensor> = ws.iter_mut().collect();
        opt.step(&mut wmuts, &grefs).unwrap();
        gpu.synchronize().unwrap();
        gpu.allocator().peak_live_bytes() as f64 / (1024.0 * 1024.0)
    };
    let dev_ms = t_dev.elapsed().as_secs_f64() * 1e3;

    // B. Pinned AsyncGradOffloader (AdamW) VRAM
    gpu.allocator().empty_cache();
    gpu.allocator().reset_peak_stats();
    let t_off = Instant::now();
    let (off_peak_mib, pinned_mib, host_state_mib) = {
        let mut ws: Vec<DenseTensor> = (0..4)
            .map(|_| DenseTensor::from_f32_slice(&gpu, &[n as i64, n as i64], &w_data).unwrap())
            .collect();
        let wrefs: Vec<&DenseTensor> = ws.iter().collect();
        let mut off =
            AsyncGradOffloader::new(Arc::clone(&gpu), &wrefs, OffloadAdamWConfig::default())
                .unwrap();
        for idx in 0..4 {
            let g = DenseTensor::from_f32_slice(&gpu, &[n as i64, n as i64], &g_data).unwrap();
            off.enqueue_grad(idx, g).unwrap();
        }
        off.finish_micro_batch();
        let mut wmuts: Vec<&mut DenseTensor> = ws.iter_mut().collect();
        let stats = off.step_host(&mut wmuts).unwrap();
        gpu.synchronize().unwrap();
        (
            gpu.allocator().peak_live_bytes() as f64 / (1024.0 * 1024.0),
            stats.pinned_staging_bytes as f64 / (1024.0 * 1024.0),
            stats.host_optimizer_state_bytes as f64 / (1024.0 * 1024.0),
        )
    };
    let off_ms = t_off.elapsed().as_secs_f64() * 1e3;

    println!(
        "CUDA_OFFLOAD_COMPARE on_device_peak={dev_peak_mib:.2}MiB ({dev_ms:.2}ms) | pinned_offload_peak={off_peak_mib:.2}MiB ({off_ms:.2}ms) | vram_saved={:.2}MiB (-{:.1}%) | pinned_staging={pinned_mib:.2}MiB host_state={host_state_mib:.2}MiB",
        dev_peak_mib - off_peak_mib,
        (1.0 - off_peak_mib / dev_peak_mib) * 100.0
    );
    assert!(
        off_peak_mib < dev_peak_mib * 0.65,
        "Pinned offload should cut peak VRAM by >35% (on_device={dev_peak_mib:.2}MiB, offload={off_peak_mib:.2}MiB)"
    );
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

    let stats = off.step_host(&mut [&mut w]).unwrap();
    assert_eq!(stats.step, 1);
}

#[test]
fn sam_and_asam_perturb_restore_and_converge_on_cpu_and_cuda_gpu() {
    let run_sam = |ctx: Arc<ComputeContext>, adaptive: bool, label: &str| {
        // Minimize f(w) = 0.5 * sum((w - target)^2) using SAM/ASAM + AdamW
        let w_init = [2.0f32, -1.5, 1.0, -0.5];
        let target = [0.2f32, 0.4, -0.3, 0.1];
        let mut w = DenseTensor::from_f32_slice(&ctx, &[4], &w_init).unwrap();
        let t_tensor = DenseTensor::from_f32_slice(&ctx, &[4], &target).unwrap();

        let mut sam = Sam::new(
            Arc::clone(&ctx),
            1,
            SamConfig {
                rho: 0.05,
                adaptive,
                eps: 1e-12,
            },
        )
        .unwrap();
        let mut base = AdamW::new(
            Arc::clone(&ctx),
            &[&w],
            AdamWConfig {
                lr: 0.1,
                weight_decay: 0.0,
                ..Default::default()
            },
        )
        .unwrap();

        // 1. Verify first_step -> restore returns exact original weights
        let g_probe = synop_compute::sub(&ctx, &w, &t_tensor).unwrap();
        let norm = sam.first_step(&mut [&mut w], &[&g_probe]).unwrap();
        assert!(norm > 0.0 && sam.is_perturbed());
        sam.restore(&mut [&mut w]).unwrap();
        assert!(!sam.is_perturbed());
        let restored = w.to_f32_vec(&ctx).unwrap();
        for (a, b) in restored.iter().zip(w_init.iter()) {
            assert!((a - b).abs() < 1e-5, "{label} restore drift: {a} vs {b}");
        }

        // 2. Run 25 full two-step SAM/ASAM updates and verify sharp convergence
        let init_loss: f32 = w_init
            .iter()
            .zip(target.iter())
            .map(|(a, b)| 0.5 * (a - b) * (a - b))
            .sum();
        for _ in 0..25 {
            let g1 = synop_compute::sub(&ctx, &w, &t_tensor).unwrap();
            sam.first_step(&mut [&mut w], &[&g1]).unwrap();
            let g_adv = synop_compute::sub(&ctx, &w, &t_tensor).unwrap();
            sam.second_step(&mut [&mut w], &[&g_adv], &mut base).unwrap();
        }
        let final_w = w.to_f32_vec(&ctx).unwrap();
        let final_loss: f32 = final_w
            .iter()
            .zip(target.iter())
            .map(|(a, b)| 0.5 * (a - b) * (a - b))
            .sum();
        assert!(
            final_loss < init_loss * 0.05,
            "{label} (adaptive={adaptive}) failed to converge: {init_loss} -> {final_loss}"
        );

        // 3. NaN in adv_grads must restore weights cleanly and return Err
        let snap = w.to_f32_vec(&ctx).unwrap();
        let g1 = synop_compute::sub(&ctx, &w, &t_tensor).unwrap();
        sam.first_step(&mut [&mut w], &[&g1]).unwrap();
        let nan_g = DenseTensor::from_f32_slice(&ctx, &[4], &[f32::NAN, 0.0, 0.0, 0.0]).unwrap();
        assert!(sam.second_step(&mut [&mut w], &[&nan_g], &mut base).is_err());
        let after_nan = w.to_f32_vec(&ctx).unwrap();
        for (a, b) in after_nan.iter().zip(snap.iter()) {
            assert!((a - b).abs() < 1e-5, "{label} NaN guard failed to restore weight");
        }
    };

    run_sam(ComputeContext::cpu(2).unwrap(), false, "CPU-SAM");
    run_sam(ComputeContext::cpu(2).unwrap(), true, "CPU-ASAM");
    if let Ok(dev) = CudaDevice::open_device(0) {
        if let Ok(gpu) = ComputeContext::cuda(dev, 4 * 1024 * 1024) {
            run_sam(Arc::clone(&gpu), false, "CUDA-SAM");
            run_sam(gpu, true, "CUDA-ASAM");
        }
    }
}
