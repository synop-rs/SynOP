//! Live full-hardware verification & microbenchmark suite for complete L0 `synop-hal`:
//! - Module `044`: Persistent `CpuWorkStealingPool` + multi-core BLIS 6×16 GEMM & Q4_0 GEMV
//! - Module `047`: Linux THP `mmap`/`madvise(MADV_HUGEPAGE)` NUMA slab allocator + parallel first-touch
//! - Module `058`: CUDA VMM (`expandable_segments` cross-boundary DMA), `cuFFT` (`libcufft.so.11`),
//!                 and CUDA 12.4+ GreenContext SM carveout (minimal `< 6 MiB` GPU VRAM)
//! - Modules `059`/`060`/`061`: Unified `enumerate_all_devices()` + non-panicking ROCm/Metal/Vulkan probes

use std::sync::Arc;
use std::time::Instant;

use synop_dtype::{GgufBlockCodec, GgufQ4_0Block, QuantCodecPair, RoundingMode};
use synop_hal::{
    AllocHint, CopyEndpoint, CpuDevice, CudaDevice, CudaFftService, CudaGreenContextCarveout,
    CudaVmmService, DeviceKind, HardwareDevice, HugePagePolicy, MetalDevice, NumaNodeId,
    RocmDevice, SlabBacking, StreamLeaseKind, StreamPriority, VulkanDevice, WorkStealingDeque,
    enumerate_all_devices,
};

fn pick_best_cuda_device() -> Option<Arc<CudaDevice>> {
    let devs = CudaDevice::enumerate_all().ok()?;
    let mut best: Option<(usize, Arc<CudaDevice>)> = None;
    for d in devs {
        if let Ok((free, _total)) = d.memory_info() {
            if best.as_ref().map_or(true, |(bf, _)| free > *bf) {
                best = Some((free, d));
            }
        }
    }
    best.map(|(_, d)| d)
}

#[test]
fn test_cpu_work_stealing_pool_and_multicore_gemm_gemv() {
    // 1. Direct WorkStealingDeque LIFO local + FIFO steal ordering check.
    let dq = WorkStealingDeque::with_capacity(16);
    dq.push_local(10usize);
    dq.push_local(20usize);
    dq.push_local(30usize);
    assert_eq!(dq.pop_local(), Some(30)); // LIFO local pop
    assert_eq!(dq.steal(), Some(10)); // FIFO steal from top
    assert_eq!(dq.steal(), Some(20));
    assert_eq!(dq.pop_local(), None);

    // 2. Compare 1-thread vs 16-thread BLIS 6x16 AVX2+FMA GEMM on 512x512x512.
    let (m, n, k) = (512usize, 512usize, 512usize);
    let a: Vec<f32> = (0..m * k)
        .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.02)
        .collect();
    let mut c_single = vec![0.0f32; m * n];
    let mut c_par = vec![0.0f32; m * n];

    let cpu1 = CpuDevice::with_threads(0, 1);
    let cpu16 = CpuDevice::with_threads(0, 16);

    // Warmup
    cpu1.gemm_f32(m, n, k, 1.0, &a, &b, 0.0, &mut c_single);
    cpu16.gemm_f32_parallel(m, n, k, 1.0, &a, &b, 0.0, &mut c_par);

    // Exact consistency between single-core and 16-core work-stealing GEMM + spot-check against f64.
    let mut max_diff = 0.0f32;
    for i in 0..m * n {
        max_diff = max_diff.max((c_single[i] - c_par[i]).abs());
    }
    assert!(
        max_diff < 1e-4,
        "16-thread GEMM diverged from 1-thread GEMM: max_diff={max_diff}"
    );
    for &(r, col) in &[(0, 0), (17, 33), (255, 511), (511, 0), (511, 511)] {
        let mut ref_acc = 0.0f64;
        for p in 0..k {
            ref_acc += (a[r * k + p] as f64) * (b[p * n + col] as f64);
        }
        let err = (c_par[r * n + col] as f64 - ref_acc).abs();
        assert!(err < 1e-3, "GEMM({r},{col}) error vs f64 = {err}");
    }

    let iters_1 = 5;
    let t0 = Instant::now();
    for _ in 0..iters_1 {
        cpu1.gemm_f32(m, n, k, 1.0, &a, &b, 0.0, &mut c_single);
    }
    let dt_1 = t0.elapsed().as_secs_f64() / (iters_1 as f64);

    let iters_16 = 20;
    let t1 = Instant::now();
    for _ in 0..iters_16 {
        cpu16.gemm_f32_parallel(m, n, k, 1.0, &a, &b, 0.0, &mut c_par);
    }
    let dt_16 = t1.elapsed().as_secs_f64() / (iters_16 as f64);

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let gflops_1 = flops / dt_1 / 1e9;
    let gflops_16 = flops / dt_16 / 1e9;
    let speedup = dt_1 / dt_16;
    let effective_cores = effective_cpu_quota_cores();
    println!(
        "[CPU WorkStealing BLIS GEMM 512^3] 1T: {:.2} GFLOP/s ({:.2} ms) | 16T: {:.2} GFLOP/s ({:.2} ms) | speedup: {:.2}x (effective_cores={:.1})",
        gflops_1,
        dt_1 * 1e3,
        gflops_16,
        dt_16 * 1e3,
        speedup,
        effective_cores
    );
    if effective_cores >= 8.0 {
        assert!(
            speedup > 3.0,
            "expected strong multi-core scaling (> 3x) with {effective_cores:.1} cores, got {speedup:.2}x"
        );
    }

    // 3. Multi-core AVX2+FMA Q4_0 GEMV (1024 x 1024) verified against synop-dtype scalar oracle.
    let (gm, gk) = (1024usize, 1024usize);
    let blocks_per_row = gk / 32;
    let row_bytes = blocks_per_row * 18;
    let mut w_f32 = vec![0.0f32; gm * gk];
    for (idx, v) in w_f32.iter_mut().enumerate() {
        *v = ((((idx as i32) * 13 + 5) % 61) - 30) as f32 * 0.05;
    }
    let mut w_q4 = vec![0u8; gm * row_bytes];
    GgufQ4_0Block::encode_slice(&w_f32, &mut w_q4, RoundingMode::NearestEven).unwrap();

    let x: Vec<f32> = (0..gk)
        .map(|i| (((i * 19 + 11) % 43) as f32 - 21.0) * 0.04)
        .collect();
    let mut y = vec![0.0f32; gm];

    cpu16.gemv_q4_0_f32_parallel(gm, gk, &w_q4, &x, &mut y);
    let mut max_q4_err = 0.0f32;
    for r in 0..gm {
        let row_slice = &w_q4[r * row_bytes..(r + 1) * row_bytes];
        let oracle = GgufQ4_0Block::ZEROED
            .dot_f32(row_slice, &[], &x)
            .unwrap();
        max_q4_err = max_q4_err.max((y[r] - oracle).abs());
    }
    assert!(
        max_q4_err < 1e-2,
        "16T Q4_0 GEMV diverged from synop-dtype oracle: max_err={max_q4_err}"
    );

    let q4_iters = 100;
    let t2 = Instant::now();
    for _ in 0..q4_iters {
        cpu16.gemv_q4_0_f32_parallel(gm, gk, &w_q4, &x, &mut y);
    }
    let dt_q4 = t2.elapsed().as_secs_f64() / (q4_iters as f64);
    let q4_gelem_s = ((gm * gk) as f64) / dt_q4 / 1e9;
    let q4_gbs = ((w_q4.len() + x.len() * 4) as f64) / dt_q4 / 1e9;
    println!(
        "[CPU WorkStealing Q4_0 GEMV 1024^2] 16T: {:.2} us | {:.2} GElem/s | {:.2} GB/s | max_err={:.2e}",
        dt_q4 * 1e6,
        q4_gelem_s,
        q4_gbs,
        max_q4_err
    );
}

#[test]
fn test_linux_thp_numa_slab_allocator() {
    let cpu = CpuDevice::with_threads(0, 8);
    let alloc = cpu.slab_allocator();

    // 1. Small size-class slab caching (64 KiB -> class 1)
    let mut hint_small = AllocHint::cpu_numa(NumaNodeId::UNSPECIFIED, HugePagePolicy::Default);
    hint_small.flags |= AllocHint::ZERO_INIT;
    {
        let mut s1 = cpu.allocate_numa_slab(48 * 1024, hint_small).unwrap();
        assert_eq!(s1.backing(), SlabBacking::SlabClass(1));
        assert_eq!(alloc.os_mmaps(), 1);
        assert_eq!(alloc.cache_hits(), 0);
        s1.as_slice_mut()[0] = 0xAA;
        s1.as_slice_mut()[48 * 1024 - 1] = 0x55;
    }
    {
        let s2 = cpu.allocate_numa_slab(48 * 1024, hint_small).unwrap();
        assert_eq!(s2.backing(), SlabBacking::SlabClass(1));
        assert_eq!(alloc.os_mmaps(), 1, "expected slab reuse with zero new mmap");
        assert_eq!(alloc.cache_hits(), 1, "expected 1 slab cache hit");
        assert_eq!(s2.as_slice()[0], 0, "ZERO_INIT must clear recycled slab");
        assert_eq!(s2.as_slice()[48 * 1024 - 1], 0);
    }

    // 2. Large >= 2 MiB THP mmap + parallel first-touch page faulting across worker pool.
    let mut hint_thp =
        AllocHint::cpu_numa(NumaNodeId::UNSPECIFIED, HugePagePolicy::PreferTransparent);
    hint_thp.flags |= AllocHint::FIRST_TOUCH_PARALLEL;
    let mut big = cpu.allocate_numa_slab(4 * 1024 * 1024, hint_thp).unwrap();
    assert_eq!(
        big.backing(),
        SlabBacking::OsMmap {
            mapped_len: 4 * 1024 * 1024,
            thp_advised: cfg!(target_os = "linux"),
        }
    );
    let sl = big.as_slice_mut();
    for page in 0..1024 {
        sl[page * 4096] = (page & 0xFF) as u8;
    }
    for page in 0..1024 {
        assert_eq!(sl[page * 4096], (page & 0xFF) as u8);
    }
    println!(
        "[CPU NUMA Slab + THP] slab_cache_hits={}, os_mmaps={}, 4MiB backing={:?}",
        alloc.cache_hits(),
        alloc.os_mmaps(),
        big.backing()
    );
}

#[test]
fn test_cuda_vmm_expandable_segments_live_gpu() {
    let Some(dev) = pick_best_cuda_device() else {
        eprintln!("[SKIP] No CUDA GPU detected");
        return;
    };
    let vmm = CudaVmmService::new(&dev).expect("CudaVmmService::new failed");
    let gran = vmm.min_granularity_bytes();
    assert_eq!(gran, 2 * 1024 * 1024, "expected 2 MiB CUDA VMM granularity");

    // Reserve 4 MiB contiguous virtual range (zero physical VRAM used yet).
    let va_range = vmm.reserve_va(2 * gran, 0, 0).expect("reserve_va failed");
    assert_ne!(va_range.base_va, 0);

    // Map physical chunk 0 (2 MiB) at base_va, then dynamically expand with chunk 1 at base_va + 2 MiB.
    let phys0 = vmm.create_physical(gran).expect("create_physical(0) failed");
    let phys1 = vmm.create_physical(gran).expect("create_physical(1) failed");
    vmm.map_and_enable_rw(va_range.base_va, gran, phys0)
        .expect("map chunk 0 failed");
    vmm.map_and_enable_rw(va_range.base_va + gran as u64, gran, phys1)
        .expect("map chunk 1 failed");

    // Copy 1024 f32s (4 KiB) STRADDLING the exact 2 MiB physical segment boundary!
    let n_floats = 1024usize;
    let byte_len = n_floats * std::mem::size_of::<f32>();
    let boundary_va = va_range.base_va + (gran as u64) - (byte_len as u64 / 2);
    let host_src: Vec<f32> = (0..n_floats).map(|i| (i as f32) * 1.375 - 500.0).collect();
    let mut host_dst = vec![0.0f32; n_floats];

    let stream = dev
        .create_stream(StreamPriority::Normal, StreamLeaseKind::Dedicated, None)
        .expect("create_stream failed");
    let src_bytes =
        unsafe { std::slice::from_raw_parts(host_src.as_ptr() as *const u8, byte_len) };
    let dst_bytes =
        unsafe { std::slice::from_raw_parts_mut(host_dst.as_mut_ptr() as *mut u8, byte_len) };

    // SAFETY: `[boundary_va, boundary_va + byte_len)` spans two mapped RW VMM physical chunks.
    let dev_ep = unsafe { CopyEndpoint::device_raw(dev.handle(), boundary_va as usize) };
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::host_slice(src_bytes, false),
        dev_ep,
        byte_len,
    )
    .expect("H2D cross-boundary VMM copy failed");
    dev.copy_async(
        stream.as_ref(),
        dev_ep,
        CopyEndpoint::host_slice_mut(dst_bytes, false),
        byte_len,
    )
    .expect("D2H cross-boundary VMM copy failed");
    dev.synchronize(stream.as_ref()).expect("sync failed");

    for i in 0..n_floats {
        assert_eq!(
            host_dst[i].to_bits(),
            host_src[i].to_bits(),
            "VMM cross-boundary mismatch at float {i}"
        );
    }

    // Clean teardown in exact CUDA VMM order: unmap -> release_physical -> release_va.
    vmm.unmap(va_range.base_va, gran).unwrap();
    vmm.unmap(va_range.base_va + gran as u64, gran).unwrap();
    vmm.release_physical(phys0).unwrap();
    vmm.release_physical(phys1).unwrap();
    vmm.release_va(va_range).unwrap();

    println!(
        "[GPU CUDA VMM expandable_segments] device={}, gran={} MiB, 4 MiB VA -> 2x2 MiB seamless cross-boundary bit-exact DMA PASS",
        dev.capabilities().device_name,
        gran / (1024 * 1024)
    );
}

#[test]
fn test_cuda_cufft_1d_batched_live_gpu() {
    let Some(dev) = pick_best_cuda_device() else {
        eprintln!("[SKIP] No CUDA GPU detected");
        return;
    };
    let fft = CudaFftService::new(&dev)
        .expect("CudaFftService::new error")
        .expect("libcufft.so.11 should be present on this CUDA host");
    let stream = dev
        .create_stream(StreamPriority::Normal, StreamLeaseKind::Dedicated, None)
        .unwrap();

    let nx = 1024usize;
    let batch = 16usize;
    let total_c64 = nx * batch;
    let byte_len = total_c64 * 8; // 128 KiB

    // Build known analytical complex signal on batch 0..batch:
    // x_b[n] = (b+1)*cos(2*pi*5*n/N) + i*(0.5*sin(2*pi*13*n/N)) + 0.25*exp(i*2*pi*37*n/N)
    let mut host_in = vec![[0.0f32; 2]; total_c64];
    for b in 0..batch {
        let amp = (b + 1) as f64;
        for n in 0..nx {
            let t = 2.0 * std::f64::consts::PI * (n as f64) / (nx as f64);
            let re = amp * (5.0 * t).cos() + 0.25 * (37.0 * t).cos();
            let im = 0.5 * (13.0 * t).sin() + 0.25 * (37.0 * t).sin();
            host_in[b * nx + n] = [re as f32, im as f32];
        }
    }

    let d_in = dev
        .allocate(byte_len, 256, AllocHint::device_local())
        .unwrap();
    let d_freq = dev
        .allocate(byte_len, 256, AllocHint::device_local())
        .unwrap();
    let d_back = dev
        .allocate(byte_len, 256, AllocHint::device_local())
        .unwrap();

    let in_bytes = unsafe { std::slice::from_raw_parts(host_in.as_ptr() as *const u8, byte_len) };
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::host_slice(in_bytes, false),
        CopyEndpoint::device_buf(d_in.as_ref(), 0),
        byte_len,
    )
    .unwrap();

    // Forward C2C FFT
    let t0 = Instant::now();
    fft.exec_c2c_1d(
        stream.as_ref(),
        nx,
        batch,
        false,
        d_in.as_ref(),
        d_freq.as_ref(),
    )
    .expect("cuFFT forward failed");
    dev.synchronize(stream.as_ref()).unwrap();
    let fwd_us = t0.elapsed().as_secs_f64() * 1e6;

    // Verify exact analytical spectrum on batch 0 at key bins against direct f64 DFT:
    let mut host_freq = vec![[0.0f32; 2]; total_c64];
    let freq_bytes =
        unsafe { std::slice::from_raw_parts_mut(host_freq.as_mut_ptr() as *mut u8, byte_len) };
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::device_buf(d_freq.as_ref(), 0),
        CopyEndpoint::host_slice_mut(freq_bytes, false),
        byte_len,
    )
    .unwrap();
    dev.synchronize(stream.as_ref()).unwrap();

    for &k in &[0usize, 5, 13, 37, nx - 13, nx - 5] {
        let mut ref_re = 0.0f64;
        let mut ref_im = 0.0f64;
        for n in 0..nx {
            let ang = -2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / (nx as f64);
            let (s, c) = ang.sin_cos();
            let xr = host_in[n][0] as f64;
            let xi = host_in[n][1] as f64;
            ref_re += xr * c - xi * s;
            ref_im += xr * s + xi * c;
        }
        let err_re = (host_freq[k][0] as f64 - ref_re).abs();
        let err_im = (host_freq[k][1] as f64 - ref_im).abs();
        assert!(
            err_re < 1e-2 && err_im < 1e-2,
            "cuFFT forward bin {k} mismatch: got {:?}, ref ({ref_re}, {ref_im})",
            host_freq[k]
        );
    }

    // Inverse C2C FFT -> divide by nx -> verify full batch roundtrip!
    fft.exec_c2c_1d(
        stream.as_ref(),
        nx,
        batch,
        true,
        d_freq.as_ref(),
        d_back.as_ref(),
    )
    .expect("cuFFT inverse failed");
    let mut host_back = vec![[0.0f32; 2]; total_c64];
    let back_bytes =
        unsafe { std::slice::from_raw_parts_mut(host_back.as_mut_ptr() as *mut u8, byte_len) };
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::device_buf(d_back.as_ref(), 0),
        CopyEndpoint::host_slice_mut(back_bytes, false),
        byte_len,
    )
    .unwrap();
    dev.synchronize(stream.as_ref()).unwrap();

    let mut max_rt_err = 0.0f32;
    for i in 0..total_c64 {
        let re = host_back[i][0] / (nx as f32);
        let im = host_back[i][1] / (nx as f32);
        max_rt_err = max_rt_err
            .max((re - host_in[i][0]).abs())
            .max((im - host_in[i][1]).abs());
    }
    assert!(
        max_rt_err < 1e-4,
        "cuFFT roundtrip max error too high: {max_rt_err}"
    );
    // Warmed cached-plan GPU FFT latency via CUDA hardware events (50 iterations).
    let ev0 = dev
        .record_event(stream.as_ref(), synop_hal::EventFlags::ENABLE_TIMING)
        .unwrap();
    for _ in 0..50 {
        fft.exec_c2c_1d(
            stream.as_ref(),
            nx,
            batch,
            false,
            d_in.as_ref(),
            d_freq.as_ref(),
        )
        .unwrap();
    }
    let ev1 = dev
        .record_event(stream.as_ref(), synop_hal::EventFlags::ENABLE_TIMING)
        .unwrap();
    dev.synchronize(stream.as_ref()).unwrap();
    let gpu_us = (dev.elapsed_ms(&ev0, &ev1).unwrap() as f64) * 1000.0 / 50.0;
    assert!(
        fft.plan_cache_hits() >= 51,
        "expected >= 51 cuFFT plan cache hits, got {}",
        fft.plan_cache_hits()
    );
    println!(
        "[GPU cuFFT v{}] C2C 1D nx={nx} x batch={batch} (128 KiB): cold_plan={:.1} ms | cached_gpu_exec={:.2} us | cache_hits={} | roundtrip max_err={:.2e}",
        fft.version(),
        fwd_us / 1e3,
        gpu_us,
        fft.plan_cache_hits(),
        max_rt_err
    );
}

#[test]
fn test_cuda_green_context_sm_carveout_live_gpu() {
    let Some(dev) = pick_best_cuda_device() else {
        eprintln!("[SKIP] No CUDA GPU detected");
        return;
    };
    let expected_sms = dev.capabilities().summary.multiprocessor_count;
    let gc = CudaGreenContextCarveout::carve_sms(&dev, 16)
        .expect("CudaGreenContextCarveout::carve_sms returned error")
        .expect("CUDA 12.4+ driver on this host should support GreenContext SM carveout");
    assert_eq!(gc.total_device_sms(), expected_sms);
    assert!(
        gc.carved_sms() >= 16,
        "expected >= 16 carved SMs, got {}",
        gc.carved_sms()
    );
    assert!(gc.remaining_sms() > 0);
    assert!(gc.carved_sms() + gc.remaining_sms() <= gc.total_device_sms());
    assert_ne!(gc.raw_green_ctx(), 0);
    println!(
        "[GPU CUDA GreenContext] device={}, total_sms={}, carved_sms={}, remaining_sms={}, handle=0x{:x}",
        dev.capabilities().device_name,
        gc.total_device_sms(),
        gc.carved_sms(),
        gc.remaining_sms(),
        gc.raw_green_ctx()
    );
}

/// Returns effective CPU core count respecting Linux cgroup v2 (`cpu.max`) and v1 (`cfs_quota_us`) quotas.
fn effective_cpu_quota_cores() -> f64 {
    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get() as f64)
        .unwrap_or(1.0);
    // cgroup v2: "<quota> <period>"
    if let Ok(content) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") {
        let mut parts = content.split_whitespace();
        if let (Some(q), Some(p)) = (parts.next(), parts.next()) {
            if let (Ok(qf), Ok(pf)) = (q.parse::<f64>(), p.parse::<f64>()) {
                if pf > 0.0 && qf > 0.0 {
                    return host_cores.min(qf / pf);
                }
            }
        }
    }
    // cgroup v1: cfs_quota_us / cfs_period_us
    if let (Ok(q), Ok(p)) = (
        std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
        std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    ) {
        if let (Ok(qf), Ok(pf)) = (q.trim().parse::<f64>(), p.trim().parse::<f64>()) {
            if pf > 0.0 && qf > 0.0 {
                return host_cores.min(qf / pf);
            }
        }
    }
    host_cores
}

#[test]
fn test_unified_multibackend_device_enumeration() {
    // Every backend enumerator must probe cleanly without errors on any host/container.
    let rocm = RocmDevice::enumerate_all().expect("ROCm enumeration failed");
    let metal = MetalDevice::enumerate_all().expect("Metal enumeration failed");
    let vulkan = VulkanDevice::enumerate_all().expect("Vulkan enumeration failed");
    #[cfg(target_os = "linux")]
    assert!(metal.is_empty(), "Metal must be empty on Linux");

    let all = enumerate_all_devices().expect("enumerate_all_devices failed");
    assert!(!all.is_empty());
    assert_eq!(all[0].handle().kind, DeviceKind::CPU);
    let cuda_count = all
        .iter()
        .filter(|d| d.handle().kind == DeviceKind::CUDA)
        .count();
    let vulkan_count = all
        .iter()
        .filter(|d| d.handle().kind == DeviceKind::VULKAN)
        .count();
    assert_eq!(vulkan_count, vulkan.len());
    println!(
        "[HAL Unified Enumerator] total={} devices (1 CPU + {} CUDA + {} ROCm + {} Metal + {} Vulkan)",
        all.len(),
        cuda_count,
        rocm.len(),
        metal.len(),
        vulkan_count
    );
    for d in &all {
        println!(
            "  - {:?}: {} (SM/cores={}, UMA={})",
            d.handle(),
            d.capabilities().device_name,
            d.capabilities().summary.multiprocessor_count,
            d.capabilities().supports_uma_zero_copy
        );
    }
    let expected_cuda = CudaDevice::enumerate_all().map(|v| v.len()).unwrap_or(0);
    assert_eq!(cuda_count, expected_cuda, "unified enumerator CUDA count mismatch");
    if expected_cuda == 0 {
        eprintln!("[info] no live CUDA device visible (CPU-only / CUDA_VISIBLE_DEVICES=)");
    }
}
