//! End-to-end CPU SIMD (AVX2+FMA+F16C) + Live GPU (cuBLASLt F32/TF32/F16/BF16/FP8 Tensor Core,
//! CUDA Graph Capture, and 4x Fused Quantized GEMV: Q4_0, Q4_K, MXFP4, BitNet158) verification & benchmarks.
//!
//! Total GPU buffer VRAM stays strictly < 6 MiB.

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;
use synop_dtype::*;
use synop_hal::*;

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

fn pick_best_cuda_device() -> Option<Arc<CudaDevice>> {
    let devs = CudaDevice::enumerate_all().expect("CUDA enumeration");
    devs.into_iter()
        .max_by_key(|d| d.memory_info().map(|(free, _)| free).unwrap_or(0))
}

// ============================================================================
// 1. CPU Explicit AVX2 + FMA + F16C Verification & Performance
// ============================================================================

#[test]
fn test_cpu_avx2_fma_f16c_gemm_and_quant_dots() {
    let cpu = CpuDevice::new(0);
    let probe = cpu.isa_probe();
    let vt = cpu.vtable();
    println!(
        "[CPU SIMD] detected={:?}, active={:?}, f16c={}, vlen={}B, BLIS={}x{}",
        probe.detected_isa,
        probe.active_isa,
        probe.has_f16c_or_fp16,
        probe.runtime_vlen_bytes,
        vt.preferred_mr,
        vt.preferred_nr
    );

    // DenormalGuard RAII check (x86_64 MXCSR FTZ+DAZ)
    {
        let g = DenormalGuard::enter(DenormalMode::FlushToZero);
        assert_eq!(g.applied_mode(), DenormalMode::FlushToZero);
    }

    // 1. AVX2+F16C F16/BF16/FP8 conversion bit-exactness & throughput
    let n = 8192usize;
    let src_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.0193).sin() * 4.0).collect();
    let mut f16_bits = vec![0u16; n];
    let mut f16_back = vec![0.0f32; n];
    let mut bf16_bits = vec![0u16; n];
    let mut bf16_back = vec![0.0f32; n];
    let fp8_raw: Vec<u8> = src_f32
        .iter()
        .map(|&v| F8E4M3FN::from_f32(v).to_bits())
        .collect();
    let mut fp8_back = vec![0.0f32; n];

    unsafe {
        (vt.f32_to_f16_slice)(src_f32.as_ptr(), f16_bits.as_mut_ptr(), n);
        (vt.f16_to_f32_slice)(f16_bits.as_ptr(), f16_back.as_mut_ptr(), n);
        (vt.f32_to_bf16_slice)(src_f32.as_ptr(), bf16_bits.as_mut_ptr(), n);
        (vt.bf16_to_f32_slice)(bf16_bits.as_ptr(), bf16_back.as_mut_ptr(), n);
        (vt.fp8_e4m3fn_decode_f32)(fp8_raw.as_ptr(), fp8_back.as_mut_ptr(), n);
    }
    for i in 0..n {
        assert_eq!(f16_bits[i], F16::from_f32_const(src_f32[i]).to_bits());
        assert_eq!(
            f16_back[i].to_bits(),
            F16::from_bits(f16_bits[i]).to_f32_const().to_bits()
        );
        assert_eq!(bf16_bits[i], BF16::from_f32_const(src_f32[i]).to_bits());
        assert_eq!(
            bf16_back[i].to_bits(),
            BF16::from_bits(bf16_bits[i]).to_f32_const().to_bits()
        );
        assert_eq!(
            fp8_back[i].to_bits(),
            F8E4M3FN::from_bits(fp8_raw[i]).to_f32().to_bits()
        );
    }

    // Measure AVX2+F16C vector conversion throughput
    let iters = 2000usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        unsafe { (vt.f16_to_f32_slice)(f16_bits.as_ptr(), f16_back.as_mut_ptr(), n) };
        black_box(&f16_back);
    }
    let f16_gelem = (n * iters) as f64 / t0.elapsed().as_secs_f64() / 1e9;

    let t0 = Instant::now();
    for _ in 0..iters {
        unsafe { (vt.f32_to_bf16_slice)(src_f32.as_ptr(), bf16_bits.as_mut_ptr(), n) };
        black_box(&bf16_bits);
    }
    let bf16_gelem = (n * iters) as f64 / t0.elapsed().as_secs_f64() / 1e9;

    // 2. Explicit AVX2+FMA Fused Q4_0 & MXFP4 dot vs synop-dtype scalar oracle
    let rhs_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.0117).cos() * 1.5).collect();
    let mut q4_bytes = vec![0u8; (n / 32) * 18];
    GgufQ4_0Block::encode_slice(&src_f32, &mut q4_bytes, RoundingMode::NearestEven).unwrap();
    let ref_q4 = GgufQ4_0Block::ZEROED
        .dot_f32(&q4_bytes, &[], &rhs_f32)
        .unwrap();
    let simd_q4 = cpu.dot_q4_0_f32(&q4_bytes, &rhs_f32);
    assert!(
        (simd_q4 - ref_q4).abs() < 1e-2,
        "AVX2 Q4_0 dot {simd_q4} vs ref {ref_q4}"
    );
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(cpu.dot_q4_0_f32(&q4_bytes, &rhs_f32));
    }
    let q4_gelem = (n * iters) as f64 / t0.elapsed().as_secs_f64() / 1e9;

    let mut mx_d = vec![0u8; (n / 32) * 16];
    let mut mx_s = vec![F8E8M0FNU::ONE; n / 32];
    Mxfp4Codec::encode_blocks(&src_f32, &mut mx_d, &mut mx_s, RoundingMode::NearestEven).unwrap();
    let mx_s_raw: Vec<u8> = mx_s.iter().map(|s| s.to_bits()).collect();
    let mx_view = MicroscalingBlockView::new_mx(QuantScheme::Mxfp4E2M1, &mx_d, &mx_s_raw).unwrap();
    let ref_mx = QuantizedDotF32::dot_mx_view_f32(mx_view, &rhs_f32).unwrap();
    let simd_mx = cpu.dot_mxfp4_f32(&mx_d, &mx_s_raw, &rhs_f32);
    assert!(
        (simd_mx - ref_mx).abs() < 1e-2,
        "AVX2 MXFP4 dot {simd_mx} vs ref {ref_mx}"
    );
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(cpu.dot_mxfp4_f32(&mx_d, &mx_s_raw, &rhs_f32));
    }
    let mx_gelem = (n * iters) as f64 / t0.elapsed().as_secs_f64() / 1e9;

    // 3. BLIS 6x16 AVX2+FMA GEMM correctness (256x256x256) & single-core GFLOP/s
    let (m, nn, k) = (256usize, 256usize, 256usize);
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let b: Vec<f32> = (0..k * nn).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
    let mut c = vec![0.0f32; m * nn];
    cpu.gemm_f32(m, nn, k, 1.0, &a, &b, 0.0, &mut c);
    // Spot-check 64 elements against exact f64 reference
    for r in (0..m).step_by(32) {
        for col in (0..nn).step_by(32) {
            let mut ref_v = 0.0f64;
            for p in 0..k {
                ref_v += (a[r * k + p] as f64) * (b[p * nn + col] as f64);
            }
            assert!(
                (c[r * nn + col] as f64 - ref_v).abs() < 1e-3,
                "BLIS GEMM mismatch at ({r},{col}): got {} ref {ref_v}",
                c[r * nn + col]
            );
        }
    }
    let gemm_iters = 50usize;
    let t0 = Instant::now();
    for _ in 0..gemm_iters {
        cpu.gemm_f32(m, nn, k, 1.0, &a, &b, 0.0, &mut c);
        black_box(&c);
    }
    let flops = 2.0 * (m as f64) * (nn as f64) * (k as f64) * (gemm_iters as f64);
    let gflops = flops / t0.elapsed().as_secs_f64() / 1e9;

    println!(
        "[CPU AVX2+F16C] F16->F32: {f16_gelem:.2} GElem/s | F32->BF16: {bf16_gelem:.2} GElem/s"
    );
    println!(
        "[CPU AVX2+FMA]  Q4_0 dot: {q4_gelem:.2} GElem/s | MXFP4 dot: {mx_gelem:.2} GElem/s | BLIS GEMM(256^3, 1-core): {gflops:.2} GFLOP/s"
    );
}

// ============================================================================
// 2. Live GPU cuBLASLt Tensor Core GEMM (F32, TF32, F16, BF16, FP8 E4M3FN)
//    + CUDA Graph Capture + 4x Fused Quantized GEMV (Q4_0, Q4_K, MXFP4, BitNet158)
// ============================================================================

#[test]
fn test_gpu_cublaslt_gemm_graph_and_quant_gemv() {
    let Some(dev) = pick_best_cuda_device() else {
        println!("No CUDA GPU available; skipping live GPU compute benchmark.");
        return;
    };
    let stream = dev
        .create_stream(StreamPriority::High, StreamLeaseKind::Dedicated, None)
        .unwrap();

    // Lightweight 2 MiB cuBLASLt workspace (keeps total test buffer VRAM < 6 MiB!)
    let blas = CudaBlasService::new(&dev, 2 * 1024 * 1024)
        .expect("cuBLASLt init")
        .expect("libcublasLt.so.12 should be present");
    println!(
        "[GPU cuBLASLt] version={}, fp8_tensor_core={}",
        blas.version(),
        blas.supports_fp8()
    );

    // -------------------------------------------------------------------------
    // A. cuBLASLt Tensor Core GEMM: M=N=K=512 (each F32 matrix = 1.0 MiB, F16/BF16 = 0.5 MiB, FP8 = 0.25 MiB)
    // -------------------------------------------------------------------------
    let (m, n, k) = (512usize, 512usize, 512usize);
    let a_f32: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.0625).collect();
    // B stored transposed [N, K] (row-major) -> enables Ada SM 8.9 TN FP8 Tensor Core path!
    let b_t_f32: Vec<f32> = (0..n * k).map(|i| ((i % 13) as f32 - 6.0) * 0.0625).collect();

    // Compute reference spot-check values for C[r, col] = dot(A[r, :], B_t[col, :])
    let ref_c = |r: usize, col: usize| -> f32 {
        let mut acc = 0.0f64;
        for p in 0..k {
            acc += (a_f32[r * k + p] as f64) * (b_t_f32[col * k + p] as f64);
        }
        acc as f32
    };

    // A1. F32 + TF32 Tensor Core GEMM
    {
        let da = dev.allocate(m * k * 4, 256, AllocHint::device_local()).unwrap();
        let db = dev.allocate(n * k * 4, 256, AllocHint::device_local()).unwrap();
        let dd = dev.allocate(m * n * 4, 256, AllocHint::device_local()).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(as_bytes(&a_f32), false), CopyEndpoint::device_buf(da.as_ref(), 0), m * k * 4).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(as_bytes(&b_t_f32), false), CopyEndpoint::device_buf(db.as_ref(), 0), n * k * 4).unwrap();

        for (label, allow_tf32) in [("F32 (FP32)", false), ("F32 (TF32 TC)", true)] {
            // Warmup
            blas.gemm_row_major(stream.as_ref(), m, n, k, ScalarDType::F32, ScalarDType::F32, ScalarDType::F32, true, allow_tf32, 1.0, da.as_ref(), db.as_ref(), 0.0, dd.as_ref(), None, None).unwrap();
            let ev0 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
            for _ in 0..50 {
                blas.gemm_row_major(stream.as_ref(), m, n, k, ScalarDType::F32, ScalarDType::F32, ScalarDType::F32, true, allow_tf32, 1.0, da.as_ref(), db.as_ref(), 0.0, dd.as_ref(), None, None).unwrap();
            }
            let ev1 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
            let mut out = vec![0.0f32; m * n];
            dev.copy_async(stream.as_ref(), CopyEndpoint::device_buf(dd.as_ref(), 0), CopyEndpoint::host_slice_mut(as_bytes_mut(&mut out), false), m * n * 4).unwrap();
            dev.synchronize(stream.as_ref()).unwrap();
            let ms = dev.elapsed_ms(&ev0, &ev1).unwrap() / 50.0;
            let tflops = (2.0 * (m * n * k) as f64) / (ms as f64 * 1e-3) / 1e12;
            println!("[GPU cuBLASLt {label:<14}] 512^3 | {:>6.2} us | {tflops:>6.2} TFLOPS", ms * 1000.0);
            for r in (0..m).step_by(64) {
                for c in (0..n).step_by(64) {
                    assert!((out[r * n + c] - ref_c(r, c)).abs() < 1e-2);
                }
            }
        }
    }

    // A2. BF16 Tensor Core GEMM (512^3, 0.5 MiB/matrix)
    {
        let a_bf: Vec<u16> = a_f32.iter().map(|&v| BF16::from_f32_const(v).to_bits()).collect();
        let b_bf: Vec<u16> = b_t_f32.iter().map(|&v| BF16::from_f32_const(v).to_bits()).collect();
        let da = dev.allocate(m * k * 2, 256, AllocHint::device_local()).unwrap();
        let db = dev.allocate(n * k * 2, 256, AllocHint::device_local()).unwrap();
        let dd = dev.allocate(m * n * 2, 256, AllocHint::device_local()).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(as_bytes(&a_bf), false), CopyEndpoint::device_buf(da.as_ref(), 0), m * k * 2).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(as_bytes(&b_bf), false), CopyEndpoint::device_buf(db.as_ref(), 0), n * k * 2).unwrap();

        blas.gemm_row_major(stream.as_ref(), m, n, k, ScalarDType::BF16, ScalarDType::BF16, ScalarDType::BF16, true, false, 1.0, da.as_ref(), db.as_ref(), 0.0, dd.as_ref(), None, None).unwrap();
        let ev0 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        for _ in 0..100 {
            blas.gemm_row_major(stream.as_ref(), m, n, k, ScalarDType::BF16, ScalarDType::BF16, ScalarDType::BF16, true, false, 1.0, da.as_ref(), db.as_ref(), 0.0, dd.as_ref(), None, None).unwrap();
        }
        let ev1 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        let mut out_bf = vec![0u16; m * n];
        dev.copy_async(stream.as_ref(), CopyEndpoint::device_buf(dd.as_ref(), 0), CopyEndpoint::host_slice_mut(as_bytes_mut(&mut out_bf), false), m * n * 2).unwrap();
        dev.synchronize(stream.as_ref()).unwrap();
        let ms = dev.elapsed_ms(&ev0, &ev1).unwrap() / 100.0;
        let tflops = (2.0 * (m * n * k) as f64) / (ms as f64 * 1e-3) / 1e12;
        println!("[GPU cuBLASLt BF16 TC       ] 512^3 | {:>6.2} us | {tflops:>6.2} TFLOPS", ms * 1000.0);
        for r in (0..m).step_by(64) {
            for c in (0..n).step_by(64) {
                let got = BF16::from_bits(out_bf[r * n + c]).to_f32_const();
                assert!((got - ref_c(r, c)).abs() < 0.05);
            }
        }
    }

    // A3. Ada SM 8.9 Native FP8 (E4M3FN x E4M3FN -> BF16) Tensor Core GEMM!
    if blas.supports_fp8() {
        let a_fp8: Vec<u8> = a_f32.iter().map(|&v| F8E4M3FN::from_f32(v).to_bits()).collect();
        let b_fp8: Vec<u8> = b_t_f32.iter().map(|&v| F8E4M3FN::from_f32(v).to_bits()).collect();
        let one_f32 = [1.0f32];
        let da = dev.allocate(m * k, 256, AllocHint::device_local()).unwrap();
        let db = dev.allocate(n * k, 256, AllocHint::device_local()).unwrap();
        let dd = dev.allocate(m * n * 2, 256, AllocHint::device_local()).unwrap();
        let ds_a = dev.allocate(4, 256, AllocHint::device_local()).unwrap();
        let ds_b = dev.allocate(4, 256, AllocHint::device_local()).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(&a_fp8, false), CopyEndpoint::device_buf(da.as_ref(), 0), m * k).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(&b_fp8, false), CopyEndpoint::device_buf(db.as_ref(), 0), n * k).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(as_bytes(&one_f32), false), CopyEndpoint::device_buf(ds_a.as_ref(), 0), 4).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(as_bytes(&one_f32), false), CopyEndpoint::device_buf(ds_b.as_ref(), 0), 4).unwrap();

        blas.gemm_row_major(stream.as_ref(), m, n, k, ScalarDType::F8E4M3FN, ScalarDType::F8E4M3FN, ScalarDType::BF16, true, false, 1.0, da.as_ref(), db.as_ref(), 0.0, dd.as_ref(), Some(ds_a.as_ref()), Some(ds_b.as_ref())).unwrap();
        let ev0 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        for _ in 0..100 {
            blas.gemm_row_major(stream.as_ref(), m, n, k, ScalarDType::F8E4M3FN, ScalarDType::F8E4M3FN, ScalarDType::BF16, true, false, 1.0, da.as_ref(), db.as_ref(), 0.0, dd.as_ref(), Some(ds_a.as_ref()), Some(ds_b.as_ref())).unwrap();
        }
        let ev1 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        let mut out_bf = vec![0u16; m * n];
        dev.copy_async(stream.as_ref(), CopyEndpoint::device_buf(dd.as_ref(), 0), CopyEndpoint::host_slice_mut(as_bytes_mut(&mut out_bf), false), m * n * 2).unwrap();
        dev.synchronize(stream.as_ref()).unwrap();
        let ms = dev.elapsed_ms(&ev0, &ev1).unwrap() / 100.0;
        let tflops = (2.0 * (m * n * k) as f64) / (ms as f64 * 1e-3) / 1e12;
        println!("[GPU cuBLASLt FP8 E4M3FN TC ] 512^3 | {:>6.2} us | {tflops:>6.2} TFLOPS", ms * 1000.0);
        for r in (0..m).step_by(64) {
            for c in (0..n).step_by(64) {
                let got = BF16::from_bits(out_bf[r * n + c]).to_f32_const();
                assert!((got - ref_c(r, c)).abs() < 0.25, "FP8 TC mismatch at ({r},{c}): got={got} ref={}", ref_c(r, c));
            }
        }
    }

    // -------------------------------------------------------------------------
    // B. 4x Fused GPU Quantized GEMV (M=1024, K=1024 -> weight buffer <= 0.56 MiB!)
    //    + CUDA Graph Capture & Replay verification!
    // -------------------------------------------------------------------------
    let (gm, gk) = (1024usize, 1024usize);
    let w_f32: Vec<f32> = (0..gm * gk).map(|i| ((i as f32) * 0.0073).sin() * 2.0).collect();
    let x_f32: Vec<f32> = (0..gk).map(|i| ((i as f32) * 0.0191).cos() * 1.2).collect();

    let dx = dev.allocate(gk * 4, 256, AllocHint::device_local()).unwrap();
    let dy = dev.allocate(gm * 4, 256, AllocHint::device_local()).unwrap();
    dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(as_bytes(&x_f32), false), CopyEndpoint::device_buf(dx.as_ref(), 0), gk * 4).unwrap();

    let gemv = CudaQuantGemvEngine::compile(dev.as_ref()).expect("compile quant GEMV kernels");
    let graph_svc = CudaGraphService::new(&dev);

    // B1. GGUF Q4_0 Fused GEMV + CUDA Graph Capture!
    {
        let mut w_q4 = vec![0u8; gm * (gk / 32) * 18];
        GgufQ4_0Block::encode_slice(&w_f32, &mut w_q4, RoundingMode::NearestEven).unwrap();
        let dw = dev.allocate(w_q4.len(), 256, AllocHint::device_local()).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(&w_q4, false), CopyEndpoint::device_buf(dw.as_ref(), 0), w_q4.len()).unwrap();

        gemv.launch_q4_0(dev.as_ref(), stream.as_ref(), dw.as_ref(), dx.as_ref(), dy.as_ref(), gm, gk).unwrap();
        let ev0 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        for _ in 0..100 {
            gemv.launch_q4_0(dev.as_ref(), stream.as_ref(), dw.as_ref(), dx.as_ref(), dy.as_ref(), gm, gk).unwrap();
        }
        let ev1 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        let mut y_gpu = vec![0.0f32; gm];
        dev.copy_async(stream.as_ref(), CopyEndpoint::device_buf(dy.as_ref(), 0), CopyEndpoint::host_slice_mut(as_bytes_mut(&mut y_gpu), false), gm * 4).unwrap();
        dev.synchronize(stream.as_ref()).unwrap();
        let ms_direct = dev.elapsed_ms(&ev0, &ev1).unwrap() / 100.0;
        let bw = (w_q4.len() as f64) / (ms_direct as f64 * 1e-3) / 1e9;
        println!("[GPU GEMV GGUF Q4_0         ] 1024^2 | {:>6.2} us | {bw:>6.1} GB/s (weight read)", ms_direct * 1000.0);

        // Verify against synop-dtype CPU oracle across all 1024 rows!
        let row_bytes = (gk / 32) * 18;
        for r in 0..gm {
            let ref_y = GgufQ4_0Block::ZEROED.dot_f32(&w_q4[r * row_bytes..(r + 1) * row_bytes], &[], &x_f32).unwrap();
            assert!((y_gpu[r] - ref_y).abs() < 1e-3, "Q4_0 GEMV mismatch at row {r}: gpu={} cpu={ref_y}", y_gpu[r]);
        }

        // Capture 10-launch chain into CUDA Graph & replay!
        let graph = graph_svc.capture(stream.as_ref(), || {
            for _ in 0..10 {
                gemv.launch_q4_0(dev.as_ref(), stream.as_ref(), dw.as_ref(), dx.as_ref(), dy.as_ref(), gm, gk)?;
            }
            Ok(())
        }).expect("CUDA graph capture");
        let gev0 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        for _ in 0..10 {
            graph.launch_on(stream.as_ref()).unwrap();
        }
        let gev1 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        let mut y_graph = vec![0.0f32; gm];
        dev.copy_async(stream.as_ref(), CopyEndpoint::device_buf(dy.as_ref(), 0), CopyEndpoint::host_slice_mut(as_bytes_mut(&mut y_graph), false), gm * 4).unwrap();
        dev.synchronize(stream.as_ref()).unwrap();
        let ms_graph = dev.elapsed_ms(&gev0, &gev1).unwrap() / 100.0;
        assert_eq!(graph.replay_count(), 10);
        assert_eq!(y_graph, y_gpu);
        println!("[GPU CUDA Graph Q4_0 x10    ] 1024^2 | {:>6.2} us/kernel (captured replay == direct)", ms_graph * 1000.0);
    }

    // B2. GGUF Q4_K Fused GEMV
    {
        let mut w_q4k = vec![0u8; gm * (gk / 256) * 144];
        GgufQ4KBlock::encode_slice(&w_f32, &mut w_q4k, RoundingMode::NearestEven).unwrap();
        let dw = dev.allocate(w_q4k.len(), 256, AllocHint::device_local()).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(&w_q4k, false), CopyEndpoint::device_buf(dw.as_ref(), 0), w_q4k.len()).unwrap();

        gemv.launch_q4_k(dev.as_ref(), stream.as_ref(), dw.as_ref(), dx.as_ref(), dy.as_ref(), gm, gk).unwrap();
        let ev0 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        for _ in 0..100 {
            gemv.launch_q4_k(dev.as_ref(), stream.as_ref(), dw.as_ref(), dx.as_ref(), dy.as_ref(), gm, gk).unwrap();
        }
        let ev1 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        let mut y_gpu = vec![0.0f32; gm];
        dev.copy_async(stream.as_ref(), CopyEndpoint::device_buf(dy.as_ref(), 0), CopyEndpoint::host_slice_mut(as_bytes_mut(&mut y_gpu), false), gm * 4).unwrap();
        dev.synchronize(stream.as_ref()).unwrap();
        let ms = dev.elapsed_ms(&ev0, &ev1).unwrap() / 100.0;
        let bw = (w_q4k.len() as f64) / (ms as f64 * 1e-3) / 1e9;
        println!("[GPU GEMV GGUF Q4_K         ] 1024^2 | {:>6.2} us | {bw:>6.1} GB/s (weight read)", ms * 1000.0);

        let row_bytes = (gk / 256) * 144;
        for r in 0..gm {
            let ref_y = GgufQ4KBlock::ZEROED.dot_f32(&w_q4k[r * row_bytes..(r + 1) * row_bytes], &[], &x_f32).unwrap();
            assert!((y_gpu[r] - ref_y).abs() < 2e-3, "Q4_K GEMV mismatch at row {r}: gpu={} cpu={ref_y}", y_gpu[r]);
        }
    }

    // B3. OCP MXFP4 Fused GEMV
    {
        let mut w_d = vec![0u8; gm * (gk / 32) * 16];
        let mut w_s = vec![F8E8M0FNU::ONE; gm * (gk / 32)];
        Mxfp4Codec::encode_blocks(&w_f32, &mut w_d, &mut w_s, RoundingMode::NearestEven).unwrap();
        let w_s_raw: Vec<u8> = w_s.iter().map(|s| s.to_bits()).collect();
        let dd = dev.allocate(w_d.len(), 256, AllocHint::device_local()).unwrap();
        let ds = dev.allocate(w_s_raw.len(), 256, AllocHint::device_local()).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(&w_d, false), CopyEndpoint::device_buf(dd.as_ref(), 0), w_d.len()).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(&w_s_raw, false), CopyEndpoint::device_buf(ds.as_ref(), 0), w_s_raw.len()).unwrap();

        gemv.launch_mxfp4(dev.as_ref(), stream.as_ref(), dd.as_ref(), ds.as_ref(), dx.as_ref(), dy.as_ref(), gm, gk).unwrap();
        let ev0 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        for _ in 0..100 {
            gemv.launch_mxfp4(dev.as_ref(), stream.as_ref(), dd.as_ref(), ds.as_ref(), dx.as_ref(), dy.as_ref(), gm, gk).unwrap();
        }
        let ev1 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        let mut y_gpu = vec![0.0f32; gm];
        dev.copy_async(stream.as_ref(), CopyEndpoint::device_buf(dy.as_ref(), 0), CopyEndpoint::host_slice_mut(as_bytes_mut(&mut y_gpu), false), gm * 4).unwrap();
        dev.synchronize(stream.as_ref()).unwrap();
        let ms = dev.elapsed_ms(&ev0, &ev1).unwrap() / 100.0;
        let bw = ((w_d.len() + w_s_raw.len()) as f64) / (ms as f64 * 1e-3) / 1e9;
        println!("[GPU GEMV OCP MXFP4         ] 1024^2 | {:>6.2} us | {bw:>6.1} GB/s (weight read)", ms * 1000.0);

        let rb_d = (gk / 32) * 16;
        let rb_s = gk / 32;
        for r in 0..gm {
            let v = MicroscalingBlockView::new_mx(
                QuantScheme::Mxfp4E2M1,
                &w_d[r * rb_d..(r + 1) * rb_d],
                &w_s_raw[r * rb_s..(r + 1) * rb_s],
            ).unwrap();
            let ref_y = QuantizedDotF32::dot_mx_view_f32(v, &x_f32).unwrap();
            assert!((y_gpu[r] - ref_y).abs() < 1e-3, "MXFP4 GEMV mismatch at row {r}: gpu={} cpu={ref_y}", y_gpu[r]);
        }
    }

    // B4. BitNet 1.58 I2_S Add-Only Fused GEMV
    {
        let bn = BitNet158Codec::DEFAULT_I2S;
        let mut w_p = vec![0u8; bn.required_dst_bytes(gm * gk).unwrap()];
        let mut w_s = vec![0.0f32; bn.required_scale_f32s(gm * gk).unwrap()];
        bn.encode_from_f32(&w_f32, &mut w_p, &mut w_s, RoundingMode::NearestEven).unwrap();
        let dp = dev.allocate(w_p.len(), 256, AllocHint::device_local()).unwrap();
        let ds = dev.allocate(w_s.len() * 4, 256, AllocHint::device_local()).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(&w_p, false), CopyEndpoint::device_buf(dp.as_ref(), 0), w_p.len()).unwrap();
        dev.copy_async(stream.as_ref(), CopyEndpoint::host_slice(as_bytes(&w_s), false), CopyEndpoint::device_buf(ds.as_ref(), 0), w_s.len() * 4).unwrap();

        gemv.launch_bitnet158(dev.as_ref(), stream.as_ref(), dp.as_ref(), ds.as_ref(), dx.as_ref(), dy.as_ref(), gm, gk).unwrap();
        let ev0 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        for _ in 0..100 {
            gemv.launch_bitnet158(dev.as_ref(), stream.as_ref(), dp.as_ref(), ds.as_ref(), dx.as_ref(), dy.as_ref(), gm, gk).unwrap();
        }
        let ev1 = dev.record_event(stream.as_ref(), EventFlags::ENABLE_TIMING).unwrap();
        let mut y_gpu = vec![0.0f32; gm];
        dev.copy_async(stream.as_ref(), CopyEndpoint::device_buf(dy.as_ref(), 0), CopyEndpoint::host_slice_mut(as_bytes_mut(&mut y_gpu), false), gm * 4).unwrap();
        dev.synchronize(stream.as_ref()).unwrap();
        let ms = dev.elapsed_ms(&ev0, &ev1).unwrap() / 100.0;
        let bw = ((w_p.len() + w_s.len() * 4) as f64) / (ms as f64 * 1e-3) / 1e9;
        println!("[GPU GEMV BitNet158 I2_S    ] 1024^2 | {:>6.2} us | {bw:>6.1} GB/s (weight read)", ms * 1000.0);

        let rb_p = gk / 4;
        let rb_s = gk / 128;
        for r in 0..gm {
            let ref_y = bn.dot_f32_add_only(&w_p[r * rb_p..(r + 1) * rb_p], &w_s[r * rb_s..(r + 1) * rb_s], &x_f32).unwrap();
            assert!((y_gpu[r] - ref_y).abs() < 1e-3, "BitNet158 GEMV mismatch at row {r}: gpu={} cpu={ref_y}", y_gpu[r]);
        }
    }

    dev.shutdown().unwrap();
}
